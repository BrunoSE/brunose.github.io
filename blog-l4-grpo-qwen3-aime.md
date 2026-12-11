# 2.5% to 22.5% on Zero-Shot AIME on a Single Colab L4: What Actually Moves GRPO Under a 4,096-Token Budget

Thirty steps of LoRA GRPO on one 24 GB Colab L4 take Qwen3-4B from 2.50% to 22.50% on zero-shot AIME 2024 + 2025, and three failed runs show which knobs mattered.

- Published: December 11, 2026
- Author: Bruno Stefoni
- Tags: Reinforcement Learning, GRPO, Evaluation, Infrastructure
- HTML version: https://brunose.github.io/blog-l4-grpo-qwen3-aime.html

---

*Follow-up to [Part 2: Zero-Shot AIME & Diagnostics](https://brunose.github.io/blog-inkling-aime-diagnostics.md), [Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md), and [Introspective Oversight on Inkling-2-Mini](https://brunose.github.io/blog-inkling-introspective-oversight.md).*

In Part 2 of this series, we put full-precision BF16 `Qwen/Qwen3-4B` through our fixed **4,096-token** zero-shot AIME 2024+2025 benchmark (`60` problems × `2` attempts = `120` rollouts) on a single Google Colab L4. The result was dramatic:

- With **thinking enabled**, `Qwen3-4B` scored **`2.50%`** (`3/120`), not because it failed at math (`3/3 = 100.0%` when it finished!), but because **`117/120` (`97.5%`)** slammed into the 4,096-token wall (`110` still inside `<think>`).
- With **thinking disabled**, completion jumped to `75.8%`, lifting overall accuracy to **`20.83%`** (`25/120`), at the cost of collapsing conditional precision (`success | completed`) from `100.0%` down to **`27.5%`**.

That left an obvious open challenge: **can pure single-GPU reinforcement learning on one 24 GB Colab L4 train `Qwen3-4B` to keep its chain-of-thought precision while escaping its 4,096-token truncation cliff, and match Thinking-OFF (`20.83%`) zero-shot on AIME 24+25?**

The short answer is **yes**. Training exclusively on Hendrycks `MATH` Levels 3-4 (strictly verified 0 exact and 0 near-duplicate overlap against AIME 24/25, Polaris 1/8, and `MATH-500`), **30 steps of single-L4 BF16 LoRA GRPO** lifted `Qwen/Qwen3-4B` from **`2.50%` to `22.50%`** on zero-shot AIME 24+25 (**`+20.00 pp [+10.83, +29.17]`**, **`15 Wins / 0 Regressions / 45 Ties`**, `9.0×` Base, edging past Thinking-OFF on point estimate) while holding **`84.4%` `success | completed`** (3× higher than Thinking-OFF's `27.5%`), and transferred **`7.0×`** (`1.04% → 7.29%`) onto unseen Polaris `1/8` Olympiad problems.

Just as valuable as the win were the **three failure modes** we hit and isolated along the way: a dead-flat low-LR null run, a **high-truncation curriculum reversal** observed across two separate hard-dataset switches (including one continuous-AdamW control that ruled out KL explosion), and a sharp **KL-collapse cliff** in Steps 39-43.

## 1. Making BF16 LoRA GRPO Fit and Fly on One 24 GB L4

Our first prototype used Hugging Face `model.generate()` on 4-bit NF4 QLoRA and then BF16 LoRA. Both fit comfortably in VRAM (`8.2 GB` and `12.8 GB`), but decode speed crawled at `29-46 tok/s`, projecting `14-23 CU` (6-10 hours) for just 30 steps.

Switching rollout generation to **colocated `vLLM 0.34.0` (`sleep(level=1)` / `wake_up()`)** alongside **BF16 LoRA (`r=16, alpha=32`, all 7 Qwen3 projections)** unlocked a `5×-8×` throughput jump (`210-275 tok/s` per-run mean) on the exact same 24 GB L4 at a rock-steady **`18.25 GB` peak VRAM** across 60 sleep/wake cycles (`18.24 GB` on the 30-step and 43-step runs).

Four small engineering fixes made multi-hour Colab L4 runs reliable:

1.  **Freeing vLLM's logical VRAM cap after `sleep()`:** `vLLM`'s `InprocClient` called `torch.cuda.set_per_process_memory_fraction(~0.713)`, so PyTorch threw OOM during Phase B backward even with `13.0-13.4 GiB` of physical GPU VRAM freed. Adding `torch.cuda.set_per_process_memory_fraction(1.0)` right after `llm.sleep(level=1)` fixed it cleanly.
2.  **Std-flooring GRPO advantages (`advantage_std_floor = 0.25`):** Standard GRPO divides by each group's reward std. When an all-correct group differs by only `0.005` in a length tiebreaker, naive normalization amplifies noise into `±1.7` advantages, matching the magnitude of a real right-vs-wrong group. Flooring the denominator at `0.25` keeps outcome-mixed groups dominant (`±1.7`) while keeping length signals proportional to real token savings.
3.  **Empirical vLLM-vs-HF policy sync logging:** Every step logs mean `|log p_vllm - log p_hf_policy|`, `|log p_vllm - log p_hf_ref|`, and `non_trunc_eos_rate` (which stayed `1.0` on every step across all runs). Across training, policy diff stayed tight (`0.006-0.022`) while reference diff trended upward as the policy moved (reaching `0.305` on Stage 1 and `1.173` on `c=0.50`), confirming live LoRA weight sync without guessing.
4.  **Colab resilience:** A 30-second remote stdout heartbeat thread eliminated Colab's idle websocket drops across multi-hour runs (4.1 hours on the 60-step run), atomic checkpoint tarballs at `--save-every 5` plus a dedicated midpoint tarball at `steps // 2` guaranteed adapter survival, and a rolling 3-step `--max-kl` circuit-breaker stopped runaway KL automatically before burning credits.

## 2. Zero-Leakage Data and Reward Design

We initially tested Polaris as a cold-start training set on Base `Qwen3-4B`, and hit **100% cold-start starvation**: both smokes truncated every rollout at `4,096` tokens (`12/12` on Polaris `2/8..5/8` and `16/16` on Polaris `7/8`), leaving `0` mixed groups and `0.0` gradient norm.

Moving to **Hendrycks `MATH` train Levels 3-4 (`math_l3_l4`, `2,048` problems)** broke cold-start starvation immediately (step-1 accuracy of `56-69%` and `31-44%` truncation, averaging `67.7%` / `32.3%` across Option 1). Before any training step, our dataset loader enforces **strictly 0 exact matches** (whitespace-normalized and alphanumeric-only) **and 0 near-duplicates** (5-word shingle Jaccard `>= 0.50`) against all four held-out evaluation sets:

- AIME 2024 (`30` problems)
- AIME 2025 (`30` problems)
- Polaris `1/8` OOD split (`6,956` problems)
- `MATH-500` (`500` problems)

Our reward function never grades anything inside `<think>` and strictly gates conciseness on getting the exact rational answer right:

``` text
reward = 1.0 * correct
       + 0.1 * think_closed_nonempty
       + 0.1 * valid_boxed_outside_think
       + c   * correct * (1.0 - output_tokens / 4096)
```

Because the conciseness term multiplies by `correct`, a short wrong answer gets **`0.0`** conciseness bonus. Every single AIME and Polaris evaluation below reports **outcome-only exact accuracy** (`correct == 1.0`), never the shaped training reward, with **95% bootstrap CIs (`10,000` task resamples, `seed=42`, computed via `tinker-inspect diff v0.4.0` for all paired deltas)**.

## 3. The Full Progression on Zero-Shot AIME 2024+2025

All thinking-mode arms ran under identical BF16 sampling settings (`temperature=0.6`, `top_p=0.95`, `max_tokens=4096`, `reasoning_parser=qwen3`, `60` problems × `2` attempts = `120` rollouts with `0` errors on completed rows; Option 1 ended on launcher timeout at `116` rollouts / `58` tasks and Stage 1 at `119` rollouts / `60` tasks; Base Think-ON and Thinking-OFF ran on `vLLM 0.34.0` while adapter evaluations ran on `vLLM 0.35.0`):

| Arm (`Qwen/Qwen3-4B`, BF16, 4,096 tok) | Overall \[95% CI\] | AIME 24 / 25 | Completed (`succ|done`) | Mean Out Tok | End KL | Paired vs. Base (10k boot) |
|----|---:|---:|----|---:|---:|----|
| Base Think-ON | `2.50% [0.00%, 6.67%]` (`3/120`) | `0.0%` / `5.0%` | `2.5%` (`100.0%`) | `4,087` | `0.000` | baseline |
| Option 1: `math_l3_l4`, `lr=2e-5`, `c=0.10` (`58` tasks) | `2.59% [0.00%, 6.90%]` (`3/116`) | `3.3%` / `1.8%` | `2.6%` (`100.0%`) | `4,084` | `0.0006` | `+0.00 pp [-3.45, +4.31]` (`1W/2R/55T`) |
| Stage 1 S30: `math_l3_l4`, `lr=1.5e-4` const, `c=0.25`, `4×4` | `14.17% [6.67%, 22.50%]` (task-weighted; `17/119` rollouts) | `16.7%` / `11.7%` | `16.8%` (`85.0%`) | `3,872` | `0.175` | **`+11.67 pp [+5.00, +19.17]` (`10W/0R/50T`)** |
| Curr-60 Mid S30: `math_l3_l4`, `lr=1.5e-4` cos, `c=0.25`, `4×4` | `13.33% [6.67%, 21.67%]` (`16/120`) | `13.3%` / `13.3%` | `13.3%` (`100.0%`) | `3,965` | `0.034` | **`+10.83 pp [+4.17, +18.33]` (`9W/0R/51T`)** |
| Stage 2 S11: `math_l5_polaris` (from S1), `kl_b=0.02` | `5.00% [0.83%, 10.83%]` (`6/120`) | `6.7%` / `3.3%` | `5.0%` (`100.0%`) | `4,014` | `1.056` | `+2.50 pp [-1.67, +8.33]` (`2W/1R/57T`) |
| Curr-60 Final S60: `+math_l4_l5` (Steps 31-60, cont. AdamW) | `5.83% [1.67%, 11.67%]` (`7/120`) | `5.0%` / `6.7%` | `5.8%` (`100.0%`) | `4,017` | `0.362` | `+3.33 pp [+0.83, +6.67]` (`4W/0R/56T`) |
| Base Thinking-OFF (ref, `temp=0.7`, `top_p=0.8`) | `20.83% [12.50%, 30.00%]` (`25/120`) | `20.0%` / `21.7%` | `75.8%` (`27.5%`) | `2,512` | n/a | reference |
| **`c=0.50` Mid S30: `math_l3_l4`, `lr=1.5e-4` cos, `c=0.50`, `4×6`** | **`22.50% [13.33%, 33.33%]`** (`27/120`) | **`23.3%` / `21.7%`** | **`26.7%` (`84.4%`)** | **`3,695`** | **`0.125`** | **`+20.00 pp [+10.83, +29.17]` (`15W/0R/45T`)** |
| `c=0.50` Final S43: KL collapse (`--max-kl 0.8` tripped) | `1.67% [0.00%, 4.17%]` (`2/120`) | `1.7%` / `1.7%` | `3.3%` (`50.0%`) | `4,067` | `1.687` | `-20.83 pp` vs. Mid-30 (`1W/16R/43T`) |

[![Zero-shot AIME 2024+2025 progression across all Qwen3-4B single-L4 GRPO arms](https://brunose.github.io/assets/blog/l4_grpo_aime_progression.webp)](https://brunose.github.io/assets/blog/l4_grpo_aime_progression.webp)

*Zero-shot AIME 24+25 accuracy (with 95% task bootstrap CIs) across all `Qwen/Qwen3-4B` single-L4 GRPO experiments at a fixed 4,096-token budget. Pure low-truncation `math_l3_l4` (`c=0.50`, `4×6`) reaches 22.50% at Step 30 (`15W/0R`), edging past Thinking-OFF (20.83%) on point estimate while keeping 84.4% conditional accuracy.*

Three key paired comparisons from `c=0.50` Mid-30 (`22.50%`):

- **vs. Base Think-ON (`2.50%`):** **`+20.00 pp [+10.83, +29.17]`**, **`15 Wins / 0 Regressions / 45 Ties`** (`9.0×` accuracy, `10.7×` completion rate, `-392` mean output tokens).
- **vs. Stage 1 S30 (`14.17%`):** **`+8.33 pp [+3.33, +14.17]`**, **`9 Wins / 0 Regressions / 51 Ties`** (statistically significant strict dominance with zero regressions).
- **vs. Base Thinking-OFF (`20.83%`):** **`+1.67 pp [-5.83, +8.33]`** (`6W / 3R / 51T`, matching and edging past Thinking-OFF on point estimate), while maintaining **3× higher `success | completed` (`84.4%` vs. `27.5%`)**. On AIME, a completed Thinking-ON rollout is right 5 out of 6 times; a completed Thinking-OFF rollout is right just over 1 in 4 times.

## 4. Three Controlled Lessons From the Failure Modes

The cleanest part of running controlled ablations on the exact same codebase and `seed=42` data is seeing *why* each knob moved the needle.

### Lesson 1: Learning Rate and Advantage Scale Make or Break LoRA GRPO (`2.59% → 14.17%`)

Option 1 (`lr=2e-5`, `kl_beta=0.02`, `c=0.10`) trained cleanly for 30 steps (`5.68 CU` est) and moved zero-shot AIME by **`+0.00 pp`** (`2.59%`, `1W/2R/55T`). Why? Under `advantage_std_floor=0.25`, `c=0.10` gave shaping-only groups tiny `grad_norm ~ 0.0015` and pinned KL at `0.0006`.

Raising `lr` to **`1.5e-4`** (matching standard LoRA RL), loosening `kl_beta` to **`0.005`**, and raising `c` to **`0.25`** on the exact same `seed=42` prompts compressed `math_l3_l4` output tokens by **`-41.7%`** (`3,114 → 1,816` in Steps 21-30), cut training cost from `5.68 CU` down to **`4.17 CU`** because shorter rollouts ran faster, and jumped zero-shot AIME to **`14.17%`** (`10W/0R`). A second independent run with cosine LR (`Curr-60 Mid S30`) replicated the jump at **`13.33%`** (`9W/0R`, paired diff `-0.83 pp [-5.83, +4.17]`).

### Lesson 2: Switching to Harder High-Truncation Problems Reverses Compression (Observed Twice)

After hitting `14.17%` on `math_l3_l4`, our intuition was classic curriculum learning: move up to harder competition math (`math_l5_polaris`, `50%` MATH Level 5 + `50%` Polaris `4/8..7/8`) to push AIME higher.

Instead, **Stage 2 (`math_l5_polaris`) regressed AIME from `14.17%` down to `5.00%`** (`-9.17 pp [-15.83, -3.33]`, `0W / 9R / 51T`). Inspecting the regressed problems showed it did not forget math (`6/6 = 100%` when completed); it **un-learned conciseness** (`aime24_01`: `2,596 → 4,096` tok; `aime24_12`: `1,991 → 4,096` tok).

At first we blamed cold-AdamW shock, `kl_beta=0.02` pulling back toward verbose Base, and `kl=1.056` (Stage 2 also differed in `G=6`, `lr=4e-5`, and warmup, and stopped at Step 11). So we ran a **clean single-trajectory control (`Curr-60`)**: one continuous AdamW optimizer from scratch, `kl_beta=0.005`, cosine LR, `math_l3_l4` for Steps 1-30 → `math_l4_l5` for Steps 31-60. The handoff at Step 31 was silky-smooth (`kl`: `0.034 → 0.039 → 0.052`, finishing at `0.362`), and training accuracy on `math_l4_l5` rose `58.1% → 67.5%`. **And AIME still regressed significantly from `13.33%` (Step 30) down to `5.83%` (Step 60)** (`-7.50 pp [-14.17, -1.67]`, `2W / 9R / 49T`, `mean_tok` rebounding `3,965 → 4,017`, `100%` `succ|comp`)!

[![Comparison of low-truncation math_l3_l4 wins vs high-truncation curriculum reversals](https://brunose.github.io/assets/blog/l4_grpo_curriculum_reversal.webp)](https://brunose.github.io/assets/blog/l4_grpo_curriculum_reversal.webp)

*Across three low-truncation `math_l3_l4` runs (`10.8-21.2%` trunc in Steps 21-30), 30 steps of GRPO produced 5.3×-9.0× AIME jumps, while both switches to harder high-truncation datasets (`math_l4_l5` at `31.9-41.9%` trunc and `math_l5_polaris` at `56%` mean trunc, per-step `16.7-91.7%`) re-lengthened AIME `<think>` chains and reversed the gain.*

**The mechanism is straightforward once you see it:** On `math_l3_l4` (`10.8-21.2%` truncation across the higher-LR runs, vs. `32.3%` in low-LR Option 1), most problems are solvable well below the limit, so outcome reward and accuracy-gated conciseness push in the **same direction**. On harder `math_l4_l5` (`31.9-41.9%` trunc; median `1,399` tokens on correct rollouts, `2,375-2,847` batch mean including truncations) and `math_l5_polaris` (`56%` mean trunc; median `2,183` tokens on correct rollouts, `3,322` batch mean including truncations), far more rollouts hit the wall and solving the harder tail takes longer chains. Even though Phase-2 training tokens in `Curr-60` trended down from `2,847 → 2,375` across Steps 31-60, the stronger `+1.0` outcome reward on long correct chains outweighed the `+0.25` conciseness bonus on unseen hard problems, pulling AIME eval tokens back up (`3,965 → 4,017`) and pushing rollouts back over the 4,096-token cliff.

That diagnosis pointed straight to the winning run: **stay 100% on low-truncation `math_l3_l4`**, increase group size to `G=6` (`24` rollouts/step), and raise strictly accuracy-gated conciseness to `c=0.50`. By Steps 21-30, `math_l3_l4` averaged `1,653` tokens at **`88.8%` accuracy** (`10.8%` trunc; Step 30 itself was `75.0%`, `1,958` tokens, `25.0%` trunc) and the Step-30 midpoint jumped AIME to **`22.50%`** (`15W/0R`).

### Lesson 3: The KL-Collapse Cliff in Steps 39-43

Even on pure `math_l3_l4`, pushing past the sweet spot hit a sharp collapse captured inside the exact same run (`l4_grpo_math34_60step_4x6_c05_r2`):

- **Steps 1-30 (sweet spot):** Across 10-step windows (Steps 1-10 → Steps 21-30), `math_l3_l4` mean accuracy rose `80.0% → 88.8%`, mean tokens fell `2,570 → 1,653`, 10-step mean `kl` rose smoothly `0.0075 → 0.0970` (Step 30: `0.1248`), and 10-step mean `grad_norm` stayed `0.008-0.018` (per-step `0.0036-0.0446`). Mid-30 hit **`22.50%`** on AIME.
- **Steps 31-38 (early KL warning signs):** Mean tokens stayed low (`1,636`, even touching `100%` accuracy at `793` tokens on Step 38), but `kl` had already jumped to `0.274-0.404` on Steps 32-35 (about 3× Step 30), with Step 35 dipping to `58.3%` accuracy and `grad_norm=0.154`.
- **Steps 39-43 (collapse):** `grad_norm` spiked to **`0.670`** at Step 39 and **`0.831`** at Step 41, driving `kl` through `0.673 → 1.136 → 1.687` across Steps 41-43 (Steps 31-40 → Steps 41-43 means: accuracy crashed `85.4% → 56.9%`, tokens rebounded `1,598 → 2,424`). Our `--max-kl 0.8` breaker tripped cleanly at Step 43, and evaluating Final-43 confirmed total collapse on AIME (**`22.50% → 1.67%`**, `-20.83 pp [-30.83, -11.67]`, `1W / 16R / 43T`).

[![Training trajectory of c=0.50 math_l3_l4 showing compression to Step 30/38 and the Step 39-43 KL collapse cliff](https://brunose.github.io/assets/blog/l4_grpo_kl_cliff.webp)](https://brunose.github.io/assets/blog/l4_grpo_kl_cliff.webp)

*Training accuracy, mean output tokens, and KL divergence across Steps 1-43 of the `c=0.50` `math_l3_l4` run. Step 30 (`kl=0.125`) delivered 22.50% on AIME; after an initial KL bump in Steps 32-35 and a 793-token Step 38, Step 39-41 gradient spikes drove KL to 1.687 and collapsed Step 43 to 1.67%.*

## 5. OOD Polaris `1/8` Transfer and Direct Comparison vs. `Inkling-2-Mini`

To check whether single-L4 compression generalized beyond AIME, we evaluated Base `Qwen3-4B`, Stage 1 S30, and `c=0.50` Mid-30 on the **exact same `48` OOD Polaris `1/8` Olympiad tasks** (`48` × `2` = `96` rollouts @ `4,096` tokens) from Parts 1 and 2:

| Model / Arm (Exact 48 OOD Polaris 1/8 Tasks @ 4,096 tok) | Overall \[95% CI\] | Completed (`succ|done`) | Trunc `<think>` | Mean Out Tok | Paired vs. Qwen Base |
|----|---:|----|---:|---:|----|
| `Qwen/Qwen3-4B` Base Think-ON | `1.04% [0.00%, 3.12%]` (`1/96`) | `4.2%` (`25.0%`) | `95.8%` | `4,016` | baseline |
| `Qwen/Qwen3-4B` Stage 1 S30 (`c=0.25`) | `6.25% [1.04%, 12.50%]` (`6/96`) | `17.7%` (`35.3%`) | `77.1%` | `3,776` | `+5.21 pp [+0.00, +11.46]` (`5W/1R`) |
| **`Qwen/Qwen3-4B` `c=0.50` Mid-30 \[Best L4 RL\]** | **`7.29% [2.08%, 13.54%]`** (`7/96`) | **`22.9%` (`31.8%`)** | **`74.0%`** | **`3,640`** | **`+6.25 pp [+1.04, +12.50]` (`6W/1R/41T`)** |
| `Inkling-2-Mini` Base CoT (`effort=0.2`) | `25.00%` (`24/96`) | `56.2%` (`44.4%`) | `38.5%` | `2,855` | reference |
| `Inkling-2-Mini` Base TIR (`effort=0.2`) | `30.21%` (`29/96`) | `56.2%` (`53.7%`) | `25.0%` | `3,103` | reference |
| `Inkling-2-Mini` TIR RL v2 Step-16 (`$0.00`) | `50.00%` (`48/96`) | `82.3%` (`60.8%`) | `11.5%` | `2,568` | reference |

Two honest takeaways from putting both models on the exact same 48 tasks:

1.  **Genuine 7.0× OOD transfer from Hendrycks `MATH` L3-L4:** Single-L4 GRPO lifted `Qwen3-4B` from `1.04% → 7.29%` (`+6.25 pp [+1.04, +12.50]`, `6W/1R/41T`) and cut thinking truncation from `95.8% → 74.0%`, even though it never saw a single Polaris problem during training.
2.  **Architecture + effort conditioning + TIR still matter enormously at 4,096 tokens:** Even after a 9× AIME jump and 7× Polaris jump, a 4B dense model without native effort conditioning or Python TIR still has `73-77%` of rollouts hitting the 4,096-token limit (`88/120` on AIME, `74/96` on Polaris `1/8`), whereas `Inkling-2-Mini` (26.4B total / ~3.4-5.4B active Looped MoE with native `effort=0.2` and Python TIR) reaches `50.0%` on Polaris `1/8` (`TIR RL v2`, which scores `76.7%` on AIME) and `80.8%` on AIME 24+25 (`TIR RL v1`) under the same token cap.

## 6. Cost Breakdown and Practical Takeaways

Across this whole project (bring-up smoke tests, 6 L4 training runs covering 3 completed runs, 2 KL-breaker stops at Steps 11 and 43, and 1 Step-3 stall at `2.18 CU`, plus 10 completed BF16 evaluations on AIME 24+25 and OOD Polaris 1/8), total billed account spend over this period was **`57.82 CU`** (`196.64 → 138.82 CU`, of which **`53.16 CU`** was on the L4 runs themselves and the remainder covered Inkling async v3 and the observer evals from the Introspective Oversight post), leaving `138.82 CU` of our 200 CU monthly Colab Pro+ plan unused. Reproducing just the winning **`c=0.50` Step-30 run + AIME evaluation** takes **`~6.9-7.3 CU` (~3.0 hours on one L4)**.

If you are running budget-constrained reasoning RL on a single GPU, four rules came directly out of these runs:

1.  **Colocated `vLLM sleep/wake` + BF16 LoRA works cleanly on a 24 GB L4** (`18.25 GB` peak VRAM, `210-275 tok/s`) once you reset `set_per_process_memory_fraction(1.0)` after `sleep(level=1)` and keep a 30-second stdout heartbeat alive.
2.  **Check `Ended How` and `kl` before scaling steps:** A flat run at `kl=0.0006` needs more LR/signal, not more steps; a spike past `kl > 0.5` needs a circuit-breaker and midpoint checkpointing.
3.  **Under a tight token cap, low-truncation training data beats hard high-truncation curricula:** Training on `math_l3_l4` (`10.8-21.2%` trunc across our higher-LR runs) aligns outcome reward and conciseness; switching to `math_l4_l5` (`31.9-41.9%` trunc) or `math_l5_polaris` (`56%` mean trunc) re-lengthens AIME `<think>` chains and reverses zero-shot AIME gains.
4.  **Always keep midpoint checkpoints:** In our winning run, Step 30 (`kl=0.125`) hit **`22.50%`** (`15W/0R`) while Step 43 (`kl=1.687`) collapsed to `1.67%`. Saving intermediate checkpoints turned a late-run KL cliff into our best checkpoint and a clean diagnostic boundary.

------------------------------------------------------------------------

### Series Links

- **Part 1:** [From 25.0% to 46.9% on Unseen Olympiad Math for \$0.00 on Free Inkling-2-Mini](https://brunose.github.io/blog-inkling-tir-rl.md)
- **Part 2:** [Closing the RL Diagnostic Loop: 80.8% on Zero-Shot AIME, 50.0% on OOD Olympiad, and Why a 4,096-Token Budget Broke Qwen3-4B](https://brunose.github.io/blog-inkling-aime-diagnostics.md)
- **Diagnostics Tool:** [Why Your RL Logs Lie: Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md)
- **Part 3:** [Training a Model to Audit Itself for \$0.00: Replicating and Stress-Testing Introspective Oversight on Inkling-2-Mini](https://brunose.github.io/blog-inkling-introspective-oversight.md)

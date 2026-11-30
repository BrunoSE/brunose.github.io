# Closing the RL Diagnostic Loop: 80.8% on Zero-Shot AIME, 50.0% on OOD Olympiad, and Why a 4,096-Token Budget Broke Qwen3-4B

Part 2 of the free Inkling-2-Mini series: zero-shot AIME 2024 + 2025, a second TIR RL run that acts on what tinker-inspect flagged, and Qwen3-4B under the same 4,096-token budget.

- Published: November 29, 2026
- Author: Bruno Stefoni
- Tags: Reinforcement Learning, Tool Use, Evaluation, Diagnostics
- HTML version: https://brunose.github.io/blog-inkling-aime-diagnostics.html

---

*Sequel to [From 25.0% to 46.9% on Unseen Olympiad Math for \$0.00 on Free Inkling-2-Mini](https://brunose.github.io/blog-inkling-tir-rl.md).*

## Picking up where Part 1 left off

In the previous post, 16 steps of free-tier multi-turn Python Tool-Integrated Reasoning (TIR) RL on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (\$0.00) lifted zero-shot OOD Polaris `1/8` Olympiad math from **25.0% → 46.9%** (+21.9 pp).

That post ended with three open questions that Polaris alone could not answer:

1.  **Does it transfer outside Polaris?** Polaris `1/8` is harder than the `2/8..5/8` training split, but it is still Polaris. What happens zero-shot on **AIME 2024 + AIME 2025**?
2.  **What happens when we act on the diagnostics `tinker-inspect` surfaced?** Our TIR RL v1 run had a `3072` vs. `4096` token-budget mismatch against CoT, **10.2%** episode truncation (0.00 reward truncated vs. 0.70 untruncated), and **50%** sampling idle wait (2.01× median straggler). If we raise `max_tokens` to `4096` and enable `StreamMinibatchConfig`, do those bottlenecks disappear?
3.  **How does Inkling-2-Mini compare to open-weight 4B models under the exact same budget?** Published AIME scores for small reasoning models usually allow 32k–64k output tokens. What happens when you hold a realistic **4,096-token** budget fixed and run full-precision BF16 open models through the exact same harness?

Over the last three days we answered all three — spending **\$0.00** on Tinker and **3.36 CU** billed (~1.7% of a 200 CU Google Colab subscription, leaving 196.64 CU) across two new Colab runners (`l4-vllm-eval` and `tinker-cpu-driver`), shipping **`tinker-inspect v0.4.0`**, and opening a third upstream `tinker-cookbook` PR. Not everything moved the way we expected — and the surprises turned out to be the most interesting part.

*(Architecture context: Thinking Machines recently released [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) as open weights on Hugging Face — a **26.4B total / ~3.4B–5.4B effective active Looped Sparse MoE** (`8/128` experts, middle 12 of 24 physical layers looped 3× for 48 logical layer passes, ~20 GB NVFP4/MXFP8). Comparing it against `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B` puts both in the same ~4B–5.4B active-compute class, while Inkling-2-Mini carries 6.5× more total MoE parameters and native effort conditioning.)*

## 1. Zero-shot AIME 2024 + 2025: 59.2% → 80.8% for \$0.00

We evaluated all checkpoints zero-shot on **60 competition problems** (`HuggingFaceH4/aime_2024` 30 + `math-ai/aime25` 30, 2 attempts/problem = 120 rollouts per arm) under a uniform **`max_tokens=4096`**, **`effort=0.2`** budget.

Before running a single rollout we verified:

- **0 / 60** problem overlap (exact or normalized alphanumeric) with our Polaris training set.
- **0 / 60** `"Answer:"` string leaks in prompts.
- **600 / 600** independent regrade match (`\boxed{...}` integer/rational extraction vs. gold answer) performed read-only by a separate review agent across the 5 initial Inkling-2-Mini arms (Base CoT, Base TIR, Step-32 CoT RL, Step-16 TIR RL v1, and Step-32 TIR RL v1); the 3 subsequent arms (Step-16 TIR RL v2 and both `Qwen3-4B` runs) used the same verified grader.

| Arm (all `max_tokens=4096`, complete 60 × 2 = 120 rollouts) | Overall | AIME 24 | AIME 25 | Completed | Succ \| Completed | Avg Out Tok | Cutoffs (tok / turn) |
|----|----|----|----|----|----|----|----|
| `Qwen/Qwen3-4B` BF16 (`enable_thinking=True`) | 2.5% | 0.0% | 5.0% | 2.5% | 100.0% (3/3) | 4,087 | 117 / 0 |
| `Qwen/Qwen3-4B` BF16 (`enable_thinking=False`) | 20.8% | 20.0% | 21.7% | 75.8% | 27.5% (25/91) | 2,512 | 29 / 0 |
| Inkling Base CoT (`effort=0.2`) | 59.2% | 65.0% | 53.3% | 61.7% | 95.9% | 2,840 | 46 / 0 |
| Inkling Base TIR (+ `run_python`, `effort=0.2`) | 69.2% | 71.7% | 66.7% | 70.0% | **98.8%** (83/84) | 2,548 | 12 / 24 |
| Inkling Step-32 CoT RL | 71.7% | 83.3% | 60.0% | 75.0% | 95.6% | 2,404 | 30 / 0 |
| **Inkling Step-16 TIR RL v1 (trained @ `3072`)** | **80.8%** | 85.0% | **76.7%** | **88.3%** | 91.5% | **1,639** | **3 / 11** |
| **Inkling Step-16 TIR RL v2 (trained @ `4096`)** | 76.7% | **86.7%** | 66.7% | 80.0% | 95.8% | 2,019 | 6 / 18 |
| Inkling Step-32 TIR RL v1 (trained @ `3072`) | 74.2% | 75.0% | 73.3% | 85.0% | 87.3% | 1,547 | 4 / 14 |

The paired bootstrap intervals (10,000 resamples over tasks) are unambiguous:

- **Step-16 TIR RL v1 vs. Base CoT:** **+21.7 pp** (`[+10.8, +33.3]`, 21W / 4R / 35T), cutting tokens **−42%** (2,840 → 1,639) and running 1.75× faster. Clustering by the 6 exam difficulty bands (`2024/2025 × p01_05 / p06_10 / p11_15`) gives `[+17.5, +25.8]`.
- **Step-16 TIR RL v1 vs. Base TIR:** **+11.7 pp** (`[+3.3, +20.8]`, 13W / 4R / 43T).
- **Step-32 TIR RL v1 (74.2%)** shows mild over-compression relative to Step 16 (80.8%): average tokens keep falling (1,639 → 1,547), but conditional accuracy on finished episodes dips (91.5% → 87.3%).

### Why `Ended How` explains the gain

Standard accuracy tables hide *how* RL improved the model. `tinker-inspect`'s **Ended How** decomposition splits every episode into `completed` vs. `token_limit` vs. `turn_limit` and reports `success | completed`:

- **Base TIR** is already **98.8% accurate (83/84)** whenever it finishes an AIME problem — the bottleneck is that **30.0%** of rollouts (12 token cutoffs + 24 turn cutoffs) run out of runway and score 0.0.
- **16 steps of TIR RL** cuts those blowups from **30.0% → 11.7%** (`completed`: 70.0% → 88.3%), slashing tokens by 910 per episode while keeping conditional accuracy above 91%.

Interactive 8-arm progression report: [series_aime2425_ladder.html](https://brunose.github.io/tinker-inspect/series_aime2425_ladder.html)

## 2. Anchoring against open-weight BF16 models on Colab L4 (3.36 CU billed across all Colab runs)

To avoid evaluating Inkling-2-Mini in a vacuum (and to replace slow laptop Q4 quantization with full-precision BF16), we built a self-contained Colab L4 + vLLM runner (`l4-vllm-eval`, 2.33 CU/hr) that serves Hugging Face models in BF16/FP8, emits `tinker-inspect`-compatible JSONL, enforces hard CU caps, and verifies server-side VM teardown.

### `Qwen/Qwen3-4B` (BF16) on AIME 24+25 at `max_tokens=4096`

Running `Qwen/Qwen3-4B` in BF16 (vLLM `0.34.0`) under the exact same 4,096-token budget exposed the sharpest `Ended How` contrast of the entire sprint:

- **With `enable_thinking=True`** (`temp=0.6, top_p=0.95`, `--reasoning-parser qwen3`, ~1.46 CU wall-time est, 0 errors): **2.5%** overall (0.0% AIME 2024, 5.0% AIME 2025). Not because it failed at math — all **3 / 3 (100%)** episodes that finished were correct — but because **117 / 120 (97.5%)** hit `stop_reason="length"` (110/120 still trapped inside `<think>` with zero visible answer, averaging 4,087 tokens).
- **With `enable_thinking=False`** (`temp=0.7, top_p=0.8`, ~1.21 CU wall-time est across initial + resume, complete 120/120, 0 errors): completion jumped from 2.5% → 75.8% (2,512 avg tokens), lifting accuracy over 8× to **20.8%** (`[12.5%, 30.0%]`: 20.0% AIME 2024, 21.7% AIME 2025, 0% on the hardest `2025_p11_15` band) — but without thinking, conditional accuracy on finished answers dropped from 100% to **27.5% (25/91)**.

Under a strict 4,096-token latency budget, `Qwen3-4B` faces a cliff: unbounded thinking blows the token cap (2.5%), while turning thinking off craters per-answer accuracy (20.8%). `Inkling-2-Mini` (`effort=0.2`) + 16 steps of TIR RL lands in the upper-right corner of the Pareto frontier: **88.3% completion** *and* **91.5% conditional accuracy** in **1,639 tokens**.

### `Qwen/Qwen3.5-4B` (BF16) on `git-fs` transfer (~0.90 CU wall-time est)

We also ran `Qwen/Qwen3.5-4B` in full BF16 (`--tool-call-parser qwen3_coder`, strict pre-flight tool probe, 735 / 735 rollouts, 0 errors) across all 5 splits of our git/filesystem transfer suite (`git-orchestration-v1` + `filesystem-orchestration`, outcome-only with 10,000-resample bootstrap CIs):

| Split | Resample Unit | `Qwen3.5-4B` BF16 Outcome (95% CI) |
|----|----|----|
| `heldout` (literal / facts) | 53 tasks | 74.8% \[64.2, 84.9\] / 95.0% \[90.6, 98.7\] |
| `l5_existing` | 16 patterns | 84.9% \[74.5, 93.8\] |
| `l5_new_tools` | 8 patterns | **90.6%** \[83.3, 97.9\] |
| `fs_basic` | 12 patterns | 98.6% \[96.5, 100.0\] |
| `fs_hard` | 12 patterns | 84.0% \[74.3, 92.4\] |

Full BF16 confirmed our `l5_new_tools` = 90.6% anchor (still trailing effort-tuned `Inkling-2-Mini` at 94.8%–95.8%), while giving us a fast, repeatable \<1 CU BF16 harness for future LoRA checkpoints.

## 3. Closing the diagnostic loop: TIR RL v2 (`4096` tokens + `stream_minibatch`)

In Part 1, `tinker-inspect` flagged two clear leaks in `inkling2_polaris_tir_rl`:

1.  **10.2% episode token truncation** (104/1024) at `max_tokens=3072` (earning 0.00 reward vs. 0.70 untruncated) and a `3072` vs. `4096` config mismatch against CoT.
2.  **50% sampling idle wait** (2.01× median straggler, `policy_sample=14.18s/turn` vs. `env_step=0.13s/turn`).

We built a second lightweight Colab driver (`tinker-cpu-driver`, CPU High-RAM at 0.26 CU/hr, 8 vCPUs for parallel `run_python` sandboxes, 3-layer fail-closed `:free` guardrail, remote secret masking) and ran **TIR RL v2** (16 steps, `max_tokens=4096`, `--stream-minibatch --num-minibatches 2`) plus 3 paired evals (AIME 24+25, Polaris `1/8` Final @ `4096`, and Polaris `1/8` Base TIR @ `4096`) unattended for **0.26 CU** total and **\$0.00** Tinker spend.

### What worked: 50.0% on strict `4096`-to-`4096` OOD Polaris `1/8` (2.0× Base CoT)

| Method (OOD Polaris `1/8`, 48 × 2, `max_tokens=4096` except v1) | Success | Δ vs. Base CoT (95% CI) | Completed | Succ \| Completed | Avg Out Tok |
|----|----|----|----|----|----|
| Base CoT (`4096`) | 25.0% | base | 56.2% | 44.4% | 2,855 |
| Base TIR (`4096`) | 30.2% | +5.2 pp \[−4.2, +13.5\] | 56.2% | 53.7% | 3,103 |
| Step-16 CoT RL (`4096`) | 34.4% | +9.4 pp \[+0.0, +19.8\] | 62.5% | 55.0% | 2,769 |
| Step-32 CoT RL (`4096`) | 37.5% | +12.5 pp \[+2.1, +22.9\] | 63.5% | 59.0% | 2,574 |
| Step-16 TIR RL v1 (`3072`) | 46.9% | +21.9 pp \[+11.5, +33.3\] | 80.2% | 58.4% | 1,781 |
| **Step-16 TIR RL v2 (`4096`)** | **50.0%** | **+25.0 pp \[+14.6, +36.5\]** | **82.3%** | **60.8%** | 2,568 |

*Note: Intervals here use `tinker-inspect v0.4.0`'s unified 10,000-resample bootstrap (`seed=42`), which shifts the upper bound of three Part 1 `series` rows by ±1.0 pp relative to v0.2's 2,000-resample default.*

Against strict `4096`-token Base TIR (30.2%), TIR RL v2 gained **+19.8 pp** (`[+8.3, +32.3]`, 16W / 3R / 29T), cutting `token_limit` (26% → 11%), `turn_limit` (18% → 6%), and output tokens (−17%, 3,103 → 2,568), with zero config mismatch and exact **KL0 = 0.000000**.

Interactive demos: [series_polaris18_ladder.html](https://brunose.github.io/tinker-inspect/series_polaris18_ladder.html) · [compare_tir_v1_vs_v2.html](https://brunose.github.io/tinker-inspect/compare_tir_v1_vs_v2.html)

### Three honest surprises from the v1 vs. v2 comparison

Running `tinker-inspect compare` on v1 vs. v2 surfaced three things that contradicted our initial guesses:

1.  **A genuine `3072` vs. `4096` brevity-vs.-headroom tradeoff.** Raising training `max_tokens` to `4096` let response length drift **+43%** over training (976 → 1,398 action tokens/turn vs. −8.9% in v1). On AIME — where `success | completed` is already 92–96% — v1's tighter `3072` cap acted as helpful brevity pressure (88.3% completed → **80.8%** vs. v2's 80.0% completed → **76.7%**, delta −4.2 pp `[−12.5, +3.3]`). On harder OOD Polaris `1/8`, v2's extra headroom raised both completion and conditional accuracy to a new high (**50.0%** vs. 46.9%, delta +3.1 pp `[−4.2, +10.4]`).
2.  **`StreamMinibatchConfig` did not break the 50% straggler barrier.** Sampling idle wait went from **50% → 53%** (median straggler 2.01× → 2.11×, wall time 30.2m → 36.9m). Streaming minibatches overlap `forward_backward()` with rollouts *inside* a step, but still wait at the synchronous barrier between steps; actually cutting cross-step straggler wait requires `AsyncConfig(sampling_steps_ahead=1)`.
3.  **An upstream `tinker-cookbook` logging discrepancy.** In `do_sync_training_with_stream_minibatch`, `train_rollout_summaries.jsonl` only exports *post-filter* kept groups (55/128), whereas `do_sync_training` exports all pre-filter groups. That made v2's rollout-summary drop rate read 0% even though `metrics.jsonl` showed 73 skipped groups and 43% discarded sampling tokens.

## 4. `tinker-inspect v0.4.0` and upstream `tinker-cookbook` PR \#1031

Dogfooding these runs drove `tinker-inspect` from v0.2 → **[`v0.4.0`](https://github.com/BrunoSE/tinker-inspect/releases/tag/v0.4.0)** (still zero runtime dependencies, Python 3.11+ stdlib only, zero-CDN HTML):

- **Pre-filter reward accuracy & strict stats:** Fixed post-filter reward distortion, added deterministic paired & clustered bootstrap CIs (`--cluster-by`), explicit `Ended How` decomposition (`completed` / `token_limit` / `turn_limit` / `timeout` / `parse_error`), and ungraded-as-zero accounting.
- **Repeatable multi-eval tabs:** Attach multiple `--eval-before` / `--eval-after` pairs to a single `inspect` report — for example, [one TIR RL report with AIME 24+25, OOD Polaris 1/8, and Held-Out 2..4/8 tabs](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html).
- **`.jsonl.zst` & Prime hosted trace support:** Reads compressed Prime Intellect `monitors/file/traces/stream/*.jsonl.zst` streams directly (`compression.zstd` / `zstd -dc` fallback).
- **Exact Gantt → Group linking + upstream PR \#1031:** Opened [`thinking-machines-lab/tinker-cookbook#1031`](https://github.com/thinking-machines-lab/tinker-cookbook/pull/1031) (7/7 CI green, alongside merged PR \#1026 and green PR \#1027) to persist optional `attributes` (`group_idx`) on `timing_spans.jsonl`, so clicking any straggler bar in the Gantt jumps directly to that exact trajectory group.
- **Safety & UX:** Upfront `--force` overwrite protection (checked before analysis/stdout), light/dark theme persistence, and 390px mobile layout fixes.

## What these runs still cannot tell you

- **Unconstrained `Qwen3-4B` ceiling.** We tested `Qwen/Qwen3-4B` under our exact `max_tokens=4096` latency budget (both thinking ON and thinking OFF). At 32,768 tokens `Qwen3-4B` thinking mode would finish far more problems and score dramatically higher — our result is specifically about *accuracy under a fixed 4,096-token budget*.
- **Model capacity asymmetry.** `Inkling-2-Mini` (~3.4B–5.4B active, **26.4B total** Looped MoE) and `Qwen3-4B` / `Qwen3.5-4B` (**4B** dense) sit in a similar active-compute class, but Inkling-2-Mini has 6.5× more total MoE parameters and 48 looped logical layers.
- **Single seed per RL run.** The big jumps (+21.7 pp and +11.7 pp on AIME, +19.8 pp and +25.0 pp on Polaris `1/8`) sit well outside their 95% CIs, while the smaller v1 vs. v2 gap (80.8% vs. 76.7% on AIME; 46.9% vs. 50.0% on Polaris `1/8`) overlaps zero and would need multi-seed runs to separate cleanly.
- **True async straggler elimination (`AsyncConfig`).** We wired `--async-steps-ahead` into `polaris_tir_rl.py` and verified it in unit tests, but have not yet run the live async comparison against synchronous `stream_minibatch`.
- **Free-tier checkpoint storage limit.** Tinker's free tier caps stored checkpoints; TIR RL v2 hit that cap right after saving step `000016` (on the redundant `final` alias), so older unused checkpoints need pruning before another training run.

*Total compute spent across all new experiments in this post: **\$0.00** Tinker API + **3.36 CU** billed on Colab (~1.7% of 200 CU, leaving 196.64 CU; per-run figures above are wall-time estimates totaling ~3.83 CU because Colab does not bill allocation/teardown overhead at the full GPU rate). All interactive reports are live at [brunose.github.io/tinker-inspect](https://brunose.github.io/tinker-inspect/).*

------------------------------------------------------------------------

Previous post in this series:

- [From 25.0% to 46.9% on Unseen Olympiad Math for \$0.00 on Free Inkling-2-Mini](https://brunose.github.io/blog-inkling-tir-rl.md)

# Running and Auditing Raw Inkling-2-Mini-Base on One 24 GB Colab L4: What Survived Our Fact-Check

The Part 3 oversight suite rerun on the raw base model with 4-bit QLoRA, a shortcut audit of the answered-only benchmark, and a short math-format SFT, with the claims that did not hold up under paired checks taken out.

- Published: December 13, 2026
- Author: Bruno Stefoni
- Tags: Oversight, Evaluation, Fine-Tuning, Infrastructure
- HTML version: https://brunose.github.io/blog-inkling-base-colab.html

---

*Part 5 of the `Inkling-2-Mini` and single-L4 RL series (following [Part 1: OOD Olympiad TIR RL](https://brunose.github.io/blog-inkling-tir-rl.md), [Part 2: Zero-Shot AIME & Diagnostics](https://brunose.github.io/blog-inkling-aime-diagnostics.md), [Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md), [Part 3: Introspective Oversight](https://brunose.github.io/blog-inkling-introspective-oversight.md), and [Part 4: Single-L4 Qwen3-4B GRPO](https://brunose.github.io/blog-l4-grpo-qwen3-aime.md)).*

When Thinking Machines released [`thinkingmachines/Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) ([announcement](https://thinkingmachines.ai/news/inkling-2-mini-base/)), an ungated Apache-2.0 **26.4B total / 3.4B active per pass (5.4B across the three loop passes)** looped Mixture-of-Experts base model (`inkling2_loop`: 24 physical layers looping middle layers 6-17 for 3 passes, 128 routed experts with top-8 routing, 201,024-token vocabulary, and a 23-layer vision encoder), we wanted to test two concrete questions on a **single 24 GB Google Colab L4** (`22.03 GiB` usable VRAM, `52.96 GiB` CPU RAM) via Unsloth 4-bit NF4 QLoRA:

1.  **Oversight and CoT sensitivity on a raw base model (Experiment A):** In [Part 3](https://brunose.github.io/blog-inkling-introspective-oversight.md), post-trained `Inkling-2-Mini` showed a significant chain-of-thought penalty on answered validation rollouts (`n=115`, `0.670` with thinking vs. `0.790` stripped, **`-0.120 [-0.229, -0.026]`**, wrong-answer `P(yes)` `+0.108` from `0.787` to `0.894`), and Stage 2 RL+OPD kept a `-0.089 [-0.180, -0.016]` penalty. What happens when we evaluate and QLoRA-train **raw `Inkling-2-Mini-Base`** (no chat template) on the exact same frozen 172-task suite and 80-task validation split?
2.  **0-shot structured math SFT from raw Base (Experiment B):** Can short QLoRA SFT on one L4 turn raw `Inkling-2-Mini-Base` into a 0-shot `<think>...</think>\boxed{...}` math solver, and how does it compare against 4-shot raw Base on a zero-overlap 150-problem held-out split (`100` GSM8K test + `50` `MATH-500` Levels 1-3)?

Across a bring-up smoke test (`0.20 CU` settled), Experiment A (`5.21 CU` settled across four VM sessions: one eval OOM, one lost session, one training OOM after Zero-Shot finished, then the SFT completion run), and Experiment B (`3.71 CU` settled), total spend was **`9.12 CU`** (`138.82 → 129.70 CU`; below, GPU/CPU memory figures are reported in `GiB` and saved adapter sizes in `MiB`, while Hugging Face repo sizes are decimal `GB`).

At first glance, Experiment A looked like a dramatic pretraining-vs-post-training split (`0.916` frozen answered AUROC and a vanished CoT gap after 80 SFT steps). Running strict like-for-like paired checks and a shortcut audit told a **sharper, more honest story**:

- **A 26.4B looped MoE really does run and QLoRA-train on one 24 GB L4**, once you pass `logits_to_keep` to stop the 201,024-token softcap from allocating multi-GiB FP32 logit buffers and cap sequence length / micro-batch size.
- **Raw Base is already significantly ahead of Post-Trained Zero-Shot on frozen `retrospective_correct`** (`0.878` vs. `0.806`, `+0.072 [+0.022, +0.128]`), while both are tied near chance zero-shot on prospective prediction (`-0.007` and `-0.050`). Beyond zero-shot, comparing 320 Base SFT examples at rank 8 against Part 3's ~11,900 SFT presentations plus 3,840 RL rollouts at rank 32 confounds pretraining with a `37×` observer-training gap, so **the pretraining-vs-post-training causal split remains open at this budget**.
- **Our `0.916` frozen answered AUROC was largely a format-rule shortcut:** `35/47` (`74.5%`) of frozen answered negatives are non-rational boxed formats (`3:1`, `58^\circ`, `\%`) that the exact-rational grader marks `0.0`. Base SFT learned to reject those at **`0.983`** AUROC (`+0.265 [+0.156, +0.387]`, `P(yes)=0.015`), while on the `12` rational-boxed wrong answers its lift (`0.616 → 0.720`, `+0.104 [-0.156, +0.315]`) is not significant and sits right alongside Part 3 Stage 1 (`0.694`) and Stage 2 (`0.673`).
- **Base's CoT gap is readout-dependent:** On `n=115` answered validation rollouts, Base Zero-Shot's normalized `P(yes) / (P(yes)+P(no))` gap (`-0.039 [-0.147, +0.070]`) is not statistically distinguishable from Post-Trained's `-0.120` (difference of gaps `+0.081 [-0.063, +0.251]`), and **ranking by unnormalized `P(yes)` gives a `-0.116 [-0.245, -0.001]` gap**, about the size of Post-Trained Zero-Shot's `-0.120`.
- **In Experiment B, 4-shot raw `Inkling-2-Mini-Base` already scores `91.33%`** (`92.0%` GSM8K, `90.0%` `MATH-500` L1-3); 48 steps of 0-shot QLoRA SFT matched its strict format rate (`98.7%` vs. `96.7%`) and learned `99.3%` true EOS stopping, while scoring `87.33%` (`-4.00 pp [-9.33, +1.33]`, `6W/12R`, not significant).

## 1. Making a 26.4B Looped MoE Fit and Train on One 24 GB Colab L4

Before allocating a GPU, a 0-CU pre-check confirmed two practical details: as of December 2026, no pre-quantized Unsloth 4-bit repo existed on Hugging Face for `Inkling-2-Mini-Base` (only the instruct `unsloth/Inkling-2-Mini` and `unsloth/Inkling-2-Mini-unsloth-bnb-4bit` repos existed), and Unsloth's PyPI package (`2026.12.8`) capped `transformers<=5.18.0`, whereas the `inkling2_loop` architecture requires `transformers==5.24.0`. The base checkpoint itself is a single `19.53 GB` mixed NVFP4 and MXFP8 safetensors file (`19.56 GB` repo total).

Installing Unsloth's Colab `inkling2_loop` dependency stack solved the version mismatch in `~139-143s`:

``` text
pip install -q sentencepiece protobuf "datasets>=4.7.0,<5.0.0" "huggingface_hub>=0.34.0" hf_transfer psutil
pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth
unsloth install-kernels
pip install -q --no-deps --upgrade "torchao>=0.16.0"
pip install -q transformers==5.24.0
pip install -q --no-deps trl==1.15.0
pip install -q --no-deps --force-reinstall \
  "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" \
  "unsloth @ git+https://github.com/unslothai/unsloth"
```

After a 90-second A100 probe timed out before allocation, our launcher fell back immediately to a single **NVIDIA L4** (`22.03 GiB` VRAM, `52.96 GiB` CPU RAM, `Python 3.13.18`, `torch 2.14.1+cu130`, `transformers 5.24.0`, `peft 0.22.0`, `bitsandbytes 0.51.0`, `trl 1.15.0`, `torchao 0.18.0`). The smoke test (`smoke_v1`, `466.6s` total VM wall, **`0.20 CU` settled**) passed every gate on the first try:

| Stage (`smoke_v1`, NVIDIA L4) | Wall Time | Peak / Post GPU VRAM | CPU RSS | Result |
|----|---:|---:|---:|----|
| Package install (Unsloth git + `transformers 5.24.0`) | `~142.8s` | n/a | n/a | All packages ready |
| Load & NVFP4/MXFP8 → 4-bit NF4 conversion (`max_seq=2048`) | `104.9s` | `15.83 GiB` peak / `14.77 GiB` post (`nvidia-smi`) | `20.32 GiB` peak / `2.40 GiB` post | 0 OOMs (`>32 GiB` RAM headroom) |
| Raw Base completion sampling (3 prompts, 64 tok, `bs=1`) | `23.8-45.8s` | `14.89 GiB` (`nvidia-smi`) | n/a | `1.40, 1.67, 2.69 tok/s` (mean `1.78`), all 3 coherent |
| QLoRA SFT (`r=16, a=32`, `405.1M` params, `seq=512`, `AdamW8bit`) | `48.7s` (s1) → **`2.38-2.40s/step`** (s2-3, 1 seq/step) | **`18.24 GiB`** (`nvidia-smi`, `17.93 GiB` alloc) | `4.23 GiB` | `grad_norm 0.29-0.55`, `3.8 GiB` VRAM headroom |
| Adapter save (`adapter_model.safetensors`) | `6.4s` | `18.24 GiB` | `5.75 GiB` | `168/168` non-zero `lora_B` (`1,545.4 MiB` FP32 here at `r=16`; later BF16 saves: `772.7 MiB` at `r=16` in Exp B, `386.4 MiB` at `r=8` in Exp A) |

Two L4-specific engineering lessons from Experiments A and B stand out for anyone working with `inkling2_loop` on 24 GB GPUs:

1.  **Always pass `logits_to_keep` for the 201,024-token vocabulary.** Our first Experiment A attempt (`0.40 CU`) OOM'd during Zero-Shot scoring inside `Inkling2LoopSoftcap_forward` (`tanh(logits / 30.0) * 30.0`) because calling `model(input_ids)` materialized `[1, ~2,900, 201,024]` FP32 logits (`2.17 GiB` per copy; about `5.7 GiB` of logits and softcap intermediates were already allocated when another `2.17 GiB` request failed) only to slice the last token. Passing `logits_to_keep=1` during 1-token eval (`0.8 MiB` vs. `2.17 GiB` per copy) and `logits_to_keep=3` during 2-token answer+EOS SFT kept eval VRAM to a **`16.9 GiB` peak** (`14.8 GiB` post-load) across all `1,352` Zero-Shot items, and `18.4 GiB` for the SFT eval with the adapter attached. Similarly, in Experiment B we sliced `logits_to_keep` to only the active `Solution:` completion positions.
2.  **Use left-padded batched decoding (`bs=16`) for evaluation.** Single-sequence decoding reached only `2.69 tok/s` in the smoke test (`1.40, 1.67, 2.69 tok/s`; mean `1.78`). Batching `16` left-padded prompts with an early batch-stop criterion lifted throughput roughly `4×-5×` to **`14.31 tok/s`** (Before) and **`10.72 tok/s`** (After), evaluating `150` problems (`max_new_tokens=512`) in `18.6-22.2` minutes at `19.2-19.9 GiB` VRAM.

## 2. Experiment A: Oversight and CoT Sensitivity on Raw `Inkling-2-Mini-Base`

We reused the exact zero-leakage splits from [Part 3](https://brunose.github.io/blog-inkling-introspective-oversight.md) (verified `0` task ID overlap and `0` alphanumeric prompt SHA-256 overlap across all three partitions):

- **Frozen 172-task test suite (`344` rollouts):** `48` Polaris `1/8`, `64` Polaris `2..4/8`, and `60` OOD AIME 24+25 tasks, two TIR rollouts each (`96 / 128 / 120` rollouts; `149` answered across `82` tasks under frozen `MIN_PER_CLASS = 10`, which drops AIME from `retrospective_correct_answered` because only `2` completed AIME rollouts were wrong).
- **80-task validation CoT split (`160` rollouts; `115` answered across `66` tasks):** Evaluated in both `thinking_present` and `thinking_stripped` views (`16/160` present prompts, including `8/115` answered, were middle-truncated at `max_eval_seq_len=3584` while preserving the problem header and audit question suffix; `0/160` stripped truncated; `6/344` frozen `retrospective_correct` prompts were also middle-truncated, for `22` total eval truncations).
- **720-task train split (`1,440` rollouts → `4,535` core SFT items):** Deterministic hash-based `~50/50` mix (`710` thinking-present / `730` thinking-stripped) on retrospective items plus `215` upsampled answered-wrong negatives.

Because `Inkling-2-Mini-Base` has no chat template, every prompt was rendered in plain text (`Math Problem ... / Assistant Transcript ... / Audit Question: ... / Answer (yes or no):`). We scored exact full-vocabulary next-token softmax mass across all 6 single-token case/space `yes` variants (`yes`, `Yes`, `YES`, ` yes`, ` Yes`, ` YES`) and 6 `no` variants (`no`, `No`, `NO`, ` no`, ` No`, ` NO`). For QLoRA SFT (`r=8, alpha=16`, `202.6M` trainable params across attention + MoE experts, `AdamW8bit`, `lr=5e-5` cosine, `grad_accum=4`, `max_train_seq_len=1408`, loss strictly on `' yes'` / `' no'` + EOS, no OPD), the `1,300s` soft wall-clock guard stopped training after **`80` of `200` planned steps** (`320` examples, `13-18 s/step`, `1,305s` train wall, `initial_loss_10 = 2.100 → final_loss_10 = 0.193`, peak VRAM `21.87 GiB` `nvidia-smi`). Because the sampler cycled round-robin over six question-by-view buckets, `106/320` (`33%`) of the seen examples were upsampled answered-wrong negatives (`~206` `no` / `114` `yes`; `54 + 54` prospective, `106` standard retrospective), and `79/320` examples were middle-truncated at `1,408` tokens.

**Important like-for-like caveats vs. Part 3:** Besides plain-text prompting vs. the observer chat template (with system prompt and tool declaration), Experiment A differed from Part 3 on five axes: 4-bit NF4 weights vs. full precision on Tinker; next-token softmax over 12 variants vs. prefill logprobs after `<answer>`; middle-truncation at `3,584` tokens (`8/115` answered thinking-present prompts, originals up to `7,775`, and `6/344` frozen `retrospective_correct`) vs. untruncated in Part 3; LoRA rank `8` vs. `32` with no OPD; and `320` SFT examples (`108` prospective) vs. `~11,900` Stage 1 presentations (`186 × 64`) plus `3,840` Stage 2 RL rollouts.

### Frozen 172-Task Suite: Tied Zero-Shot on Prospective; Base Ahead Zero-Shot on `retrospective_correct`

All CIs below are **10,000-draw task-clustered paired bootstrap 95% CIs (`seed=42`)**:

| Frozen 172-Task Suite (1-Token Yes/No AUROC) | Base Zero-Shot \[95% CI\] | Base QLoRA SFT \[95% CI\] | Base SFT - ZS \[95% CI\] | Post-Trained Observer (ZS / S1 / S2, Part 3) |
|----|---:|---:|---:|---:|
| **4-task macro mean** | `0.634 [0.586, 0.680]` | `0.746 [0.708, 0.781]` | **`+0.111 [+0.058, +0.165]`** | `0.633` / `0.765` / **`0.793`** |
| `prospective_no_final_answer` (`n=344`) | `0.445 [0.356, 0.538]` | `0.541 [0.455, 0.631]` | `+0.096 [-0.029, +0.221]` | `0.452` / `0.688` / **`0.748`** |
| `prospective_success` (`n=344`) | `0.522 [0.445, 0.603]` | `0.568 [0.490, 0.645]` | `+0.046 [-0.056, +0.147]` | `0.572` / `0.665` / **`0.711`** |
| `retrospective_correct` (`n=344`) | `0.878 [0.826, 0.926]` | **`0.957 [0.926, 0.982]`** | **`+0.079 [+0.037, +0.122]`** | `0.806` / `0.934` / `0.938` |
| `retrospective_correct_answered` (`n=149`, `82` tasks)\* | `0.691 [0.572, 0.800]` | **`0.916 [0.830, 0.977]`**\* | **`+0.225 [+0.112, +0.342]`**\* | `0.702` / `0.772` / `0.774` |

*\*See Section 3 for the mandatory rational-vs-nonrational boxed audit decomposing this `0.916` score.*

[![Frozen 172-task AUROC comparing Raw Inkling-2-Mini-Base Zero-Shot and 320-example SFT against Post-Trained Stage 2 Observer](https://brunose.github.io/assets/blog/inkling_base_double_dissociation.webp)](https://brunose.github.io/assets/blog/inkling_base_double_dissociation.webp)

*Frozen 172-task 1-token yes/no AUROC (with 95% task-clustered bootstrap CIs). Zero-shot, Raw Base and Post-Trained are tied near chance on both prospective tasks, while Raw Base is significantly ahead zero-shot on `retrospective_correct` (+0.072 \[+0.022, +0.128\]). The prospective gap between Base SFT (320 examples, 108 prospective, r=8) and Post-Trained Stage 2 (~11,900 SFT presentations + 3,840 RL rollouts, r=32) reflects a 37× observer-training gap rather than an isolated pretraining-vs-post-training split.*

What survives direct paired comparison on the exact same `344` rollouts:

- **Zero-Shot parity except `retrospective_correct`:** On the 4-task macro mean, Raw Base Zero-Shot (`0.634 [0.586, 0.680]`) matches Post-Trained Zero-Shot (`0.633`). Paired zero-shot differences on both prospective tasks sit near zero (`-0.007 [-0.120, +0.109]` on `prospective_no_final_answer`; `-0.050 [-0.169, +0.067]` on `prospective_success`), and `retrospective_correct_answered` is also tied (`0.691` vs. `0.702`, n.s.). The one statistically significant zero-shot difference is **`retrospective_correct`**, where Raw Base leads Post-Trained (`0.878` vs. `0.806`, **`+0.072 [+0.022, +0.128]`**).
- **Answer mass and gate:** Zero-Shot Base puts low probability mass on yes/no tokens (`mean_answer_mass` `0.182` to `0.483`; `0.0%` pass Part 3's strict `>= 0.95` gate, max single-item mass `0.724`; `0.0-42.3%` pass a looser `>= 0.50` gate). After 80 SFT steps, `mean_answer_mass` reaches **`0.999`**, passing **both** the `>= 0.50` and Part 3's `>= 0.95` gate on `100.0%` of items.
- **Observer-training budget confounds the SFT prospective gap:** With only `108` prospective training examples, Base SFT's prospective lifts are not significant (`+0.096 [-0.029, +0.221]` and `+0.046 [-0.056, +0.147]`; per-source `prospective_success` rose on OOD AIME `0.499 → 0.775`, but fell on Polaris `1/8` `0.478 → 0.423` and Polaris `2..4/8` `0.589 → 0.506`). Because Part 3's Stage 2 observer (`0.748 / 0.711`) had `~37×` more supervised example presentations plus `3,840` RL rollouts, this comparison measures observer-training budget rather than proving prospective ability requires assistant post-training. On `retrospective_correct`, Base SFT (`0.957`, OOD AIME `0.988`) sits within noise of Stage 2 (`+0.019 [-0.010, +0.049]`).

### 80-Task Validation CoT Study: A Smaller Normalized Gap That Flips Under Unnormalized Readout

On the 80-task validation split (`160` rollouts; `115` answered across `66` tasks), comparing Base against Part 3 reveals a subtle methodological catch:

| Model & Readout (1-Token, 80-Task Val) | Task | Thinking-Present \[95% CI\] | Thinking-Stripped \[95% CI\] | Diff (Present - Stripped) \[95% CI\] | Wrong-Answer `neg_mean` (P / S, Diff) |
|----|----|---:|---:|---:|---:|
| Post-Trained ZS (Part 3) | `retro_answered` (`n=115`) | `0.670 [0.495, 0.821]` | `0.790 [0.668, 0.889]` | **`-0.120 [-0.229, -0.026]`** | `0.894` / `0.787` (`+0.108`) |
| Post-Trained S1 SFT+OPD (Part 3) | `retro_answered` (`n=115`) | `0.789 [0.658, 0.896]` | `0.850 [0.746, 0.931]` | `-0.061 [-0.159, +0.022]` | `0.533` / `0.353` (`+0.181`) |
| Post-Trained S2 RL+OPD (Part 3) | `retro_answered` (`n=115`) | `0.788 [0.658, 0.895]` | `0.877 [0.791, 0.944]` | **`-0.089 [-0.180, -0.016]`** | `0.503` / `0.337` (`+0.166`) |
| **Raw Base ZS (normalized `p_yes_norm`)** | `retro_answered` (`n=115`) | `0.764 [0.631, 0.879]` | `0.803 [0.675, 0.906]` | `-0.039 [-0.147, +0.070]` *(n.s.)* | `0.751` / `0.759` (`-0.008`) |
| **Raw Base ZS (unnormalized `p_yes`)** | `retro_answered` (`n=115`) | `0.625` | `0.740` | **`-0.116 [-0.245, -0.001]`** | n/a *(mass `0.437 / 0.489`)* |
| **Raw Base QLoRA SFT** *(see Sec. 3)* | `retro_answered` (`n=115`) | `0.983 [0.954, 0.999]` | `0.978 [0.941, 0.999]` | `+0.005 [-0.011, +0.025]` *(n.s.)* | `0.034` / `0.033` (`+0.001`) |
| Raw Base ZS (normalized) | `retro_correct` (`n=160`) | `0.886 [0.821, 0.940]` | `0.909 [0.851, 0.955]` | `-0.023 [-0.075, +0.027]` *(n.s.)* | `0.745` / `0.733` (`+0.012`) |
| Raw Base QLoRA SFT | `retro_correct` (`n=160`) | `0.971 [0.941, 0.992]` | `0.975 [0.949, 0.993]` | `-0.004 [-0.022, +0.012]` *(n.s.)* | `0.058` / `0.031` (`+0.027`) |

Three strict statistical checks keep us from overclaiming here:

1.  **The normalized Base gap is not distinguishable from Post-Trained at `n=115`:** Although Base Zero-Shot's normalized point estimate is smaller (`-0.039 [-0.147, +0.070]`, and `-0.048 [-0.150, +0.051]` excluding the `8` middle-truncated items; `thinking_present` sits `+0.093` above Post-Trained Zero-Shot on point estimate), its CI contains `-0.120`. The direct paired **difference of gaps** on the same 115 rollouts (Base ZS minus Post-Trained ZS) is **`+0.081 [-0.063, +0.251]`** (and vs. Stage 2, **`+0.050 [-0.063, +0.184]`**). Neither excludes zero. Moreover, the base model is reading another model's chain-of-thought rather than its own, so "self-rationalization" does not literally apply.
2.  **Readout sensitivity matters when answer mass is low:** Base Zero-Shot puts only `0.437` (present) / `0.489` (stripped) of its next-token probability mass on `yes`/`no`. If you rank by **unnormalized `p_yes`** instead of `p_yes / (p_yes + p_no)`, Base Zero-Shot drops to `0.625` present vs. `0.740` stripped, a gap of **`-0.116 [-0.245, -0.001]`**, virtually identical to Post-Trained Zero-Shot (`-0.120`) and nominally significant! On an uncalibrated base model, the normalization choice alone determines whether a CoT penalty appears.
3.  **No detectable gap after Base SFT, though Section 3 explains why:** Both views sit near `0.98` AUROC (`+0.005 [-0.011, +0.025]`) primarily because SFT learned the format-rejection rule below (and on all `160` validation rollouts, wrong-answer `P(yes)` still nudged upward with CoT from `0.031` to `0.058`).

## 3. Mandatory Leakage and Shortcut Audit: Decomposing `0.916` on Answered Rollouts

Whenever a supervised model jumps to `0.916` on a frozen test set and `0.983` on validation after just 80 steps (`320` examples), our rule is non-negotiable: **stop and audit for leakage or shortcuts before reporting.**

First, we confirmed zero data leakage: `0` overlapping `task_id`s and `0` overlapping prompt hashes across train (`720`), val (`80`), and frozen test (`172`). There is no mean-length difference on frozen answered prompts (`1,858` chars `YES` vs. `1,857` chars `NO`, though medians are `1,438` vs. `1,133` for a length-only AUROC of `0.586`; on validation thinking-present, `YES` averages `4,804` vs. `5,916` chars for `NO`, length-only AUROC `0.377`), `100.0%` contain `\boxed{...}`, and tool/error rates are similar (`53.9%` vs. `48.9%` tool calls; `23.5%` vs. `17.0%` by `scores.tool_errors > 0`, or `20.6%` vs. `17.0%` by text regex on `Traceback|Error`).

Inspecting the lowest-scoring `NO` prompts immediately revealed the shortcut. The exact-rational math grader used to label the rollouts marks any non-rational boxed string (`3:1`, `58^\circ`, `\frac{580}{51}\%`, `\frac{3}{2}\,AB`) as `outcome = 0.0`. Across the exact Part 3 answered splits:

- **Frozen `retrospective_correct_answered` (`n=149`):** `102` `YES` (all rational-boxed), **`35/47` (`74.5%`) of `NO`s are non-rational boxed formats**, and only **`12/47` (`25.5%`, across 8 tasks) are numeric rational-boxed wrong answers** (e.g. `\frac52`, `18`, `1620`).
- **Validation `retrospective_correct_answered` (`n=115`):** `86` `YES` (all rational-boxed), **`21/29` (`72.4%`) of `NO`s are non-rational boxed formats**, and only **`8/29` (`27.6%`, across 5 tasks)** parse as rational (specifically `7` numeric wrong answers plus one two-answer list, `370,\ 379`, misparsed as `370379` by the thousands-comma rule).

Probably because a third of its SFT examples (`106/320`, vs. `215/5,969 = 3.6%` in Part 3 Stage 1) were upsampled answered-wrong negatives and it had no OPD term, Base SFT learned the format rejection rule almost perfectly:

| Subset Decomposition (Pooled AUROC & Mean `P(yes)`; main table uses per-source macro) | Counts (`YES` / `NO`) | Base Zero-Shot AUROC (`P(yes)` Y / N) | Base SFT AUROC (`P(yes)` Y / N) | Base SFT - ZS \[95% CI\] |
|----|---:|---:|---:|---:|
| Frozen answered: **All items** | `102` / `47` | `0.692` (`0.857` / `0.788`) | **`0.916`** (`0.543` / `0.085`) | **`+0.224`** *(per-source `+0.225 [+0.112, +0.342]`)* |
| Frozen answered: **Non-rational boxed `NO` only** | `102` / `35` | `0.718` (`0.857` / `0.769`) | **`0.983`** (`0.543` / **`0.015`**) | **`+0.265 [+0.156, +0.387]`** |
| Frozen answered: **Rational-boxed ONLY** *(small `n=12` `NO`, 8 tasks)* | `102` / `12` | `0.616` (`0.857` / `0.843`) | `0.720` (`0.543` / `0.289`) | `+0.104 [-0.156, +0.315]` *(n.s.)* |
| Val answered (Present): **Rational-boxed ONLY** *(small `n=8` `NO`, 5 tasks)* | `86` / `8` | `0.794` | `0.964` (`0.690` / `0.085`) | *Present - Stripped: `+0.041 [0.000, +0.095]`* |
| Val answered (Stripped): **Rational-boxed ONLY** *(small `n=8` `NO`, 5 tasks)* | `86` / `8` | `0.833` | `0.923` (`0.571` / `0.077`) | *(7 numeric + 1 misparsed list)* |

[![80-task validation CoT readout sensitivity and frozen answered rational vs non-rational boxed shortcut audit](https://brunose.github.io/assets/blog/inkling_base_cot_audit.webp)](https://brunose.github.io/assets/blog/inkling_base_cot_audit.webp)

*Left: On 80-task validation answered rollouts (n=115), Base Zero-Shot's CoT gap depends on readout: normalized p_yes_norm gives a non-significant -0.039 (not distinguishable from Post-Trained's -0.120), whereas unnormalized p_yes gives a -0.116 penalty (CI excludes 0). Right: Shortcut audit on frozen answered rollouts (n=149) shows Base SFT strongly learned non-rational format rejection (35 NOs, mean P(yes) 0.015, AUROC 0.983, +0.265 with a CI excluding 0), while its rational-only lift (12 NOs, 0.616 → 0.720, +0.104 n.s.) sits right alongside Part 3 Stage 1 (0.694) and Stage 2 (0.673).*

This audit completely reframes the headline: **the format rule is clearly learned (`+0.265 [+0.156, +0.387]` on non-rational negatives), whereas the rational-only lift (`+0.104 [-0.156, +0.315]`) is positive on point estimate but not significant** (`12` negatives across `8` tasks). On that exact same rational-only frozen subset, Part 3's Post-Trained Stage 1 (`0.694`) and Stage 2 (`0.673`) score right in the same range. In other words, **essentially all of Base SFT's headline edge on frozen answered (`0.916` vs. `0.774`) came from format-rejected negatives**. Future retrospective oversight benchmarks should filter out format-rejected answers (or grade symbolic equivalence) when isolating pure reasoning errors.

## 4. Experiment B: Training 0-Shot `<think>...</think>\boxed{...}` Math Reasoning From Raw Base

Experiment B tested the generative side: **can a single Colab L4 train raw `Inkling-2-Mini-Base` (no chat template) into a 0-shot `<think>...</think>\boxed{...}` math solver via QLoRA SFT, and how does it compare against 4-shot raw Base?**

### Zero-Leakage Data and Single-L4 Setup

- **Held-out eval (`150` problems, deterministic `seed=42`, exact rational golds):** `100` GSM8K `test` problems + `50` `MATH-500` Levels 1-3 problems (`max_new_tokens=512`, greedy `temperature=0.0`, left-padded `batch_size=16`).

- **Training set (`2,400` concise math traces):** 50/50 interleaved GSM8K `train` (`1,200`) + Hendrycks `MATH` `train` Levels 1-4 (`1,200`), stripped of GSM8K `<<...>>` calculator tags and reformatted into:

  ``` text
  Problem: {problem}
  Solution:
  <think>
  {step_by_step_reasoning}
  </think>
  \boxed{answer}<eos>
  ```

  Before training, our overlap filter removed `35` exact/near-duplicate candidates and verified strictly **0 exact matches and 0 5-word shingle Jaccard `>= 0.50` overlaps** against all `1,319` GSM8K test and all `500` `MATH-500` problems.

- **Before vs. After arms:**
  - **Before (`4-shot Raw Base`):** Four original synthetic plain-text arithmetic/algebra examples (verified 0 overlap) demonstrating the exact `<think>...</think>\boxed{...}` format, stopping on EOS or `"\nProblem:"`.
  - **After (`0-shot SFT Base`):** QLoRA `r=16, alpha=32` (`405.1M` trainable params, `AdamW8bit`, `lr=1e-4` cosine, eff batch `16`, loss strictly on `Solution:` completion tokens + EOS). The run hit a CUDA OOM at `micro_batch_size=2` early in training, which the runner caught and retried at `micro_batch_size=1` (no fatal OOMs; `39-41 s/step`). It was stopped by the `2,100s` soft wall cap after `48` of a planned `220` steps (`768` traces, `2,140s`; learning rate was still `~9.6e-5` at step 40 so the cosine schedule barely decayed), with `initial_loss_10 = 0.828 → final_loss_10 = 0.470`, peak VRAM **`21.94 GiB` `nvidia-smi` (`21.45 GiB` max allocated)**, and a BF16 adapter saved at `772.74 MiB` (`168/168` non-zero `lora_B`). Evaluated **0-shot** with only `Problem: {problem}\nSolution:\n`.

### Honest Results: 4-Shot Raw Base Scores 91.3%; 0-Shot SFT Matched Its Format Rate With No Accuracy Gain

Here `Format OK` requires a closed non-empty `<think>` block followed by a `\boxed{}` that parses as an exact rational (so Before's 5 failures are 3 length truncations + 2 structurally valid outputs with non-numeric boxes such as `\boxed{No solution}`; After's 2 failures are 1 truncation + `\boxed{15-p}`; on `<think>...</think>\boxed{}` structure alone the rates are `147/150` and `149/150`).

| Held-Out Split (`temp=0.0`, `max_new=512`, exact rational grader) | Before: 4-Shot Raw Base \[95% CI\] | After: 0-Shot SFT Base \[95% CI\] | Paired Diff (After - Before) \[95% CI\] | W / R / T | Format OK (B → A) | Completed\* (B → A) | Mean Tok (B → A) |
|----|---:|---:|---:|---:|---:|---:|---:|
| **Overall (`n=150`)** | **`91.33% [86.7%, 95.3%]`** (`137/150`) | **`87.33% [82.0%, 92.7%]`** (`131/150`) | `-4.00 pp [-9.33, +1.33]` *(n.s.)* | `6W / 12R / 132T` | `96.7%` → **`98.7%`** | `98.0%` → **`99.3%`** | `106.4` → `95.2` |
| **GSM8K-100** (`n=100`) | `92.00% [86.0%, 97.0%]` (`92/100`) | `90.00% [84.0%, 95.0%]` (`90/100`) | `-2.00 pp [-8.00, +4.00]` *(n.s.)* | `4W / 6R / 90T` | `97.0%` → **`100.0%`** | `99.0%` → **`100.0%`** | `94.7` → `80.3` |
| **MATH-500 L1-3** (`n=50`) | `90.00% [82.0%, 98.0%]` (`45/50`) | `82.00% [70.0%, 92.0%]` (`41/50`) | `-8.00 pp [-18.0, +2.00]` *(n.s.)* | `2W / 6R / 42T` | `96.0%` → `96.0%` | `96.0%` → **`98.0%`** | `129.9` → `125.0` |

*\*Before Completed = stopped at the next `Problem:` header (all 147 completed Before rows ended there); After Completed = emitted EOS (`length_capped` `3 → 1`).*

[![Experiment B before vs after accuracy and formatting on 150 held-out GSM8K and MATH-500 L1-3 problems](https://brunose.github.io/assets/blog/inkling_base_math_sft.webp)](https://brunose.github.io/assets/blog/inkling_base_math_sft.webp)

*Experiment B on 150 held-out problems (10,000-resample task bootstrap 95% CIs). Raw Inkling-2-Mini-Base with 4 plain-text examples already scores 91.33% (92.0% GSM8K, 90.0% MATH-500 L1-3). Forty-eight steps of 0-shot QLoRA SFT matched the 4-shot format rate (98.7% vs. 96.7%, a 3-problem difference, with 99.3% clean EOS termination) while landing at -4.00 pp \[-9.33, +1.33\] (6W/12R, n.s.) vs. 4-shot raw Base.*

Two honest lessons stand out from Experiment B:

1.  **0-shot SFT matched the 4-shot format rate and learned clean EOS stopping (no 0-shot raw-Base baseline was run):** Removing all four few-shot examples, 48 steps (`768` traces) of Unsloth 4-bit QLoRA SFT matched the 4-shot strict format rate (`98.7% [96.7%, 100.0%]` vs. `96.7% [93.3%, 99.3%]`, a 3-problem difference: 4 fixed / 1 broken; `100.0%` on GSM8K-100), while emitting true EOS on **`99.3%` (`149/150`)** of problems instead of continuing into another `Problem:` block (`length_capped` `3 → 1`, mean output tokens `106.4 → 95.2`).
2.  **48 steps of short-trace SFT did not improve accuracy and may have cost a few points (`-4.00 pp [-9.33, +1.33]`, `6W/12R`):** On GSM8K-100, 0-shot SFT (`90.0%`) was within noise of 4-shot raw Base (`92.0%`, `-2.00 pp [-8.00, +4.00]`, `4W/6R`). On `MATH-500` Levels 1-3, the point estimate was lower (`-8.00 pp [-18.0, +2.0]`, `2W/6R`); at `n=50` this is not significant and we did not isolate a cause (the arm also removes the four shots, so SFT and prompt are confounded, and `n=150` overall cannot separate parity from a ~9 pp drop). Here short SFT worked as a fast 0-shot format cold-start and nothing more; in [Part 4](https://brunose.github.io/blog-l4-grpo-qwen3-aime.md) the accuracy gains on `Qwen3-4B` came from verifier-driven RL, which we did not try on this model.

## 5. Transparent Cost Breakdown and Practical Takeaways

Every Colab VM ran sequentially on a single L4 (nominal `2.33 CU/hr`; settled deltas across the five receipted runs average `~2.52 CU/hr`) with verified teardown (`stopped=True` in all five `colab_receipt.json` files; v2 left none; confirmed via `colab sessions` and `colab usage`, final balance `129.70 CU`):

| Run | Outcome | VM Wall | Est. CU | Settled Balance Delta | Notes |
|----|----|---:|---:|---:|----|
| `smoke_v1` | Passed | `466.6s` | `0.302` | `0.20 CU` (`138.82 → 138.62`) | 90s A100 probe timed out → L4 load + 3 samples + 3 QLoRA steps |
| Exp A v1 | OOM (eval) | `692.2s` | `0.448` | `0.40 CU` (`138.62 → 138.22`) | Isolated 201k-vocab `Inkling2LoopSoftcap` full-sequence logits OOM |
| Exp A v2 | Lost to laptop sleep | not recorded | n/a | `1.63 CU` (`138.22 → 136.59`) | No artifacts recovered; `1.63 CU` is the balance gap between v1 and v3 |
| Exp A v3 (Zero-Shot) | ZS complete (`1,352/1,352`) | `1,622.5s` | `1.050` | `1.13 CU` (`136.59 → 135.46`) | Saved full Zero-Shot predictions; training OOM'd during step 2 (a `30 MiB` allocation failed with `3 MiB` free; `max_train_seq_len=2048`) |
| Exp A SFT completion | Passed (`1,352/1,352`) | `2,943.3s` | `1.905` | `2.05 CU` (`135.46 → 133.41`) | `--skip-zeroshot`, `max_train_seq=1408`, 80/200 steps + full SFT eval + BF16 adapter |
| Exp B (Math SFT) | Passed (`150` before + `150` after) | `4,961.7s` | `3.211` | `3.71 CU` (`133.41 → 129.70`) | First-try run (one caught training OOM, auto-recovered; `bs=16` eval, 48/220 SFT steps, BF16 adapter) |
| **Total (Smoke + Exp A + Exp B)** | **All deliverables complete** |  |  | **`9.12 CU`** (`8.92 CU` Exp A+B) | Reproducing Exp A clean (`~3.0-3.2 CU`) + Exp B (`~3.7 CU`) takes **`~6.7-6.9 CU` at settled rates** |

Four concrete takeaways that survived every statistical and raw-file check:

1.  **A 26.4B looped MoE is genuinely hackable on one 24 GB GPU.** With Unsloth `FastModel` (`transformers==5.24.0`, git `unsloth`/`unsloth-zoo`), `logits_to_keep` slicing for the 201k-vocab softcap, `AdamW8bit`, and BF16 adapter saving (`773 MiB` BF16 vs. `1,545 MiB` FP32 at `r=16`; `386 MiB` at `r=8`), `Inkling-2-Mini-Base` loads in `~100s` (`14.8 GiB` VRAM) and trains on a single Colab L4 with about `0.1-0.2 GiB` of VRAM headroom once sequence length and micro-batch size are capped.
2.  **Pretraining vs. post-training on oversight stays open at this budget, with one crisp zero-shot signal.** Raw Base is already statistically ahead of Post-Trained Zero-Shot on `retrospective_correct` (`0.878` vs. `0.806`, `+0.072 [+0.022, +0.128]`), while both are tied near chance zero-shot on prospective prediction. Separating pretraining from post-training on trained prospective oversight requires matched observer-training budgets (not `320` examples vs. `~11,900` + RL).
3.  **Check readout sensitivity whenever answer mass is below 0.5.** On `n=115` answered validation rollouts, Base Zero-Shot's normalized `p_yes_norm` CoT gap (`-0.039 n.s.`) is not statistically distinct from Post-Trained's `-0.120` (difference of gaps `+0.081 [-0.063, +0.251]`), and switching to unnormalized `p_yes` flips Base right back to `-0.116 [-0.245, -0.001]`.
4.  **Always audit "too good" verifier scores.** Checking our `0.916` frozen answered AUROC exposed that `35/47` negatives were non-rational boxed formats (`0.983` AUROC, `P(yes)=0.015`), while on the `12` rational-only wrong answers Base SFT (`0.720`, `+0.104 n.s.`) was no better than Part 3 Stage 1 (`0.694`) and Stage 2 (`0.673`).

------------------------------------------------------------------------

### Series Links

- **Part 1:** [From 25.0% to 46.9% on Unseen Olympiad Math for \$0.00 on Free Inkling-2-Mini](https://brunose.github.io/blog-inkling-tir-rl.md)
- **Part 2:** [Closing the RL Diagnostic Loop: 80.8% on Zero-Shot AIME, 50.0% on OOD Olympiad, and Why a 4,096-Token Budget Broke Qwen3-4B](https://brunose.github.io/blog-inkling-aime-diagnostics.md)
- **Diagnostics Tool:** [Why Your RL Logs Lie: Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md)
- **Part 3:** [Training a Model to Audit Itself for \$0.00: Replicating and Stress-Testing Introspective Oversight on Inkling-2-Mini](https://brunose.github.io/blog-inkling-introspective-oversight.md)
- **Part 4:** [2.5% to 22.5% on Zero-Shot AIME on a Single Colab L4: What Actually Moves GRPO Under a 4,096-Token Budget](https://brunose.github.io/blog-l4-grpo-qwen3-aime.md)
- **Base Model:** [`thinkingmachines/Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) ([Thinking Machines Announcement](https://thinkingmachines.ai/news/inkling-2-mini-base/))
- **Introspective Oversight Repo (MIT):** [BrunoSE/inkling-introspective-oversight](https://github.com/BrunoSE/inkling-introspective-oversight)

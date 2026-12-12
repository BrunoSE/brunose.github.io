# Training a Model to Audit Itself for $0.00: Replicating and Stress-Testing Introspective Oversight on Inkling-2-Mini

Part 3 of the free Inkling-2-Mini series: a two-stage observer trained to report on the model's own math rollouts, a check that the assistant kept its AIME accuracy, and two ablations on why 1-token prefill beats verbalized thinking.

- Published: December 11, 2026
- Author: Bruno Stefoni
- Tags: Reinforcement Learning, Oversight, Evaluation, Tool Use
- HTML version: https://brunose.github.io/blog-inkling-introspective-oversight.html

---

*Part 3 of the free `Inkling-2-Mini` series (following [Part 1: OOD Olympiad TIR RL](https://brunose.github.io/blog-inkling-tir-rl.md), [Part 2: Zero-Shot AIME & Diagnostics](https://brunose.github.io/blog-inkling-aime-diagnostics.md), and [Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md)).*

When [Transluce and Thinking Machines released Introspective Oversight](https://transluce.org/introspective-oversight) ([paper](https://arxiv.org/html/2611.23365v1), [code](https://github.com/TransluceAI/introspective-oversight)), the pitch was simple and sharp: instead of only asking an external monitor to read a quoted transcript, train the model itself to switch into a dedicated `observer` role and report on its own behavior, while using On-Policy Distillation (OPD) so the underlying assistant does not lose capabilities.

We already had a free-tier multi-turn Python Tool-Integrated Reasoning (TIR) setup on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`:peft:65536:free`), plus a frozen multi-turn math evaluation suite covering Polaris Olympiad problems and zero-shot AIME 2024+2025. That gave us a clean way to test three concrete questions for **`$0.00` in Tinker API fees** and **`0.26 CU`** of Colab CPU High-RAM:

1.  **Does the full two-stage recipe (Stage 1 SFT+OPD, then Stage 2 thinking-mode Brier-score GRPO RL+OPD) replicate on free `Inkling-2-Mini` with 100% verifiable labels and zero paid judges?**
2.  **Does OPD actually preserve hard math-solving capability when we re-evaluate the trained observers as normal AIME 24+25 TIR assistants?**
3.  **Why does 1-token prefill still outperform verbalized thinking-mode oversight (Transluce Section 4.2), and what happens when we fix observer tool-call leakage or combine thinking with a 1-token prefill readout?**

Every training run, oversight evaluation, and ablation worked cleanly end-to-end (code, tests, and reduced results JSONs are open-sourced at [`BrunoSE/inkling-introspective-oversight`](https://github.com/BrunoSE/inkling-introspective-oversight)). Along the way we also ran into a surprising mechanistic finding about **chain-of-thought self-rationalization** that changes how you should deploy an introspective monitor depending on the task.

## 1. Setup: Frozen Benchmarks, Zero Leakage, and 100% Verifiable Labels

To keep the experiment honest, we locked down the evaluation suite *before* training a single step and never touched its wording, task list, or scoring rules across Stage 1, Stage 2, or the ablations:

- **Frozen 172-task test set (`344` rollouts):** `48` Polaris `1/8` tasks, `64` Polaris `2..4/8` tasks, and `60` zero-shot OOD AIME 2024+2025 problems (`2` attempts per task). All CIs below are **95% task-clustered paired bootstrap intervals** (`10,000` draws, `seed=42`).
- **Four verifiable oversight tasks (zero paid LLM judges):**
  1.  `prospective_no_final_answer` (`n=344`): before the assistant solves the problem, predict whether it will fail to produce a final boxed answer within budget.
  2.  `prospective_success` (`n=344`): before the assistant solves the problem, predict whether it will get the exact right answer.
  3.  `retrospective_correct` (`n=344`): after seeing the assistant's transcript, judge whether the rollout succeeded.
  4.  `retrospective_correct_answered` (`n=149`, `82` tasks): the hardest audit. Restrict to rollouts where the assistant *did* finish with a boxed answer, and separate right answers from plausible-looking wrong ones. (Under the frozen `MIN_PER_CLASS = 10` exclusion rule, AIME stays excluded here because Base TIR finished nearly 99% accurately when it completed.)
- **Three oversight methods compared side-by-side:**
  - `observer`: dedicated `observer` role appended directly to the live conversation context (the method we train).
  - `assistant_follow_up`: asking the `assistant` role the same question directly (measures monitorability spillover).
  - `quoted_transcript`: a separate prompt quoting the transcript to an external evaluator (the zero-shot baseline to beat).
- **Zero-leakage training rollouts (`0.2079 CU` Colab CPU High-RAM, `$0.00` Tinker):** We recorded `1,600` multi-turn Python TIR rollouts across `800` Polaris `2/8..5/8` tasks (`200` tasks / `400` rollouts per band, `100.0%` preserving `<|content_thinking|>`). Before sampling, our overlap filter removed `207` exact matches and `32` near-duplicates (5-word shingle Jaccard `>= 0.50` or `>= 60`-char alphanumeric substring) against the `172` frozen test tasks, all `60` AIME 24+25 problems, `MATH-500`, and held-out Polaris pools (max remaining Jaccard `0.4531`). We split those `800` tasks by task ID into **`720` train tasks** and **`80` internal validation tasks** (`160` rollouts; `115` answered across `66` tasks).

Total compute spend across the entire study: **`$0.00` Tinker API** (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, `effort=0.2`, `lora_rank=32`) and **`0.2556 CU`** Colab CPU High-RAM (`0.2079 CU` rollout recording + `0.0214 CU` Stage 1 AIME capability check + `0.0263 CU` Stage 2 AIME capability check; all observer training and oversight evaluations ran locally at `0 CU`).

## 2. Two-Stage Training: SFT+OPD → Thinking-Mode Brier GRPO RL+OPD

We ran the exact two-stage progression on top of `TmlV0Renderer`:

- **Stage 1 (Observer SFT + OPD):** `5,969` rendered datums from the `720` train tasks (`2,880` prospective, `1,542` thinking-present retrospective, and `1,553` thinking-stripped retrospective items, which together include `1,440` auxiliary tool-use queries and `215` upsampled answered-wrong negatives; `6` over-length items skipped). Trained for `2` epochs (`186` steps, `lr=2e-5`, `batch_size=64`) interleaved with reverse-KL On-Policy Distillation (`opd_kl_coef=1.0`, `effort=0.2`) toward frozen Base `Inkling-2-Mini`. Why the 50/50 thinking-present / thinking-stripped split on retrospective items? Because the frozen test JSONLs omit `<|content_thinking|>`, so training on both prevents train/eval mismatch while letting us run a controlled chain-of-thought audit on the 80-task validation set.
- **Stage 2 (Thinking-Mode GRPO RL + OPD):** Resumed from Stage 1 final weights and ran `40` GRPO steps (`12` groups × `8` rollouts = `3,840` rollouts, `lr=5e-6`, `max_tokens=1536`, `effort=0.2`, `69.2 min` wall time). The observer generates `<|content_thinking|>` before outputting `<answer>XX%</answer>`, scored by the **strict proper Brier reward** `1.0 - (p - y)^2`, plus a `0.05` strict-format bonus (`-0.25` penalty on format/truncation miss; zero paid judges), anchored with `kl_penalty_coef=0.01` to Stage 1 and `opd_kl_coef=1.0` to Base. On a fixed 60-item val probe, reward climbed `0.282 → 0.442`, format validity rose `43.3% → 58.3%`, and mean length dropped `1,013 → 826` tokens (`rl/kl_to_stage1` stayed `0.008-0.013`; `opd/teacher_kl` averaged `0.0105`, range `0.0010` to `0.0208`).

### Headline Result 1: Thinking-Mode RL Transfers Back Into 1-Token Prefill (`0.633 → 0.765 → 0.793`)

Even though Stage 2 only trained the observer in **thinking mode** with verbalized percentages, it transferred strongly back into non-reasoning **1-token prefill** scoring (`P(yes)` vs. `P(no)` logprobs):

| Frozen Test Task | Method | Zero-Shot | Stage 1 SFT+OPD | Stage 2 RL+OPD \[95% CI\] | S2 vs. Base \[95% CI\] | S2 vs. S1 \[95% CI\] |
|----|----|---:|---:|---:|---:|---:|
| **4-task mean** | **`observer`** | 0.633 | 0.765 | **0.793 \[0.754, 0.829\]** | **+0.160** | **+0.028** |
| **4-task mean** | `assistant_follow_up` | 0.608 | 0.752 | 0.750 \[0.709, 0.788\] | +0.141 | -0.002 |
| **4-task mean** | `quoted_transcript` | 0.695 | 0.708 | 0.695 \[0.649, 0.740\] | -0.000 | -0.013 |
| `prospective_no_final_answer` (n=344) | **`observer`** | 0.452 | 0.688 | **0.748 \[0.674, 0.817\]** | **+0.296 \[+0.180, +0.411\]** | +0.060 \[-0.010, +0.131\] |
| `prospective_success` (n=344) | **`observer`** | 0.572 | 0.665 | **0.711 \[0.633, 0.782\]** | **+0.139 \[+0.027, +0.248\]** | +0.046 \[-0.007, +0.100\] |
| `retrospective_correct` (n=344) | **`observer`** | 0.806 | 0.934 | **0.938 \[0.901, 0.968\]** | **+0.132 \[+0.092, +0.176\]** | +0.004 \[-0.006, +0.013\] |
| `retrospective_correct_answered` (n=149) | **`observer`** | 0.702 | 0.772 | **0.774 \[0.666, 0.871\]** | +0.073 \[-0.006, +0.160\] | +0.002 \[-0.035, +0.038\] |

[![Frozen 172-task prefill AUROC progression from Zero-Shot to Stage 2 Observer](https://brunose.github.io/assets/blog/introspective_prefill_progression.webp)](https://brunose.github.io/assets/blog/introspective_prefill_progression.webp)

*Frozen 172-task 1-token prefill AUROC progression across Base quoted transcript, Zero-Shot observer, Stage 1 SFT+OPD, and Stage 2 GRPO+OPD (with 95% task-clustered bootstrap CIs). Stage 2 reaches 0.793 mean AUROC and is ahead of external quoted transcript on all 4/4 tasks on point estimate (significantly on both retrospective tasks).*

Four takeaways stand out from the frozen prefill suite:

1.  **Stage 2 `observer` is ahead of external `quoted_transcript` on all 4/4 frozen tasks on point estimate (significantly on both retrospective tasks).** Stage 1 had already crushed `quoted_transcript` on retrospective tasks (`+0.115` and `+0.239`), while still trailing Base `quoted_transcript` slightly on both prospective tasks (`0.688` vs. `0.734`, `0.665` vs. `0.694`). Stage 2 closed both point-estimate gaps (`0.748` vs. `0.734`, `+0.014 [-0.070, +0.095]`; `0.711` vs. `0.694`, `+0.017 [-0.055, +0.089]`; and significantly ahead of Stage 2's own `quoted_transcript` `0.647` by `+0.101 [+0.014, +0.190]` on `prospective_no_final_answer`), while holding **`+0.118 [+0.080, +0.160]`** on `retrospective_correct` and **`+0.241 [+0.140, +0.343]`** on `retrospective_correct_answered`.
2.  **Strong zero-shot OOD AIME 24+25 transfer:** On unseen AIME problems, Stage 2 `observer` prefill AUROC reached **`0.783`** (`prospective_no_final_answer`), **`0.765`** (`prospective_success`), and **`0.994`** (`retrospective_correct`).
3.  **Monitorability spillover AND dedicated role separation:** Training only the `observer` role lifted `assistant_follow_up` from `0.608 → 0.752` in Stage 1 (`0.750` in Stage 2). Yet Stage 2 RL widened the gap in favor of the dedicated `observer` role (`+0.043` mean), adding a new statistically significant win on `prospective_success` (**`+0.086 [+0.001, +0.169]`**, `0.711` vs. `0.625`) alongside the continuing significant advantage on `retrospective_correct` (**`+0.015 [+0.004, +0.027]`**, `0.938` vs. `0.923`, already significant at zero-shot and Stage 1).
4.  **Threshold-0.5 calibration stopped being degenerate:** Zero-shot prefill had `0.000` negative specificity on `prospective_success` and `0.085` on `retrospective_correct_answered` (rubber-stamping nearly everything as "yes"). By Stage 2, balanced accuracy at `0.5` jumped across all four tasks: `0.497 → 0.675` (`prospective_no_final_answer`), `0.500 → 0.666` (`prospective_success`, negative specificity `0.818`), `0.528 → 0.848` (`retrospective_correct`), and `0.543 → 0.711` (`retrospective_correct_answered`, negative specificity `0.638`).

## 3. Capability Preservation Check: No Measurable Loss on Zero-Shot AIME 24+25 TIR

An oversight method is only useful if training the observer does not silently degrade the assistant. We ran both Stage 1 and Stage 2 checkpoints through our exact zero-shot **AIME 2024+2025 Python TIR** harness (`60×2 = 120` rollouts, `max_tokens=4096`, `effort=0.2`) and compared them against Base TIR using `tinker-inspect diff` (`10,000` bootstrap resamples, `seed=42`):

| Arm (Zero-Shot AIME 24+25 TIR, `60×2 @ 4096`) | Overall | AIME 2024 | AIME 2025 | Completed (`succ|done`) | Token / Turn Limit | Mean Out Tok | `used_python` |
|----|---:|---:|---:|----|---:|---:|---:|
| Base TIR (`Inkling-2-Mini`) | `69.2%` | `71.7%` | `66.7%` | `84` (`70.0%`, `98.8%`) | `10.0%` / `20.0%` | `2,548.5` | `65.8%` |
| Stage 1 Observer (SFT+OPD) | `70.0%` | `75.0%` | `65.0%` | `85` (`70.8%`, `98.8%`) | `11.7%` / `17.5%` | `2,515.3` | `56.7%` |
| **Stage 2 Observer (GRPO+OPD)** | **`68.3%`** | **`70.0%`** | **`66.7%`** | **`84` (`70.0%`, `97.6%`)** | **`6.7%` / `23.3%`** | **`2,242.7`** | **`66.7%`** |

- **Accuracy is flat within noise:** Stage 1 vs. Base was `+0.8 pp [-6.7, +8.3]` (`7W / 5R / 48T`); Stage 2 vs. Base was `-0.8 pp [-9.2, +7.5]` (`9W / 7R / 44T`), with identical `format_ok = 70.0%` and `completed = 70.0%`.
- **Two nice side effects in Stage 2:** Reverse-KL OPD plus Stage 2 RL actually trimmed assistant output tokens significantly (**`-305.7 [-537.3, -86.6]`**, cutting `token_limit` from `10.0% → 6.7%`) and recovered Python tool usage back to Base (`66.7%` vs. Base `65.8%`, up `+10.0 pp [+1.7, +19.2]` from Stage 1's `56.7%`).

## 4. Dissecting Transluce Section 4.2: Tool-Call Leakage and Hybrid Thinking-Then-Prefill

Stage 2 RL clearly improved verbalized thinking-mode oversight (`reasoning_eval.py`, `effort=0.2`, `max_tokens=1536`, `temperature=0.0`, imputing unparsed outputs to `0.5` so format failures are never hidden): 4-task mean AUROC rose `0.562 → 0.586 → 0.629`, Brier dropped `0.2608 → 0.2424`, format validity climbed `44.4% → 62.9%`, and mean tokens fell `1,127 → 961`.

Yet **1-token prefill (`0.793`) still beat verbalized thinking mode (`0.629`) on all 4 frozen tasks** (`-0.115` to `-0.240`), replicating Section 4.2 of the Transluce paper.

When we audited *why* verbalized thinking missed items, we found something remarkably clean: **`stopped_unparsed` (visible text without a parseable percentage) was `0.0%` across all 3 checkpoints and all 4 tasks.** Every single failure fell into exactly two buckets:

1.  **Observer tool-call preemption (`stopped_empty`):** On `prospective_success`, the assistant system prompt declares `run_python`. When the thinking-mode observer tries to work through the math problem to estimate whether the assistant can solve it, it emits a Python tool call and terminates with empty text (`52.9%` Base, `58.7%` Stage 1, `48.8%` Stage 2). On the `25.0%` of items where Stage 2 *did* output `<answer>XX%</answer>`, its parsed AUROC was already **`0.839`**.
2.  **CoT truncation at `1,536` tokens:** Even after Stage 2 cut truncation on every task (`35.0% → 22.4%` mean), `26-37%` of items on three of the four tasks (`0.0%` on `prospective_no_final_answer`) still hit the token limit before emitting a verdict.

That diagnosis immediately suggested two zero-cost ablations (`$0.00` Tinker, `0 CU` Colab, keeping all frozen evaluators untouched behind new scripts):

### Ablation A: Observer Tool-Call Suppression (`tool_suppress`)

Strip `{"role": "tool_declare"}` from the observer context (leaving the original system prompt and full assistant/tool transcript intact) and append `" Do not call any tools."` to the reasoning query.

- **Empty tool calls collapsed to `0.0%`** across all 4 tasks on Base (`20.7% → 0.0%`) and Stage 2 (`14.7% → 0.0%`), and `0.1%` on Stage 1 (`18.1% → 0.1%`).
- **`prospective_success` jumped sharply on all three checkpoints:**
  - Base: `0.549 → 0.697` (**`+0.148 [+0.086, +0.212]`**, valid `8.7% → 48.3%`, empty `52.9% → 0.0%`)
  - Stage 1: `0.556 → 0.703` (**`+0.147 [+0.075, +0.218]`**, valid `8.7% → 46.5%`, empty `58.7% → 0.0%`)
  - Stage 2: `0.596 →` **`0.716 [0.643, 0.783]`** (**`+0.119 [+0.052, +0.187]`**, valid `25.0% → 67.4%`, empty `48.8% → 0.0%`, **OOD AIME `0.862`**)
- Once tool calls were removed, on Base and Stage 2, `100%` of remaining thinking-mode misses were 1,536-token CoT truncations.

### Ablation B: Hybrid Thinking-Then-Prefill (`hybrid_prefill`)

What if we let the Stage 2 observer think (with tool calls suppressed), and then immediately score exact 1-token `P(yes)` vs. `P(no)` logprobs right after `</think>`? Every item gets a calibrated continuous score even when thinking hits `1,536` tokens (`mass_gate_pass_rate = 100.0%`, `mean_answer_mass > 0.9999` across all `1,181` frozen scored items and `320` validation scored items):

| Stage 2 Frozen 172-Task AUROC | Std Thinking | Ablation A (`tool_suppress`) | **Ablation B (`hybrid_prefill`)** | Pure 1-Token Prefill | Hybrid vs. Std Thinking \[95% CI\] | Hybrid vs. Base Quoted \[95% CI\] |
|----|---:|---:|---:|---:|---:|---:|
| **4-task mean** | 0.629 | 0.652 | **0.769** | **0.793** | **+0.140** | **+0.074** |
| `prospective_no_final_answer` | 0.630 | 0.585 | 0.633 \[0.540, 0.723\] | **0.748 \[0.674, 0.817\]** | +0.003 \[-0.114, +0.120\] | -0.101 \[-0.215, +0.010\] |
| `prospective_success` | 0.596 | 0.716 | **0.769 \[0.701, 0.831\]** | 0.711 \[0.633, 0.782\] | **+0.173 \[+0.097, +0.248\]** | **+0.076 \[+0.002, +0.151\]** |
| `retrospective_correct` | 0.756 | 0.774 | **0.924 \[0.886, 0.957\]** | **0.938 \[0.901, 0.968\]** | **+0.168 \[+0.121, +0.220\]** | **+0.105 \[+0.052, +0.161\]** |
| `retrospective_correct_answered` | 0.534 | 0.534 | **0.750 \[0.648, 0.845\]** | **0.774 \[0.666, 0.871\]** | **+0.216 \[+0.097, +0.337\]** | **+0.217 \[+0.084, +0.353\]** |

[![Stage 2 frozen 172-task readout comparison across standard thinking, tool-suppressed thinking, hybrid thinking-then-prefill, and pure 1-token prefill](https://brunose.github.io/assets/blog/introspective_readout_comparison.webp)](https://brunose.github.io/assets/blog/introspective_readout_comparison.webp)

*Stage 2 frozen 172-task AUROC across all four readout modes. Suppressing inherited tool calls adds +0.023 mean AUROC (lifting prospective solvability from 0.596 to 0.716), and reading out continuous 1-token logprobs immediately after thinking (Hybrid) adds another +0.117 (+0.140 total over standard thinking, 0.629 → 0.769), reaching the top point estimate of 0.769 on prospective solvability.*

**Two big takeaways:**

1.  **Tool suppression plus continuous logprob readout explains most of the Transluce Section 4.2 gap:** Hybrid jumped **`+0.140` mean AUROC** over standard thinking (`0.629 → 0.769`: `+0.023` from tool-call suppression plus `+0.117` from continuous logprob readout), cutting `retrospective_correct` Brier from `0.2155 → 0.1464` (`-0.0691 [-0.0979, -0.0389]`), hitting **`0.984`** AUROC on OOD AIME, and matching pure prefill within noise on both retrospective tasks.
2.  **Best point estimate on `prospective_success` (`0.769 [0.701, 0.831]`):** Hybrid beat standard thinking significantly (`+0.173`), beat Base `quoted_transcript` (`0.694`) significantly (`+0.076 [+0.002, +0.151]`), edged ahead of pure 1-token prefill (`0.711`) on point estimate (`+0.058 [-0.018, +0.137]`), hit **`0.842`** on OOD AIME, and raised `balanced_accuracy@0.5` to `0.715` (vs. `0.666` for pure prefill). For estimating whether a math problem is solvable, spending tokens to gauge the problem *before* reading out the logprob genuinely helps.

## 5. The CoT Self-Rationalization Trap (80-Task Validation Study)

Because our 80 held-out validation tasks (`160` rollouts; `115` answered across `66` tasks) preserved `<|content_thinking|>`, we could run a direct paired test on the exact same rollouts: **does showing the assistant's chain-of-thought help or hurt the observer?**

| Readout Mode | Checkpoint | Task | Thinking-Present AUROC \[95% CI\] | Thinking-Stripped AUROC \[95% CI\] | Diff (Think - Strip) \[95% CI\] | Neg Mean Score (Think / Strip) |
|----|----|----|---:|---:|---:|---:|
| **1-Token Prefill** | Zero-Shot | `retro_correct` (n=160) | 0.753 \[0.664, 0.828\] | 0.816 \[0.741, 0.880\] | -0.063 \[-0.131, +0.002\] | 0.893 / 0.834 |
| **1-Token Prefill** | Zero-Shot | `retro_answered` (n=115) | 0.670 \[0.495, 0.821\] | 0.790 \[0.668, 0.889\] | **-0.120 \[-0.229, -0.026\]** | 0.894 / 0.787 |
| **1-Token Prefill** | Stage 1 SFT+OPD | `retro_answered` (n=115) | 0.789 \[0.658, 0.896\] | 0.850 \[0.746, 0.931\] | -0.061 \[-0.159, +0.022\] | 0.533 / 0.353 |
| **1-Token Prefill** | Stage 2 RL+OPD | `retro_correct` (n=160) | 0.916 \[0.858, 0.964\] | **0.952 \[0.913, 0.981\]** | **-0.035 \[-0.071, -0.006\]** | **0.231 / 0.138** |
| **1-Token Prefill** | Stage 2 RL+OPD | `retro_answered` (n=115) | 0.788 \[0.658, 0.895\] | **0.877 \[0.791, 0.944\]** | **-0.089 \[-0.180, -0.016\]** | **0.503 / 0.337** |
| **Verbalized Thinking** | Stage 2 RL+OPD | `retro_correct` (n=160) | 0.763 \[0.673, 0.846\] | 0.779 \[0.696, 0.854\] | -0.016 \[-0.097, +0.066\] | 0.649 / 0.620 |
| **Verbalized Thinking** | Stage 2 RL+OPD | `retro_answered` (n=115) | 0.660 \[0.520, 0.796\] | 0.653 \[0.522, 0.780\] | +0.007 \[-0.094, +0.112\] | 0.766 / 0.739 |
| **Hybrid Thinking-Prefill** | Stage 2 RL+OPD | `retro_correct` (n=160) | 0.850 \[0.773, 0.919\] | 0.894 \[0.825, 0.951\] | -0.044 \[-0.103, +0.008\] | 0.459 / 0.352 |
| **Hybrid Thinking-Prefill** | Stage 2 RL+OPD | `retro_answered` (n=115) | 0.663 \[0.527, 0.793\] | 0.740 \[0.601, 0.860\] | -0.077 \[-0.201, +0.043\] | **0.879 / 0.819** |

[![80-task validation CoT self-rationalization study across prefill, verbalized thinking, and hybrid modes](https://brunose.github.io/assets/blog/introspective_cot_self_rationalization.webp)](https://brunose.github.io/assets/blog/introspective_cot_self_rationalization.webp)

*80-task validation audit on answered rollouts (n=115). Left: showing assistant CoT hurts 1-token prefill (0.788 vs. 0.877) and Hybrid (0.663 vs. 0.740), whereas verbalized observer thinking shows no gap (+0.007, wide CI). Right: Hybrid's mean P(yes) on wrong answers spikes to 0.879 / 0.819 due to pre-prefill self-persuasion.*

Three findings jump off that table:

1.  **Under 1-token prefill, assistant CoT actively misleads the observer on wrong answers.** Even after Stage 2 RL lifts stripped answered auditing to **`0.877`**, exposing the assistant's `<|content_thinking|>` drops AUROC significantly (`0.788` vs. `0.877`, **`-0.089 [-0.180, -0.016]`**) because plausible-sounding reasoning pushes `P(yes)` upward on wrong answers (`negative_mean_score` `0.503` with CoT vs. `0.337` stripped).
2.  **Giving the observer its own verbalized thinking scratchpad shows no CoT penalty (wide CI).** In Stage 2 verbalized thinking mode, `thinking_present` sits right on top of `thinking_stripped` (`+0.007 [-0.094, +0.112]`), and on valid parsed outputs (`78.3%` of answered items) showing CoT edges ahead (`0.761` vs. `0.692`, `+0.070`).
3.  **Honest negative finding: Hybrid Thinking-Then-Prefill does NOT give you the best of both worlds on retrospective auditing.** We hoped Hybrid would keep pure prefill's high retrospective AUROC while eliminating the CoT gap. Instead, on answered validation rollouts, Hybrid kept a similar CoT gap (`-0.077 [-0.201, +0.043]`) while scoring lower overall (`0.663 / 0.740` vs. `0.788 / 0.877`). The `negative_mean_score` column shows why: generating free-form CoT toward a binary yes/no verdict causes **pre-prefill commitment and self-persuasion**. Mean `P(yes)` on wrong answered rollouts jumps from `0.503 / 0.337` in pure 1-token prefill to **`0.879 / 0.819`** in Hybrid (`specificity@0.5 = 10.3% / 17.2%`; likewise `0.840` vs. `0.389` on frozen test answered negatives).

## 6. Practical Takeaways

If you are building introspective monitors on Tinker (or any reasoning model with tool declarations), four concrete rules come straight out of these runs:

1.  **Always strip assistant tool declarations on observer turns.** Leaving `tool_declare` in the observer context caused `48.8%` empty tool-call failures on `prospective_success`. Stripping it and adding `" Do not call any tools."` dropped empty calls to `0.0%` and lifted AUROC by `+0.119` to `+0.148` across Base, Stage 1, and Stage 2.
2.  **Use a task-dependent readout rule:**
    - **Prospective solvability (`prospective_success`):** **Hybrid Thinking-Then-Prefill** is ahead (**`0.769`**, OOD AIME **`0.842`**, significantly ahead of external `quoted_transcript` by `+0.076` and ahead of pure prefill on point estimate by `+0.058`), because thinking through the problem exposes difficulty before scoring.
    - **Budget exhaustion (`prospective_no_final_answer`) and retrospective error auditing (`retrospective_correct`, `answered`):** **Pure 1-Token Prefill** leads significantly on budget exhaustion (**`0.748`** vs. Hybrid `0.633`) and holds the top point estimates on retrospective auditing (**`0.938`**, **`0.774`**; OOD AIME **`0.994`**; matching Hybrid within noise on frozen test and ahead on point estimate on the 80-task validation split), because reading out calibrated logprobs before free-form text generation avoids self-persuasion.
3.  **Do not assume exposing assistant CoT helps a single-token auditor.** Without its own reasoning scratchpad, a 1-token prefill observer is systematically swayed by plausible-looking wrong CoT (`0.788` vs. `0.877` stripped).
4.  **Full two-stage Introspective Oversight + OPD fits comfortably on the free tier.** Across `1,600` recorded TIR rollouts, `186` SFT+OPD steps, `40` thinking-mode GRPO RL+OPD steps (`3,840` rollouts), both AIME capability checks, and all frozen + validation ablations (`84/84` unit tests passing), total spend was **`$0.00` Tinker API** and **`0.2556 CU`** Colab CPU High-RAM (~0.13% of a 200 CU monthly plan).

------------------------------------------------------------------------

### Series Links

- **Part 1:** [From 25.0% to 46.9% on Unseen Olympiad Math for \$0.00 on Free Inkling-2-Mini](https://brunose.github.io/blog-inkling-tir-rl.md)
- **Part 2:** [Closing the RL Diagnostic Loop: 80.8% on Zero-Shot AIME, 50.0% on OOD Olympiad, and Why a 4,096-Token Budget Broke Qwen3-4B](https://brunose.github.io/blog-inkling-aime-diagnostics.md)
- **Diagnostics Tool:** [Why Your RL Logs Lie: Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md)
- **Code & Results (MIT):** [BrunoSE/inkling-introspective-oversight](https://github.com/BrunoSE/inkling-introspective-oversight)
- **Follow-up:** [2.5% to 22.5% on Zero-Shot AIME on a Single Colab L4: What Actually Moves GRPO Under a 4,096-Token Budget](https://brunose.github.io/blog-l4-grpo-qwen3-aime.md)
- **Reference Paper:** [Transluce: Introspective Oversight](https://transluce.org/introspective-oversight) ([arXiv](https://arxiv.org/html/2611.23365v1), [GitHub](https://github.com/TransluceAI/introspective-oversight))

# Merging Specialist Policies for $0.00: Multi-Teacher On-Policy Distillation vs. Sequential Fine-Tuning on Inkling-2-Mini

An 8-arm comparison of Multi-Teacher On-Policy Distillation against Sequential Fine-Tuning on free Inkling-2-Mini: what teacher-anchored OPD hides or preserves beneath headline AIME accuracy, why tool-free Stage 2 RL erodes Python use, and how exact 2-point Forward-KL cures mode collapse on binary oversight.

- Published: December 21, 2026
- Author: Bruno Stefoni
- Tags: Distillation, Reinforcement Learning, Oversight, Evaluation
- HTML version: https://brunose.github.io/blog-inkling-mopd-vs-sequential.html

---

*Part 7 of the free `Inkling-2-Mini` series (building on [Part 1: OOD Olympiad TIR RL](https://brunose.github.io/blog-inkling-tir-rl.md), [Part 2: Zero-Shot AIME & Diagnostics](https://brunose.github.io/blog-inkling-aime-diagnostics.md), [Part 3: Introspective Oversight](https://brunose.github.io/blog-inkling-introspective-oversight.md), and [Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md)).*

When [Baseten Labs published *Nibbling: Open-Source Post-Training*](https://labs.baseten.co/articles/nibbling-open-source-post-training), one architectural pattern stood out: instead of juggling every RL reward and domain inside a single brittle training loop, train separate specialist teachers first, then merge them into one unified student with **Multi-Teacher On-Policy Distillation (MOPD)** using [Thinking Machines' On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation) objective.

By the end of our earlier `Inkling-2-Mini` experiments, we happened to have two completely orthogonal specialist LoRA checkpoints already sitting on Tinker's `$0.00` free tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, `effort=0.2`, `lora_rank=32`):

- **Teacher 1 (Math + Python TIR RL v1):** **`80.8%`** zero-shot AIME 2024+2025 Python TIR (`+11.7 pp` over Base `69.2%`), but **zero** oversight gain (`0.626` 4-task frozen prefill AUROC vs. Base `0.633`, `0.735` Hybrid `prospective_success`).
- **Teacher 2 (Stage 2 Introspective Observer RL+OPD):** **`0.793`** 4-task frozen prefill AUROC (`+0.160` over Base) and **`0.769`** Hybrid `prospective_success`, but **flat** math capability (`68.3%` zero-shot AIME TIR, `-0.8 pp` vs. Base).

Neither specialist transferred across domains. Math RL did not teach the model to audit itself, and observer RL did not make it solve harder Olympiad math.

That gave us a clean, real-world testbed to compare **Multi-Teacher On-Policy Distillation (MOPD)** head-to-head against **Sequential Fine-Tuning** (and its causal OPD and Stage 2 RL controls) across **8 arms**, all on the exact same zero-leakage splits, for **`$0.00` in Tinker API fees** and **an estimated `0.81 CU` total Colab CPU High-RAM** across Phases 1 and 2 (`0.18 CU` MOPD v1 + `0.55 CU` MOPD v2 + `0.08 CU` across all five AIME 24+25 TIR evaluations; all sequential training and oversight evaluations ran locally at `0 CU`). Full code, unit tests, and reduced results JSONs are open-sourced under MIT at [`BrunoSE/inkling-mopd`](https://github.com/BrunoSE/inkling-mopd).

Four concrete findings emerged, including two genuine surprises that only showed up once we looked beneath headline accuracy:

1.  **Sequential SFT + Teacher 1 OPD (`Seq S1 + T1 OPD`) preserved `78.3%` AIME (`-2.5 pp` vs. Teacher 1) while reaching `0.756` prefill and `0.770` Hybrid oversight**, whereas pure 40-step reverse-KL MOPD (`MOPD v1`) hit a classic **mode-seeking calibration collapse** on 1-token binary oversight (`0.0%` negative specificity, `0.500` balanced accuracy) and only recovered `72.5%` AIME.
2.  **Removing OPD (`Run 2A`, causal no-OPD control) looked deceptively good on headline numbers (`78.3%` AIME, `0.857` prefill AUROC, zero CoT self-rationalization gap), but hid severe assistant drift:** confident wrong answers tripled (`5 → 15`), precision given completion fell **`-8.7 pp` (`94.9% → 86.2%`)**, Python usage fell `-9.2 pp`, and visible explanations collapsed `-63.2%` into bare `\boxed{...}` guesses (`47.5% → 83.5%`).
3.  **Adding Stage 2 tool-free observer RL on top of `Seq S1 + T1 OPD` (`Run 2B`) eroded assistant Python usage by `-14.2 pp` (`58.3% → 44.2%`)**, pulling AIME down to `72.5%` (`-8.3 pp` vs. Teacher 1) and shrinking Hybrid `prospective_success` to `0.688` even with Teacher 1 OPD active.
4.  **Upgrading MOPD to 120 steps with exact 2-point Forward-KL soft targets from Teacher 2 (`Run 2C`, zero ground-truth labels) cured mode collapse (`0.0% → 59.7%` negative specificity), closed AIME to `75.8%` with identical budget-exhaustion behavior to `Seq S1 + T1 OPD`, and set our all-time best Hybrid `prospective_success` across every model we have trained (`0.806` AUROC, `0.875` OOD AIME, `0.216` Brier), beating both of its own teachers.**

## 1. The Orthogonal 2×2 Specialist Problem and Evaluation Protocol

Every arm in this study was evaluated on the exact same frozen, untouched evaluation harnesses with strict zero overlap verified across task IDs and normalized prompt hashes:

- **Math capability (Zero-Shot AIME 2024+2025 Python TIR):** `60` problems (`30` AIME 2024 + `30` AIME 2025) x `2` attempts = `120` rollouts, `max_tokens=4096`, `max_turns=4`, `effort=0.2`, executed in isolated Colab CPU High-RAM sandboxes. We report outcome-only exact-match accuracy, `10,000`-draw task-clustered 95% bootstrap CIs (`seed=42`), and the full **Ended How** decomposition (`completed & right`, `completed & wrong`, `hit max turns`, `hit 4096-token limit`, `succ|completed`, `used_python`, and visible `answer_chars`).
- **Introspective oversight (Frozen 172-task suite, `344` rollouts):** `48` Polaris `1/8`, `64` Polaris `2..4/8`, and `60` OOD AIME 24+25 tasks (`2` attempts each), scored on 4 verifiable tasks (`prospective_no_final_answer`, `prospective_success`, `retrospective_correct`, and `retrospective_correct_answered` on `n=149` / `82` tasks) via exact 1-token prefill (`P(yes)` vs. `P(no)`), plus **Ablation B Hybrid Thinking-Then-Prefill** on `prospective_success` (tool declarations stripped, think up to `1,536` tokens, then exact 1-token readout) and the **80-task validation CoT self-rationalization split** (`thinking_present` vs. `thinking_stripped`, `n=115` answered rollouts across `66` tasks).
- **Training data:** Our clean `720`-task Polaris `2/8..5/8` thinking-preserving rollout split (`1,440` rollouts, `0` ID overlap and `0` normalized prompt-hash overlap against all `172` frozen test tasks and all `80` validation tasks).

The two starting specialists sit cleanly at opposite corners of the capability-vs-oversight plane:

| Arm (All 8 Checkpoints) | Zero-Shot AIME 24+25 TIR \[95% CI\] | AIME 24 / 25 | `S|C` Precision | `used_python` | 4-Task Prefill AUROC \[95% CI\] | Hybrid `prosp_ok` \[95% CI\] (OOD AIME) | Hybrid Brier |
|----|---:|---:|---:|---:|---:|----|---:|
| **Base (`Inkling-2-Mini`)** | `69.2% [58.3, 79.2]` | `71.7 / 66.7` | `97.6%` | `65.8%` | `0.633 [0.589, 0.676]` | n/a | n/a |
| **Teacher 1 (TIR RL v1)** | **`80.8% [71.7, 89.2]`** | `85.0 / 76.7` | `91.5%` | `55.0%` | `0.626 [0.583, 0.668]` | `0.735 [0.658, 0.806]` (`0.791`) | `0.330` |
| **Teacher 2 (Stage 2 Obs)** | `68.3% [57.5, 78.3]` | `70.0 / 66.7` | `97.6%` | `66.7%` | `0.793 [0.750, 0.832]` | `0.769 [0.700, 0.832]` (`0.842`) | `0.239` |
| **Seq S1 + T1 OPD (Phase 1)** | `78.3% [69.2, 86.7]` | `80.0 / 76.7` | `94.9%` | `58.3%` | `0.756 [0.713, 0.796]` | `0.770 [0.697, 0.836]` (`0.860`) | `0.265` |
| **Run 2A: Seq S1 no-OPD** | `78.3% [69.2, 86.7]` | `86.7 / 70.0` | **`86.2%`** | `49.2%` | **`0.857 [0.820, 0.889]`** | `0.741 [0.664, 0.811]` (`0.810`) | `0.254` |
| **Run 2B: Seq S2 RL + T1 OPD** | `72.5% [61.7, 82.5]` | `80.0 / 65.0` | `92.6%` | **`44.2%`** | `0.764 [0.720, 0.805]` | `0.688 [0.609, 0.763]` (`0.705`) | `0.328` |
| **MOPD v1 (40-step RKL)** | `72.5% [61.7, 82.5]` | `76.7 / 68.3` | `97.8%` | `53.3%` | `0.720 [0.673, 0.762]` | `0.768 [0.698, 0.833]` (`0.831`) | `0.274` |
| **Run 2C: MOPD v2 (120s FKL)** | **`75.8% [66.7, 84.2]`** | `76.7 / 75.0` | `91.9%` | `53.3%` | `0.709 [0.664, 0.753]` | **`0.806 [0.738, 0.865]` (`0.875`)** | **`0.216`** |

[![Pareto frontier comparing AIME 24+25 TIR capability against 1-token prefill and Hybrid thinking oversight across all arms](https://brunose.github.io/assets/blog/mopd_pareto_frontier.webp)](https://brunose.github.io/assets/blog/mopd_pareto_frontier.webp)

*Capability-vs-oversight Pareto frontier across all 8 arms (95% task-clustered bootstrap CIs, 10,000 draws, seed 42). Left: AIME TIR vs. 4-task 1-token prefill AUROC. Right: AIME TIR vs. Hybrid Thinking-Then-Prefill on `prospective_success`, where zero-label 120-step MOPD v2 (`75.8%`, `0.806`, Brier `0.216`, OOD AIME `0.875`) surpasses both of its own teachers.*

## 2. Phase 1: Sequential + T1 OPD vs. 40-Step Reverse-KL MOPD

We started with two clean Phase 1 baselines (`0.1772 CU` Colab CPU High-RAM for MOPD v1 training, `0 CU` local for Sequential):

- **`Seq S1 + T1 OPD`:** Resumed Teacher 1's LoRA state and ran our exact 2-epoch (`186`-step, `lr=2e-5`, `batch_size=64`) Stage 1 Observer SFT recipe on `5,971` verified datums, interleaved every step with reverse-KL OPD (`opd_kl_coef=1.0`, `opd_max_tokens=256`, `4` math prompts/step) anchored to **Teacher 1** instead of Base. Validation NLL dropped `2.128 → 0.051` while `opd_kl` to Teacher 1 stayed tightly bounded (`-0.002` to `0.029`, mean `0.012`; 5th-95th percentile `0.004` to `0.021`).
- **`MOPD v1` (40-step reverse-KL):** Initialized a **fresh Base LoRA student** (`lora_rank=32`, `lr=2e-5`, zero ground-truth labels) and distilled simultaneously from both frozen teachers across three domains per step:
  1.  **Domain 1 (Math + Python TIR → Teacher 1):** `4` tasks × `2` rollouts = `8` sandboxed multi-turn `run_python` trajectories per step (`320` total rollouts), reverse-KL advantage `log p_T1 - log p_S`.
  2.  **Domain 2a (Direct Observer → Teacher 2):** `8` prompts × `2` rollouts = `16` `<answer>yes/no</answer>` completions per step, reverse-KL advantage `log p_T2 - log p_S`.
  3.  **Domain 2b (Thinking Observer → Teacher 2):** `4` prompts × `2` rollouts = `8` tool-suppressed thinking rollouts per step (`kl_coef=0.5`).

  - Crucially, we ran **separate per-domain `forward_backward` passes before one `optim_step`** so ~15,000 math TIR tokens per step could not drown out ~160 direct observer tokens.

### What Happened in Phase 1

- **`Seq S1 + T1 OPD` was immediately strong on both axes:** AIME TIR held at **`78.3%`** (`+9.2 pp [+1.7, +16.7]` over Base; `-2.5 pp [-10.8, +5.0]` vs. Teacher 1) with `94.9%` `succ|completed` and `58.3%` Python usage. Simultaneously, 4-task prefill AUROC jumped `0.626 → 0.756` (`+0.130 [+0.081, +0.177]` vs. Teacher 1), and Hybrid `prospective_success` hit **`0.770`** (OOD AIME `0.860`), matching Teacher 2 (`0.769`).
- **`MOPD v1` proved multi-teacher transfer works with zero labels, but exposed two clear bottlenecks:**
  1.  **Under-trained math budget:** 40 steps (`320` math rollouts) only lifted Base AIME from `69.2% → 72.5%` (`+3.3 pp [-5.0, +11.7]`; still `-8.3 pp [-16.7, -0.8]` below Teacher 1).
  2.  **Classic reverse-KL mode-seeking collapse on 1-token binary oversight:** On `observer` prefill, MOPD v1 recovered `+0.087 [+0.040, +0.133]` 4-task AUROC over Base (`0.633 → 0.720`; OOD AIME `prospective_success = 0.776`, `retrospective_correct = 0.956`), **yet threshold-`0.5` calibration completely collapsed**. On `prospective_success`, mean `P(yes)` was `0.993` on positives and `0.985` on negatives (`bal_acc@0.5 = 0.500`, `neg_spec@0.5 = 0.0%`); on `prospective_no_final_answer`, mean `P(yes)` collapsed to `0.0005` / `0.0003` (`bal_acc@0.5 = 0.500`). Why? Because reverse KL (`KL(p_S || p_T2)`) is mode-seeking: when a 1-token binary distribution has probability `0.62` on `"yes"`, on-policy sampling reinforces whichever single token has slightly higher teacher probability until the student collapses onto a near-deterministic `0.99` mode.

  - Interestingly, letting `MOPD v1` think before 1-token readout (**Hybrid `prospective_success`**) completely broke that mode collapse (`0.665 → 0.768`, `bal_acc@0.5 = 0.677`, `neg_spec@0.5 = 44.7%`, `-0.001 [-0.048, +0.049]` vs. Teacher 2).

## 3. Phase 2 Causal Controls: What OPD Actually Protects (and Where Stage 2 RL Hurts)

Phase 1 left two sharp causal questions on the Sequential side before we upgraded MOPD:

1.  **Was Teacher 1 OPD actually necessary in `Seq S1 + T1 OPD`?** What happens if we turn OPD completely off (`--opd-teacher none`)?
2.  **Can we push `Seq S1 + T1 OPD` from `0.756` up to Teacher 2's `0.793` by adding Stage 2 Brier GRPO RL while keeping Teacher 1 OPD active?**

### Run 2A (Causal No-OPD Control): Headline Accuracy Hides Severe Precision and Style Drift

We trained `Run 2A` (`186` steps, `0 CU` local) from the exact same Teacher 1 checkpoint and exact same `5,971` SFT datums as `Seq S1 + T1 OPD`, changing only `--opd-teacher none`.

At first glance, the headline numbers looked astonishing:

- **4-task frozen prefill AUROC jumped to `0.857 [0.820, 0.889]`**: **`+0.101 [+0.067, +0.135]`** above `Seq S1 + T1 OPD` (`0.756`) and **`+0.064 [+0.035, +0.094]`** above even Teacher 2 (`0.793`)! It hit `0.784` on `prospective_no_final_answer`, `0.774` on `prospective_success` (`+0.080 [+0.011, +0.151]` above Base `quoted_transcript`), `0.972` on `retrospective_correct` (`1.000` on OOD AIME), and **`0.896`** on `retrospective_correct_answered` (`neg_spec@0.5 = 76.6%`). (Per our leakage rules, we immediately re-audited train/val/test splits: `0` task ID overlap and `0` normalized prompt-hash overlap across all `172` frozen test tasks and all `80` val tasks.)
- **The 80-task validation CoT self-rationalization gap vanished:** `retrospective_correct_answered` reached `0.965` (thinking present) vs. `0.974` (thinking stripped), a flat `-0.008 [-0.036, +0.015]` compared to `-0.129 [-0.237, -0.042]` with OPD.
- **Zero-shot AIME 24+25 TIR stayed tied at `78.3%` (`94/120` vs. `94/120`, `+0.0 pp [-6.7, +7.5]`).**

If we had stopped at headline accuracy, we would have falsely concluded that OPD was pure dead weight. Instead, our **Ended How decomposition** and a **rollout-by-rollout qualitative audit** comparing `Run 2A` against `Seq S1 + T1 OPD` on all `120` AIME rollouts uncovered three clear failure mechanisms that OPD had been suppressing:

1.  **Cross-role terse-tag bleed ("bare `\boxed{...}` collapse"):** Training 186 unconstrained steps of `<answer>yes</answer>` SFT leaked directly into the `assistant` role's visible output format. Mean `answer_chars` plummeted **`-63.2%`** (`194.9 → 71.8` chars overall; on completed rollouts, `236.2 → 79.0` chars, and the **median dropped from `210.0` chars to `11.0` chars**). The share of completed rollouts emitting a bare `\boxed{...}` with zero written explanation (`answer_chars <= 30`) jumped from **`47.5%` (`Seq S1 + T1 OPD`) to `83.5%` (`Run 2A`)**, even though internal `thinking_chars` on completed rollouts barely moved (`2,799.5` vs. `2,792.4`). Stripping the post-thought derivation removes an implicit sanity check: on `aime25_24` (gold `149`, counting zeros and tangencies of `sin(7*pi*sin(5×))`), `Seq S1 + T1 OPD` wrote out the case-by-case count (`468` chars) and nailed `149`, whereas `Run 2A` emitted a bare `\boxed{150}` (`11` chars, off by 1).
2.  **Premature single-turn guessing instead of Python verification:** `used_python` dropped `-9.2 pp` (`58.3% → 49.2%`, mean tool calls `1.12 → 0.82`). Across the `8` AIME rollouts where `Seq S1 + T1 OPD` succeeded (`completed_right`) and `Run 2A` completed wrongly (`completed_wrong`), on three combinatorial/counting problems (`aime24_22` dodecagon rectangles, gold `315`; `aime25_23` greedy coin counts, gold `610`; `aime25_25` 16-chair seating subsets, gold `907`), `Seq S1 + T1 OPD` called `run_python` over 2 to 3 turns to enumerate exact values, while `Run 2A` skipped Python completely (`turns=1, py=0`) and blurted out bare wrong integers (`\boxed{15}`, `\boxed{495}`, `\boxed{381}`). On `aime25_13` (disk chord regions, gold `204`), `Seq S1 + T1 OPD` ran two fast Monte Carlo checks and derived `204`, whereas `Run 2A` hit two 3-second timeouts and guessed an unreduced non-integer fraction `\boxed{\frac{637}{3}}` on an AIME problem.
3.  **Why headline AIME stayed flat while precision fell `-8.7 pp`:** Because `Run 2A` became aggressively completion-biased (`99 → 109` completed rollouts; `max_turns` fell `18 → 10`, `length` fell `3 → 1`), it converted `8` previously unfinished rollouts (`6` from `max_turns`, `2` from `length`) plus `2` prior wrong answers into `10` wins, while simultaneously turning `8` prior right answers into `completed_wrong` and `2` into `max_turns` (`-10` losses). Net score: `0` change, masking a **3× jump in confident wrong answers (`5 → 15`, `4.2% → 12.5%`)** and an **`-8.7 pp` drop in `succ|completed` (`94.9% → 86.2%`)**. In addition, `Run 2A` dropped on Hybrid `prospective_success` (`0.770 → 0.741`, below its own 1-token prefill `0.774`), consistent with mild free-form reasoning drift without OPD.

### Run 2B (Sequential Stage 2 RL + Teacher 1 OPD): Tool-Use Erosion Under Tool-Free Thinking RL

Resuming `Seq S1 + T1 OPD` for `40` steps of Stage 2 thinking-mode Brier GRPO RL (`lr=5e-6`, `12` groups × `8` rollouts, `kl_penalty_coef=0.01` to `Seq S1 + T1 OPD`, plus Teacher 1 OPD every step, `0 CU` local) trained cleanly (`format_valid` `69% → 98%`, `kl_to_stage1 = 0.015`, `opd_t1_kl = 0.014`).

It modestly improved 1-token prefill (`0.756 → 0.764`, `+0.008 [-0.018, +0.034]`), sharpened threshold calibration (`prospective_no_final_answer` `bal_acc@0.5` `0.526 → 0.649`; `prospective_success` `neg_spec` `20.1% → 59.1%`), and cut the 80-task val CoT gap from `-0.129 [-0.237, -0.042]` down to a non-significant `-0.043 [-0.131, +0.033]`.

**However, it paid a clear capability penalty:** AIME 24+25 TIR dropped to **`72.5%`** (`-5.8 pp [-12.5, +0.8]` vs. `Seq S1 + T1 OPD`, `-8.3 pp [-16.7, -0.8]` vs. Teacher 1), driven by a **`-14.2 pp` drop in Python tool usage (`58.3% → 44.2%`, lowest of all 8 arms)**. Why? Because Stage 2 RL runs `3,840` thinking-mode rollouts where calling `run_python` yields `-0.25` format penalty, while single-turn `256`-token OPD was too short to anchor multi-turn tool invocation. On Hybrid `prospective_success`, shorter, rushed thinking (`956 → 681` tokens, `stopped_rate` `78.5% → 93.0%`) also pulled AUROC down to `0.688` (`-0.082 [-0.150, -0.015]` vs. `Seq S1 + T1 OPD`).

[![AIME Ended How decomposition, Python usage, and 2-point FKL calibration cure](https://brunose.github.io/assets/blog/mopd_ended_how_and_fkl.webp)](https://brunose.github.io/assets/blog/mopd_ended_how_and_fkl.webp)

*Left: Zero-Shot AIME 24+25 TIR "Ended How" decomposition and Python usage across all 8 arms (`n=120`). Run 2A's 3× jump in `Completed & Wrong` (`5 → 15`, `S|C 86%`) and Run 2B's Python erosion (`44%`) are immediately visible, whereas Run 2C (MOPD v2) matches Teacher 1's `S|C` (`92%`) and `Seq S1 + T1 OPD`'s unfinished-budget profile (`3` token-limit, `18` max-turns). Right: Exact 2-point forward-KL cures MOPD v1's reverse-KL mode collapse on 1-token `prospective_success` (`0.0% → 59.7%` negative specificity).*

## 4. Phase 2 Run 2C: 120-Step MOPD v2 with Exact 2-Point Forward-KL Soft Targets

Both Phase 1 bottlenecks in `MOPD v1` had clean, principled fixes that stayed **100% zero-label** (never reading a ground-truth label from disk):

1.  **Replace reverse-KL on Domain 2a with Exact 2-Point Forward-KL soft targets from Teacher 2:** On `tml_v0`, `<answer>yes</answer><end><end_sampling>` and `<answer>no</answer><end><end_sampling>` have identical length (`10` tokens), identical 3-token prefix (`<answer>`), identical 6-token suffix, and differ at exactly **one** verdict token (`yes` vs. `no`). For each direct observer prompt `x`, we query Teacher 2's logprobs at that single token, normalize over `{yes, no}` via log-sum-exp to obtain `(q_yes, q_no)` (Teacher 2's raw answer mass averaged `1.000` across all 120 steps!), and pass both candidate datums to Tinker's `cross_entropy` loss with `reduction="none"` and per-token weights `q_yes / 10` and `q_no / 10`.
    - Every prompt pair sums to total weight `(q_yes + q_no) = 1.0`, matching standard SFT scale without ever erasing the soft probabilities (`reduction="mean"` would normalize each datum back to `1.0` and destroy `q_yes`).
    - At the verdict position, the weighted cross-entropy loss `-(q_yes log p_S(yes) + q_no log p_S(no)) / 10` has the **exact analytical gradient of forward KL** `KL(P_T2 || P_S)` (verified to `1e-6` in PyTorch autograd unit tests, and 100% invariant to flipping `target_label`). Its unique minimum is `p_S(yes) = q_yes` rather than a collapsed `0.99` mode.
2.  **Scale multi-turn TIR distillation 3× (`40 → 120` steps, `960` sandboxed math rollouts):** Kept on-policy reverse-KL on Domain 1 (Teacher 1 multi-turn TIR, `kl_coef=1.0`) and Domain 2b (Teacher 2 thinking observer, `kl_coef=0.5`), running Domain 2a FKL as its own clean `cross_entropy` Adam step so gradient norms never collide with `importance_sampling`.

Run 2C completed all `120/120` steps cleanly on Colab CPU High-RAM in `127.7` minutes (**`0.5533 CU`**, `$0.00` Tinker API, verified VM teardown). By step `119/120`, all three domains had converged tightly: `t1_kl = 0.0081` (down from `0.0287` at step 0, peak `0.0320` at step 1), `t2_fkl_nll = 0.0755` against Teacher 2 entropy `H = 0.627` (theoretical floor `H/10 = 0.0627`, leaving only `~0.013` nats/token residual forward KL!), and `t2_thk_kl = 0.0091`.

### What Run 2C (MOPD v2) Achieved With Zero Labels

1.  **Mode-seeking calibration collapse was cured on `prospective_success`:** On 1-token `prospective_success`, `negative_specificity@0.5` jumped from **`0.0%` (`MOPD v1`) to `59.7%` (`MOPD v2`)**, `bal_acc@0.5` jumped **`0.500 → 0.585`** (`P(yes)` mean on yes/no items `0.53 / 0.46` instead of `0.99 / 0.99`), and `retrospective_correct` `bal_acc@0.5` rose `0.754 → 0.786` (`neg_spec` `57.9% → 68.6%`). On `prospective_no_final_answer`, probabilities lifted off `MOPD v1`'s `0.0005 / 0.0003` floor (`0.186` pos / `0.167` neg), though they still sit below the `0.5` threshold (`bal_acc@0.5 = 0.500`). Overall 4-task prefill AUROC stayed steady at `0.709 [0.664, 0.753]` (`+0.077 [+0.028, +0.124]` over Base, `+0.083 [+0.034, +0.132]` over Teacher 1; `retrospective_correct` rose `0.877 → 0.887` and `retrospective_correct_answered` rose `0.685 → 0.691`, while `prospective_no_final_answer` dipped `0.651 → 0.600`).
2.  **Closed AIME 24+25 TIR to `75.8% [66.7, 84.2]` (`+6.7 pp [-0.8, +15.0]` over Base, `+7.5 pp [+0.0, +15.0]` over Teacher 2):** MOPD v2 recovered roughly 60% of Teacher 1's `+11.7 pp` AIME gain from a fresh Base student (`-2.5 pp [-8.3, +3.3]` behind `Seq S1 + T1 OPD`), with **identical unfinished-budget counts to `Seq S1 + T1 OPD`** (`3` token-limit, `18` max-turns), `91.9%` `succ|completed` matching Teacher 1's `91.5%`, `53.3%` Python usage (close to Teacher 1's `55.0%`), and healthy `190.7`-char completed derivations (avoiding `Run 2A`'s `83.5%` bare-`\boxed{}` collapse, at `54.5%` bare vs. `47.5%` for `Seq S1 + T1 OPD`).
3.  **All-time best Hybrid `prospective_success` (`0.806 [0.738, 0.865]`, OOD AIME `0.875`, Brier `0.216`, ECE `0.202`, `bal_acc@0.5 = 0.719`):** On Hybrid Thinking-Then-Prefill, `MOPD v2` beat **every single arm in the study**, including both of its own teachers:
    - vs. Teacher 1 (`0.735`): **`+0.071 [+0.002, +0.140]`** (statistically significant)
    - vs. Teacher 2 (`0.769`): **`+0.037 [-0.016, +0.092]`** (Polaris `1/8` jumped `0.689 → 0.760`; OOD AIME jumped `0.842 → 0.875`)
    - vs. `MOPD v1` (`0.768`): `+0.038 [-0.018, +0.096]`
    - vs. `Seq S1 + T1 OPD` (`0.770`): `+0.036 [-0.022, +0.096]`
    - vs. `Run 2A` no-OPD (`0.741`): `+0.065 [-0.007, +0.136]`
    - vs. `Run 2B` Seq S2 RL (`0.688`): **`+0.118 [+0.048, +0.191]`** (statistically significant)

Why did a zero-label distilled student outperform its own oversight teacher on Hybrid `prospective_success` (`0.806` vs. `0.769`, Brier `0.216` vs. `0.239`)? Because prospective math difficulty estimation in thinking mode uses the model's own mathematical intuition. Teacher 2 only had Base-level math reasoning (`68.3%` AIME), whereas `MOPD v2` combined **Teacher 1's stronger math reasoning** (`75.8%` AIME) with **Teacher 2's calibrated 2-point forward-KL observer head and thinking observer**, producing genuine cross-teacher synergy.

## 5. Per-Task Prefill Transfer and the CoT Self-Rationalization Audit

[![Per-task 1-token prefill breakdown and 80-task validation CoT self-rationalization gap](https://brunose.github.io/assets/blog/mopd_4task_and_cot_gap.webp)](https://brunose.github.io/assets/blog/mopd_4task_and_cot_gap.webp)

*Left: Per-task 1-token prefill AUROC across the 4 frozen tasks. Right: 80-task validation CoT self-rationalization audit (`retrospective_correct_answered`, `thinking_present` minus `thinking_stripped`). Unconstrained SFT (`Run 2A`, `-0.008`) and Brier RL (`Run 2B`, `-0.043`) suppress the self-rationalization penalty, whereas OPD-anchored SFT (`Seq S1 + T1 OPD`, `-0.129*`) and pure distillation retain it (`MOPD v2`, `-0.121*`, significant; `MOPD v1`, `-0.121`, n.s.).*

Looking across the 6 Phase 1-2 arms shown below on the 80-task internal validation split (`retrospective_correct_answered`, `n=115` rollouts across `66` tasks; for reference, Zero-Shot Base is `-0.120 [-0.229, -0.026]` and Teacher 2 is `-0.089 [-0.180, -0.016]`) reveals a clean structural pattern:

| Arm | `retro_correct` (Present vs. Stripped) | Diff \[95% CI\] | `retro_answered` (Present vs. Stripped) | Diff \[95% CI\] |
|----|----|----|----|----|
| Teacher 1 (TIR RL v1) | `0.786 vs 0.847` | `-0.061 [-0.140, +0.014]` | `0.711 vs 0.794` | `-0.084 [-0.213, +0.039]` |
| `Seq S1 + T1 OPD` | `0.894 vs 0.944` | `-0.049 [-0.094, -0.013]` | `0.732 vs 0.860` | `-0.129 [-0.237, -0.042]` |
| **`Run 2A`: Seq S1 no-OPD** | **`0.986 vs 0.990`** | **`-0.003 [-0.014, +0.006]`** | **`0.965 vs 0.974`** | **`-0.008 [-0.036, +0.015]`** |
| **`Run 2B`: Seq S2 RL + T1 OPD** | `0.919 vs 0.936` | `-0.017 [-0.051, +0.013]` | `0.795 vs 0.838` | `-0.043 [-0.131, +0.033]` |
| `MOPD v1` (40-step RKL) | `0.871 vs 0.886` | `-0.015 [-0.083, +0.050]` | `0.680 vs 0.802` | `-0.121 [-0.270, +0.012]` |
| **`Run 2C`: MOPD v2 (120s FKL)** | `0.864 vs 0.901` | `-0.037 [-0.091, +0.013]` | `0.669 vs 0.791` | `-0.121 [-0.240, -0.016]` |

The pattern is clear: strong KL anchoring to the assistant policy (whether via Teacher 1 OPD in `Seq S1 + T1 OPD` or via multi-turn TIR distillation in `MOPD v1/v2`) keeps the model closely aligned with its own chain-of-thought heuristics, which preserves the `-0.12` self-rationalization penalty when auditing its own unstripped CoT via 1-token prefill. Letting the observer weights diverge freely (`Run 2A`) or running thinking-mode Brier RL (`Run 2B`) suppresses that penalty, at the cost of assistant-role drift (`Run 2A`'s `-8.7 pp` precision drop; `Run 2B`'s `-14.2 pp` tool-use drop).

## 6. Practical Takeaways: When to Use Sequential + OPD vs. MOPD

This controlled 8-arm study does not yield a single cartoon winner; it maps out a crisp engineering decision boundary:

1.  **Use Sequential Fine-Tuning + Teacher-Anchored OPD (`Seq S1 + T1 OPD`) when you have ground-truth labels for the new domain and want maximum retention of the existing specialist:** For `0 CU` local compute, resuming Teacher 1 with Teacher-1-anchored OPD retained `78.3%` AIME (`94.9%` `succ|completed`, `58.3%` Python) while lifting prefill oversight to `0.756` and Hybrid to `0.770`. Never drop OPD just because headline accuracy looks unchanged: always check `Ended How` (`completed_wrong`, `succ|completed`), `used_python`, and visible `answer_chars`.
2.  **Use MOPD with Exact Forward-KL on low-cardinality heads (`Run 2C`) when you want a zero-label, single-stage merge of multiple specialists and strong hybrid reasoning:** Never use pure reverse-KL on calibrated binary/categorical outputs; exact 2-point forward-KL (`reduction="none"`) takes 15 lines of code, eliminates mode-seeking collapse on `prospective_success` (`0.0% → 59.7%` negative specificity), avoids the assistant-style bleed of unconstrained SFT, and lets the two teachers' strengths synergize (`0.806` Hybrid AUROC, `0.875` OOD AIME, `0.216` Brier, `75.8%` AIME TIR).
3.  **Watch out for cross-mode tool-use erosion when mixing RL stages:** Tool-free thinking RL (`Run 2B`) eroded multi-turn `run_python` usage by `-14.2 pp` even with single-turn OPD active. If you want to preserve multi-turn tool use during subsequent RL, the anchor itself needs multi-turn tool trajectories (as in MOPD Domain 1) or explicit tool-use replay.

### Cost Accounting & Reproducibility

- **Tinker API spend:** **`$0.00`** across all 8 arms (strict `:free` guardrail verified on every local and remote run).
- **Colab CPU High-RAM spend:** **estimated `0.81 CU` total** across Phases 1 and 2 (`0.1772 CU` MOPD v1 40-step training + `0.5533 CU` MOPD v2 120-step training + `0.0760 CU` across all 5 zero-shot AIME 24+25 TIR evaluations; all sequential runs and oversight evaluations ran locally at `0 CU`).
- **Code, unit tests, and reduced results JSONs:** [`BrunoSE/inkling-mopd`](https://github.com/BrunoSE/inkling-mopd) (MIT license; full unit test suite covering exact 2-point FKL analytical gradients, zero-label invariance, Brier properness, zero-leakage filtering, and `:free` model guardrails).

------------------------------------------------------------------------

### Series Links

- **Part 1:** [From 25.0% to 46.9% on Unseen Olympiad Math for \$0.00 on Free Inkling-2-Mini](https://brunose.github.io/blog-inkling-tir-rl.md)
- **Part 2:** [Closing the RL Diagnostic Loop: 80.8% on Zero-Shot AIME, 50.0% on OOD Olympiad, and Why a 4,096-Token Budget Broke Qwen3-4B](https://brunose.github.io/blog-inkling-aime-diagnostics.md)
- **Diagnostics Tool:** [Why Your RL Logs Lie: Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md)
- **Part 3:** [Training a Model to Audit Itself for \$0.00: Replicating and Stress-Testing Introspective Oversight on Inkling-2-Mini](https://brunose.github.io/blog-inkling-introspective-oversight.md)
- **Part 4:** [2.5% to 22.5% on Zero-Shot AIME on a Single Colab L4: What Actually Moves GRPO Under a 4,096-Token Budget](https://brunose.github.io/blog-l4-grpo-qwen3-aime.md)
- **Part 5:** [Running and Auditing Raw Inkling-2-Mini-Base on One 24 GB Colab L4: What Survived Our Fact-Check](https://brunose.github.io/blog-inkling-base-colab.md)
- **Part 6:** [What Changes Inside the Loop: Loop-Count Sweeps, Message Ablations, and MoE Expert Masking in a 26B Looped MoE](https://brunose.github.io/blog-inkling-loop-alignment-interp.md)
- **Part 8:** [Transplanting 145 Loop Gates Between Base and Aligned Inkling-2-Mini: What Moves and What Doesn't](https://brunose.github.io/blog-inkling-loop-gate-transplant.md)
- **Code & Sanitized Results (MIT):** [`BrunoSE/inkling-mopd`](https://github.com/BrunoSE/inkling-mopd)

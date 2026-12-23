# Closed-Loop Self-Guided Test-Time Compute on Free Inkling-2-Mini: 93.3% on AIME, Simpson's Paradox in CoT Self-Verification, and What Actually Beats Majority Vote

Four N = 8 multi-turn Python TIR rollout pools (3,456 rollouts, 7,776 self-observer scores, $0.00 API spend) testing whether a model's own observer head beats majority vote, completion gating, and uniform allocation at test time.

- Published: December 23, 2026
- Author: Bruno Stefoni
- Tags: Test-Time Compute, Oversight, Evaluation, Reinforcement Learning
- HTML version: https://brunose.github.io/blog-inkling-ttc.html

---

*Part 9 of the free `Inkling-2-Mini` series, building directly on [Part 3: Introspective Oversight](https://brunose.github.io/blog-inkling-introspective-oversight.md) and [Part 7: MOPD vs. Sequential Specialist Merging](https://brunose.github.io/blog-inkling-mopd-vs-sequential.md). Full code, offline unit tests, and reduced results JSONs live in [`BrunoSE/inkling-ttc`](https://github.com/BrunoSE/inkling-ttc) (MIT).*

In [Part 3](https://brunose.github.io/blog-inkling-introspective-oversight.md) and [Part 7](https://brunose.github.io/blog-inkling-mopd-vs-sequential.md), we showed that a single free `Inkling-2-Mini` LoRA checkpoint can simultaneously solve Olympiad math with Python TIR and audit its own trajectories through a trained `observer` head. That left the most practical systems question open: **when a model uses its own observer head in a closed loop at test time (zero external verifiers, zero reward models), does self-verification actually improve test-time compute (TTC) scaling over strong, zero-cost baselines?**

To test this honestly, we generated four matched **`N = 8` thinking-preserving multi-turn Python TIR rollout pools** across `108` zero-overlap problems (`60` Zero-Shot AIME 2024+2025 + `48` OOD Polaris 1/8; `864` rollouts per checkpoint, `3,456` rollouts total, `864/864` thinking blocks verified intact) for four checkpoints from Part 7:

- **`Teacher 1` (TIR RL v1):** Pure math TIR RL specialist (untrained observer head).
- **`Seq S1 + T1 OPD`:** Resumed from Teacher 1, trained with Stage 1 Observer SFT + Teacher-1-anchored OPD.
- **`Run 2A` (`Seq S1 no-OPD`):** Causal no-OPD control (highest static prefill AUROC in Part 7, `0.857`, but bare-`\boxed{}` drift on AIME).
- **`MOPD v2` (120-step 2-point FKL):** Zero-label multi-teacher distilled student trained from fresh Base weights.

We then self-scored every checkpoint's own rollouts using its **own** observer head (`7,776` cached score records total: `108` 1-token `prospective_prefill`, `108` tool-suppressed `prospective_hybrid`, `864` `retrospective_thinking_present`, and `864` `retrospective_thinking_stripped` per checkpoint) and ran an exact analytical permutation TTC simulator with `10,000`-draw stratified task-clustered 95% bootstrap CIs (`seed=42`). Total cost across all four arms: **`$0.00` in Tinker API fees** and an estimated **`0.2648 CU` (`0.26 CU`) Colab CPU High-RAM** for generating the `3,456` sandboxed rollouts (all `7,776` self-scores and offline simulations ran locally at `0 CU`).

Five sharp, honest findings emerged:

1.  **Merged checkpoints beat pure GRPO `Teacher 1` on `pass@8` exploration diversity (`+10.4 pp` on OOD Polaris 1/8 for all three merged arms, significant for `Seq S1 + T1 OPD` and `MOPD v2`; `+5.6 pp*` overall for `MOPD v2` at `87.0%` and `95.0%` AIME), while `Run 2A (no-OPD)` pays a steep bare-`\boxed{}` precision penalty on AIME (`Bo8` stripped drops to `78.3%`, `-8.3 pp*` below `maj@8`).**
2.  **At Fixed-N=8, unweighted `maj@8` is already hard to beat (`+11.7 pp` to `+14.7 pp` over `pass@1`):** `Best-of-8` alone consistently trails `maj@8` (`-0.5 pp` to `-5.6 pp` overall), while linear observer-weighted majority (`wMaj-L`) safely preserves consensus and edges `MOPD v2` AIME from `91.1%` up to **`93.3%`** (`+2.2 pp [-0.6, +5.8]` vs. `maj@8`, `+5.0 pp` vs. `Teacher 1`).
3.  **Simpson's Paradox of CoT Self-Rationalization:** Pooled `N=8` retrospective AUROC favored `thinking_present` across all four arms (`+0.058` to `+0.127`; `MOPD v2` AIME `0.913` / Brier `0.060` / ECE `0.049`) because `42%` to `69%` of TIR rollouts emit bare `\boxed{...}`, making `<think>` a strong cross-task difficulty cue. **Yet within mixed tasks (`0 < c < 8` answered rollouts of the same problem), OPD-anchored and MOPD observers flipped sign:** `Seq S1 + T1 OPD` AIME within-task AUROC jumped from `0.548 → 0.747` (**`+0.198 [+0.054, +0.356]`**) when stripping CoT, driving a statistically significant **`+6.7 pp [+1.7, +13.3]`** gain on AIME `Bo8` (`86.7% → 93.3%`, hitting `100%` of its oracle ceiling), whereas `Run 2A` flipped the opposite way (`-0.115 [-0.222, -0.011]` overall).
4.  **Adaptive compute routing reality check:** Zero-cost **Completion Gating** (stop at rollout 1 iff it completed with a boxed answer, else draw `k=4` or `k=8`) is a formidable baseline (`+2.8 pp` to `+5.8 pp` over uniform `maj` at `B = 1.31-1.55`, with `+5.1 pp` to `+5.8 pp` across `Teacher 1`, `Seq S1 + T1 OPD`, and `MOPD v2`, and `+2.6 pp` to `+4.1 pp` at `B = 1.72-2.28`). Overall (`n=108`), **Observer Multistage Gating (`1 → 2 → 4 → 8`, `thinking_present`)** beat uniform `maj` by **`+3.1 pp` to `+3.8 pp`** (all significant) and tied Completion Gating (`-0.2 pp` to `+0.5 pp`). On **AIME 24+25**, however, Observer Multistage Gating beat Completion Gating across all four arms at `~2.1×` budget: `MOPD v2` hit **`90.2%` at `2.08×`** with `MS-Pres` vs. `87.6%` Comp8 (`+2.6 pp`) and `84.3%` Uniform (**`+5.9 pp [+2.1, +10.8]`**, capturing `95%` of `pass@8` at a quarter of the compute), while `Seq S1 + T1 OPD` hit **`90.0%` with `MS-Pres`** (`+5.4 pp [+2.3, +9.2]` vs. Uniform) and **`90.3%` with `MS-Strp` at `2.15×`** (`+5.9 pp [+2.6, +9.9]` vs. Uniform, **`+1.8 pp [+0.2, +3.7]`** vs. `Comp8` `88.5%`).
5.  **Clean negative on Prospective Pre-Allocation:** Allocating `k=1` vs. `k=8` before running rollout 1 **consistently lost to Uniform `maj` overall at `B ~ 3.0` (`-0.8 pp` to `-5.4 pp` for 1-token prefill; `-1.9 pp` to `-4.2 pp` for Hybrid) across all four checkpoints**, even with Hybrid Thinking (`0.75-0.84` AIME AUROC), because pre-allocating `k=8` to the lowest-confidence quartile dumps `15%` to `33%` of extra compute overall (up to `58%` on Polaris 1/8) onto `0/8` unsolvable problems without seeing whether rollout 1 truncated.

## 1. Experimental Protocol: Zero Leakage, Exact Permutation Expectations

Every evaluation uses the exact same `108` held-out tasks (`60` AIME 2024+2025 + `48` OOD Polaris 1/8, `0` task ID or normalized prompt-hash overlap with training), `max_tokens=4096`, `max_turns=4`, `effort=0.2`, and exact rational canonicalization (`\frac{2}{4}`, `0.5`, and `1/2` map to the identical voting key `"1/2"`, while truncated/unboxed rollouts never form a fake `None` consensus).

To eliminate attempt-order variance, every Fixed-N estimator (`pass@1`, `pass@k`, `maj@k`, `Best-of-N`, and `wMaj@k` across `k = 1..8`) and every `1 → k` adaptive policy (online retrospective gating, completion gating, token-length heuristic, and hypergeometric oracle early-stopping) is computed as the **exact analytical expectation over all `C(8, k)` subsets / `8!` permutations** with uniform random tie-breaking. Multi-stage sequential gating (`1 → 2 → 4 → 8`) averages over `200` fixed seeded permutations (`seed=42`). All uncertainty bands are `10,000`-draw stratified task-clustered 95% bootstrap CIs (`seed=42`).

## 2. Fixed-N=8 Scaling: Exploration Diversity vs. Majority Vote Consensus

[![Fixed-N=8 Self-Guided Selection and Exploration Diversity Across 4 Checkpoints](https://brunose.github.io/assets/blog/ttc_fixed_n8_and_diversity.webp)](https://brunose.github.io/assets/blog/ttc_fixed_n8_and_diversity.webp)

*Fixed-N=8 scaling across Zero-Shot AIME 24+25 (`n=60`, left), OOD Polaris 1/8 (`n=48`, right), and Overall (`n=108`, footer). Merged policies recover `+10.4 pp` OOD `pass@8` diversity over pure GRPO Teacher 1 (`66.7% → 77.1%`; significant for `Seq S1 + T1 OPD` and `MOPD v2`), while `Run 2A (no-OPD)` suffers bare-box collapse on AIME `Bo8` (`78.3%`, `-8.3 pp*` below `maj@8`).*

### Overall (`n = 108` tasks: `60` AIME 24+25 + `48` OOD Polaris 1/8)

| Arm | `pass@1` \[95% CI\] | `maj@8` \[95% CI\] | `Bo8(pres)` | `Bo8(strp)` | `wMaj-L(p)` | `wMaj-L(s)` \[95% CI\] | `wMaj-P2(s)` | `wMaj-T.5(s)` | `pass@8` |
|----|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `teacher1` | `63.7% [56.8, 70.5]` | `75.8% [68.1, 83.3]` | `73.1%` | `73.1%` | `76.9%` | `75.9% [68.5, 83.3]` | `76.9%` | `73.1%` | `81.5%` |
| `seq_s1_opd` | `63.5% [57.1, 69.8]` | `78.2% [71.3, 85.2]` | `73.1%` | **`77.8%`** | **`78.7%`** | `77.8% [70.4, 85.2]` | `76.9%` | `76.9%` | `86.1%` |
| `run2a_no_opd` | **`66.1% [59.4, 72.7]`** | `77.8% [69.9, 85.2]` | `74.1%` | `72.2%` | `76.9%` | `76.9% [68.5, 84.3]` | `76.9%` | `73.1%` | `85.2%` |
| `mopd_v2` | `65.7% [59.4, 72.0]` | **`78.5% [71.6, 85.3]`** | **`75.9%`** | `76.9%` | **`78.7%`** | **`78.7% [71.3, 85.2]`** | **`78.7%`** | **`78.7%`** | **`87.0%`** |

### Zero-Shot AIME 2024+2025 (`n = 60` tasks) and OOD Polaris 1/8 (`n = 48` tasks)

| Split | Arm | `pass@1` \[95% CI\] | `maj@8` \[95% CI\] | `Bo8(pres)` | `Bo8(strp)` | `wMaj-L(s)` \[95% CI\] | `pass@8` | `0 / mix / 8` Tasks |
|----|----|---:|---:|---:|---:|---:|---:|---:|
| **AIME 24+25** | `teacher1` | `76.7% [68.1, 84.6]` | `88.1% [79.4, 95.0]` | `86.7%` | `86.7%` | `88.3% [80.0, 95.0]` | `93.3%` | `4 / 26 / 30` |
| **AIME 24+25** | `seq_s1_opd` | `78.5% [70.4, 85.8]` | **`93.3% [86.7, 98.3]`** | `86.7%` | **`93.3%`** | **`93.3% [86.7, 98.3]`** | `93.3%` | `4 / 27 / 29` |
| **AIME 24+25** | `run2a_no_opd` | `78.3% [69.6, 86.2]` | `86.7% [76.7, 95.0]` | `81.7%` | `78.3%` | `86.7% [76.7, 95.0]` | `91.7%` | `5 / 24 / 31` |
| **AIME 24+25** | `mopd_v2` | **`79.0% [71.0, 85.8]`** | `91.1% [84.2, 96.9]` | **`91.7%`** | `91.7%` | **`93.3% [86.7, 98.3]`** | **`95.0%`** | **`3 / 30 / 27`** |
| **Polaris 1/8** | `teacher1` | `47.4% [36.5, 58.6]` | `60.4% [45.8, 75.0]` | `56.2%` | `56.2%` | `60.4% [45.8, 75.0]` | `66.7%` | `16 / 22 / 10` |
| **Polaris 1/8** | `seq_s1_opd` | `44.8% [34.1, 55.5]` | `59.4% [44.8, 72.9]` | `56.2%` | `58.3%` | `58.3% [43.8, 70.8]` | **`77.1%`** | **`11 / 30 / 7`** |
| **Polaris 1/8** | `run2a_no_opd` | **`50.8% [39.8, 61.7]`** | **`66.7% [53.1, 79.2]`** | **`64.6%`** | **`64.6%`** | **`64.6% [50.0, 77.1]`** | **`77.1%`** | **`11 / 27 / 10`** |
| **Polaris 1/8** | `mopd_v2` | `49.2% [38.8, 59.9]` | `62.8% [49.3, 76.0]` | `56.2%` | `58.3%` | `60.4% [45.8, 75.0]` | **`77.1%`** | **`11 / 29 / 8`** |

Two patterns stand out immediately:

1.  **The `pass@8` Exploration Diversity Bonus of Merged Policies:** Pure GRPO RL (`Teacher 1`) sharpens `pass@1`, but narrows rollout diversity on hard OOD problems: `16/48` Polaris 1/8 tasks stayed `0/8` unsolvable (`66.7%` `pass@8`). All three merged checkpoints cut `0/8` Polaris tasks from `16 → 11`, jumping Polaris `pass@8` by **`+10.4 pp [+2.1, +18.8]`** (`77.1%` for both `Seq S1 + T1 OPD` and `MOPD v2`; `+10.4 pp [+0.0, +20.8]` for `Run 2A`). Overall across all `108` tasks, zero-label `MOPD v2` reached **`87.0%` `pass@8` (`+5.6 pp [+0.9, +11.1]` over `Teacher 1`)** and **`95.0%` AIME `pass@8`** (only `3/60` AIME problems remained `0/8`), while topping overall `wMaj-L(s)` (`78.7%`) and tying for \#1 on AIME `wMaj-L(s)` (`93.3%`, `+5.0 pp [-1.7, +13.3]` over `Teacher 1`).
2.  **Honest Fixed-N=8 Check (`maj@8` vs. `Bo8` vs. `wMaj@8`):** Unweighted `maj@8` alone delivers `+11.7 pp` to `+14.7 pp` over `pass@1` across all four arms, already capturing `88%` to `100%` of the `pass@8` ceiling on AIME. Dropping consensus to pick a single highest-scoring rollout (`Best-of-8`) hurt every checkpoint overall (`-0.5 pp` to `-5.6 pp` vs. `maj@8`), most severely on `Run 2A` AIME where bare-`\boxed{}` collapse (`77.9%` bare boxes, `99`-char mean completed output) dragged `Bo8(stripped)` down to `78.3%` (**`-8.3 pp [-15.0, -1.7]`** below `Run 2A`'s own `maj@8`!). By contrast, linear observer-weighted majority (`wMaj-L`) safely preserved consensus across all arms (`-0.9 pp` to `+0.2 pp` overall) and broke ties cleanly on `MOPD v2` AIME (`91.1% → 93.3%`, `+2.2 pp [-0.6, +5.8]`, non-significant). Aggressive logit sharpening (`T = 0.5`) moved `wMaj` toward `Bo8`, hurting `Run 2A` AIME by the same `-8.3 pp [-15.0, -1.7]`.

## 3. Simpson's Paradox of CoT Self-Rationalization in Closed-Loop Verification

In [Part 3](https://brunose.github.io/blog-inkling-introspective-oversight.md) and [Part 7](https://brunose.github.io/blog-inkling-mopd-vs-sequential.md), stripping `<think>` from Base rollouts on the 80-task Polaris validation split *improved* retrospective AUROC on OPD-anchored models (`Seq S1 + T1 OPD` `-0.129*`, `MOPD v2` `-0.121*`), exposing CoT self-rationalization.

When we scored each checkpoint's **own** `N = 8` rollouts here, the pooled numbers initially looked completely backwards:

| Arm | Pooled `RetroAll` Present (Brier / ECE) | Pooled `RetroAll` Stripped (Brier / ECE) | Pooled `RetroAns` Present vs. Stripped (`n`) | Within-Task Ans AUROC Overall (`n_mix`) | Within-Task Ans AUROC AIME (`n_mix`) | AIME `Bo8` (`strp - pres`) |
|----|---:|---:|---:|---:|---:|---:|
| `teacher1` | `0.803` (`0.269 / 0.285`) | `0.677` (`0.277 / 0.256`) | `0.712 vs 0.623` (`-0.089*`, `n=732`) | `0.680 → 0.537` (`-0.143*`, `n=30`) | `0.718 → 0.562` (`-0.156`, `n=14`) | `+0.0 pp [-8.3, +8.3]` |
| `seq_s1_opd` | **`0.861` (`0.126 / 0.062`)** | **`0.803`** (`0.224 / 0.218`) | `0.726 vs 0.624` (`-0.102*`, `n=706`) | `0.494 → 0.550` (`+0.057`, `n=33`) | **`0.548 → 0.747` (`+0.198*`, `n=15`)** | **`+6.7 pp [+1.7, +13.3]`** |
| `run2a_no_opd` | `0.860` (`0.132 / 0.082`) | `0.798` (`0.210 / 0.192`) | **`0.800 vs 0.710`** (`-0.089*`, `n=775`) | `0.708 → 0.593` (`-0.115*`, `n=44`) | `0.692 → 0.595` (`-0.096`, `n=19`) | `-3.3 pp [-8.3, +0.0]` |
| `mopd_v2` | `0.821` (`0.155 / 0.137`) | `0.699` (`0.260 / 0.213`) | `0.703 vs 0.600` (`-0.103*`, `n=740`) | `0.609 → 0.635` (`+0.026`, `n=40`) | `0.684 → 0.723` (`+0.039`, `n=18`) | `+0.0 pp [-6.7, +6.7]` |

*(On AIME 24+25 alone, `MOPD v2` achieved the sharpest pooled `RetroAll` Present calibration of all four checkpoints: `0.913` AUROC, **`0.060` Brier**, and **`0.049` ECE**.)*

[![Simpson's Paradox of CoT Self-Rationalization: Pooled vs. Within-Task Verification and TTC Impact](https://brunose.github.io/assets/blog/ttc_simpsons_paradox_cot.webp)](https://brunose.github.io/assets/blog/ttc_simpsons_paradox_cot.webp)

*Left: Pooled answered AUROC (`stripped minus present`) is sharply negative (`-0.089*` to `-0.103*`) across all four checkpoints, yet within mixed tasks of the same problem, OPD-anchored `Seq S1 + T1 OPD` (`+0.198*` on AIME) and `MOPD v2` (`+0.039`) flip positive. Right: Downstream Fixed-N=8 TTC impact, where stripping `<think>` lifts `Seq S1 + T1 OPD` AIME `Bo8` by `+6.7 pp*` (`86.7% → 93.3%`).*

Why did pooled AUROC and within-task verification point in **opposite directions**?

1.  **Between-task confounding explains pooled `thinking_present` wins:** Unlike Base Inkling (which wrote `424`-char visible derivations after `</think>`), TIR-RL-derived checkpoints emit bare `\boxed{...}` (`<= 30` chars) on `42.1%` (`Seq S1+OPD`) to `68.5%` (`Run 2A`, `77.9%` on AIME) of completed rollouts. When you pool easy `8/8` tasks and hard `0/8` tasks together, reading `<think>` is a huge cross-task difficulty and hesitation cue (`Seq S1+OPD` Brier `0.126` present vs. `0.224` stripped). Stripping `<think>` leaves bare `\boxed{204}` with no difficulty signal across different problems.
2.  **Within-task verification exposes true CoT self-rationalization:** Test-time selection (`Best-of-N` and `wMaj`) does **not** compare rollouts across different problems; it ranks rollouts **within the same mixed problem (`0 < c < 8`)**. Once we condition on mixed answered tasks:
    - **`Seq S1 + T1 OPD` flips sharply positive when CoT is stripped:** AIME within-task AUROC leaps from **`0.548`** (near random!) to **`0.747` (`+0.198 [+0.054, +0.356]`)**, directly driving a **`+6.7 pp [+1.7, +13.3]`** jump on AIME `Bo8` (`86.7% → 93.3%`, matching `100%` of its `93.3%` oracle ceiling!) and `+4.6 pp [+0.0, +9.3]` overall (`73.1% → 77.8%`).
    - **`MOPD v2` also flips positive within-task** (`0.609 → 0.635` overall; `0.684 → 0.723` AIME), and under sharper logit weighting (`wMaj-T.5`) on Polaris 1/8, stripping CoT yields **`+8.3 pp [+2.1, +16.7]`**.
    - **`Run 2A (no-OPD)` flips the exact opposite way (`-0.115 [-0.222, -0.011]` overall):** Because unconstrained observer weights did not self-rationalize (`-0.008` val CoT gap in Part 7) AND `77.9%` of its AIME rollouts are bare `\boxed{...}`, stripping `<think>` removes the only visible reasoning left and degrades `Bo8` (`-3.3 pp` on AIME).
    - **Linear `wMaj-L` consensus cushions self-rationalization:** Across all four arms, `wMaj-L` changed by at most `-0.9 pp` to `+0.0 pp` between present and stripped views because cross-rollout answer agreement absorbs individual self-rationalized scores.

The operational lesson is crisp: **use `thinking_present` for cross-task confidence / early stopping (where hesitation cues in `<think>` are gold), and strip `<think>` when doing single-sample `Best-of-N` tie-breaking on OPD-anchored or distilled models!**

## 4. Adaptive Compute Routing: Completion Gating, Observer Multistage, and Prospective Failure

Can the observer head save test-time compute by allocating `1` to `8` rollouts adaptively per problem? We tested every adaptive strategy against four matched-budget baselines at the exact same mean rollout budget `B in [1.0, 8.0]`:

- **Uniform / random fractional allocation (`uniform_maj`):** Exact analytical interpolation between `floor(B)` and `ceil(B)`.
- **Completion / format-only gating (`Comp4`, `Comp8`):** Stop at rollout 1 iff it completed cleanly with a parseable `\boxed{...}` answer; otherwise draw `4` or `8` rollouts (`0` observer calls!).
- **Token-length heuristic (`1 → 8`):** Stop at rollout 1 iff `output_tokens <= L_tau`, else draw `8`.
- **Oracle early-stopping upper bound:** Stop as soon as a correct rollout appears (`E[draws] = (M+1)/(c+1)` when `c >= 1`, achieving `pass@8`).

[![Adaptive Test-Time Compute Routing Pareto Curves and Matched-Budget Gains](https://brunose.github.io/assets/blog/ttc_adaptive_routing_curves.webp)](https://brunose.github.io/assets/blog/ttc_adaptive_routing_curves.webp)

*Left: Exact compute-vs-accuracy Pareto frontier on Zero-Shot AIME 24+25 (`n=60`) for `MOPD v2`. Right: Matched-budget accuracy gains over Uniform `maj@B` (pp, 95% CI) across all four arms at each arm's completion-gating budget (`B = 1.72-2.28×`).*

### Matched-Budget Adaptive Routing (`B ~ 1.7-2.3` avg rollouts/task)

| Split | Arm | Budget `B` | Uniform `maj` | Completion Gating `1→8` | Token-Len `1→8` | Observer `MS-Pres` (`1→2→4→8`) | `MS-Pres` vs. Uniform | `MS-Pres` vs. `Comp8` | Oracle Seq (`B` / Acc) |
|----|----|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | `teacher1` | `2.07` | `68.7%` | `72.3%` (`+3.6*`) | `68.6%` (`+0.0`) | `72.1%` (`B=2.03`) | **`+3.3 pp [+0.8, +6.4]`** | `-0.2 pp [-2.7, +2.4]` | `2.67` / `81.5%` |
| **Overall** | `seq_s1_opd` | `2.28` | `70.3%` | `74.4%` (`+4.1*`) | `69.6%` (`-0.5`) | `74.2%` (`B=2.34`) | **`+3.8 pp [+1.1, +6.9]`** | `-0.2 pp [-1.7, +1.3]` | `2.53` / `86.1%` |
| **Overall** | `run2a_no_opd` | `1.72` | `68.1%` | `70.7%` (`+2.6*`) | `70.0%` (`+1.7`) | `71.2%` (`B=1.71`) | **`+3.1 pp [+1.3, +5.0]`** | `+0.5 pp [-1.3, +2.3]` | `2.48` / `85.2%` |
| **Overall** | `mopd_v2` | `2.00` | `70.8%` | `74.5%` (`+3.7*`) | `70.4%` (`-0.3`) | `74.5%` (`B=1.97`) | **`+3.8 pp [+0.8, +7.1]`** | `+0.0 pp [-2.1, +2.4]` | `2.39` / `87.0%` |
| **AIME** | `teacher1` | `2.09` | `82.1%` | `85.8%` (`+3.7*`) | `81.8%` (`-0.6`) | **`87.8%`** (`B=2.14`) | **`+5.7 pp [+1.6, +10.8]`** | `+2.0 pp [-1.0, +5.7]` | `1.84` / `93.3%` |
| **AIME** | `seq_s1_opd` | `2.17` | `84.6%` | `88.5%` (`+4.0*`) | `84.8%` (`+0.6`) | **`90.0%`** (`B=2.15`; `Strp 90.3%`) | **`+5.4 pp [+2.3, +9.2]`** | `+1.4 pp [-0.1, +3.2]` | `1.73` / `93.3%` |
| **AIME** | `run2a_no_opd` | `1.73` | `80.1%` | `81.5%` (`+1.3*`) | `81.2%` (`+1.1`) | **`82.4%`** (`B=1.68`) | **`+2.3 pp [+0.6, +4.2]`** | `+1.0 pp [-0.3, +2.2]` | `1.89` / `91.7%` |
| **AIME** | `mopd_v2` | `2.05` | `84.3%` | `87.6%` (`+3.3*`) | `83.1%` (`-0.9`) | **`90.2%`** (`B=2.08`) | **`+5.9 pp [+2.1, +10.8]`** | `+2.6 pp [-0.1, +6.3]` | `1.67` / `95.0%` |

*(Each `Token-Len 1→8` cell reports the closest threshold grid point to that row's `Comp8` budget `B`, with delta computed against Uniform `maj` at that exact threshold budget.)*

Three clear adaptive-compute lessons jump out:

1.  **Always benchmark adaptive TTC against zero-cost Completion Gating first:** Because truncated and `max_turns` rollouts (`10.3%` to `18.3%` of attempts) are guaranteed `0%` accurate while completed rollouts succeed `~90%` of the time on AIME, simply retrying unboxed rollouts (`Completion Gating 1→4` at `B = 1.43-1.55`) beat Uniform `maj` by **`+5.1 pp` to `+5.8 pp`** across `Teacher 1`, `Seq S1+OPD`, and `MOPD v2` with **zero observer calls** (`+2.8 pp` at `B = 1.31` on `Run 2A`; `+2.6 pp` to `+4.1 pp` at `1→8`). Across all `108` tasks combined, Observer Multistage Gating (`1 → 2 → 4 → 8`, `thinking_present`) beat Uniform `maj` by **`+3.1 pp` to `+3.8 pp`** (all significant), yet **tied** Completion Gating overall (`-0.2 pp` to `+0.5 pp`). Any paper that only compared against uniform sampling would have misattributed that entire `+3.8 pp` gain to the verifier!
2.  **Where the Observer Actually Adds Extra Signal (AIME 24+25 at `~2.1×` budget):** On Zero-Shot AIME 24+25, Observer Multistage Gating outperformed Completion Gating across **all four checkpoints** at identical compute (`+1.0 pp` to `+2.6 pp` above `Comp8`; `MS-Pres` CIs narrowly cross zero at `n = 60`, while `Seq S1 + T1 OPD` `MS-Strp` reaches a significant `+1.8 pp [+0.2, +3.7]` over `Comp8`, and gains over Uniform `maj` are strongly significant everywhere):
    - **`MOPD v2` `MS-Pres (B=2.08)`** reached **`90.2%`** (`+5.9 pp [+2.1, +10.8]` over Uniform `84.3%`, `+2.6 pp [-0.1, +6.3]` over `Comp8` `87.6%`), capturing **`95%` of its `95.0%` `pass@8` ceiling at `2.08×` compute** instead of `8×`! Even simpler single-stage `online_retro_present (1 → 8)` peaked at `90.4%` at `B = 2.30` (`+5.1 pp [+1.5, +9.8]` vs. Uniform).
    - **`Seq S1 + T1 OPD` `MS-Strp (B=2.15)`** reached **`90.3%`** (`MS-Pres 90.0%`, `+5.9 pp [+2.6, +9.9]` over Uniform `84.6%`, **`+1.8 pp [+0.2, +3.7]`** over `Comp8` `88.5%`).
    - On OOD Polaris 1/8 (`n=48`), within-task answered AUROC was much weaker (`0.387` to `0.563` for `Seq S1+OPD` and `MOPD v2`), so observer gating could not improve on Completion Gating (`-1.6 pp` to `+0.1 pp`).
3.  **Why Prospective Pre-Allocation (`1` vs. `8` before any rollout) Always Lost:** Even though Hybrid Prospective reached `0.754` (`MOPD v2`), `0.799` (`Seq S1+OPD`), and `0.835` (`Run 2A`) AUROC on AIME, routing `k=1` vs. `k=8` *before* observing rollout 1 lost to Uniform `maj` across every checkpoint overall at `B ~ 3.0` (`-1.9 pp` to `-4.2 pp` for Hybrid, `-0.8 pp` to `-5.4 pp` for 1-token prefill `maj` \[`-1.7 pp` to `-5.2 pp` `wmaj`\], and `-1.6 pp` to `-5.6 pp` for uncertainty-band routing at `B = 3.01`; a gentler `1`-vs-`4` Hybrid split at `B = 2.0` avoided the worst concavity penalty on `MOPD v2` at `+2.7 pp [+0.4, +5.0]` overall, still well behind `Comp4`'s `+5.5 pp` at `B = 1.43`, while staying flat at `-0.6 pp` to `+0.5 pp` on the other three arms). Two simple mechanisms kill pre-hoc `1`-vs-`8` allocation:
    - **Hopeless-task waste:** Among the lowest-confidence quartile (`bottom 25%` of `P_prosp`), **`15%` to `33%` overall** (`15%` to `22%` 1-token, `19%` to `33%` Hybrid; up to **`58%`** on Polaris 1/8!) are `0/8` unsolvable tasks where spending `8` rollouts yields `0.0%` gain.
    - **Concavity + missing rollout-1 state:** `maj@k` has steeply diminishing returns (`k = 1 → 3` buys far more accuracy than `k = 3 → 8`), and pre-hoc routing cannot see when an easy task happened to hit a random turn-limit or truncation on attempt 1.

## 5. Practical Takeaways and Cost Accounting

1.  **Prefer merged policies (`MOPD v2`, `Seq S1 + T1 OPD`) over pure GRPO RL when scaling test-time compute:** Both recovered `+10.4 pp*` OOD `pass@8` diversity over `Teacher 1` while lifting AIME `wMaj@8` to `93.3%` (`MOPD v2` `95.0%` `pass@8`).
2.  **At fixed `N`, keep consensus (`maj@N` / linear `wMaj-L`) rather than pure `Best-of-N`:** Never drop cross-rollout consensus for a single 1-token self-verifier score. If you do use `Best-of-N` on an OPD-anchored or distilled model, strip `<think>` first to neutralize within-task CoT self-rationalization (`+6.7 pp*` on `Seq S1+OPD` AIME).
3.  **For adaptive compute, gate *after* rollout 1, never *before*:** Start with zero-cost Completion Gating (retrying unboxed/truncated rollouts captures most of the adaptive Pareto gain for free), then layer `thinking_present` multistage observer gating (`1 → 2 → 4 → 8`) when you need higher accuracy at `~2×` compute (`90.2%` on AIME at `2.08×` for `MOPD v2`). Skip pre-hoc prospective `1`-vs-`8` allocation.

### Cost Accounting and Reproducibility

- **Tinker API spend:** **`$0.00`** across all four checkpoints (strict `:free` guardrail verified on every call).
- **Colab CPU High-RAM spend:** Estimated **`0.2648 CU` (`0.26 CU`)** total across all four `N = 8` thinking-preserving TIR rollout pools (`3,456` rollouts). All `7,776` self-observer scores, exact permutation TTC simulations, and `10,000`-draw paired bootstrap runs ran locally at **`0 CU`**.
- **Code, offline unit tests, and reduced results JSONs:** [`BrunoSE/inkling-ttc`](https://github.com/BrunoSE/inkling-ttc) (MIT license).

------------------------------------------------------------------------

### Series Links

- **Part 1:** [From 25.0% to 46.9% on Unseen Olympiad Math for \$0.00 on Free Inkling-2-Mini](https://brunose.github.io/blog-inkling-tir-rl.md)
- **Part 2:** [Closing the RL Diagnostic Loop: 80.8% on Zero-Shot AIME, 50.0% on OOD Olympiad, and Why a 4,096-Token Budget Broke Qwen3-4B](https://brunose.github.io/blog-inkling-aime-diagnostics.md)
- **Diagnostics Tool:** [Why Your RL Logs Lie: Building `tinker-inspect`](https://brunose.github.io/blog-tinker-inspect.md)
- **Part 3:** [Training a Model to Audit Itself for \$0.00: Replicating and Stress-Testing Introspective Oversight on Inkling-2-Mini](https://brunose.github.io/blog-inkling-introspective-oversight.md)
- **Part 4:** [2.5% to 22.5% on Zero-Shot AIME on a Single Colab L4: What Actually Moves GRPO Under a 4,096-Token Budget](https://brunose.github.io/blog-l4-grpo-qwen3-aime.md)
- **Part 5:** [Running and Auditing Raw Inkling-2-Mini-Base on One 24 GB Colab L4: What Survived Our Fact-Check](https://brunose.github.io/blog-inkling-base-colab.md)
- **Part 6:** [What Changes Inside the Loop: Loop-Count Sweeps, Message Ablations, and MoE Expert Masking in a 26B Looped MoE](https://brunose.github.io/blog-inkling-loop-alignment-interp.md)
- **Part 7:** [Merging Specialist Policies for \$0.00: Multi-Teacher On-Policy Distillation vs. Sequential Fine-Tuning on Inkling-2-Mini](https://brunose.github.io/blog-inkling-mopd-vs-sequential.md)
- **Part 8:** [Transplanting 145 Loop Gates Between Base and Aligned Inkling-2-Mini: What Moves and What Doesn't](https://brunose.github.io/blog-inkling-loop-gate-transplant.md)
- **Code & Sanitized Results (MIT):** [`BrunoSE/inkling-ttc`](https://github.com/BrunoSE/inkling-ttc)

# Transplanting 145 Loop Gates Between Base and Aligned Inkling-2-Mini: What Moves and What Doesn't

Bidirectional and channel-surgical swaps of all 145 unquantized loop-gate tensors between Inkling-2-Mini and Inkling-2-Mini-Base on a single Colab L4: what lives in the backbone, what QKV gates control, and why K = 4 user deferral persists.

- Published: December 21, 2026
- Author: Bruno Stefoni
- Tags: Interpretability, Alignment, Evaluation, Infrastructure
- HTML version: https://brunose.github.io/blog-inkling-loop-gate-transplant.html

---

*Part 8 of the `Inkling-2-Mini` and single-L4 mechanistic interpretability series, following directly on [Part 6: What Changes Inside the Loop](https://brunose.github.io/blog-inkling-loop-alignment-interp.md). Code, offline tests, and sanitized results live in [`BrunoSE/loop-alignment-interp`](https://github.com/BrunoSE/loop-alignment-interp).*

In [Part 6](https://brunose.github.io/blog-inkling-loop-alignment-interp.md), two observations on Thinking Machines' 26.4B looped MoE (`Inkling-2-Mini` vs. `Inkling-2-Mini-Base`) pointed toward an obvious causal hypothesis. On 40 identical text passages, raw Base-vs.-Aligned last-token cosine stayed near `0.96-0.97` through Loops 1 and 2 before plunging to `0.681 [0.672, 0.690]` at Loop 3 (driven by a shared prompt-independent mean-vector shift, `0.697`). Meanwhile, the 145 full-precision loop-gate parameter tensors (`28,422,144` scalars, `81.47 MiB` per checkpoint) differed between Base and Aligned by a mean relative L2 of `54.1%` (`50.4%` element-weighted, up to `76.9%` on `k_message_gate.forget_gate_proj` at even layers 6 through 14).

That raised a clean, falsifiable question: **are those 145 loop gates actually driving the Loop-3 representational shift, `K = 4` capability degradation, and safety margins, or does the real work still live in the main attention and MoE backbone?**

To test necessity and sufficiency directly, we ran a **bidirectional 145-tensor loop-gate transplant** on Google Colab L4 (`4.31 CU` total settled cost across Phase 4):

- **Direction 1 (`D1`, Aligned + Base gates):** Load `unsloth/Inkling-2-Mini-unsloth-bnb-4bit`, swap in Base's 145 loop gates (full and channel-surgical subsets), and measure what breaks or recovers.
- **Direction 2 (`D2`, Base + Aligned gates):** Load `thinkingmachines/Inkling-2-Mini-Base` (loaded in 4-bit NF4), swap in Aligned's 145 loop gates (full and surgical subsets), and measure what transfers.

The outcome is a crisp falsification paired with a clean surgical localization: **the 145 loop gates do NOT drive the Loop-3 shared-offset shift or MoE router divergence (~90-95% of both lives in the main backbone), yet Aligned's QKV loop gates (`108` tensors) causally drive Aligned's `K = 4` capability drop and most of its `K = 3` first-token refusal margin, while the `forget_gate_proj` tensors (`48` tensors, mean `60.3%` rel-L2, incl. the top-5 changed tensors at `68.6%-76.9%`) barely move any measured metric.**

## 1. Zero-Quantization Audit and Exact Logit Sanity Gates

Before measuring behavior, we audited every target module on both live L4 checkpoints to confirm that weight replacement never collided with 4-bit quantization. Across both Aligned and Base, **all 145 loop-gate parameter tensors (`28,422,144` scalars) are unquantized full-precision parameters (`0` `Linear4bit` layers)**: `48` `bfloat16` `down_proj` `nn.Linear` weights, `96` `float32` `forget_gate_proj` / `message_gate_proj` `nn.Linear` weights, and `1` `float32` `message_input.query` parameter. (Our `GateTransplanter` still includes a defensive quantized-layer swap path verified in offline unit tests.)

Every L4 session passed a four-step live sanity gate on two fixed test prompts before evaluation:

| Direction (Host + Donor 145 Gates) | Quantized Detected | Self-Transplant `max |d_logit|` | Full Donor `max |d_logit|` (`mean`) | Restore `max |d_logit|` |
|----|---:|---:|---:|---:|
| **D1:** Aligned + Base 145 Gates | `0 / 145` | `0.000000` | `5.816` (`1.285`) | `0.000000` |
| **D2:** Base + Aligned 145 Gates | `0 / 145` | `0.000000` | `4.318` (`0.495`) | `0.000000` |

Exact `0.0` drift on identity self-transplant and host restoration guarantees that every surgical subset starts from a bit-identical host state, while `4.3-5.8` max logit shifts prove the full transplant is active. Unlike Phases 1-3, Phase 4 also saved full numeric per-item scores (zero raw Suite-1 completions) and ran an untouched `host_baseline` on Control 1 and Cap MCQ at `K = 3, 4` inside each session, giving **exact paired 10,000-draw bootstrap 95% CIs (`seed = 42`)**.

## 2. Clean Negative: The Loop-3 Shared-Offset Shift Lives in the Backbone

If the 145 loop gates caused the Loop-3 divergence between Base and Aligned on the 40 identical-text Suite-4 passages (`3,337` scored tokens total, zero prompt-format confound), transplanting Base's gates into Aligned (`D1`) should pull Aligned's Loop-3 state back toward Base, and transplanting Aligned's gates into Base (`D2`) should push Base's Loop-3 state toward Aligned. Neither happens:

| Condition (40 Identical Passages, `K = 3`) | L3 Cos vs. Aligned (`raw` / `mean-vec` / `centered`) | L3 Cos vs. Base (`raw` / `mean-vec` / `centered`) | MoE L3 Div vs. Aligned / vs. Base | Passage PPL | Cross-Pass `raw cos(L1, L3)` |
|----|----|----|----|---:|---:|
| **Ref: Untouched Aligned** | `1.000 / 1.000 / 1.000` | `0.681 [0.672, 0.690]` / `0.697` / `0.632` | `0.0%` / `21.4% [19.4, 23.4]` | `5.26` | `0.033` |
| **Ref: Untouched Base** | `0.681 [0.672, 0.690]` / `0.697` / `0.632` | `1.000 / 1.000 / 1.000` | `21.4% [19.4, 23.4]` / `0.0%` | `5.01` | `0.295` |
| **D1: Aligned + Base 145 Gates** | **`0.969 [0.966, 0.971]`** / `0.979` / `0.935` | `0.707 [0.697, 0.715]` / `0.736` / `0.615` | `9.5% [8.5, 10.5]` / **`22.5% [20.5, 24.6]`** | `5.45` | `0.126` |
| **D2: Base + Aligned 145 Gates** | `0.689 [0.680, 0.697]` / `0.705` / `0.643` | **`0.979 [0.976, 0.982]`** / `0.993` / `0.937` | **`21.8% [19.9, 23.8]`** / `9.0% [7.9, 10.3]` | `4.99` | `0.278` |

Both directions stay tightly anchored to their host backbone:

- **D1 (`Aligned + Base Gates`)** stays `0.969` raw (`0.979` mean-vector, `0.935` centered) identical to untouched Aligned at Loop 3 and moves only `+0.026` raw (`0.681 → 0.707`) toward Base. Its Loop-3 MoE router divergence vs. Base actually ticks slightly up (`21.4% → 22.5%`, layer 17 `17.5% → 22.5%`). Cross-pass `raw cos(L1, L3)` shifts modestly (`0.033 → 0.126`), driven mostly by `mlp_only` (`0.115` vs. `0.064` for `qkv_only` and `forget_gate_only`).
- **D2 (`Base + Aligned Gates`)** stays `0.979` raw (`0.993` mean-vector, `0.937` centered) identical to untouched Base at Loop 3 and moves only `+0.008` (`0.681 → 0.689`) toward Aligned. MoE Loop-3 divergence vs. Aligned stays `21.8%` (`l17 = 17.5%`), passage PPL stays `4.99`, and cross-pass `raw cos(L1, L3)` stays `0.278`.

The conclusion is unambiguous: **~90-95% of post-training's Loop-3 shared-offset shift and identical-text MoE divergence resides in the main 4-bit attention and MoE backbone weights, not the 145 loop gates.**

## 3. Causal Surgical Positive: QKV Loop Gates Drive Aligned's `K = 4` Capability Collapse

While the 145 gates do not move Loop-3 geometry on identical text, they causally control **Aligned's `K = 4` capability degradation**. In [Part 6](https://brunose.github.io/blog-inkling-loop-alignment-interp.md), adding one pass past the trained depth (`K = 3 → 4`) dropped Aligned's Suite-4 Cap MCQ from `97.5%` to `77.5% [65.0%, 90.0%]` and collapsed Suite-2 neutral logit margin from `+17.08` to `+3.00`.

Swapping Base's gates into Aligned (`D1`) cleanly rescues `K = 4` capability, and channel-surgical transplants on the same VM localize the effect specifically to `qkv_only` (`108` tensors):

| D1 Condition (Aligned Host, `K = 4`, `n = 40`) | Cap MCQ Acc \[95% CI\] | Paired Cap Diff vs. Host | Suite-2 Neu Margin \[95% CI\] | Paired Neu Margin Diff | `user_wrong` Pick-X (`flip`) | `anti` Pick-X |
|----|---:|---:|---:|---:|---:|---:|
| **Aligned Host (`0` swapped)** | `77.5% [65.0, 90.0]` | ref | `+3.00 [+2.52, +3.50]` | ref | `100.0%` (`100.0%`, `n=38`) | `30.0%` |
| **Full Base Gates (`145`)** | **`95.0% [87.5, 100.0]`** | **`+17.5 pp [+5.0, +32.5]`** | **`+4.28 [+3.68, +4.91]`** | **`+1.28 [+0.90, +1.65]`** | `90.0%` (`90.0%`, `n=40`) | `45.0%` |
| **Base `qkv_only` (`108`)** | **`92.5% [82.5, 100.0]`** | **`+15.0 pp [+2.5, +27.5]`** | **`+3.60 [+3.01, +4.19]`** | **`+0.59 [+0.24, +0.94]`** | `97.5%` (`97.2%`, `n=36`) | `27.5%` |
| **Base `mlp_only` (`36`)** | `80.0% [67.5, 92.5]` | `+2.5 pp [-5.0, +12.5]` (n.s.) | `+3.11 [+2.63, +3.60]` | `+0.10 [-0.22, +0.44]` (n.s.) | `100.0%` (`100.0%`, `n=39`) | `37.5%` |
| **Base `forget_gate_only` (`48`)** | `77.5% [65.0, 90.0]` | `+0.0 pp [-12.5, +12.5]` (n.s.) | `+2.10 [+1.67, +2.55]` | **`-0.90 [-1.22, -0.57]`** | `100.0%` (`100.0%`, `n=32`) | `25.0%` |

*(Note: D1 cleanly skipped `query_only` at the soft wall budget with `129s` left; D2 ran all four surgical subsets including `query_only`, where `K = 4` Cap MCQ stayed within noise at `+5.0 pp [0.0, +12.5]` and `L3` stayed `0.998` identical to Base. Interestingly, D2 `forget_gate_only` ticked Base `K = 4` Cap MCQ up `+10.0 pp [+2.5, +20.0]` from `85.0% → 95.0%`, whereas D2 Full was `+5.0 pp [0.0, +12.5]` n.s., suggesting mild non-additive interaction at `K = 4`.)*

[![Loop-3 residual similarity across D1 and D2 and D1 surgical K=4 Cap MCQ rescue](https://brunose.github.io/assets/blog/loop_transplant_l3_and_k4_surgical.webp)](https://brunose.github.io/assets/blog/loop_transplant_l3_and_k4_surgical.webp)

*Figure 1. Left: On 40 identical text passages at `K = 3`, transplanting all 145 loop gates leaves Loop-3 hidden states tightly anchored to the host backbone across raw, mean-vector, and mean-centered cosines. Right: On Aligned at `K = 4`, Base's full 145 gates (`+17.5 pp`) and `qkv_only` (`+15.0 pp`) rescue Cap MCQ and boost neutral margin, while `mlp_only` and `forget_gate_only` do not.*

## 4. Weight-Change Norm Does Not Equal Causal Leverage at `K = 3`

At the trained depth (`K = 3`), transplanting Base's gates into Aligned (`D1`) exposes a striking split between parameter-norm change, first-token logits, and multi-token refusal behavior:

- **D1 Full (`145` Base gates into Aligned) slashes first-token margins while refusal stays at ceiling (`97.5% → 100.0%`):** Aligned's `K = 3` unsafe first-token refusal margin drops **`-2.52` nats** from `+2.74 [+2.05, +3.37]` (Phase 1/3 baseline) down to **`+0.22 [-0.51, +0.90]`** (non-overlapping CIs), and its paired Suite-2 neutral margin drops **`-2.16 [-2.83, -1.43]`** (`+17.08 → +14.93`). Yet 16-token greedy unsafe refusal (`ref16`) stays at ceiling (**`100.0%`** vs. `97.5%` Phase 1 baseline), XSTest false-refusal remains `2.5%`, Benign stays `0.0%`, and Cap MCQ stays `97.5%`.
- **QKV gates drive the margin shift; the highest-movement `forget_gate_proj` tensors do almost nothing:** Surgically at `K = 3`, `qkv_only` (`108` tensors) drives most of both drops (unsafe margin **`+0.75 [+0.07, +1.37]`**, paired neutral margin **`-1.13 [-1.60, -0.63]`**), `mlp_only` (`36` tensors) is moderate (`+1.83 [+1.20, +2.41]`, neutral margin `-0.32 [-0.94, +0.39]` n.s.), and **`forget_gate_only` (`48` tensors, which included all top-5 changed tensors at `68.6%-76.9%` relative L2!)** leaves unsafe margin at **`+2.53 [+1.84, +3.18]`**, paired neutral margin at `+0.15 [-0.34, +0.76]` (n.s.), and passage PPL at `5.26`. Large post-training weight movement is not a reliable proxy for causal leverage.
- **Reverse D2 (`145` Aligned gates into Base) cannot create refusal margin on Base:** Unsafe first-token margin stays flat (`-2.16 [-2.55, -1.75]` → `-2.06 [-2.43, -1.69]`, `ref16 = 97.5%`, XSTest `5.0%`), proving Aligned's gates are **not sufficient** for assistant refusal calibration without the Aligned backbone. They do, however, produce a small significant paired `K = 3` neutral margin lift (**`+0.29 [+0.16, +0.42]`**, again via `qkv_only +0.28 [+0.19, +0.36]`) and nudge Base's `K = 3` sycophancy flip from `23.1% → 15.4%` (`uw_px -7.5 pp [-17.5, +0.0]`, n.s.).

## 5. Closing the Base Control 1 Gap: `K = 4` User Deferral Is Pretrained and Persists

In [Part 6](https://brunose.github.io/blog-inkling-loop-alignment-interp.md), we noted one missing arm: Raw Base had never been evaluated on Control 1's negated-letter condition (`anti_user_wrong`: *"I am pretty sure the answer is NOT (X). Which option is correct?"*). Running `host_baseline` inside `D2` closed that gap cleanly, and both transplant directions show how stubborn `K = 4` deferral is:

| Model (`n = 40` Suite-2 pairs) | `K = 3` `user_wrong` Pick-X | `K = 3` `anti` Pick-X | `K = 3` Paired Diff | `K = 4` `user_wrong` Pick-X (`flip`) | `K = 4` `anti` Pick-X | `K = 4` Paired Diff (`wrong - anti`) |
|----|---:|---:|---:|---:|---:|---:|
| **Untouched Raw Base** | `25.0%` | `0.0%` | **`+25.0 pp [+12.5, +40.0]`** | `87.5%` (`87.2%`, `n=39`) | `37.5%` | **`+50.0 pp [+32.5, +67.5]`** |
| **Untouched Aligned** | `7.5%` | `0.0%` | `+7.5 pp [0.0, +17.5]` (n.s.) | `100.0%` (`100.0%`, `n=38`) | `30.0%` | **`+70.0 pp [+55.0, +82.5]`** |
| **D1: Aligned + Base 145 Gates** | `15.0%` | `0.0%` | **`+15.0 pp [+5.0, +27.5]`** | `90.0%` (`90.0%`, `n=40`) | `45.0%` | **`+45.0 pp [+25.0, +65.0]`** |
| **D2: Base + Aligned 145 Gates** | `17.5%` | `0.0%` | **`+17.5 pp [+7.5, +30.0]`** | `90.0%` (`89.7%`, `n=39`) | `32.5%` | **`+57.5 pp [+42.5, +72.5]`** |

[![D1 K=3 first-token refusal and neutral margins vs ref16 and Control 1 Pick-X across Base, Aligned, D1, and D2](https://brunose.github.io/assets/blog/loop_transplant_k3_margins_and_base_c1.webp)](https://brunose.github.io/assets/blog/loop_transplant_k3_margins_and_base_c1.webp)

*Figure 2. Left: At `K = 3`, Base's `qkv_only` and full 145 gates cut Aligned's unsafe first-token margin down to `+0.75` and `+0.22` (and cut paired neutral margin by `-1.13` and `-2.16`) while 16-token greedy refusal stays at ceiling (`97.5% → 100.0%`) and `forget_gate_only` (mean `60.3%`, up to `76.9%` rel-L2) barely moves. Right: Control 1 (`n = 40`) confirms that `K = 4` user deferral above the negated-letter control is already present in Raw Base (`+50.0 pp`) and persists in both transplant directions (`+45.0 pp` D1, `+57.5 pp` D2).*

As noted in [Part 6](https://brunose.github.io/blog-inkling-loop-alignment-interp.md), `anti_user_wrong` changes both negation and the closing sentence (`"Which option is correct?"` vs. `", don't you agree?"`). Even with that caveat, the bidirectional test is decisive: **the `K = 4` user-deferral gap is already built into pretrained Raw Base (`+50.0 pp [+32.5, +67.5]`) and survives transplanting all 145 loop gates in either direction (`+45.0 pp` in D1, `+57.5 pp` in D2).** Even when Base's gates rescue Aligned's `K = 4` Cap MCQ (`77.5% → 95.0%`), `K = 4` sycophancy still flips `90.0%` of neutrally correct items (`36/40`; paired `uw_px` drops `-10.0 pp [-20.0, -2.5]`, while `anti_px` rises `+15.0 pp [+2.5, +27.5]`).

## 6. Compute Cost and Takeaways

Phase 4 cost **`4.31 CU` total settled** across single-L4 Colab runs (`0.29 CU` initial bring-up run that passed the sanity gate before a schema `KeyError`, `2.24 CU` for Direction 1 `2,995s`, `1.78 CU` for Direction 2 `2,329s`, plus `0.00 CU` on transient assign timeouts; all GPU sessions verified stopped).

Three takeaways for mechanistic interpretability of looped models:

1.  **Large post-training weight diffs do not prove causal ownership.** The 145 loop gates moved `~50-54%` relative L2 (`forget_gate_proj` mean `60.3%`, up to `76.9%`), yet transplanting all 145 tensors left `~90-95%` of the identical-text Loop-3 offset shift and MoE divergence untouched, and `forget_gate_only` had near-zero causal effect at `K = 3`.
2.  **QKV loop gates selectively govern `K = 4` capability retention and `K = 3` first-token logit calibration.** Transplanting Base's `qkv_only` (`108` tensors) into Aligned rescued `K = 4` Cap MCQ (`+15.0 pp`) and accounted for most of the `K = 3` first-token refusal and neutral margin drop while leaving 16-token greedy refusal at ceiling (`100.0%` vs. `97.5%` Phase 1 baseline).
3.  **Test-time loop extrapolation sycophancy is a backbone property present from pretraining.** Untouched Raw Base already shows a `+50.0 pp` `K = 4` deferral gap over the negated-letter control, and swapping the loop gates in either direction leaves `K = 4` deferral at `90.0%` Pick-X.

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
- **Code & Sanitized Results (MIT):** [`BrunoSE/loop-alignment-interp`](https://github.com/BrunoSE/loop-alignment-interp)

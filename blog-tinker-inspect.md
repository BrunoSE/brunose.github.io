# Why Your RL Logs Lie: Building tinker-inspect, a Zero-Dependency Diagnostics Viewer for Multi-Turn RL

Five ways multi-turn RL training logs mislead, and the one-command CLI that reports each of them from a Tinker log directory.

- Published: November 29, 2026
- Author: Bruno Stefoni
- Tags: Reinforcement Learning, Diagnostics, Evaluation, Open Source
- HTML version: https://brunose.github.io/blog-tinker-inspect.html

---

Standard RL training logs make broken runs look healthy and healthy runs look flat.

Over the last few weeks of running multi-turn tool-use RL on [Tinker](https://github.com/thinking-machines-lab/tinker-cookbook) and [Prime Intellect](https://github.com/PrimeIntellect-ai/verifiers), the most expensive bugs we hit were never crashes. They were silent metric distortions: 71% of rollouts dropped before metrics were computed, 3.45× hidden multi-turn prefill amplification, 50% of sampling time spent waiting on stragglers, and an evaluation where 97.5% of episodes were token-limit cutoffs rather than wrong answers.

I built **[`tinker-inspect`](https://github.com/BrunoSE/tinker-inspect)** (`v0.4.0`, MIT, now live on [PyPI](https://pypi.org/project/tinker-inspect/)) to surface all of those automatically in one terminal command and one self-contained, zero-CDN HTML report:

``` text
uvx tinker-inspect /path/to/tinker/log_dir
```

Zero runtime dependencies (Python 3.11+ stdlib only, 96 kB wheel, installs in milliseconds via `uvx`). Every example below links to a live interactive report generated directly by `tinker-inspect`.

[![tinker-inspect report for the 16-step Python TIR RL run: summary tiles for run time, pre-filter reward, constant-group drop, multi-turn prefill and eval success, above three health-check warnings.](https://brunose.github.io/assets/blog/tinker-inspect-overview.webp)](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html)

*The top of the report for the 16-step Python TIR RL run: pre-filter reward `0.527 → 0.703`, `52%` of groups dropped, `1.86×` prefill, and three warnings, one of them `50%` sampling idle wait. [Open the interactive report](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html).*

## 5 hidden RL failure modes `tinker-inspect` catches

### 1. Post-filter reward distortion & hidden group drop rates

In `tinker_cookbook.rl.train` with `remove_constant_reward_groups=True`, `metrics.jsonl` is logged *after* the filter. That creates two nasty illusions:

- **Hidden wasted compute:** `env/all/by_group/frac_mixed` reads `1.0` even when **71%** of sampled groups were dropped (`283` of `400`, `269` of them all-good, in [demo_full25.html](https://brunose.github.io/tinker-inspect/demo_full25.html)).
- **Flat-looking reward on a winning run:** In our 16-step Python TIR RL run ([demo_inkling2_polaris_tir_rl_ood18.html](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html)), post-filter trained reward looked completely flat (**`0.604 → 0.607`**, `+0.003`) while pre-filter reward across all sampled rollouts actually jumped **`0.527 → 0.703`** (`+0.176`), because easy solved problems were silently filtered out as all-good groups (`52%` dropped).

`tinker-inspect` reconciles pre-filter `iteration_*/train_rollout_summaries.jsonl` against post-filter `metrics.jsonl` to separate true sampled reward from post-filter trained reward and report exact `mixed` / `all_good` / `all_bad` drop rates. Cross-checking those two files even caught a real upstream discrepancy in `do_sync_training_with_stream_minibatch` ([compare_tir_v1_vs_v2.html](https://brunose.github.io/tinker-inspect/compare_tir_v1_vs_v2.html)): streaming mode only exports post-filter kept groups (`55/128`) to rollout summaries, hiding `73` skipped groups and `43%` discarded sampling tokens until `metrics.jsonl` is reconciled beside it.

### 2. Multi-turn prefill amplification (2×–4× hidden tokens)

Counting unique trajectory tokens severely understates multi-turn RL cost because every assistant turn re-prefills the growing prompt and tool-output history.

- On our 4-turn Python TIR RL run: **`1.86×`** prefill-to-unique ratio (`2.43M` prefill vs. `1.31M` unique, `55%` measured prefix cache hits).
- On a multi-turn git tool-use RL run ([demo_full25.html](https://brunose.github.io/tinker-inspect/demo_full25.html)): **`3.45×`** prefill amplification (`~76%` prefix-cacheable).

`tinker-inspect` reads native `tokens/*` and `cost/*` from `tinker-cookbook` `main`, and falls back to exact turn-by-turn reconstruction (`sum(ob_len)` vs. `final_ob_len` plus prefix-cacheable split) on older logs. Offline by default; pass `--rates` or `--fetch-pricing` when you want USD estimates on older runs.

### 3. Synchronous straggler walls & exact Gantt → Group linking

A step-level wall timer hides how much time concurrent rollouts spend sitting idle waiting for one slow trajectory. On our Python TIR RL run, `tinker-inspect` parsed `timing_spans.jsonl` and surfaced **`50%` sampling idle wait** (`2.01×` median straggler ratio, peak **`3.77×`** at step 12; `policy_sample=14.18s/turn` vs. `env_step=0.13s/turn`).

[![Step timing Gantt for step 12 of the TIR RL run: seven short rollout bars and one long red bar for the slowest rollout, followed by the training step.](https://brunose.github.io/assets/blog/tinker-inspect-gantt.webp)](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html#gantt)

*Step 12, the worst straggler step (`3.77×`): mean rollout `34.4s`, slowest rollout `129.6s`, and the whole batch waits for it before training starts. [Open the interactive report](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html#gantt).*

To make stragglers directly debuggable, I opened upstream PR [`thinking-machines-lab/tinker-cookbook#1031`](https://github.com/thinking-machines-lab/tinker-cookbook/pull/1031) (`7/7` CI green) to persist optional span `attributes` (`group_idx`) on rollout timing spans. In `tinker-inspect v0.4.0`, clicking any long bar in the per-step Gantt jumps straight to that exact trajectory group and opens its turns and tool calls.

### 4. `Ended How` decomposition (why scalar accuracy misleads)

A single accuracy number lumps together "wrong reasoning," "ran out of tokens inside `<think>`," "hit `max_turns`," "timed out," and "parse error." `tinker-inspect` breaks every evaluation into explicit end states (`completed`, `token_limit`, `turn_limit`, `timeout`, `parse_error`) and reports `success | completed` alongside overall accuracy.

[![Ended How breakdown for AIME 24+25, Base TIR against Step-16 TIR RL: stacked bars of completed, token_limit and turn_limit rollouts, with success rate per end state.](https://brunose.github.io/assets/blog/tinker-inspect-ended-how.webp)](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html#evaldiff)

*`Ended How` for AIME 24+25, Base TIR vs. Step-16 TIR RL: completed rollouts go from `84` (`70%`) to `106` (`88%`) of `120`, and every rollout that hit a token or turn limit scored zero. [Open the interactive report](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html#evaldiff).*

Three places where `Ended How` immediately changed our diagnosis:

- **Rescuing a flat RL run ([compare_polaris_v1_vs_v2.html](https://brunose.github.io/tinker-inspect/compare_polaris_v1_vs_v2.html)):** Run \#1 looked dead (`+0.0 pp`) until pre-filter summaries showed **`61.3%` `max_tokens` cutoffs** and `109/192` all-bad groups. Run \#2 raised `max_tokens` from `2048 → 4096` (and also changed group size, learning rate and training split), which cut truncation to `19.8%` and came out at **`+10.9 pp`** (`56.2% → 67.2%`).
- **Diagnosing `Qwen/Qwen3-4B` on AIME 2024+2025 ([series_aime2425_ladder.html](https://brunose.github.io/tinker-inspect/series_aime2425_ladder.html)):** Under a fixed `4,096`-token budget, `Qwen3-4B` BF16 (`enable_thinking=True`) scored **`2.5%`**, not because it failed at math (`3/3 = 100.0%` when finished!), but because **`117/120` (`97.5%`)** hit `token_limit` (`110` inside `<think>`). Turning thinking off raised completion to `75.8%`, but dropped `success | completed` to `27.5%` (`20.8%` overall).
- **Seeing *how* RL improved Inkling-2-Mini:** On AIME 24+25, Base TIR was already **`98.8%`** accurate (`83/84`) when it finished, with `30%` cutoffs; 16 steps of TIR RL (`80.8%`) won primarily by cutting blowups (`30% → 11.7%`) and tokens (`-36%`).

[![tinker-inspect series report for zero-shot AIME 2024+2025 at 4,096 tokens: a config-mismatch warning, summary tiles, a bar chart of success across eight arms and a scatter of accuracy against mean output tokens.](https://brunose.github.io/assets/blog/tinker-inspect-aime-series.webp)](https://brunose.github.io/tinker-inspect/series_aime2425_ladder.html)

*Eight arms on zero-shot AIME 24+25 at `4,096` tokens: `Qwen3-4B` at `2.5%` (thinking on) and `20.8%` (thinking off), Inkling Step-16 TIR RL at `80.8%`. The banner at the top is the automatic config-mismatch warning. [Open the interactive report](https://brunose.github.io/tinker-inspect/series_aime2425_ladder.html).*

### 5. Statistical footguns & multi-format evaluation

Comparing checkpoints across JSONL dumps is full of quiet traps: dropping ungraded rows inflates scores, pooling splits without warning skews averages, mismatching `max_tokens` creates apples-to-oranges claims, and naive per-episode bootstrapping overstates confidence when tasks are clustered by pattern or family.

`tinker-inspect` enforces strict defaults across `diff`, `series`, and `inspect`:

- **Deterministic 95% bootstrap CIs** (`10,000` resamples, `seed=42`, shared between `diff` and `series`), with **`--cluster-by`** (errors explicitly on unknown fields or `<5` clusters, never silently falls back to zero-width intervals).
- **Ungraded / errored rows count as `0.0`** (never silently omitted), with automatic warnings for unmatched task counts, config mismatches (`max_tokens`, `max_turns`), and multi-split pooling.
- **Repeatable multi-eval tabs** on `inspect` (attach AIME + OOD + held-out eval diffs as tabs in one report, e.g. [demo_inkling2_polaris_tir_rl_ood18.html](https://brunose.github.io/tinker-inspect/demo_inkling2_polaris_tir_rl_ood18.html)).
- **Cross-framework input:** Reads Tinker eval JSONLs, `git_tool_rl` / `verifiers` exports, and **Prime Intellect hosted `.jsonl.zst` trace streams** (`monitors/file/traces/stream/*.jsonl.zst`, via Python 3.14 `compression.zstd` or `zstd -dc` fallback).

## Five commands you actually use

``` text
# 1. Inspect a Tinker RL run (terminal health check + self-contained HTML)
uvx tinker-inspect /path/to/log_dir

# 2. Attach multiple before/after eval pairs as interactive tabs
uvx tinker-inspect /path/to/log_dir \
  --eval-before base_heldout.jsonl --eval-after final_heldout.jsonl \
  --base-label "Base Held-Out" --final-label "Final Held-Out" \
  --eval-before base_ood.jsonl --eval-after final_ood.jsonl \
  --base-label "Base OOD" --final-label "Final OOD" \
  --sanitize-paths --out report.html --open

# 3. Standalone paired diff with cluster bootstrap + CI regression gate (exits 2 on regression)
uvx tinker-inspect diff base.jsonl.zst final.jsonl.zst \
  --cluster-by family --fail-if-regression success --out diff.html

# 4. Side-by-side run comparison or multi-checkpoint progression curve + flip heatmap
uvx tinker-inspect compare run_v1/ run_v2/ --out compare.html
uvx tinker-inspect series "Base=base.jsonl" "Step 16=s16.jsonl" "Step 32=s32.jsonl" --out series.html

# 5. Live-watch an active RL run and exit 2 immediately on KL0 drift or health failure
uvx tinker-inspect watch /path/to/active/log_dir --interval 5 --fail-fast
```

A few small details I care about in CLI tools: default HTML paths refuse silent overwrite unless you pass `-f/--force` (checked *before* analysis or `--json` stdout emission), `--sanitize-paths` strips local home directories before sharing HTML files publicly, and every report works offline in light/dark mode down to 390px mobile screens with zero external scripts or CDNs.

## Try it

- **Run now:** `uvx tinker-inspect /path/to/log_dir`
- **PyPI:** [pypi.org/project/tinker-inspect](https://pypi.org/project/tinker-inspect/)
- **GitHub (MIT):** [github.com/BrunoSE/tinker-inspect](https://github.com/BrunoSE/tinker-inspect)
- **Live Interactive Demos:** [brunose.github.io/tinker-inspect](https://brunose.github.io/tinker-inspect/)

------------------------------------------------------------------------

The experiments these examples come from:

- [From 25.0% to 46.9% on Unseen Olympiad Math for \$0.00 on Free Inkling-2-Mini](https://brunose.github.io/blog-inkling-tir-rl.md)
- [Closing the RL Diagnostic Loop: 80.8% on Zero-Shot AIME, 50.0% on OOD Olympiad, and Why a 4,096-Token Budget Broke Qwen3-4B](https://brunose.github.io/blog-inkling-aime-diagnostics.md)

# What Offline Ablations Reveal About Agentic Tool-Use Rewards

We scored fixed policies across 200 git episodes under six reward variants. The numbers are offline. They show why scoring tool responses erases the learning signal GRPO needs, and that a small write-tool bonus opens a gap offline. Live, that gap was not shown to matter.

- Published: July 15, 2026
- Author: Bruno Stefoni
- Tags: Reinforcement Learning, GRPO, Reward Design, Tool Use
- HTML version: https://brunose.github.io/blog-reward-ablations.html

> *Update, November 2026.* Three statements below were corrected after the held-out evaluation in [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md) and are marked: the write-tool bonus was not shown to matter in live training, the filesystem stub was never run on a trained model, and the live comparison is one run per recipe. The environment variable shown is from July; the current environment takes the reward recipe as a configuration argument.

---

This is not a training curve. We did not re-train Qwen3-4B under each ablation. We scored fixed policies on a fixed episode set under six reward configs (A0-A5) and one buffer setting (A6). That is enough to say something sharp about reward design, and not enough to claim a new trained model.

The earlier training story still stands: we ran agentic RL on git tool use, watched rewards saturate at 0.96, fixed a lying reward, trained for hundreds of steps, and hit a W-shaped collapse. The offline numbers below explain *why* that first reward was fatal, and which fix actually creates a learnable signal.

## The environment, briefly

The model gets a natural-language goal and 13 git tools. `repo_path` is injected server-side. Read episodes score whether the final message contains the right extracted values. Write episodes score whether the repo ends in the right state. Sandboxes are seeded and disposable.

## Result 1: A3 erases the perfect-vs-empty signal

On read episodes, compare two policies:

- **perfect**: call tools, then report the real values in the final message
- **empty final**: call tools, then say almost nothing useful

| Config | Empty-final mean | Perfect - empty advantage | Zero-advantage rate |
|----|----|----|----|
| A0 (final-message only) | 0.100 | **0.900** | 0% |
| A3 (score tool responses too) | 0.980 | **0.020** | **94%** |

A3 does not merely over-credit lazy rollouts. It makes the good policy and the lazy policy look almost the same. Under GRPO, advantages are `(r_i - mean) / std` within a group. If perfect and empty both score ~0.99, there is nothing left to reinforce. That is the offline explanation of the original failure mode: the reward was already saturated before training started.

## Result 2: the write-tool bonus opens a small gap offline

Hold write-episode outcomes at zero and compare only the tool bonus:

| Config | Write-tool policy | Read-tool policy | Gradient |
|--------|-------------------|------------------|----------|
| A0     | 0.26              | 0.16             | **0.10** |
| A1     | 0.16              | 0.16             | **0.00** |

The 0.10 gap is small in absolute terms and large in GRPO terms. It is enough to prefer "attempt a write tool" over "only inspect." Remove it (A1), and that preference disappears. *(Corrected November 2026. The heading called this bootstrap “small and decisive”. The 0.10 gap is arithmetic on the reward formula. Whether it changes what a model learns was not shown: in the live runs below, Qwen3.5-4B solved every write task the first time it saw it, so the bonus had nothing to add.)*

## Result 3: A6 shows why filter thresholds matter

| Buffer | Stuck write groups kept | Stuck write groups discarded |
|----|----|----|
| A0 (`hard_threshold=0.0`) | 86/86 | 0 |
| A6 (`hard_threshold=0.1`) | 18/86 | **68/86** |

If stuck write attempts score around 0.1-0.4, a hard threshold of 0.1 throws most of them out before the model can climb. That matches the buffer-drain failure mode from training.

## Result 4: the filesystem stub is an untested transfer probe

| Policy on FS L1-L2 (22 episodes) | Mean  |
|----------------------------------|-------|
| perfect                          | 1.0   |
| tool_only                        | 0.386 |
| no_tools                         | 0.0   |

This is not a trained transfer result. It is the eval harness: same reward shape, different tools, room to measure whether a git-trained policy learned orchestration structure or git trivia.

*(Corrected November 2026. The heading called the stub “a clean transfer probe”. It was never run on a trained model, and its read tasks are graded like the git ones, by looking for expected strings in the final answer, so a model that answers at length would score on it too. The transfer test that was run in November used a separate filesystem task set, graded on the final state of the files and on exact values. The trained model did worse on it than the untrained one: [follow-up](https://brunose.github.io/blog-git-rl-transfer.md).)*

## Live confirmation: A0 vs A1 vs A3 on Prime

Short hosted GRPO jobs (Qwen3.5-4B, 50 steps, batch 128, 8 rollouts) with `GIT_ORCH_ABLATION=A0|A1|A3` on the same env package.

| Metric | A0 (baseline) | A1 (no write bonus) | A3 (score tool responses) |
|----|----|----|----|
| Status | Completed 50/50 | Completed 50/50 | Failed at step 43 |
| Reward mean, step 0 | 0.897 | 0.922 | **0.975** |
| Zero-advantage rate | **82%** | 89% | **94%** |
| Effective batch (avg) | **0.18** | 0.11 | **0.06** |
| git_add / git_commit rate | **0.20 / 0.22** | 0.19 / 0.21 | 0.18 / 0.20 |

**A3** is catastrophic: over-credits tool responses, almost no within-group variance, then post-batch filters drop every rollout until the job dies.

**A1** is milder: training finishes, but zero-advantage is higher and effective batch is smaller than A0, with slightly less write-tool use. That is the direction the offline result predicts, but it is one run per recipe with no intervals: `git_add` rates were 0.200 for A0 and 0.186 for A1. *(Corrected November 2026. The original said this “lines up with the offline result that the elevated write-tool bonus is a small but real bootstrap signal”.)*

**A0** remains the healthiest short-run recipe among the three, in one run each. *(“In one run each” added November 2026. There are no repeat runs and no intervals, and all of A0's measured gain was on read tasks graded on git's literal output.)*

## What this does not claim

- These live runs are short (50 steps) and not a full re-train of the original 300-step experiment
- No claim that a new checkpoint improved from offline scores alone
- No claim that filesystem transfer already works for a trained policy

The offline numbers explain the failure modes. The live runs above, one per recipe, are consistent with the ordering: A3 saturates and dies, A1 trains weakly, A0 stays healthiest.

## What is next

1.  **Zero-shot FS eval** of the best git-trained checkpoint: does it transfer orchestration structure or git trivia? *Update, November 2026: done for Qwen3.5-2B, on a separate filesystem task set. It did not transfer: the trained model did worse than the untrained one. See [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md).*
2.  **Per-level reward breakdown**: confirm Level 1 saturates while Level 4 still climbs.
3.  **Full-scale A0 run** (256 batch / 16 rollouts) to check the short-run ranking holds.

------------------------------------------------------------------------

*No API keys or credentials were used in these offline scores.*

Follow-up:

- [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md) (held-out evaluation, November 2026)

# Teaching a 4B Model to Chain Git Operations Through Pure RL: A Debugging Story

Training Qwen3-4B to discover multi-turn git tool chains entirely from reward signal — no demonstrations, no SFT. Six reward function versions, four failure modes, and the fix that finally worked.

- Published: March 10, 2026
- Author: Bruno Stefoni
- Tags: Reinforcement Learning, LLM Agents, GRPO, Tool Use
- HTML version: https://brunose.github.io/blog-pirl.html

> *Version note.* This post describes a 100-episode dataset (L1: 20, L2: 21, L3: 28, L4: 31). The environment has since grown to **v0.8.0** with 200 episodes (L1: 30, L2: 50, L3: 58, L4: 62). The debugging narrative is kept as-run.

> *Update, November 2026.* The question in “What's Next” is now answered for a smaller model (Qwen3.5-2B): [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md). That run did not memorize its training tasks and did not improve on harder L5 tasks. It cannot say what the model in this post did, which was never evaluated on held-out tasks. Several statements below were corrected in November 2026, some from that evaluation and some from the stored metrics of the runs described here. Each is marked. This post did not record run ids. For the collapse, the metrics are those of the run the February post names. For the plateau and for the run that worked, they are from the only runs still stored on the platform that match the ones described: a 300-step run of 1 March 2026 that sat at 0.68, and a 300-step run of 8 March 2026. The training setup is as it was in March: the platform has since retired LoRA training in favour of full fine-tuning.

---

Training a language model to use tools is usually done with supervised fine-tuning — you collect demonstrations of correct tool use and train the model to imitate them. We took a different approach: **pure reinforcement learning with no demonstrations**. The model had to discover how to chain git operations (status → log → show → add → commit) entirely from reward signal.

This is the story of how we got a 4-billion-parameter model (Qwen3-4B-Instruct) from training runs stuck at a reward of 0.68 to a run that held about 0.99 on the 100 training episodes — and the four things that broke along the way. *(Corrected November 2026. The original said “from broken to near-perfect on multi-turn git tool use”, which had no base-model or held-out number behind it. A first correction said the model went “from a training reward of 0.68 to 0.97–1.00”; the run's stored metrics show it started at 0.92, and 0.68 is where the earlier runs were stuck.)*

## The Setup

### Environment

We built a sandboxed git environment with **13 tools** the model can call:

| Category | Tools |
|----|----|
| Read | `git_status`, `git_log`, `git_show`, `git_diff`, `git_diff_staged`, `git_diff_unstaged`, `git_branch` |
| Write | `git_add`, `git_commit`, `git_checkout`, `git_create_branch`, `git_reset`, `git_pull` |

Each episode drops the model into a fresh, deterministic git repository (seeded from the question text) and asks it to complete a task. There are four sandbox templates:

- **clean**: 5 commits, clean working tree
- **dirty**: 4 commits + modified tracked file + untracked `scratch.py`
- **staged**: 4 commits + staged but uncommitted changes
- **multi_branch**: 3 branches (`main`, `feature-a`, `feature-b`) with independent commits

### Episodes

100 episodes across 4 difficulty levels:

| Level | Tools Required | Example |
|----|----|----|
| L1 (20) | 1 tool | "Check the repository status" |
| L2 (21) | 2 tools | "Get the HEAD commit hash from the log and show that commit" |
| L3 (28) | 3-4 tools | "Show staged diff, then find and display the two most recent commits" |
| L4 (31) | 4-5+ tools | "Switch to feature-a, get its HEAD hash, return to main, create a branch from feature-a's HEAD" |

Episodes are split roughly 50/50 between **read** (report information) and **write** (mutate the repository). Read episodes use dynamic fragment matching — placeholders like `$head_commit_hash` are resolved against the actual sandbox state at runtime, so the model can't guess answers.

### Training Setup

- **Model**: Qwen3-4B-Instruct-2507 (4B parameters)
- **Algorithm**: GRPO (Group Relative Policy Optimization) with LoRA
- **Platform**: Prime Intellect's TOPLOC distributed RL infrastructure
- **Batch size**: 256, **rollouts per example**: 16
- **Max tokens**: 1024, **temperature**: 0.9

GRPO works by sampling multiple rollouts per episode, computing rewards, then normalizing within each group: advantage = (r - mean(r)) / std(r). The model learns to do more of what scored above average and less of what scored below.

## v0.3.0: Variance Starvation

Our first full training run looked promising for about 150 steps, then collapsed.

``` text
Step 0:   Reward 0.86
Step 24:  Reward 1.00
Step 149: Reward 0.95
Step 152: Reward 0.00
Step 153: Reward 0.0312
...
Step 170: Reward 0.04
Step 171: Reward 0.70
```

**What happened**: The reward function was scoring tool *responses*, not the model's final answer. Since git commands return deterministic output, even random tool calls produced reward ~0.96. The model quickly hit 0.99+ on all 16 rollouts within each group.

When all rollouts score nearly the same, `std(r) ≈ 0`. GRPO divides by std, so the advantages become enormous noisy values → the gradient signal degrades → the model's policy drifts → it stops making tool calls entirely → reward collapses to 0.0312 (the format-gate minimum for a single partial match).

**The 19-step dead zone** (steps 152-170) sat at or near 0.0312 — the model had stopped making tool calls (0.01 per rollout, down from 3.7) and was getting minimal partial credit from text that happened to contain a matching fragment.

**Root cause**: Variance starvation. When the reward function doesn't discriminate between rollouts, GRPO has nothing to learn from.

*(Corrected November 2026 from the run's stored metrics. The original put the collapse at steps 50–68 of a run that started at 0.96. No stored run does that. The collapse is at step 152 of the 200-step run of 27 February, which started at 0.86. The [February post](https://brunose.github.io/blog-llm-git-rl.md) places that run after the reward was changed to score only the final message, not before as this section says. The stored metrics do not record the reward version, but they fit the February account: the only stored run that started near 0.96 was stopped after 18 steps. The mechanism described here, rewards saturating until rollouts in a group no longer differ, applies either way.)*

## v0.4.0: The Plateau

We redesigned the reward function with three components:

1.  **Format gate**: No tool calls → reward 0.0 (hard cutoff)
2.  **Tool bonus**: 0.1 × fraction of successful tool calls
3.  **Outcome score** (0.0–1.0):
    - Read episodes: fraction of expected fragments found in the *final assistant message only*
    - Write episodes: fraction of expected state conditions satisfied (branches exist, clean working tree, correct commit message, etc.)

Key fix: only scoring the final message stopped the model from being paid for a tool call alone. It does not stop it from pasting the tool output into its answer, which later runs showed it learns to do. *(Corrected November 2026. The original said the model had to understand and report what it found, not just parrot tool output.)*

We also added **dynamic fragments** — `$head_commit_hash`, `$commit_count`, etc. — resolved against the actual sandbox at episode setup time. This prevented the model from memorizing static answers.

We enabled **online difficulty filtering** to focus training on episodes the model hadn't mastered yet.

**Result**: The reward fell from 0.82 to 0.68 within about 50 steps and stayed there to the end of the run. The next two runs failed.

``` text
Steps 0-9:     Reward 0.78
Steps 50-149:  Reward 0.68
Steps 150-298: Reward 0.68
```

*(Corrected November 2026 from the stored metrics. The original said the reward was 0.68 from step 1 and that this run crashed at step 265. The stored run completed; the two runs after it failed, after 155 and 79 steps.)*

**Diagnosing the plateau**: We decoded the reward value. With the tool bonus formula, a reward of 0.68 means:

- Read episodes: ~0.1 (tool bonus) + ~0.58 (outcome) ≈ 0.68 (partial fragment matching)
- Write episodes: ~0.1 (tool bonus) + 0.0 (outcome) ≈ 0.1

The *average* was 0.68 because read episodes scored ~0.8+ while write episodes scored exactly 0.1. The model had learned to use read tools effectively but stopped calling write tools (`git_add`, `git_commit`, `git_create_branch`) after the first five steps. *(Corrected November 2026. The original said it “never learned to call write tools”. In the run's stored metrics it calls them in steps 0–4 and not once after.)*

**Why write episodes stalled**: On write episodes, the model would call read tools (git_status, git_log) — earning the 0.1 tool bonus — but stopped attempting git_add or git_commit. Since all 16 rollouts for a write episode scored the same 0.1, there was no within-group variance → no gradient → no learning. The same variance starvation problem, just at 0.1 instead of 0.99.

## v0.5.0–v0.6.0: Buffer Drain

We tried two fixes:

**v0.5.0**: Added a **write-tool bonus** — if the model calls any write-specific tool (`git_add`, `git_commit`, `git_checkout`, `git_create_branch`, `git_reset`), it gets a 0.2 bonus instead of 0.1 × tool_success_rate. This creates a gradient: rollouts that attempt write operations score higher than those that only read.

We also tried a **phased curriculum**: Phase 1 trains on read-only episodes first, Phase 2 adds writes.

**v0.5.1**: The reads-only Phase 1 worked but saturated quickly. Moving to Phase 2 with difficulty filtering enabled caused a crash:

``` text
RuntimeError: No environments left with examples
```

The difficulty filter was draining episodes faster than the model could learn them. An episode with all rollouts scoring 1.0 gets marked "easy" and removed. An episode with all rollouts scoring 0.1 gets marked "hard" and removed. Eventually, no episodes remain.

**v0.6.0**: Same crash. The filter's easy/hard thresholds couldn't handle the bimodal reward distribution (reads ≈ 1.0, writes ≈ 0.1).

## v0.6.1: The Fix

Two changes:

1.  **Disabled difficulty filtering entirely**. The write-tool bonus provides enough within-group variance for GRPO to learn without needing to filter episodes.
2.  **Kept the write-tool bonus at 0.2**. This is the key insight: on write episodes, a rollout that calls `git_add` scores 0.2 while one that only calls `git_status` scores 0.1. That 0.1 difference gives GRPO signal to reinforce the write-tool behavior, which then leads to actual successful writes (outcome score \> 0) in later rollouts.

**Result**:

``` text
Steps 0-9:     Reward 0.91
Steps 40-59:   Reward 0.94
Steps 90-109:  Reward 0.96
Steps 140-159: Reward 0.98
Steps 190-209: Reward 0.99
Steps 240-259: Reward 0.99
Steps 280-299: Reward 0.99
```

The run started at 0.92 and climbed to about 0.99 over the first 150 steps, then stayed between 0.93 and 1.00 (mean 0.99) for the remaining 150. Total training time: about 3 hours 20 minutes. *(Corrected November 2026 from the run's stored metrics. The original listing started at 0.68 and the text said “The model went from 0.68 to near-perfect in ~150 steps”. 0.68 is where the earlier runs were stuck, not where this one began.)*

## What the Model Learned

By step 150, the model was using these multi-step tool chains, with no demonstrations in training:

**Read chains**: `git_log` → extract commit hash → `git_show <hash>` → report findings. The model learned to parse structured git output, extract specific values (commit hashes, file names), and thread them into subsequent tool calls.

**Write chains**: `git_status` → `git_add .` → `git_commit -m "message"` → `git_create_branch <name>`. The model learned the correct ordering of git operations and that you must stage before committing.

**Cross-branch navigation**: `git_checkout feature-a` → `git_log` → extract info → `git_checkout main` → `git_create_branch <name>`. The model learned to navigate between branches, gather information, and return — a 4-5 tool chain requiring state tracking across turns.

*(Corrected November 2026. The original said the model “had discovered” these chains. The run's stored metrics do not show that. In its first ten steps the model already made these calls about as often as in its last fifty: `git_add` 0.21 against 0.18 calls per rollout, `git_commit` 0.23 against 0.23, `git_log` 0.39 against 0.36, `git_show` 0.32 against 0.42. What rose was the training reward, from 0.92 to 0.99.)*

## Why This Is Interesting

**Model size**: 4B parameters. *(Corrected November 2026. The original went on to say that most published tool-use training uses SFT with curated demonstrations on 70B+ models, and that this model was 17× smaller. No source was given for that comparison.)*

**No demonstrations**: The model was given no examples of correct tool use during training. Its only training signal was the reward telling it "you reported the right commit hash" vs "you didn't." *(Corrected November 2026. The original said it “discovered” `git_log → extract hash → git_show` “entirely from the reward signal”. The untrained model already made these calls in the first steps of the run.)*

**Multi-turn reasoning**: This isn't single-turn function calling. The model makes 3-5 sequential tool calls, each depending on the output of the previous one. It learned to parse structured text output, extract specific values, and use them as arguments in subsequent calls.

**The reward design was everything**: We spent 6 versions getting the reward right. The run that worked had a small bonus (0.2 vs 0.1) for *attempting* the right category of tool, and no difficulty filter. The bonus was never tested on its own: the runs with the bonus and the filter crashed, and no run had the filter off without the bonus. *(Corrected November 2026. The original said the bonus “is enough to bootstrap learning” and that this “is general”. A later test of the bonus on another model, Qwen3.5-4B, could not show an effect, because that model already solved every write task.)*

## Lessons Learned

1.  **Variance starvation is the silent killer of GRPO training**. If all rollouts in a group score the same, there's no gradient — no matter how high or low the score. Watch for flat reward curves and decode the actual per-episode-type rewards.
2.  **Difficulty filtering can backfire with bimodal reward distributions**. If half your episodes are "easy" (reward ≈ 1.0) and half are "hard" (reward ≈ 0.1), the filter removes everything. The model never gets a chance to learn the hard tasks because they're filtered before it can start making progress.
3.  **A small reward bonus may matter, but these runs do not isolate it**. The run that worked had both the 0.1 difference between "called a write tool" (0.2) and "only called read tools" (0.1) and no difficulty filter. In the stored metrics the model called write tools from the first step of that run. In the earlier run that stuck at 0.68 it called them for five steps and then never again. So the two runs differ in whether write-tool calls survived training, not in whether the model could make them. *(Corrected November 2026. The original said the 0.1 difference “was enough to bootstrap an entire capability”.)*
4.  **Decode your reward values**. When we saw 0.68, we didn't just see "needs improvement." We decomposed it: 0.68 = average of read episodes (~0.8+) and write episodes (~0.1). This told us exactly what was broken and why.
5.  **Start simple, add complexity only when you understand the failure mode**. We tried difficulty filtering, phased curricula, reads-only training — all before understanding that the core issue was within-group variance on write episodes. The fix was simpler than any of the attempted solutions.

## What's Next

- **Evaluation on held-out L5 tasks**: Merge conflicts, cherry-pick, stash/pop — git operations the model has never seen. Does it generalize from the tool-use patterns it learned, or did it memorize 100 task templates? *Update, November 2026: answered for Qwen3.5-2B in [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md). Not memorized, and no gain on L5.*
- **Scale the model**: Qwen3-8B or 14B with the same curriculum. If 4B hits 1.0, a larger model may generalize better to unseen scenarios.
- **Harder curricula**: Interactive rebase, conflict resolution, multi-remote workflows — tasks that require genuine reasoning, not just tool chaining.

------------------------------------------------------------------------

*Trained on [Prime Intellect](https://www.primeintellect.ai/) using TOPLOC distributed RL. Environment built with [verifiers](https://github.com/willccbb/verifiers).*

------------------------------------------------------------------------

*Follow-ups:*

- [What Offline Ablations Reveal About Agentic Tool-Use Rewards](https://brunose.github.io/blog-reward-ablations.md) — the reward science behind the six versions
- [Effective Batch Is the Real KPI for GRPO Tool-Use Runs](https://brunose.github.io/blog-effective-batch.md) — live A0/A1/A3 comparison
- [How Multi-Turn Git RL Rollouts Actually Run](https://brunose.github.io/blog-grpo-infra.md) — the pipeline
- [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md) — the held-out evaluation this post asked for

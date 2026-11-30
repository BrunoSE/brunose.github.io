# Teaching an LLM to Use Git Through Pure Reinforcement Learning

We built an agentic RL environment, watched rewards immediately saturate at 0.96, realized our reward function was lying, fixed it, trained for 200 steps, and got a W-shaped reward curve with a 20-step catastrophic collapse in the middle.

- Published: February 27, 2026
- Author: Bruno Stefoni
- Tags: Reinforcement Learning, LLM Agents, GRPO, Tool Use
- HTML version: https://brunose.github.io/blog-llm-git-rl.html

> *Version note.* This narrative is from the v0.3.0 era (66 episodes, 25 with dynamic fragments, temperature 0.7). The environment has since grown to **v0.8.0**: 200 episodes (L1: 30, L2: 50, L3: 58, L4: 62), formalized reward presets A0–A6, and pinned training hyperparameters. The story below is kept as-run; for what the numbers taught us, see the follow-ups.

> *Update, November 2026.* A later run on a smaller model (Qwen3.5-2B) was evaluated on held-out tasks: [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md). The trained model improved on unseen tasks of the same kind, mostly on tasks where a longer answer is enough to satisfy the grader, and did not improve on harder tasks or on new git tools. Four statements below are marked: one about echoing tool output and one about the run ending in a stable policy, which were corrected; the hypothesis about unfamiliar MCP servers, which a later test did not support; and the closing line about the reward having no proxy path, which the later run showed it still has. A detail of the dead zone was also corrected from the run's stored metrics. Commands and training setup are as they were in February: the CLI command is now `prime train`, and the platform has retired LoRA training in favour of full fine-tuning.

---

## The Bug We Hit First

Three hours into our first training run:

``` text
Step 0 → Reward: 0.960
Step 1 → Reward: 0.971
Step 2 → Reward: 0.983
```

We'd solved multi-turn Git tool orchestration in two gradient steps. Qwen3-4B, fresh out of the box, was scoring 0.96 with zero RL training.

Either we'd made something embarrassingly easy, or our reward function was cheating. It was the reward function.

**The goal:** train a model via outcome-only RL to chain Git tool calls to accomplish natural language goals — no hand-written step-by-step instructions. The hypothesis: the same approach that gave us o1-style reasoning for math should work for agentic tool use. A model trained this way should be able to pick up an unfamiliar MCP server and chain its tools effectively, because it has internalized the *structure* of tool orchestration, not memorized specific sequences. *(Update, November 2026. We tested this on one run of a smaller model, Qwen3.5-2B, and it did not hold there: the trained model did worse than the untrained one on a different tool server, and no better on git tools it had not trained on. See [the follow-up](https://brunose.github.io/blog-git-rl-transfer.md).)*

------------------------------------------------------------------------

## The Environment

We chose Git for three reasons: state is fully inspectable (reward is a state diff, not a vibes check), tools have natural data-passing relationships that force multi-step planning (`git_log` → extract hash → `git_show`), and sandboxing is trivial — each episode gets a seeded temp repo, deterministic and isolated.

Built on [Prime Intellect Lab](https://www.primeintellect.ai/) using the [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) library and GitPython.

### The Tools

The model has access to 13 Git tools. Critically, `repo_path` is hidden — the environment injects it automatically on every call, so the model sees clean schemas:

``` json
{
  "type": "function",
  "function": {
    "name": "git_status",
    "description": "Show the working tree status of the repository.",
    "parameters": { "type": "object", "properties": {}, "required": [] }
  }
}
```

``` json
{
  "type": "function",
  "function": {
    "name": "git_show",
    "description": "Show the contents and diff of a commit.",
    "parameters": {
      "type": "object",
      "properties": {
        "revision": {
          "type": "string",
          "description": "Commit hash or reference to show (e.g. HEAD, abc1234)"
        }
      },
      "required": ["revision"]
    }
  }
}
```

| Tool                | Type  | Key Parameters               |
|---------------------|-------|------------------------------|
| `git_status`        | Read  | —                            |
| `git_log`           | Read  | `max_count`                  |
| `git_show`          | Read  | `revision`                   |
| `git_diff_unstaged` | Read  | —                            |
| `git_diff_staged`   | Read  | —                            |
| `git_diff`          | Read  | `target`                     |
| `git_branch`        | Read  | —                            |
| `git_add`           | Write | `files: list[str]`           |
| `git_commit`        | Write | `message`                    |
| `git_reset`         | Write | —                            |
| `git_create_branch` | Write | `branch_name`, `start_point` |
| `git_checkout`      | Write | `branch_name`                |
| `git_init`          | Write | —                            |

### Episode Structure

``` mermaid
sequenceDiagram
participant Env as Environment
participant Model as Qwen3-4B
participant Repo as Sandboxed Git Repo

Env->>Repo: Create isolated tmpdir from template
Env->>Env: Snapshot initial state
Env->>Env: Resolve dynamic expected values

Env->>Model: System prompt + tool schemas + goal

loop Up to 10 turns
Model->>Env: Tool call
Env->>Repo: Execute (inject repo_path)
Repo->>Env: Tool output
Env->>Model: Tool response
end

Model->>Env: Final answer (no tool calls)
Env->>Repo: Snapshot final state, delete tmpdir
Env->>Env: Compute reward
```

### Repo Templates

Each episode starts from a seeded template:

| Template       | Description                                                |
|----------------|------------------------------------------------------------|
| `clean`        | 5 commits, single `main` branch, clean working tree        |
| `dirty`        | 4 commits + modified tracked file + untracked `scratch.py` |
| `staged`       | 4 commits + `staged_feature.py` staged but not committed   |
| `multi_branch` | 3 base commits + `feature-a` + `feature-b` branches        |

### 66 Episodes, Four Levels

``` mermaid
graph LR
L1["Level 1
20 episodes
Single tool call"]
L2["Level 2
21 episodes
2-tool chain"]
L3["Level 3
12 episodes
3-4 tool chain"]
L4["Level 4
13 episodes
cross-tool threading
+ branch navigation"]

L1 -->|"+ data passing"| L2
L2 -->|"+ conditional logic
+ multi-condition writes"| L3
L3 -->|"+ git_diff
+ round-trips
+ 5 conditions"| L4

L1a["git_log → report exact hash"]
L1b["git_create_branch → state verified"]
L2a["git_log → git_show
extract hash, use in show"]
L2b["git_add → git_commit
clean working tree"]
L3a["git_log → git_show → git_branch
exact values + full diff"]
L3b["git_create_branch → git_checkout
→ git_add → git_commit"]
L4a["git_branch → git_diff → git_show
first use of git_diff"]
L4b["checkout → log → checkout → log
round-trip, report both messages"]

L1 --- L1a & L1b
L2 --- L2a & L2b
L3 --- L3a & L3b
L4 --- L4a & L4b
```

With `batch_size=256` and `rollouts_per_example=16`, each step draws 16 distinct episodes, each simulated 16 times. The 66 episodes cycle through roughly every 4 steps.

------------------------------------------------------------------------

## Infrastructure

Three commands cover the cycle from code to trained model:

``` bash
prime env push                                    # publish to Hub as a versioned Python package
prime rl run configs/lab/git_orchestration.toml  # launch on Prime's GPU cluster
prime rl logs <run-id> -f                         # stream logs
```

The environment is published as a versioned package (`bstefoni/git-orchestration@0.3.0`). The training cluster installs that exact version, so fixing a reward bug mid-run means bumping the version and relaunching — old runs aren't contaminated.

The config is minimal:

``` toml
model = "Qwen/Qwen3-4B-Instruct-2507"
max_steps = 200
batch_size = 256
rollouts_per_example = 16

[sampling]
max_tokens = 1024
temperature = 0.7

[[env]]
id = "bstefoni/git-orchestration"
```

------------------------------------------------------------------------

## The Reward Function

Back to the original 0.96 problem.

### Why the First Version Was Lying

For **read episodes** (model must report information from tool output), we checked whether expected text fragments appeared anywhere in the completion:

``` python
# BROKEN: checks all messages including tool responses
for msg in completion:
    if msg["role"] in ("assistant", "tool"):
        text += str(msg.get("content") or "")

matches = sum(1 for f in fragments if f.lower() in text.lower())
reward = matches / len(fragments)
```

If the expected fragment is `"nothing to commit"` and the model calls `git_status`, the *tool response* contains exactly that string. The model gets full reward for making a tool call, regardless of whether its final answer made any sense.

The base model already knows which git tool to call for common tasks. It was essentially pre-trained to score 1.0 on this reward. No learning signal.

### Fix 1: Final-Message-Only Scoring

Only check the model's **last assistant message** — the one with no tool calls:

``` python
def _extract_final_assistant_text(completion):
for msg in reversed(completion):
    if msg.get("role") == "assistant":
        if not msg.get("tool_calls"):  # terminal message
            return str(msg.get("content") or "")
return ""
```

Now the model must synthesize tool output into a final answer. Calling `git_status` alone no longer scores. Echoing its output in the final answer still does. *(Corrected November 2026. The original said echoing the output does not help; later runs showed the model learns to do exactly that.)*

### Fix 2: Dynamic Fragment Extraction

The second weakness: if fragments are static strings like `"nothing to commit"`, the model can learn them as a lookup table. The v0.2.0+ episodes use **dynamic fragments** — placeholders resolved against the actual repo at episode start:

``` python
# Episode template
{
    "question": "What is the abbreviated commit hash of the most recent commit? "
                "Include the exact hash in your answer.",
    "expected_output_contains": ["$head_commit_hash"],  # resolved at runtime
}
```

At `setup_state()`, the placeholder becomes the real value:

``` python
for frag in expected["expected_output_contains"]:
if frag.startswith("$"):
    val = snapshot.get(frag[1:])  # e.g., "d17aac75"
    resolved.append(str(val))
```

``` mermaid
sequenceDiagram
participant E as setup_state()
participant S as Sandbox Repo
participant M as Model
participant R as Reward

E->>S: Create repo (seed=42)
S->>E: snapshot["head_commit_hash"] = "d17aac75"
E->>E: Resolve "$head_commit_hash" to "d17aac75"
Note over E: expected_output_contains = ["d17aac75"]

E->>M: "What is the HEAD commit hash?"
M->>S: git_log()
S->>M: "commit d17aac75, Author: Alice..."
M->>R: Final: "The HEAD commit hash is d17aac75"
R->>R: "d17aac75" in final_text? yes
R->>M: reward = 1.0

Note over M,R: Hallucinating "a1b2c3d4" gives reward = 0.0
```

25 of 66 episodes use dynamic fragments. The model can't memorize the answer — it must genuinely extract the value from tool output and carry it into its final message.

### Write Episodes: State Diff

Write episodes don't check the model's text at all. Reward comes from **repo state after the episode ends**:

``` python
def _score_write_episode(actual_state, expected_state):
conditions_checked = 0
conditions_met = 0

if "expected_branches_include" in expected_state:
    expected = set(expected_state["expected_branches_include"])
    actual = set(actual_state["branches"])
    conditions_checked += len(expected)
    conditions_met += len(expected & actual)

if "expected_head_branch" in expected_state:
    conditions_checked += 1
    if actual_state["head_branch"] == expected_state["expected_head_branch"]:
        conditions_met += 1

if "expected_is_clean" in expected_state:
    conditions_checked += 1
    if actual_state["is_clean"] == expected_state["expected_is_clean"]:
        conditions_met += 1

if "expected_head_commit_message_contains" in expected_state:
    conditions_checked += 1
    head_msg = (actual_state.get("head_commit_message") or "").lower()
    if expected_state["expected_head_commit_message_contains"].lower() in head_msg:
        conditions_met += 1

if "initial_commit_count" in expected_state:
    conditions_checked += 1
    if actual_state["commit_count"] > expected_state["initial_commit_count"]:
        conditions_met += 1

return conditions_met / conditions_checked
```

Reward is partial — an episode like "create branch feature-x, switch to it, stage everything, commit" scores 0.5 if the model creates and switches but fails to commit. Zero reward on a near-miss kills the learning signal.

------------------------------------------------------------------------

## Training

Qwen3-4B-Instruct-2507 with GRPO + LoRA. LoRA freezes base weights and trains small adapter matrices at each layer — keeping memory low enough to run inference and training simultaneously on the same hardware, which matters a lot for GRPO's rollout-heavy sampling.

| Parameter   | Value                           |
|-------------|---------------------------------|
| Model       | Qwen/Qwen3-4B-Instruct-2507     |
| Training    | GRPO + LoRA                     |
| Max steps   | 200                             |
| Batch size  | 256 (16 episodes × 16 rollouts) |
| Max turns   | 10                              |
| Max tokens  | 1024                            |
| Temperature | 0.7                             |

------------------------------------------------------------------------

## Results: 200 Steps, One Collapse, Full Recovery

The full reward curve for run `sheni3zblfgl2376amy1aa99`:

``` text
Steps 123–149:  0.66 → climbing → 0.95–1.00  (saturation zone)
                steps 135, 138, 141 hit exactly 1.0000

Steps 150–151:  0.70 → 0.52                  (pre-collapse)
Step  152:      0.0000                         ← cliff
Steps 153–170:  stuck at ~0.0312              (dead zone, 18 steps)

Step  171:      0.70                           ← sudden recovery
Steps 172–175:  0.66 → 0.75 → 0.81 → 0.97
Steps 176–189:  0.83–0.99                     (second plateau)

Steps 190–191:  0.61 → 0.42                  (mini-collapse)
Steps 192–199:  0.95 → 0.9964+               (finishing strong)
```

### What Caused the Collapse

**GRPO computes advantages as `(r_i - mean) / std` within each group of rollouts.** When the model scores 0.99–1.0 on all 16 rollouts of a given prompt, `std(r) ≈ 0` — the gradient signal degrades to noise. Steps 135–149 look great on the reward chart, but they're the most dangerous phase: the model is near-saturated, and accumulated noisy gradients are quietly shifting the policy.

At step 152, the shift crosses a threshold. The model exits "tool-call mode."

Two clues confirm this is a format collapse, not random noise:

**Clue 1 — The 0.0312 number.** `0.0312 = 1/32`. The dead zone isn't noise — on 8 of its 18 steps the reward is *exactly* that, one unit of partial credit per batch, and on the rest it is between 0.000 and 0.094. It's doing something consistent and specific, earning a small fixed reward from one satisfied condition while completely failing at tool calls. *(Corrected November 2026. The original said the model was stuck at exactly this value for 19 steps.)*

**Clue 2 — Step execution times.** During normal operation, steps take 60–90 seconds. During the dead zone (steps 153–170): 20–35 seconds. The model is generating far fewer tokens — short non-tool-call responses instead of multi-turn sequences.

The trap completes itself: once the model stops making tool calls, all rewards drop to ~0. Now `std(r) = 0` again from the other direction — uniformly bad. GRPO can't recover without variance. The only way out is temperature-driven luck: eventually `temperature=0.7` produces a rollout that includes a valid tool call, breaks the uniformity, and gives GRPO a gradient to work with.

That's why recovery at step 171 is sudden — one lucky rollout cascades into 5 steps from 0.07 to 0.97.

The second collapse at steps 190–191 is shorter (2 steps vs. 19) because the model has already learned the recovery path once.

### What to Do Differently

The collapse reveals a specific gap in the reward design: **no partial credit for valid tool calls**. If the model makes correct tool calls but gives a wrong final answer, it scores 0 on read episodes. There's a sharp cliff between "doing tool use" and "not doing tool use" — and GRPO has no gradient to pull it back from that cliff once it falls.

For the next run:

- **Tool-call bonus** (~0.1 weight): small reward for any step with a valid tool call. Creates a gradient floor — the model never falls to true-zero, and GRPO can always find a path back without needing luck.
- **Curriculum scheduling**: unlock harder levels as easier ones saturate. 66 episodes with 16 rollouts each saturates fast; the saturation → noisy gradient cycle is the root cause of both collapses.
- **KL coefficient**: check whether it's set. A non-zero KL penalty anchors the model to the reference policy and limits drift.
- **More episodes**: 200+ would spread signal across more prompts and reduce per-episode saturation speed.

The run ends at a high training reward: steps 192–199 sit between 0.954 and 0.996. Eight steps, coming straight after a second collapse, are not enough to call the policy stable, and there is no held-out number. The shape still tells us what to tune. *(Corrected November 2026. The original gave the range as 0.9943–0.9964 and said “the model found a stable policy. The shape is a feature, not a failure”.)*

------------------------------------------------------------------------

## What's Next

- **Per-level reward breakdown.** The aggregate curve hides the signal. We want to see Level 1 saturating while Level 4 is still climbing — that's the shape that confirms the curriculum is working.
- **Error recovery episodes.** Every tool in the current dataset either succeeds or returns a predictable error the model can ignore. A harder variant: the model encounters genuine failures mid-chain (checking out a branch with uncommitted changes, committing with nothing staged) and must recover from the error message. This tests adaptive replanning, not just forward chaining.
- **Other MCP servers.** The same framework should work for a filesystem server, GitHub API server, or database server. Git is clean because state is inspectable — the interesting question is what domains have similarly verifiable reward signals.

------------------------------------------------------------------------

## The Code

The environment is ~700 lines of Python across 5 files. The hard part was the reward function — designing one where the only path to high reward is actually solving the task, not satisfying a proxy. *(Update, November 2026. The reward this post ends on still has such a path. On read tasks, a long answer that contains the expected strings is paid in full, including when it also says wrong things. In a later run the median final answer grew from 264 to 2,244 characters as the score on those tasks rose. See [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md).)*

That, it turns out, requires more iterations than you'd expect.

------------------------------------------------------------------------

*Follow-ups:*

- [Teaching a 4B Model to Chain Git Operations Through Pure RL: A Debugging Story](https://brunose.github.io/blog-pirl.md) — six reward versions, four failure modes
- [What Offline Ablations Reveal About Agentic Tool-Use Rewards](https://brunose.github.io/blog-reward-ablations.md) — why the original reward failed, measured
- [Effective Batch Is the Real KPI for GRPO Tool-Use Runs](https://brunose.github.io/blog-effective-batch.md) — the metric that predicts run death
- [Did RL on Git Tool Use Transfer? We Finally Checked](https://brunose.github.io/blog-git-rl-transfer.md) — held-out evaluation of what the training transferred

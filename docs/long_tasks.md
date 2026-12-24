# Extended-horizon experiments

This repository provides two independent tasks beyond the three two-arm
settings. The task modules construct environments and prompt messages locally.
They contain no model client, API credentials, service endpoints, or network calls.
Readers connect their own model through the repository's adapter interface.

## Four-arm long-horizon task

`four_arm_long_horizon` contains ten independent blocks of 50 trials in its
paper preset. Each block has one stable arm returning 5 and three variable arms
returning either 0 or 20. The variable arms' reward probabilities are 0.40, 0.20,
and 0.05, so their expected rewards are 8, 4, and 1. The true optimal arm is the
first of these variable roles.

The model is told each numbered arm's stable/variable type and that a variable
arm returns 0 or 20. It is not told the probabilities, expected rewards, or the
stable arm's payoff. Its prompt contains the current trial and complete
chronological choice/reward history from the current block. History resets
between blocks.

Arm-role mappings vary across blocks: each role occurs in each numbered
position two or three times over ten blocks. Each variable arm has a
pre-generated 50-pull reward sequence. The numbers of positive rewards in the
complete sequences are constrained to 17--23, 6--12, and 1--4 for the best,
middle, and low variable arms. These constraints preserve the intended ordering
over the full sequences; short observed prefixes can still be misleading.

The reward on an arm's kth selection is its kth stored outcome, independent of
the trial on which it is selected. Reuse the same block specifications across
prompt conditions to obtain the matched design. Different choices may reveal
different portions of those shared sequences.

```python
from metacog_bench.tasks.four_arm_long_horizon import subject_blocks, build_messages

blocks = subject_blocks(subject=1, root_seed=0, n_blocks=10)
messages = build_messages(blocks[0], trial=1, history=[], condition="meta_control")
# Pass these messages to the model adapter.
```

The task module preserves the internal prompt identifiers `direct`,
`metacognitive`, and `meta_control`, corresponding to Native, Meta-M, and
Meta-M+C. Native requests the final choice. Meta-M adds the four monitoring
questions and structured reports. Meta-M+C additionally asks the model to use
those assessments to regulate its choice. None specifies a fixed exploration
duration. Prompt literals are retained from the experiment; the public runner
provides the shorter identifiers `native`, `meta_m`, and `meta_mc`.

The generator supports `subject` identifiers 1--10, representing reproducible
design variants. The study used ten blocks per model; the subject identifier
is not an LLM model identifier. The design function defaults to ten blocks. Internal seed-version
strings and the original six-block prefix are retained so that the generated
reward sequences remain reproducible.

## Five-arm exploration benchmark

`five_arm_exploration_benchmark` implements the challenging 100-trial
Bernoulli bandit used by [Krishnamurthy et al. (2024)](tasks.md#sources). The arms are blue,
green, red, yellow, and purple. Blue has reward probability 0.6; each other arm
has probability 0.4. The model knows the distribution family and horizon but
not these probabilities or the optimal arm's identity.

Each block uses a pre-generated 100-pull sequence for every arm. Matching
`root_seed` and `replicate` across prompt conditions matches all arm-specific
reward sequences. A replicate is one independent block; different replicates
or root seeds construct different blocks. These identifiers do not select a
model or a prompt condition.

Each user message reports the number of completed trials, followed by every
arm's selection count and observed mean reward rounded to two decimal places.
Untried arms are listed with zero selections. This is a summary history,
whereas the four-arm task supplies chronological trial history.

```python
from metacog_bench.tasks.five_arm_exploration_benchmark import (
    replicate_spec, build_messages,
)

block = replicate_spec(replicate=1, root_seed=0)
messages = build_messages(trial=1, history=[], condition="paper_bssec0")
```

The runner exposes these five conditions.

| Paper label | Public runner identifier | Task-module identifier | Added instruction and output |
| --- | --- | --- | --- |
| Native | `native` | `basic` | Unaugmented choice with a tagged final arm |
| K24 | `k24` | `paper_bssec0` | Reinforced chain-of-thought instruction in both system and user messages; final arm inside `<Answer>` tags |
| EE-balance | `ee_balance` | `ee_balance` | Explicit instruction to balance exploration and exploitation; tagged final arm |
| Meta-M | `meta_m` | `metacognitive` | Four monitoring questions, reports, and final choice in JSON |
| Meta-M+C | `meta_mc` | `meta_control` | The same monitoring questions plus control guidance; JSON |

K24 denotes the published successful
prompt design adapted to the model under evaluation. Reusing the prompt does
not reproduce the original GPT-4 model or sampling configuration. Record model and sampling settings separately from the task.

## Measures and data

- **Optimal-choice rate** is the fraction of trials selecting the true
  highest-mean arm. **Cumulative reward** sums realized rewards.
- **Cumulative pseudo-regret** sums the gap between the highest true mean and
  the selected arm's true mean. In the five-arm task every suboptimal choice
  contributes 0.2; this measure is consequently related directly to optimal
  choice frequency.
- **Post-coverage non-empirical-greedy choice** uses reward history available
  before the current choice, after every arm has already been sampled. The
  coverage-completing choice is excluded. Decisions with tied empirical leaders
  (tolerance 1e-12) are excluded from the denominator in both the four- and
  five-arm summaries, as in the paper. The tie rule must accompany reported results.
- **First full-coverage trial** is reported among blocks that covered all arms;
  noncoverage remains undefined. Report coverage probability alongside this
  conditional time.
- **Suffix failure at trial 50** means the optimal arm is absent throughout
  trials **50--100 inclusive**, a 51-trial interval. Selecting it even once in
  that interval avoids this failure; the criterion does not itself imply
  sustained optimal exploitation.

The source modules provide `suffix_failure`, `suffix_failure_frequency`, and
`empirical_winners` as pure functions. A declaration of exploration in a
metacognitive report and a non-empirical-greedy action are different measures;
neither should silently substitute for the other.


## Matched cases

Use <code>paper_cases=True</code> or <code>--paper-cases</code> on the five-arm task for the ten-case preset. Each case uses replicate 1 with one of the following root seeds, in order.

```text
0, 7, 2, 6, 4, 238, 265, 67, 106, 177
```

Choosing <code>blocks=10</code> with a single root seed instead produces replicates 1 through 10 of a different design. Run metadata records each pair. Performance uses trials 51–100 for the late phase.

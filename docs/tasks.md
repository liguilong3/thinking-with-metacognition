# Task designs

All five environments generate a new reward after each choice. Each block begins with no observations. The model receives only the task information and past feedback allowed by the protocol.

## Two-arm settings

Each block contains ten trials. The package includes block configurations from the experimental schedules used in the study. The files contain task parameters only. Each subject index selects a schedule. No recorded choices or rewards are used in a new experiment.

| Setting | Schedules × blocks | Reward rule | Visible arm types |
|---|---|---|---|
| [setting1](../src/metacog_bench/tasks/two_arm/schedules/setting1.csv) | 45 × 20 | Rounded Gaussian with SD 1 vs. fixed zero | Stochastic / deterministic |
| [setting2](../src/metacog_bench/tasks/two_arm/schedules/setting2.csv) | 44 × 20 | Rounded Gaussian with SD 1 on both arms | Stochastic / stochastic |
| [setting3](../src/metacog_bench/tasks/two_arm/schedules/setting3.csv) | 46 × 30 | Risky draws have SD 6 and are rounded. Safe arms return their mean. | Risky / safe in four combinations |

The templates encode setting 3 combinations as 1 = RS, 2 = SR, 3 = RR and 4 = SS. A safe or deterministic choice consumes no random draw. The generator uses one sequential random stream per subject and condition. Matching seeds matches the initial stream. Different choices can consume different draws. The cognitive observer uses its own fixed variance assumptions, described in [fitting](fitting.md).

```python
from metacog_bench import evaluate, load_templates

schedule = load_templates("setting3")
one_agent = evaluate("mock", task="setting3", subject=2, blocks=30, seed=42)
```

Select a schedule with <code>subject</code> and take the first <code>blocks</code> blocks in order. To run a [custom design](data_format.md), pass <code>templates=</code> with a DataFrame. The simulator reads only design columns, even when a table contains other fields. Never pass the schedule itself to a model.

## Longer horizons

| Task | Design | Example |
|---|---|---|
| Four arms | 50 trials × up to 10 blocks. One stable arm, three variable arms. | <code>evaluate("mock", task="four_arm_long_horizon", blocks=10)</code> |
| Five arms | 100 Bernoulli choices per case. The ten-case preset uses matched root seeds. | <code>evaluate("mock", task="five_arm_exploration_benchmark", paper_cases=True)</code> |

Long tasks use pull-indexed rewards. The kth draw of an arm in the same block reveals the same reward across conditions even if the trial number differs. See [long-task details](long_tasks.md).

The Python comparison defaults to four blocks. The CLI uses eight for the offline demo and one for a model run. Specify block counts explicitly for research. Each condition uses an independent history. A seed controls the environment and the offline agent. Model inference may have its own random state.

## Sources

- **Settings 1 and 2** use the block configurations from Gershman’s [2018 experiments](https://github.com/sjgershm/exploration). **Setting 3** uses his [2019 experiment](https://github.com/sjgershm/exploration_uncertainty). The bundled schedules retain subject and block indices, arm means and, for Setting 3, condition codes. They exclude participants’ choices, observed rewards and response times.
- **Five arms** follows the benchmark in [Krishnamurthy et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d951f73c521d069fefbb73396df01424-Abstract-Conference.html). K24 adapts the authors’ prompt for this task.

The [MIT License](../LICENSE) covers the original code in this repository. Third-party materials retain their original terms. See the [study references](references.bib).

<p align="center">
<a href="https://thinking-with-metacognition.pages.dev/">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/header-mobile.svg">
    <img width="100%" src="docs/assets/header.svg" alt="Thinking with Metacognition — Rebalanced Exploration–Exploitation in LLMs">
  </picture>
</a>
</p>

<p align="center">
  <strong><a href="https://thinking-with-metacognition.pages.dev/">Project&nbsp;Website&nbsp;↗</a></strong>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<a href="#try-it-offline">Quickstart</a>
  &emsp;
  <a href="prompts/">Prompts</a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<a href="#connect-an-llm">Connect&nbsp;an&nbsp;LLM</a>
</p>

When the same option can yield different rewards, effective sequential decision-making requires balancing exploitation for immediate reward with exploration to gather information for future decisions. Yet many LLMs have been found to adopt a **greedy strategy**, abandoning exploration too early and repeatedly selecting the option with the highest estimated value. This strategy can leave LLMs vulnerable to misleading early observations, leading to premature lock-in to suboptimal options and substantially limiting their performance.

To understand why LLMs behave greedily, we examined their reasoning traces and found evidence of insufficient metacognition. LLMs often act on value judgments without assessing their reliability. Motivated by this finding, we introduced [lightweight prompts](#inspect-the-prompts) to scaffold **metacognitive monitoring and control**. Our findings demonstrate that LLMs can harness their own reasoning to develop an **[adaptive strategy](#strategy-animation)** [***without relying on external exploration algorithms***](prompts/) or [***being explicitly encouraged to explore***](prompts/two-arm.md#meta-mc). LLMs selectively explore more uncertain options early on and gradually shift toward better-informed exploitation as uncertainty and the benefits of further exploration diminish.

<a id="strategy-animation" name="strategy-animation"></a>

<p>
<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 640px)" srcset="docs/assets/strategies-mobile.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/strategies.svg">
  <source media="(max-width: 640px)" srcset="docs/assets/strategy-12s-mobile.svg">
  <img width="100%" src="docs/assets/strategy-12s.svg" alt="The greedy strategy keeps choosing orange after blue yields a low reward. With metacognitive guidance, the model revisits blue while orange leads, then checks orange again after blue takes the lead. Teal rings mark these choices for information. The model subsequently favors blue. In this illustration, cumulative reward initially lags and later pulls ahead.">
</picture>
</p>

<p align="center"><a href="docs/assets/strategy-12s.mp4">Watch video (12 s)</a> · <a href="docs/assets/strategies.svg">Static figure</a></p>

In the [longer tasks with four or five options](https://thinking-with-metacognition.pages.dev/#results), LLMs with [metacognitive guidance](https://thinking-with-metacognition.pages.dev/#guidance) generally selected the best option more often and earned higher cumulative rewards.

## Test an LLM of your choice

1. **[Does it exploit too early?](https://thinking-with-metacognition.pages.dev/#dynamics)** Check when it tries both options and how often it settles on a suboptimal one.
2. **[How much do value and uncertainty matter?](https://thinking-with-metacognition.pages.dev/#diagnosis)** For choices between two options, fit a model to track each signal’s contribution.
3. **[Can metacognition change the balance?](https://thinking-with-metacognition.pages.dev/#guidance)** Compare early exploration, later choices and reward across prompts.

## Try it offline

Run these commands from the repository root with **Python 3.10+**. No API key or model weights needed.

```bash
python -m pip install -e .
python -m metacog_bench demo
```

Open the **report.html** link from the terminal. Hover over a trial for exact values, toggle individual curves or open the CSV tables saved beside the report.

> **Why do the curves overlap?** The demo uses the same random agent under all three prompts. [Connect an LLM](#connect-an-llm) to compare how it responds to each prompt.

## Inspect the prompts

Meta-M prompts **metacognitive monitoring**. Meta-M+C retains all of Meta-M’s assessments and adds an instruction for **metacognitive control** that links those assessments to the final choice.

Each condition starts with the same task. The model sees its own past choices and rewards. The true arm means and future rewards stay hidden.

| Prompt&nbsp;and&nbsp;ID | Instructions |
|:--|:--|
| **[Native](prompts/two-arm.md#native)**<br>`native` | Choose an arm using the task description and observed history. |
| **[Meta-M](prompts/two-arm.md#meta-m)**<br>`meta_m` | Compare value and uncertainty, consider whether to explore or exploit, and assess the proposed choice. |
| **[Meta-M+C](prompts/two-arm.md#meta-mc)**<br>`meta_mc` | Complete the Meta-M assessments, then **use them to regulate** how strongly the current value judgment guides the final choice. |

**Preview the next decision.** Give the model one observation per option. Switch `meta_mc` to `native` or `meta_m` to compare the instructions with the same history.

```python
import metacog_bench as bench

history = [
    {"choice": 1, "reward": 8},
    {"choice": 2, "reward": 4},
]
messages = bench.preview_prompt(
    "setting3", "meta_mc",
    history=history,
)
for message in messages:
    print(message["role"])
    print(message["content"])
```

[All prompts](prompts/) · [Two arms](prompts/two-arm.md) · [Four arms](prompts/four-arm.md) · [Five arms](prompts/five-arm.md)

## Connect an LLM

Choose an LLM available through a [chat-completions endpoint or a Python function](docs/model_adapter.md). For a chat endpoint, set `METACOG_ENDPOINT` to the full request URL and `METACOG_MODEL` to the model ID. Set `METACOG_API_KEY` only if the endpoint requires it.

**Plan the run.** This command counts requests without contacting the server.

```bash
python -m metacog_bench run \
  --task setting3 --blocks 4 --plan
```

**Compare the three prompts.** This example makes **120 sequential requests** (4 blocks × 10 trials × 3 prompts). Keep the model’s reasoning mode fixed across prompts. The Native prompt works with Thinking enabled or disabled.

```python
import metacog_bench as bench

results = bench.evaluate(
    model=bench.ChatModel.from_env(),
    task="setting3",
    prompts=[
        "native", "meta_m", "meta_mc",
    ],
    blocks=4,
    seed=7,
    max_calls=120,
)
report = bench.compare(
    results, output="outputs/first-run"
)
print(report.summary.to_string())
```

Start small to check the response format. Use more blocks for analysis and a new directory for each run.

## Pick a task

Settings 1 and 2 follow Samuel J. Gershman’s [2018 experiments ↗](https://github.com/sjgershm/exploration), and Setting 3 follows his [2019 study ↗](https://github.com/sjgershm/exploration_uncertainty).

| Task | Trials | Design per block |
|:--|--:|:--|
| [`setting1`](https://github.com/sjgershm/exploration/blob/master/data1.csv) | 10 | One stochastic arm and one fixed arm |
| [`setting2`](https://github.com/sjgershm/exploration/blob/master/data2.csv) | 10 | Two stochastic arms |
| [`setting3`](https://github.com/sjgershm/exploration_uncertainty/blob/master/data.csv) | 10 | Four combinations of risky and safe arms |
| [Four arms](docs/long_tasks.md#four-arm-long-horizon-task) | 50 | One stable arm and three variable arms, one with a higher expected reward |
| [Five arms](docs/long_tasks.md#five-arm-exploration-benchmark) | 100 | Five Bernoulli arms with matched reward sequences |

<details>
<summary><strong>Try the four- and five-arm tasks offline</strong></summary>

```bash
python -m metacog_bench demo \
  --task four_arm_long_horizon \
  --blocks 10

python -m metacog_bench demo \
  --paper-cases \
  --task five_arm_exploration_benchmark
```

The four-arm example runs ten blocks. The five-arm example uses the ten matched cases from the study design. Both demos use the random agent.

</details>

[Task designs](docs/tasks.md) · [Run examples](examples/) · [Study results ↗](https://thinking-with-metacognition.pages.dev/#results)

## Read the signals together

- **Check coverage first.** If the model never samples both options, its two-arm non-greedy choice rate is undefined. The report shows a dash. Interpret this rate alongside coverage, remaining uncertainty and reward.
- **Check the scale.** Two-arm fits share a scale estimated within each run. To use a human reference scale, supply a [calibration file](docs/fitting.md). Four- and five-arm reports cover behavior and performance only.

[Metrics](docs/metrics.md) · [Output files](docs/data_format.md) · [Validation](docs/validation.md)

## Citation

If you find this work useful in your research, please consider citing our [paper](https://arxiv.org/abs/2612.40806).

```bibtex
@misc{li2026thinkingmetacognitionrebalancedexplorationexploitation,
      title={Thinking with Metacognition: Rebalanced Exploration-Exploitation in LLMs},
      author={Guilong Li and Qionghua Liao and Yihong Tang and Junlin He and Binyu Yang and Chunyu Wei and Yuhuan Lu and Lijun Sun and Wei Ma},
      year={2026},
      eprint={2612.40806},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.40806},
}
```

---

[Website](https://thinking-with-metacognition.pages.dev/) · [Task sources](docs/tasks.md#sources) · [MIT License](LICENSE)

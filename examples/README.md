# Run examples

From the repository root, install the package with <code>python -m pip install -e .</code> and choose an entry point.

| Goal | Command |
|:--|:--|
| Inspect the messages for one decision | <code>python -m metacog_bench preview-prompt --setting setting2 --prompt meta_mc</code> |
| Generate a two-arm offline report | <code>python -m metacog_bench demo --task setting3</code> |
| Try a longer horizon offline | <code>python -m metacog_bench demo --task four_arm_long_horizon --blocks 10</code> |
| Use all ten matched five-arm cases offline | <code>python -m metacog_bench demo --task five_arm_exploration_benchmark --paper-cases</code> |
| Estimate the budget before inference | <code>python -m metacog_bench run --task setting3 --blocks 30 --plan</code> |
| Exercise all task families offline | <code>python examples/offline_smoke.py</code> |

[Connect a chat endpoint](../docs/model_adapter.md) or copy [the adapter example](adapter_template.py) to an ignored local file and plug in a stateless Python function. For a small networked experiment with a configured endpoint, use <code>python -m metacog_bench run --task setting3 --blocks 1 --max-calls 30</code>. This requests 10 choices under each of three prompts.

[Interpret your report](../docs/metrics.md) · [Choose a task](../docs/tasks.md)

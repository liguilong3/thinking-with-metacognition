# Prompt library

Copy both messages for one condition or generate a prompt for the exact trial you want. The examples below come directly from the same Python builders used at inference time.

| Task | Native | Meta-M | Meta-M+C | Other prompts |
|---|---|---|---|---|
| Two arms | [Choose](two-arm.md#native) | [Monitor](two-arm.md#meta-m) | [Monitor + control](two-arm.md#meta-mc) | [EE-balance](two-arm.md#ee-balance) |
| Four arms | [Choose](four-arm.md#native) | [Monitor](four-arm.md#meta-m) | [Monitor + control](four-arm.md#meta-mc) | — |
| Five arms | [Choose](five-arm.md#native) | [Monitor](five-arm.md#meta-m) | [Monitor + control](five-arm.md#meta-mc) | [EE-balance](five-arm.md#ee-balance), [K24](five-arm.md#k24) |

[Explore the prompt design on the project website ↗](https://thinking-with-metacognition.pages.dev/#guidance)

## What changes between conditions?

- **Native** gives the model the task, the permitted history and a choice format. Model-side Thinking is a separate inference option.
- **Meta-M** elicits estimates of value and uncertainty, a decision mode, and a confidence judgment. Value and uncertainty concern the options themselves. Confidence invites the model to evaluate its own judgment.
- **Meta-M+C** adds one instruction linking those assessments to action. The model still decides which arm to choose and when to switch.

> Use these metacognitive assessments to regulate the final choice. When the current value judgment is uncertain or confidence is limited, do not let it rigidly determine the action; preserve flexibility when additional information could matter. When the evidence is strong and confidence is well supported, allow stronger commitment to the currently favored option.

## Render a specific trial

```bash
python -m metacog_bench preview-prompt --setting setting3 --prompt meta_mc \
  --history '[{"choice":1,"reward":8},{"choice":2,"reward":2}]'
```

The next message describes trial 3. Pass only past observations from this block. Long tasks use the same interface with their task IDs. The five-arm history uses colors, with observed rewards of 0 or 1.

[Task-specific instructions](../docs/prompts.md) · [Response formats](../docs/model_adapter.md) · [Back to Quickstart](../README.md#try-it-offline)

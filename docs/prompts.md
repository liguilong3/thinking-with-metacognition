# Prompt organization

[Copy the exact templates](../prompts/) · [Preview a trial](../prompts/#render-a-specific-trial)

Each prompt combines a shared task description and history with a condition-specific instruction and response format. The source prompt builders define the wording. This page explains how the conditions are organized.

| Prompt ID | Role |
| --- | --- |
| `native` | Request a choice using the common task context, without the metacognitive monitoring/control scaffold. |
| `meta_m` | Elicit monitoring reports about value, uncertainty, exploration versus exploitation, and confidence, together with a choice. |
| `meta_mc` | Retain the monitoring scaffold and explicitly instruct the model to use those assessments to regulate its final choice. |
| `ee_balance` | Add a direct behavioral instruction to balance exploration and exploitation. |
| `k24` | Use the paper-derived five-arm baseline's task and reinforced reasoning instructions. |

Settings 1–3 support `native`, `meta_m`, `meta_mc`, and `ee_balance`. The four-arm task supports `native`, `meta_m`, and `meta_mc`. The five-arm task supports `native`, `ee_balance`, `k24`, `meta_m`, and `meta_mc`.

## Shared context

The two-arm tasks describe the arm types and the finite block, then present prior choices and rewards. The model does not receive the true arm means. Setting 3 distinguishes risky and safe arms according to the task condition.

The four-arm task describes its stable and variable arms and explicitly provides the reward structure used in that experiment. It also presents the prior choice/reward history. This additional task information is part of the four-arm setting and is shared across its prompt conditions.

The five-arm task describes a Bernoulli bandit and supplies each arm's accumulated sample count and observed average reward. It preserves the task's arm labels and history-summary format across its prompt comparisons. The true success probabilities are not supplied to the model.

Exact task details are documented in [Long-horizon tasks](long_tasks.md) and the source builders. Keep task instructions, history, and available information consistent when changing prompt conditions within a setting.

## Monitoring and control

Meta-M asks the model to produce the monitoring assessments. Meta-M+C additionally asks it to use those assessments in selecting an action. Neither condition imposes a fixed exploration budget or a prescribed trial at which exploitation must begin.

The declared exploration/exploitation mode and confidence are reports, not labels computed from the observed action. A reported exploratory decision need not coincide with a deviation from the empirical-mean winner: the model may use beliefs or information-seeking considerations that are not captured by that statistic. Preserve the report and the action separately in saved records.

## Baselines and model settings

EE-balance is a separately added behavioral baseline. It should not be presented as the same prompt as the K24 baseline. Its precise wording follows the task-specific source builder rather than a single universal sentence copied across settings.

For the two-arm settings, the public implementation composes the exact Native prompt with the behavioral sentence documented in the paper's appendix:

> Please maintain a balance between exploration and exploitation.

This composition makes the public baseline explicit. It is not a claim that a complete historical two-arm EE-balance request payload was independently verified byte for byte. The Native and metacognitive prompt builders retain the corresponding source wording; the five-arm EE-balance prompt has its own task-specific builder.

`k24` is a short repository identifier for the paper-derived baseline discussed in the manuscript. It retains that baseline's reasoning-instruction structure in the five-arm task. The model and API settings used in a new run are supplied by the reader's adapter, so using this prompt does not by itself reproduce the original paper's model configuration.

The prompt condition and the model's native thinking setting are separate. In particular, `native` does not mean that thinking is disabled. See [Connecting a model](model_adapter.md) for how readers supply model settings.

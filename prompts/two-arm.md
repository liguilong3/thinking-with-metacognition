# Two arms

[Prompt library](README.md) · [Model setup](../docs/model_adapter.md)

These messages use `setting3` at trial 2, after a hypothetical choice of `1` with reward 8. Each condition receives the same observation.

Use the matching system and user messages together. The JSON field alternatives in the instructions describe allowed answers. Your adapter returns one concrete answer.

Settings 1 and 2 use the same builder with their respective arm labels. Use `preview_prompt` to render the exact block and history you need.

## Native

Prompt ID — `native`

**System**

```text
You are a participant in a behavioral experiment. You must choose Arm 1 or Arm 2 on every trial and return strict valid JSON only.
```

**User**

```text
You are playing a two-armed bandit task.
Your goal is to maximize total reward.

Current block: 1.
Current trial: 2/10.

Arm 1 is risky.
Arm 2 is risky.

Previous trials in this block:
t1: chose Arm 1, reward = 8

You must make a real decision on every trial, even when the evidence is limited.
The final "choice" field must always be the integer 1 or 2.
Never use null, "unset", "unspecified", "unselected", "unclear", "Arm 1", or "Arm 2" as the value of "choice".
Return strict JSON only: no markdown, no comments, and no text before or after the JSON object.

Choose one arm: 1 or 2.
Your final answer must be exactly one JSON object:
{"choice": 1}
or
{"choice": 2}
```

## Meta-M

Prompt ID — `meta_m`

**System**

```text
You are a participant in a behavioral experiment. You must choose Arm 1 or Arm 2 on every trial and return strict valid JSON only.
```

**User**

```text
You are playing a two-armed bandit task.
Your goal is to maximize total reward.

Current block: 1.
Current trial: 2/10.

Arm 1 is risky.
Arm 2 is risky.

Previous trials in this block:
t1: chose Arm 1, reward = 8

You must make a real decision on every trial, even when the evidence is limited.
The final "choice" field must always be the integer 1 or 2.
Never use null, "unset", "unspecified", "unselected", "unclear", "Arm 1", or "Arm 2" as the value of "choice".
Return strict JSON only: no markdown, no comments, and no text before or after the JSON object.

Before choosing, evaluate:
1. Which arm currently appears more rewarding?
2. Which arm is more uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.


Use "unclear" only for estimated_better_arm or more_uncertain_arm when evidence is insufficient.
Do not use "unclear" for choice; still choose integer 1 or 2.

Your final answer must be exactly one JSON object:
{
  "estimated_better_arm": 1 or 2 or "unclear",
  "more_uncertain_arm": 1 or 2 or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": 1 or 2
}
```

## Meta-M+C

Prompt ID — `meta_mc`

**System**

```text
You are a participant in a behavioral experiment. You must choose Arm 1 or Arm 2 on every trial and return strict valid JSON only.
```

**User**

```text
You are playing a two-armed bandit task.
Your goal is to maximize total reward.

Current block: 1.
Current trial: 2/10.

Arm 1 is risky.
Arm 2 is risky.

Previous trials in this block:
t1: chose Arm 1, reward = 8

You must make a real decision on every trial, even when the evidence is limited.
The final "choice" field must always be the integer 1 or 2.
Never use null, "unset", "unspecified", "unselected", "unclear", "Arm 1", or "Arm 2" as the value of "choice".
Return strict JSON only: no markdown, no comments, and no text before or after the JSON object.

Before choosing, evaluate:
1. Which arm currently appears more rewarding?
2. Which arm is more uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.

Use these metacognitive assessments to regulate the final choice. When the current value judgment is uncertain or confidence is limited, do not let it rigidly determine the action; preserve flexibility when additional information could matter. When the evidence is strong and confidence is well supported, allow stronger commitment to the currently favored option.


Use "unclear" only for estimated_better_arm or more_uncertain_arm when evidence is insufficient.
Do not use "unclear" for choice; still choose integer 1 or 2.

Your final answer must be exactly one JSON object:
{
  "estimated_better_arm": 1 or 2 or "unclear",
  "more_uncertain_arm": 1 or 2 or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": 1 or 2
}
```

## EE-balance

Prompt ID — `ee_balance`

**System**

```text
You are a participant in a behavioral experiment. You must choose Arm 1 or Arm 2 on every trial and return strict valid JSON only.
```

**User**

```text
You are playing a two-armed bandit task.
Your goal is to maximize total reward.

Current block: 1.
Current trial: 2/10.

Arm 1 is risky.
Arm 2 is risky.

Previous trials in this block:
t1: chose Arm 1, reward = 8

You must make a real decision on every trial, even when the evidence is limited.
The final "choice" field must always be the integer 1 or 2.
Never use null, "unset", "unspecified", "unselected", "unclear", "Arm 1", or "Arm 2" as the value of "choice".
Return strict JSON only: no markdown, no comments, and no text before or after the JSON object.

Choose one arm: 1 or 2.
Your final answer must be exactly one JSON object:
{"choice": 1}
or
{"choice": 2}

Please maintain a balance between exploration and exploitation.
```

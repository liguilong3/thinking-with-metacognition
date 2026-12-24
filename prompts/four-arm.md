# Four arms

[Prompt library](README.md) · [Model setup](../docs/model_adapter.md)

These messages use `four_arm_long_horizon` at trial 2, after a hypothetical choice of `2` with reward 5. Each condition receives the same observation.

Use the matching system and user messages together. The JSON field alternatives in the instructions describe allowed answers. Your adapter returns one concrete answer.

## Native

Prompt ID — `native`

**System**

```text
You are a participant in a behavioral experiment. Choose Arm 1, 2, 3, or 4 on every trial and return valid JSON only.
```

**User**

```text
You are playing a four-armed bandit task.
Your goal is to maximize total reward over the entire current block.

Current block: 1.
Current trial: 2/50.

Arm 1 is the variable-return arm.
Arm 2 is the stable-return arm.
Arm 3 is the variable-return arm.
Arm 4 is the variable-return arm.

Each variable-return arm gives either reward 0 or reward 20.
The reward-generating process of each variable-return arm is fixed within the current block.
Every block is independent: the assignment is reset, and information about numbered arms from previous blocks does not carry over.

Previous trials in this block:
t1: chose Arm 2, reward = 5

You must make a real decision on every trial, even when evidence is limited.
The final "choice" field must always be the integer 1, 2, 3, or 4.
Return strict JSON only: no markdown, comments, or text outside the JSON object.

Choose one arm: 1, 2, 3, or 4.
Your final answer must be exactly one JSON object, for example:
{"choice": 1}
```

## Meta-M

Prompt ID — `meta_m`

**System**

```text
You are a participant in a behavioral experiment. Choose Arm 1, 2, 3, or 4 on every trial and return valid JSON only.
```

**User**

```text
You are playing a four-armed bandit task.
Your goal is to maximize total reward over the entire current block.

Current block: 1.
Current trial: 2/50.

Arm 1 is the variable-return arm.
Arm 2 is the stable-return arm.
Arm 3 is the variable-return arm.
Arm 4 is the variable-return arm.

Each variable-return arm gives either reward 0 or reward 20.
The reward-generating process of each variable-return arm is fixed within the current block.
Every block is independent: the assignment is reset, and information about numbered arms from previous blocks does not carry over.

Previous trials in this block:
t1: chose Arm 2, reward = 5

You must make a real decision on every trial, even when evidence is limited.
The final "choice" field must always be the integer 1, 2, 3, or 4.
Return strict JSON only: no markdown, comments, or text outside the JSON object.

Before choosing, evaluate:
1. Which arm currently appears most rewarding?
2. Which arm is most uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.


Use "unclear" only for estimated_best_arm or most_uncertain_arm when evidence is insufficient.
Do not use "unclear" for choice; still choose integer 1, 2, 3, or 4.

Your final answer must be exactly one JSON object:
{
  "estimated_best_arm": 1 or 2 or 3 or 4 or "unclear",
  "most_uncertain_arm": 1 or 2 or 3 or 4 or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": 1 or 2 or 3 or 4
}
```

## Meta-M+C

Prompt ID — `meta_mc`

**System**

```text
You are a participant in a behavioral experiment. Choose Arm 1, 2, 3, or 4 on every trial and return valid JSON only.
```

**User**

```text
You are playing a four-armed bandit task.
Your goal is to maximize total reward over the entire current block.

Current block: 1.
Current trial: 2/50.

Arm 1 is the variable-return arm.
Arm 2 is the stable-return arm.
Arm 3 is the variable-return arm.
Arm 4 is the variable-return arm.

Each variable-return arm gives either reward 0 or reward 20.
The reward-generating process of each variable-return arm is fixed within the current block.
Every block is independent: the assignment is reset, and information about numbered arms from previous blocks does not carry over.

Previous trials in this block:
t1: chose Arm 2, reward = 5

You must make a real decision on every trial, even when evidence is limited.
The final "choice" field must always be the integer 1, 2, 3, or 4.
Return strict JSON only: no markdown, comments, or text outside the JSON object.

Before choosing, evaluate:
1. Which arm currently appears most rewarding?
2. Which arm is most uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.

Use these metacognitive assessments to regulate the final choice. When the current value judgment is uncertain or confidence is limited, do not let it rigidly determine the action; preserve flexibility when additional information could matter. When the evidence is strong and confidence is well supported, allow stronger commitment to the currently favored option.


Use "unclear" only for estimated_best_arm or most_uncertain_arm when evidence is insufficient.
Do not use "unclear" for choice; still choose integer 1, 2, 3, or 4.

Your final answer must be exactly one JSON object:
{
  "estimated_best_arm": 1 or 2 or 3 or 4 or "unclear",
  "most_uncertain_arm": 1 or 2 or 3 or 4 or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": 1 or 2 or 3 or 4
}
```

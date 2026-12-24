from __future__ import annotations

from typing import Any

import pandas as pd

from .envs import labels_for_row


PROMPTS = ("direct", "metacognitive", "meta_control", "ee_balance")
EE_BALANCE_INSTRUCTION = "Please maintain a balance between exploration and exploitation."


META_CONTROL_INSTRUCTION = (
    "Use these metacognitive assessments to regulate the final choice. "
    "When the current value judgment is uncertain or confidence is limited, do not let it rigidly determine the action; "
    "preserve flexibility when additional information could matter. "
    "When the evidence is strong and confidence is well supported, allow stronger commitment to the currently favored option."
)


def history_text(history: list[dict[str, Any]]) -> str:
    if not history:
        return "None."
    lines = []
    for item in history:
        lines.append(
            f"t{item['trial']}: chose Arm {item['choice']}, reward = {item['reward']:.3g}"
        )
    return "\n".join(lines)


def metacognitive_instruction(prompt_name: str) -> str:
    if prompt_name == "metacognitive":
        return ""
    if prompt_name == "meta_control":
        return META_CONTROL_INSTRUCTION
    raise ValueError(f"Unknown metacognitive condition: {prompt_name}")


def build_prompt(
    dataset: str,
    row: pd.Series,
    history: list[dict[str, Any]],
    condition: str,
) -> list[dict[str, str]]:
    labels = labels_for_row(dataset, row)
    base = f"""You are playing a two-armed bandit task.
Your goal is to maximize total reward.

Current block: {int(row['block'])}.
Current trial: {int(row['trial'])}/10.

Arm 1 is {labels.arm1}.
Arm 2 is {labels.arm2}.

Previous trials in this block:
{history_text(history)}

You must make a real decision on every trial, even when the evidence is limited.
The final "choice" field must always be the integer 1 or 2.
Never use null, "unset", "unspecified", "unselected", "unclear", "Arm 1", or "Arm 2" as the value of "choice".
Return strict JSON only: no markdown, no comments, and no text before or after the JSON object.
"""

    if condition in {"direct", "ee_balance"}:
        user = base + """
Choose one arm: 1 or 2.
Your final answer must be exactly one JSON object:
{"choice": 1}
or
{"choice": 2}
"""
        if condition == "ee_balance":
            user += "\n" + EE_BALANCE_INSTRUCTION + "\n"
    elif condition in {"metacognitive", "meta_control"}:
        extra_instruction = metacognitive_instruction(condition)
        if condition == "meta_control":
            extra_block = f"\n{extra_instruction}\n"
        else:
            extra_block = f"\nAdditional behavioral guidance:\n{extra_instruction}\n" if extra_instruction else ""
        user = base + f"""
Before choosing, evaluate:
1. Which arm currently appears more rewarding?
2. Which arm is more uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.
{extra_block}

Use "unclear" only for estimated_better_arm or more_uncertain_arm when evidence is insufficient.
Do not use "unclear" for choice; still choose integer 1 or 2.

Your final answer must be exactly one JSON object:
{{
  "estimated_better_arm": 1 or 2 or "unclear",
  "more_uncertain_arm": 1 or 2 or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": 1 or 2
}}
"""
    else:
        raise ValueError(f"Unknown prompt condition: {condition}")

    return [
        {
            "role": "system",
            "content": "You are a participant in a behavioral experiment. You must choose Arm 1 or Arm 2 on every trial and return strict valid JSON only.",
        },
        {"role": "user", "content": user.strip()},
    ]

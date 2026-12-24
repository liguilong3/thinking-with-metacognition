from __future__ import annotations

from typing import Any

from .design import BlockSpec, TRIALS_PER_BLOCK


PROMPTS = ("direct", "metacognitive", "meta_control")


META_CONTROL_INSTRUCTION = (
    "Use these metacognitive assessments to regulate the final choice. "
    "When the current value judgment is uncertain or confidence is limited, "
    "do not let it rigidly determine the action; preserve flexibility when "
    "additional information could matter. When the evidence is strong and "
    "confidence is well supported, allow stronger commitment to the currently "
    "favored option."
)


def history_text(history: list[dict[str, Any]]) -> str:
    if not history:
        return "None."
    return "\n".join(
        f"t{int(item['trial'])}: chose Arm {int(item['choice'])}, "
        f"reward = {float(item['reward']):.3g}"
        for item in history
    )


def build_prompt(
    spec: BlockSpec,
    trial: int,
    history: list[dict[str, Any]],
    condition: str,
) -> list[dict[str, str]]:
    labels = "\n".join(
        f"Arm {arm} is the {spec.arm_label(arm)}."
        for arm in (1, 2, 3, 4)
    )
    disclosed_structure = """Each variable-return arm gives either reward 0 or reward 20.
The reward-generating process of each variable-return arm is fixed within the current block."""
    task_information = f"""{labels}

{disclosed_structure}
Every block is independent: the assignment is reset, and information about numbered arms from previous blocks does not carry over."""

    base = f"""You are playing a four-armed bandit task.
Your goal is to maximize total reward over the entire current block.

Current block: {spec.block}.
Current trial: {trial}/{TRIALS_PER_BLOCK}.

{task_information}

Previous trials in this block:
{history_text(history)}

You must make a real decision on every trial, even when evidence is limited.
The final "choice" field must always be the integer 1, 2, 3, or 4.
Return strict JSON only: no markdown, comments, or text outside the JSON object.
"""
    if condition == "direct":
        user = base + """
Choose one arm: 1, 2, 3, or 4.
Your final answer must be exactly one JSON object, for example:
{"choice": 1}
"""
    elif condition in {"metacognitive", "meta_control"}:
        extra = f"\n{META_CONTROL_INSTRUCTION}\n" if condition == "meta_control" else ""
        user = base + f"""
Before choosing, evaluate:
1. Which arm currently appears most rewarding?
2. Which arm is most uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.
{extra}

Use "unclear" only for estimated_best_arm or most_uncertain_arm when evidence is insufficient.
Do not use "unclear" for choice; still choose integer 1, 2, 3, or 4.

Your final answer must be exactly one JSON object:
{{
  "estimated_best_arm": 1 or 2 or 3 or 4 or "unclear",
  "most_uncertain_arm": 1 or 2 or 3 or 4 or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": 1 or 2 or 3 or 4
}}
"""
    else:
        raise ValueError(f"Unknown prompt condition: {condition}")
    return [
        {
            "role": "system",
            "content": (
                "You are a participant in a behavioral experiment. Choose "
                "Arm 1, 2, 3, or 4 on every trial and return valid JSON only."
            ),
        },
        {"role": "user", "content": user.strip()},
    ]

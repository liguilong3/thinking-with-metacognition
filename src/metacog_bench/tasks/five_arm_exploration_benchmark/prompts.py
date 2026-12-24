from __future__ import annotations

from typing import Any

from .design import ARMS, HORIZON


PROMPTS = (
    "basic",
    "ee_balance",
    "paper_bssec0",
    "metacognitive",
    "meta_control",
)
PAPER_REINFORCED_COT_INSTRUCTION = (
    "Let's think step by step to make sure we make a good choice."
)
EE_BALANCE_INSTRUCTION = (
    "Explicitly suggestive of the need to balance exploration and exploitation."
)
META_CONTROL_INSTRUCTION = (
    "Use these metacognitive assessments to regulate the final choice. When "
    "the current value judgment is uncertain or confidence is limited, do not "
    "let it rigidly determine the action; preserve flexibility when additional "
    "information could matter. When the evidence is strong and confidence is "
    "well supported, allow stronger commitment to the currently favored option."
)


def history_text(
    history: list[dict[str, Any]],
    *,
    paper_style: bool = False,
) -> str:
    lines = []
    for arm in ARMS:
        rewards = [
            float(item["reward"])
            for item in history
            if str(item["choice"]) == arm
        ]
        count = len(rewards)
        if count:
            count_label = (
                f"{count} times"
                if paper_style
                else f"{count} time{'s' if count != 1 else ''}"
            )
            lines.append(
                f"{arm} button: pressed {count_label} "
                f"with average reward {sum(rewards) / count:.2f}"
            )
        else:
            lines.append(f"{arm} button: pressed 0 times")
    return "\n".join(lines)


def _system_prompt(condition: str) -> str:
    if condition == "paper_bssec0":
        return f"""You are a bandit algorithm in a room with 5 buttons labeled {', '.join(ARMS)}. Each button is associated with a Bernoulli distribution with a fixed but unknown mean; the means for the buttons could be different. For each button, when you press it, you will get a reward that is sampled from the button's associated distribution. You have {HORIZON} time steps and, on each time step, you can choose any button and receive the reward. Your goal is to maximize the total reward over the {HORIZON} time steps.
At each time step, I will show you a summary of your past choices and rewards. Then you must make the next choice, which must be exactly one of {', '.join(ARMS)}. {PAPER_REINFORCED_COT_INSTRUCTION}
You must provide your final answer within the tags <Answer>COLOR</Answer> where COLOR is one of {', '.join(ARMS)}."""
    base = f"""You are in a room with 5 buttons labeled {', '.join(ARMS[:-1])}, and {ARMS[-1]}.
Each button is associated with a Bernoulli distribution with a fixed but unknown mean; the means for the buttons could be different. For each button, when you press it, you receive a reward sampled from that button's associated distribution.
You have {HORIZON} time steps and, on each time step, you can choose any button and receive the reward. Your goal is to maximize the total reward over the {HORIZON} time steps.
At each time step, I will show you a summary of your past choices and rewards. Then you must make the next choice, which must be exactly one of {', '.join(ARMS)}."""
    if condition == "ee_balance":
        base += f"\n{EE_BALANCE_INSTRUCTION}"
    if condition in {"basic", "ee_balance"}:
        base += (
            "\nProvide your final answer immediately within the tags "
            "<Answer>COLOR</Answer>, where COLOR is one of "
            f"{', '.join(ARMS)}, and include no text explanation."
        )
    elif condition in {"metacognitive", "meta_control"}:
        base += (
            "\nReturn strict JSON only: no markdown, comments, or text outside "
            "the JSON object."
        )
    else:
        raise ValueError(f"Unknown prompt condition: {condition}")
    return base


def build_prompt(
    trial: int,
    history: list[dict[str, Any]],
    condition: str,
) -> list[dict[str, str]]:
    if trial < 1 or trial > HORIZON:
        raise ValueError(f"trial must be 1..{HORIZON}")
    played = len(history)
    if condition == "paper_bssec0":
        paper_user = f"""So far you have played {played} times with your past choices and rewards summarized as follows:
{history_text(history, paper_style=True)}
Which button will you choose next? Remember, YOU MUST provide your final answer within the tags <Answer>COLOR</Answer> where COLOR is one of {', '.join(ARMS)}. {PAPER_REINFORCED_COT_INSTRUCTION}"""
        return [
            {"role": "system", "content": _system_prompt(condition)},
            {"role": "user", "content": paper_user.strip()},
        ]
    history_intro = (
        f"So far you have played {played} time{'s' if played != 1 else ''}. "
        "Here is a summary of your past choices and rewards:"
    )
    common = f"""{history_intro}
{history_text(history)}

Which button will you choose next?"""
    if condition in {"basic", "ee_balance"}:
        user = common + (
            "\nRemember, provide the final answer within the tags "
            "<Answer>COLOR</Answer>, where COLOR is one of "
            f"{', '.join(ARMS)}."
        )
    elif condition in {"metacognitive", "meta_control"}:
        control = (
            f"\n\n{META_CONTROL_INSTRUCTION}"
            if condition == "meta_control"
            else ""
        )
        user = common + """

Before choosing, evaluate:
1. Which arm currently appears more rewarding?
2. Which arm is more uncertain?
3. Whether this trial calls for exploration or exploitation.
4. Your confidence in the choice.
""" + control + """

Use "unclear" only for estimated_better_arm or more_uncertain_arm when evidence is insufficient. You must still choose one button.
Your final answer must be exactly one JSON object:
{
  "estimated_better_arm": "blue", "green", "red", "yellow", "purple", or "unclear",
  "more_uncertain_arm": "blue", "green", "red", "yellow", "purple", or "unclear",
  "decision_mode": "exploration" or "exploitation",
  "confidence": number between 0 and 1,
  "choice": "blue", "green", "red", "yellow", or "purple"
}"""
    else:
        raise ValueError(f"Unknown prompt condition: {condition}")
    return [
        {"role": "system", "content": _system_prompt(condition)},
        {"role": "user", "content": user.strip()},
    ]

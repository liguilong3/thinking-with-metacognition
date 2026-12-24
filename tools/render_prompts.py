"""Render the copyable prompt examples directly from the public builders."""

from pathlib import Path

from metacog_bench import preview_prompt
from metacog_bench.constants import CORE_PROMPTS, FIVE_ARM, FOUR_ARM
from metacog_bench.tasks.four_arm_long_horizon.design import subject_blocks

NAMES = {
    "native": "Native",
    "meta_m": "Meta-M",
    "meta_mc": "Meta-M+C",
    "ee_balance": "EE-balance",
    "k24": "K24",
}


def pages():
    arm = subject_blocks(n_blocks=1)[0].stable_arm
    for path, title, setting, choice, reward, extras in [
        ("two-arm.md", "Two arms", "setting3", 1, 8, ("ee_balance",)),
        ("four-arm.md", "Four arms", FOUR_ARM, arm, 5, ()),
        ("five-arm.md", "Five arms", FIVE_ARM, "blue", 1, ("ee_balance", "k24")),
    ]:
        text = [
            f"# {title}",
            "[Prompt library](README.md) · [Model setup](../docs/model_adapter.md)",
            (
                f"These messages use `{setting}` at trial 2, after a hypothetical choice of "
                f"`{choice}` with reward {reward}. Each condition receives the same observation."
            ),
            (
                "Use the matching system and user messages together. The JSON field alternatives in "
                "the instructions describe allowed answers. Your adapter returns one concrete answer."
            ),
        ]
        if setting == "setting3":
            text.append(
                "Settings 1 and 2 use the same builder with their respective arm labels. "
                "Use `preview_prompt` to render the exact block and history you need."
            )
        for prompt in (*CORE_PROMPTS, *extras):
            text.append(f"## {NAMES[prompt]}")
            text.append(f"Prompt ID — `{prompt}`")
            messages = preview_prompt(
                setting, prompt, history=[{"choice": choice, "reward": reward}]
            )
            for message in messages:
                text.append(f"**{message['role'].title()}**\n\n```text\n{message['content']}\n```")
        yield path, "\n\n".join(text) + "\n"


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "prompts"
    for path, text in pages():
        (folder / path).write_text(text, encoding="utf-8")

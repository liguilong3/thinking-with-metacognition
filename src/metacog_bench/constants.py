TWO_ARM_SETTINGS = ("setting1", "setting2", "setting3")
FOUR_ARM = "four_arm_long_horizon"
FIVE_ARM = "five_arm_exploration_benchmark"
SETTINGS = (*TWO_ARM_SETTINGS, FOUR_ARM, FIVE_ARM)
COLORS = ("blue", "green", "red", "yellow", "purple")
CORE_PROMPTS = ("native", "meta_m", "meta_mc")
# The archived comparison used replicate 1 under each of these root seeds.
PAPER_CASE_SEEDS = (0, 7, 2, 6, 4, 238, 265, 67, 106, 177)
HORIZONS = {**{s: 10 for s in TWO_ARM_SETTINGS}, FOUR_ARM: 50, FIVE_ARM: 100}
PHASES = {
    **{s: (5, 6) for s in TWO_ARM_SETTINGS},
    FOUR_ARM: (25, 26),
    FIVE_ARM: (20, 51),
}
PROMPT_MAP = {
    "native": "direct",
    "meta_m": "metacognitive",
    "meta_mc": "meta_control",
    "ee_balance": "ee_balance",
    "k24": "paper_bssec0",
}
PROMPTS_BY_SETTING = {
    **{s: ("native", "meta_m", "meta_mc", "ee_balance") for s in TWO_ARM_SETTINGS},
    FOUR_ARM: ("native", "meta_m", "meta_mc"),
    FIVE_ARM: ("native", "k24", "ee_balance", "meta_m", "meta_mc"),
}


def check_condition(setting: str, prompt: str) -> None:
    if setting not in SETTINGS:
        raise ValueError(f"Unknown setting: {setting}")
    if prompt not in PROMPTS_BY_SETTING[setting]:
        raise ValueError(f"Prompt {prompt!r} is not available for {setting}")


def arms_for(setting: str) -> tuple:
    if setting in TWO_ARM_SETTINGS:
        return (1, 2)
    if setting == FOUR_ARM:
        return (1, 2, 3, 4)
    if setting == FIVE_ARM:
        return COLORS
    raise ValueError(f"Unknown setting: {setting}")

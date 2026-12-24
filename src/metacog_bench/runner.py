"""Run sequential decisions with a fresh history for each block."""

import math
from collections import Counter
from numbers import Real

import pandas as pd

from .adapters import ModelCallable, ResponseError, parse_response
from .constants import (
    FIVE_ARM,
    FOUR_ARM,
    HORIZONS,
    PROMPT_MAP,
    TWO_ARM_SETTINGS,
    arms_for,
    check_condition,
)
from .tasks.five_arm_exploration_benchmark.design import replicate_spec
from .tasks.five_arm_exploration_benchmark.prompts import build_prompt as five_prompt
from .tasks.four_arm_long_horizon.design import subject_blocks
from .tasks.four_arm_long_horizon.prompts import build_prompt as four_prompt
from .tasks.two_arm import RewardSampler, normalize_templates
from .tasks.two_arm import build_prompt as two_prompt
from .tasks.two_arm.envs import optimal_choice, regret
from .tasks.two_arm.templates import load_templates


class ModelCallError(RuntimeError):
    """Model failure with provider exception text intentionally suppressed."""


def _call(model, messages, setting, prompt):
    try:
        response = model(messages)
    except Exception:  # noqa: BLE001 - Provider exceptions may contain credentials.
        raise ModelCallError(
            "Reader model callable failed; inspect it locally without sharing credentials"
        ) from None
    return parse_response(response, setting, prompt)


def run_task(
    setting: str,
    prompt: str,
    model: ModelCallable,
    *,
    agent_id: str = "reader_model",
    seed: int = 0,
    templates: pd.DataFrame | None = None,
    subject: int = 1,
    blocks: int | None = None,
    case_seeds: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Run one independent agent on one task/condition and return clean trials.

    The callable must be stateless across requests: each message contains all
    permitted history for the current block. Hidden means/tapes are not passed.
    Invalid responses fail before sampling reward; no silent repair or retry.
    This function does not write files, log responses, or resume partial runs.
    Use the same seed/subject/blocks for matched four-/five-arm conditions.
    Two-arm sampling retains its distinct original sequential-RNG mechanism.
    """
    check_condition(setting, prompt)
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise ValueError("agent_id must be a nonempty public identifier")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(subject) is not int or subject < 1:
        raise ValueError("subject must be a positive integer")
    if blocks is not None and (type(blocks) is not int or blocks < 1):
        raise ValueError("blocks must be a positive integer")
    if case_seeds is not None:
        if setting != FIVE_ARM or seed != 0 or not case_seeds:
            raise ValueError("case_seeds requires the five-arm task and replaces seed")
        if any(type(s) is not int or s < 0 for s in case_seeds) or len(set(case_seeds)) != len(
            case_seeds
        ):
            raise ValueError("Provide distinct nonnegative integer case seeds")
        if blocks is not None and blocks != len(case_seeds):
            raise ValueError("blocks must match the number of case seeds")
    internal = prompt_id(setting, prompt)
    rows = []
    if setting in TWO_ARM_SETTINGS:
        if templates is None:
            templates = load_templates(setting)
        selected = normalize_templates(templates, setting)
        selected = selected.loc[selected.subject == subject]
        if selected.empty:
            raise ValueError("No templates for the requested subject")
        if blocks is not None:
            if blocks > len(selected):
                raise ValueError("Requested more blocks than provided templates")
            selected = selected.head(blocks)
        sampler = RewardSampler(seed)
        specs = [row for _, row in selected.iterrows()]
        horizon = 10
    elif setting == FOUR_ARM:
        specs = subject_blocks(subject, root_seed=seed, n_blocks=blocks or 10)
        horizon = 50
    else:
        if subject != 1:
            raise ValueError("Five-arm instances use block/replicate IDs; keep subject=1")
        if case_seeds is not None:
            specs = [replicate_spec(1, root_seed=s) for s in case_seeds]
        else:
            specs = [replicate_spec(i, root_seed=seed) for i in range(1, (blocks or 5) + 1)]
        horizon = 100
    for index, spec in enumerate(specs, 1):
        history = []
        pulls = Counter()
        for trial in range(1, horizon + 1):
            if setting in TWO_ARM_SETTINGS:
                row = spec.copy()
                row["trial"] = trial
                block = int(row["block"])
                messages = two_prompt(setting, row, history, internal)
            elif setting == FOUR_ARM:
                block = spec.block
                messages = four_prompt(spec, trial, history, internal)
            else:
                block = index
                messages = five_prompt(trial, history, internal)
            try:
                decision = _call(model, messages, setting, prompt)
            except (ModelCallError, ResponseError) as exc:
                raise type(exc)(
                    f"{setting}/{prompt}, block {block}, trial {trial}: {exc}"
                ) from None
            choice = decision["choice"]
            pulls[choice] += 1
            record = {
                "setting": setting,
                "agent_id": agent_id,
                "prompt": prompt,
                "subject": subject,
                "block": block,
                "trial": trial,
                "root_seed": seed,
                **decision,
            }
            if setting == FIVE_ARM:
                record["replicate"] = spec.replicate
                if case_seeds is not None:
                    record["root_seed"] = case_seeds[index - 1]
            if setting in TWO_ARM_SETTINGS:
                reward = sampler.sample(setting, row, choice)
                record.update(mu1=float(row.mu1), mu2=float(row.mu2))
                if setting == "setting3":
                    record["cond"] = int(row.cond)
                optimal = optimal_choice(row)
                expected_regret = regret(row, choice)
            else:
                reward = spec.reward_for_pull(choice, pulls[choice])
                optimal = spec.optimal_arm
                if setting == FOUR_ARM:
                    expected_regret = spec.expected_mean(optimal) - spec.expected_mean(choice)
                else:
                    expected_regret = spec.mean(optimal) - spec.mean(choice)
            record.update(
                reward=float(reward), optimal_choice=optimal, expected_regret=float(expected_regret)
            )
            rows.append(record)
            history.append({"trial": trial, "choice": choice, "reward": float(reward)})
    return pd.DataFrame(rows)


def prompt_id(setting, prompt):
    check_condition(setting, prompt)
    if setting == FIVE_ARM and prompt == "native":
        return "basic"
    return PROMPT_MAP[prompt]


def preview_prompt(setting, prompt, *, seed=0, subject=1, templates=None, history=(), block=1):
    """Render the exact next request from an optional within-block history.

    History items supply choice and reward in chronological order. The runner
    assigns trial numbers and strips any other fields before rendering.
    """
    internal = prompt_id(setting, prompt)
    if not isinstance(history, (tuple, list)) or not all(isinstance(v, dict) for v in history):
        raise ValueError("History must be a list of observed decisions")
    if type(subject) is not int or subject < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Use a positive subject and a nonnegative integer seed")
    if setting == FIVE_ARM and subject != 1:
        raise ValueError("Use subject 1 on the five-arm task")
    if type(block) is not int or block < 1 or len(history) >= HORIZONS[setting]:
        raise ValueError("Check block number and history length")
    past = []
    for trial, item in enumerate(history, 1):
        arm = item.get("choice")
        reward = item.get("reward")
        if (
            type(arm) is not type(arms_for(setting)[0])
            or arm not in arms_for(setting)
            or isinstance(reward, bool)
            or not isinstance(reward, Real)
            or not math.isfinite(reward)
        ):
            raise ValueError("Invalid observed choice or reward")
        if setting == FIVE_ARM and reward not in (0, 1):
            raise ValueError("Five-arm rewards must be 0 or 1")
        past.append({"trial": trial, "choice": arm, "reward": float(reward)})
    trial = len(past) + 1
    if setting in TWO_ARM_SETTINGS:
        frame = normalize_templates(
            load_templates(setting) if templates is None else templates, setting
        )
        selected = frame.loc[frame.subject == subject]
        if len(selected) < block:
            raise ValueError("No such subject/block in templates")
        row = selected.iloc[block - 1].copy()
        row["trial"] = trial
        return two_prompt(setting, row, past, internal)
    if templates is not None:
        raise ValueError("Only two-arm tasks accept templates")
    if setting == FOUR_ARM:
        spec = subject_blocks(subject, root_seed=seed, n_blocks=block)[-1]
        return four_prompt(spec, trial, past, internal)
    return five_prompt(trial, past, internal)

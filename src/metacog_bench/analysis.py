"""Transparent behavioral summaries, separate from cognitive-model fitting."""

from collections import Counter

import numpy as np
import pandas as pd

from .constants import (
    FIVE_ARM,
    HORIZONS,
    PHASES,
    TWO_ARM_SETTINGS,
    arms_for,
    check_condition,
)

KEYS = ["setting", "agent_id", "prompt", "block"]


def validate_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Validate complete observed prefixes; return normalized, sorted copies.

    Missing trials cannot be silently ignored when reconstructing history.
    This validator is for LLM trajectories, not filtered human fitting data.
    """
    required = KEYS + ["trial", "choice", "reward"]
    if trials.empty or not set(required).issubset(trials.columns):
        raise ValueError(f"Nonempty trial data require columns: {required}")
    frame = trials.copy().reset_index(drop=True)
    if frame[required].isna().any().any():
        raise ValueError("Required trial fields cannot be missing")
    for name in ["setting", "agent_id", "prompt"]:
        frame[name] = frame[name].astype(str)
        if (frame[name].str.strip() == "").any():
            raise ValueError(f"{name} cannot be empty")
    for name in ["block", "trial", "reward"]:
        if frame[name].map(lambda x: isinstance(x, (bool, np.bool_))).any():
            raise ValueError(f"{name} cannot contain booleans")
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"{name} must be finite")
    for name in ["block", "trial"]:
        if (frame[name] < 1).any() or not (frame[name] == np.floor(frame[name])).all():
            raise ValueError(f"{name} must be a positive integer")
        frame[name] = frame[name].astype(int)
    if frame.duplicated(KEYS + ["trial"]).any():
        raise ValueError(
            "Duplicate setting/agent/prompt/block/trial; use distinct agent IDs for repeated participants"
        )
    frame["choice"] = frame.choice.astype(object)
    if "optimal_choice" in frame:
        frame["optimal_choice"] = frame.optimal_choice.astype(object)
    for (setting, _, prompt, _), group in frame.groupby(KEYS, sort=False):
        check_condition(setting, prompt)
        horizon = HORIZONS[setting]
        if setting == FIVE_ARM and not group.reward.isin([0, 1]).all():
            raise ValueError("Five-arm rewards must be 0 or 1")
        if sorted(group.trial.tolist()) != list(range(1, len(group) + 1)) or len(group) > horizon:
            raise ValueError(
                "Each block must be an unbroken prefix of its task horizon, starting at trial 1"
            )
        for column in ["choice", "optimal_choice"]:
            if column not in group:
                continue
            values = group[column]
            if values.map(lambda x: isinstance(x, (bool, np.bool_))).any():
                raise ValueError("Arm IDs cannot be booleans")
            if setting != FIVE_ARM:
                values = pd.to_numeric(values, errors="raise")
                if not values.isin(arms_for(setting)).all():
                    raise ValueError(f"Invalid {column}")
                values = values.astype(int)
            elif not values.isin(arms_for(setting)).all():
                raise ValueError(f"Invalid {column}")
            frame.loc[group.index, column] = values.astype(object)
        if "optimal_choice" in group and group.optimal_choice.nunique() != 1:
            raise ValueError("True optimal arm must stay fixed within a block")
    if "expected_regret" in frame:
        frame["expected_regret"] = pd.to_numeric(frame.expected_regret, errors="raise")
        if not np.isfinite(frame.expected_regret).all() or (frame.expected_regret < -1e-12).any():
            raise ValueError("expected_regret must be finite and nonnegative")
    return frame.sort_values(KEYS + ["trial"]).reset_index(drop=True)


def trial_metrics(trials: pd.DataFrame) -> pd.DataFrame:
    """Compute post-coverage empirical non-greed using PRE-choice history.

    All tasks require a unique empirical leader (tolerance 1e-12); decisions
    with tied leaders are excluded from the denominator, matching the paper.
    Non-greed is a behavioral proxy, not a claim about a model's beliefs.
    """
    frame = validate_trials(trials)
    chunks = []
    for (setting, _, _, _), group in frame.groupby(KEYS, sort=False):
        counts, sums = Counter(), Counter()
        eligible, nongreedy, coverage, first_coverage = [], [], [], None
        n_arms = len(arms_for(setting))
        for row in group.itertuples():
            covered = len(counts) == n_arms
            winners = []
            if covered:
                means = {arm: sums[arm] / counts[arm] for arm in counts}
                maximum = max(means.values())
                winners = [arm for arm, value in means.items() if abs(value - maximum) <= 1e-12]
            is_eligible = covered and len(winners) == 1
            eligible.append(is_eligible)
            nongreedy.append(float(row.choice not in winners) if is_eligible else np.nan)
            counts[row.choice] += 1
            sums[row.choice] += row.reward
            coverage.append(len(counts))
            if len(counts) == n_arms and first_coverage is None:
                first_coverage = row.trial
        part = group.copy()
        part["postcoverage_eligible"] = eligible
        part["non_empirical_greedy"] = nongreedy
        part["arms_covered"] = coverage
        part["covered"] = (part.arms_covered == n_arms).astype(float)
        part["first_full_coverage_trial"] = first_coverage if first_coverage is not None else np.nan
        part["cumulative_reward"] = part.reward.cumsum()
        if "optimal_choice" in part:
            part["is_optimal"] = (part.choice == part.optimal_choice).astype(float)
            # A tie in the latent expected means has no unique optimum.
            if setting in TWO_ARM_SETTINGS and {"mu1", "mu2"} <= set(part):
                part.loc[part.mu1 == part.mu2, "is_optimal"] = np.nan
        else:
            part["is_optimal"] = np.nan
        if "expected_regret" in part:
            part["cumulative_regret"] = part.expected_regret.cumsum()
        chunks.append(part)
    return pd.concat(chunks, ignore_index=True)


def summarize_blocks(trials: pd.DataFrame) -> pd.DataFrame:
    """One row per block. Rates are fractions; unavailable values stay NaN."""
    return block_metrics(trial_metrics(trials))


def block_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Collapse annotated trials while keeping each eligibility denominator."""
    rows = []
    for key, group in metrics.groupby(KEYS, sort=False):
        setting = key[0]
        horizon = HORIZONS[setting]
        early_end, late_start = PHASES[setting]
        early = group.trial <= early_end
        late = group.trial >= late_start
        streak = longest = 0
        for value in group.is_optimal:
            streak = streak + 1 if value == 1 else 0
            longest = max(longest, streak)
        record = dict(zip(KEYS, key))
        record.update(
            n_trials=len(group),
            complete=len(group) == horizon,
            arms_covered=int(group.arms_covered.iloc[-1]),
            full_coverage=int(group.arms_covered.iloc[-1] == len(arms_for(setting))),
            first_full_coverage_trial=group.first_full_coverage_trial.iloc[0],
            cumulative_reward=group.reward.sum(),
            optimal_rate=group.is_optimal.mean(),
            final_optimal=group.is_optimal.iloc[-1] if len(group) == horizon else np.nan,
            early_optimal_rate=group.loc[early, "is_optimal"].mean(),
            n_optimal_eligible=int(group.is_optimal.count()),
            early_eligible=int(group.loc[early, "postcoverage_eligible"].sum()),
            late_eligible=int(group.loc[late, "postcoverage_eligible"].sum()),
            late_optimal_rate=group.loc[late, "is_optimal"].mean(),
            longest_optimal_streak=longest if group.is_optimal.notna().any() else np.nan,
            non_empirical_greedy_rate=group.non_empirical_greedy.mean(),
            early_non_empirical_greedy_rate=group.loc[early, "non_empirical_greedy"].mean(),
            late_non_empirical_greedy_rate=group.loc[late, "non_empirical_greedy"].mean(),
            n_eligible=int(group.postcoverage_eligible.sum()),
            n_non_empirical_greedy=int(group.non_empirical_greedy.sum()),
            cumulative_regret=group.expected_regret.sum() if "expected_regret" in group else np.nan,
        )
        if setting == FIVE_ARM:
            middle = ~early & ~late
            record["middle_optimal_rate"] = group.loc[middle, "is_optimal"].mean()
            record["middle_non_empirical_greedy_rate"] = group.loc[
                middle, "non_empirical_greedy"
            ].mean()
            record["suffix_failure_50"] = (
                int(group.loc[group.trial >= 50, "is_optimal"].sum() == 0)
                if len(group) == 100 and group.is_optimal.notna().all()
                else np.nan
            )
        rows.append(record)
    return pd.DataFrame(rows)


def summarize_conditions(trials: pd.DataFrame) -> pd.DataFrame:
    """Equal-block averages plus an explicitly pooled non-greedy denominator.

    Require complete blocks to prevent partial-run bias. Coverage latency is
    averaged over covered blocks only; no sentinel trial is substituted.
    """
    blocks = summarize_blocks(trials)
    if not blocks.complete.all():
        raise ValueError("Condition summaries require complete blocks")
    keys = KEYS[:-1]
    result = blocks.groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    counts = (
        blocks.groupby(keys, sort=False)
        .agg(
            n_blocks=("block", "size"),
            eligible_total=("n_eligible", "sum"),
            nongreedy_total=("n_non_empirical_greedy", "sum"),
        )
        .reset_index()
    )
    result = result.drop(columns=["block", "complete"], errors="ignore").merge(counts, on=keys)
    result["pooled_non_empirical_greedy_rate"] = (
        result.nongreedy_total / result.eligible_total.replace(0, np.nan)
    )
    return result

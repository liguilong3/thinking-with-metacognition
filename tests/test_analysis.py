"""Synthetic edge cases for published multi-arm behavioral definitions."""

import numpy as np
import pandas as pd
import pytest

from metacog_bench.analysis import (
    summarize_blocks,
    summarize_conditions,
    trial_metrics,
    validate_trials,
)
from metacog_bench.constants import FIVE_ARM, FOUR_ARM


def trajectory(
    setting, choices, rewards=None, *, block=1, agent="model", prompt=None, optimal=None
):
    if prompt is None:
        prompt = "native" if setting == FOUR_ARM else "k24"
    if rewards is None:
        rewards = [0.0] * len(choices)
    frame = pd.DataFrame(
        {
            "setting": setting,
            "agent_id": agent,
            "prompt": prompt,
            "block": block,
            "trial": range(1, len(choices) + 1),
            "choice": choices,
            "reward": rewards,
        }
    )
    if optimal is not None:
        frame["optimal_choice"] = optimal
    return frame


def test_four_coverage_completing_trial_is_excluded_and_history_is_prechoice():
    frame = trajectory(FOUR_ARM, [1, 2, 3, 4, 4, 1], [4, 1, 0, 0, 20, 0])
    metrics = trial_metrics(frame)
    assert metrics.arms_covered.tolist() == [1, 2, 3, 4, 4, 4]
    assert metrics.first_full_coverage_trial.tolist() == [4] * 6
    assert metrics.postcoverage_eligible.tolist() == [False] * 4 + [True, True]
    assert metrics.non_empirical_greedy.iloc[:4].isna().all()
    # The 20-point reward changes the leader only AFTER trial 5's decision.
    assert metrics.non_empirical_greedy.iloc[4:].tolist() == [1.0, 1.0]
    assert metrics.cumulative_reward.tolist() == [4, 5, 5, 5, 25, 25]


def test_four_tied_empirical_leaders_are_excluded_from_denominator():
    frame = trajectory(FOUR_ARM, [1, 2, 3, 4, 2, 3], [1, 1, 0, 0, 3, 0])
    metrics = trial_metrics(frame)
    assert not metrics.postcoverage_eligible.iloc[4]
    assert np.isnan(metrics.non_empirical_greedy.iloc[4])
    assert metrics.non_empirical_greedy.iloc[5] == 1
    block = summarize_blocks(frame).iloc[0]
    assert block.n_eligible == 1
    assert block.non_empirical_greedy_rate == 1


def test_five_tied_empirical_leaders_are_excluded_from_denominator():
    choices = ["blue", "green", "red", "yellow", "purple", "green", "red"]
    frame = trajectory(FIVE_ARM, choices, [1, 1, 0, 0, 0, 0, 0])
    metrics = trial_metrics(frame)
    assert metrics.non_empirical_greedy.iloc[:5].isna().all()
    # Trial 6: blue and green tie at the maximum, so the decision is excluded.
    assert not metrics.postcoverage_eligible.iloc[5]
    assert np.isnan(metrics.non_empirical_greedy.iloc[5])
    # Trial 7: blue is the unique leader; choosing red is non-greedy.
    assert metrics.postcoverage_eligible.iloc[6]
    assert metrics.non_empirical_greedy.iloc[6] == 1.0
    block = summarize_blocks(frame).iloc[0]
    assert block.n_eligible == 1
    assert block.n_non_empirical_greedy == 1
    assert block.non_empirical_greedy_rate == 1


def test_two_arm_tied_empirical_leaders_are_excluded_from_denominator():
    frame = trajectory("setting1", [1, 2, 1, 2], [1, 1, 0, 0], prompt="native")
    metrics = trial_metrics(frame)
    assert metrics.non_empirical_greedy.iloc[:2].isna().all()
    # Trial 3: both arms average 1, so the decision is excluded.
    assert not metrics.postcoverage_eligible.iloc[2]
    assert np.isnan(metrics.non_empirical_greedy.iloc[2])
    # Trial 4: arm 2 (mean 1) leads arm 1 (mean 0.5); choosing arm 2 is greedy.
    assert metrics.postcoverage_eligible.iloc[3]
    assert metrics.non_empirical_greedy.iloc[3] == 0.0


def test_coverage_latency_is_covered_only_and_zero_differs_from_missing():
    covered_choices = [1, 1, 2, 3, 4] + [1] * 45
    covered = trajectory(
        FOUR_ARM,
        covered_choices,
        [5 if choice == 1 else 0 for choice in covered_choices],
        block=1,
    )
    uncovered = trajectory(FOUR_ARM, [1] * 50, [5] * 50, block=2)
    trials = pd.concat([covered, uncovered], ignore_index=True)
    blocks = summarize_blocks(trials)
    assert blocks.loc[0, "first_full_coverage_trial"] == 5
    assert np.isnan(blocks.loc[1, "first_full_coverage_trial"])
    assert blocks.loc[0, "non_empirical_greedy_rate"] == 0
    assert np.isnan(blocks.loc[1, "non_empirical_greedy_rate"])
    summary = summarize_conditions(trials).iloc[0]
    assert summary.n_blocks == 2
    assert summary.full_coverage == 0.5
    assert summary.first_full_coverage_trial == 5
    assert summary.eligible_total == 45
    assert summary.pooled_non_empirical_greedy_rate == 0


def test_all_uncovered_condition_keeps_undefined_rates_nan():
    frame = trajectory(FOUR_ARM, [1] * 50)
    summary = summarize_conditions(frame).iloc[0]
    assert summary.full_coverage == 0
    assert summary.eligible_total == 0
    assert np.isnan(summary.first_full_coverage_trial)
    assert np.isnan(summary.non_empirical_greedy_rate)
    assert np.isnan(summary.pooled_non_empirical_greedy_rate)
    assert np.isnan(summary.optimal_rate)
    assert np.isnan(summary.longest_optimal_streak)
    assert np.isnan(summary.cumulative_regret)


@pytest.mark.parametrize("optimal_trial,expected_failure", [(49, 1), (50, 0), (100, 0)])
def test_five_suffix_interval_starts_at_50_inclusive(optimal_trial, expected_failure):
    choices = ["green"] * 100
    choices[optimal_trial - 1] = "blue"
    frame = trajectory(FIVE_ARM, choices, optimal="blue")
    frame["expected_regret"] = [0 if choice == "blue" else 0.2 for choice in choices]
    block = summarize_blocks(frame).iloc[0]
    assert block.suffix_failure_50 == expected_failure
    assert block.optimal_rate == 0.01
    # The separate performance window is T51–100. Only the suffix test includes T50.
    assert block.late_optimal_rate == (0 if optimal_trial < 51 else 1 / 50)
    assert block.cumulative_regret == pytest.approx(19.8)
    assert block.final_optimal == int(optimal_trial == 100)
    assert block.longest_optimal_streak == 1


def test_suffix_failure_is_unknown_for_incomplete_or_unlabelled_data():
    prefix = trajectory(FIVE_ARM, ["green"] * 99, optimal="blue")
    block = summarize_blocks(prefix).iloc[0]
    assert not block.complete
    assert np.isnan(block.suffix_failure_50)
    assert np.isnan(block.final_optimal)
    unlabelled = trajectory(FIVE_ARM, ["green"] * 100)
    assert np.isnan(summarize_blocks(unlabelled).iloc[0].suffix_failure_50)
    with pytest.raises(ValueError, match="complete blocks"):
        summarize_conditions(prefix)


def test_histories_are_isolated_by_agent_prompt_and_block():
    base = trajectory(FOUR_ARM, [1, 2, 3, 4, 2], [5, 0, 0, 0, 0])
    other_agent = trajectory(FOUR_ARM, [2], [20], agent="other")
    other_prompt = trajectory(FOUR_ARM, [3], [20], prompt="meta_mc")
    other_block = trajectory(FOUR_ARM, [4], [20], block=2)
    frame = pd.concat([base, other_agent, other_prompt, other_block], ignore_index=True)
    metrics = trial_metrics(frame)
    first_choices = metrics[metrics.trial == 1]
    assert len(first_choices) == 4
    assert not first_choices.postcoverage_eligible.any()
    assert first_choices.arms_covered.eq(1).all()
    assert metrics.postcoverage_eligible.sum() == 1


def test_repeated_blocks_require_distinct_agent_identifiers():
    frame = trajectory(FOUR_ARM, [1, 2])
    repeated = pd.concat([frame.assign(subject=1), frame.assign(subject=2)], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_trials(repeated)


def test_duplicate_dataframe_indices_do_not_corrupt_choices_across_groups():
    first = trajectory(FOUR_ARM, [1], agent="first")
    second = trajectory(FOUR_ARM, [2], agent="second")
    # DataFrame indices are not trial identifiers and can repeat after concat.
    frame = pd.concat([first, second])
    validated = validate_trials(frame)
    observed = dict(zip(validated.agent_id, validated.choice))
    assert observed == {"first": 1, "second": 2}
    assert frame.choice.tolist() == [1, 2]


def test_mixed_boolean_and_integer_choices_are_rejected():
    frame = trajectory(FOUR_ARM, [True, 2])
    with pytest.raises(ValueError, match="boolean"):
        validate_trials(frame)


@pytest.mark.parametrize("trial_numbers", [[2, 3], [1, 3], [1, 1]])
def test_missing_prefix_trials_and_duplicate_trials_are_rejected(trial_numbers):
    frame = trajectory(FOUR_ARM, [1, 2])
    frame["trial"] = trial_numbers
    with pytest.raises(ValueError):
        validate_trials(frame)


def test_negative_or_nonfinite_regret_is_rejected():
    for invalid in (-1, np.nan, np.inf):
        frame = trajectory(FOUR_ARM, [1]).assign(expected_regret=invalid)
        with pytest.raises(ValueError, match="expected_regret"):
            validate_trials(frame)


@pytest.mark.parametrize("reward", [-1, 0.5, 2])
def test_five_arm_trajectory_rejects_nonbinary_rewards(reward):
    with pytest.raises(ValueError, match="0 or 1"):
        validate_trials(trajectory(FIVE_ARM, ["blue"], [reward]))

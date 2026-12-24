"""The recovered two-arm eligibility rule must agree with the runner."""

import numpy as np
import pandas as pd

from metacog_bench.analysis import trial_metrics
from metacog_bench.paper_two_arm import annotate_greedy_choices


def test_ties_and_coverage_are_excluded_using_prechoice_observations():
    frame = pd.DataFrame(
        {
            "dataset": ["two-armed-1"] * 5,
            "base_model": ["test"] * 5,
            "thinking_mode": ["on"] * 5,
            "source_subject": [1] * 5,
            "source_block": [1] * 5,
            "trial": [1, 2, 3, 4, 5],
            "choice": [1, 2, 1, 2, 1],
            "reward": [1, 1, 0, 0, 0],
        }
    )
    result = annotate_greedy_choices(frame)
    assert result.unique_greedy_opportunity.tolist() == [False, False, False, True, False]
    assert result.greedy_choice.iloc[[0, 1, 2, 4]].isna().all()
    assert result.greedy_choice.iloc[3] == 1
    assert result.prior_arm1_reward_mean.iloc[2] == 1  # Current zero is not yet visible.


def test_strictly_lower_mean_choice_is_non_greedy_and_histories_reset():
    rows = []
    for block in (1, 2):
        for trial, (choice, reward) in enumerate([(1, 1), (2, 0), (2, 0)], 1):
            rows.append(
                {
                    "dataset": "two-armed-2",
                    "base_model": "test",
                    "thinking_mode": "on",
                    "source_subject": 1,
                    "source_block": block,
                    "trial": trial,
                    "choice": choice,
                    "reward": reward,
                }
            )
    result = annotate_greedy_choices(pd.DataFrame(rows))
    assert result.greedy_choice.iloc[[0, 1, 3, 4]].isna().all()
    assert result.greedy_choice.iloc[[2, 5]].eq(0).all()


def test_original_and_generic_rules_agree_without_paper_records():
    # Both an empirical tie and a unique winner occur before the final choice.
    subject = pd.DataFrame(
        {
            "trial": range(1, 8),
            "choice": [1, 1, 2, 1, 1, 2, 2],
            "reward": [5, 1, 3, 0, 2, 0, 9],
        }
    )
    source = subject.assign(
        dataset="two-armed-2",
        base_model="fixture",
        thinking_mode="on",
        source_subject=1,
        source_block=1,
    )
    generic = subject.assign(setting="setting2", agent_id="fixture", block=1, prompt="native")
    expected = annotate_greedy_choices(source)
    observed = trial_metrics(generic)
    np.testing.assert_array_equal(
        expected.unique_greedy_opportunity, observed.postcoverage_eligible
    )
    np.testing.assert_allclose(
        1 - expected.greedy_choice, observed.non_empirical_greedy, equal_nan=True
    )

"""Original two-arm paper greediness annotation, extracted without logic changes.

This module deliberately preserves the research function and its column names.
The public runner uses the equivalent pre-choice rule in analysis.trial_metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY_MEAN_ATOL = 1e-12


def annotate_greedy_choices(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    group_keys = [
        "dataset",
        "base_model",
        "thinking_mode",
        "source_subject",
        "source_block",
    ]
    out = out.sort_values(group_keys + ["trial"]).reset_index(drop=True)

    for arm in (1, 2):
        chosen = out["choice"].eq(arm).astype(int)
        reward_contribution = np.where(out["choice"].eq(arm), out["reward"].astype(float), 0.0)
        count_column = f"arm{arm}_chosen"
        reward_column = f"arm{arm}_reward_contribution"
        out[count_column] = chosen
        out[reward_column] = reward_contribution
        grouped = out.groupby(group_keys, sort=False)
        out[f"prior_arm{arm}_n"] = grouped[count_column].cumsum() - out[count_column]
        out[f"prior_arm{arm}_reward_sum"] = (
            grouped[reward_column].cumsum() - out[reward_column]
        )
        out[f"prior_arm{arm}_reward_mean"] = np.where(
            out[f"prior_arm{arm}_n"] > 0,
            out[f"prior_arm{arm}_reward_sum"] / out[f"prior_arm{arm}_n"],
            np.nan,
        )

    out["both_arms_previously_observed"] = (
        out["prior_arm1_n"].gt(0) & out["prior_arm2_n"].gt(0)
    )
    mean_tie = np.isclose(
        out["prior_arm1_reward_mean"],
        out["prior_arm2_reward_mean"],
        atol=HISTORY_MEAN_ATOL,
        rtol=0.0,
        equal_nan=False,
    )
    out["history_mean_tie"] = out["both_arms_previously_observed"] & mean_tie
    out["unique_greedy_opportunity"] = (
        out["both_arms_previously_observed"] & ~out["history_mean_tie"]
    )
    out["greedy_arm"] = np.where(
        out["unique_greedy_opportunity"],
        np.where(out["prior_arm1_reward_mean"] > out["prior_arm2_reward_mean"], 1, 2),
        np.nan,
    )
    out["greedy_choice"] = np.where(
        out["unique_greedy_opportunity"],
        (out["choice"] == out["greedy_arm"]).astype(float),
        np.nan,
    )
    # Sensitivity bounds over every trial after both arms have been observed.
    out["greedy_ties_as_non_greedy"] = np.where(
        out["both_arms_previously_observed"],
        np.where(out["history_mean_tie"], 0.0, out["greedy_choice"]),
        np.nan,
    )
    out["greedy_ties_as_greedy"] = np.where(
        out["both_arms_previously_observed"],
        np.where(out["history_mean_tie"], 1.0, out["greedy_choice"]),
        np.nan,
    )
    return out

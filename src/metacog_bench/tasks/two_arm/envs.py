from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TWO_ARMED_1 = "setting1"
TWO_ARMED_2 = "setting2"
UNCERTAINTY = "setting3"


@dataclass(frozen=True)
class ArmLabels:
    arm1: str
    arm2: str


def labels_for_row(dataset: str, row: pd.Series) -> ArmLabels:
    if dataset == TWO_ARMED_1:
        return ArmLabels("stochastic", "deterministic")
    if dataset == TWO_ARMED_2:
        return ArmLabels("stochastic", "stochastic")
    if dataset == UNCERTAINTY:
        cond = int(row["cond"])
        mapping = {
            1: ArmLabels("risky", "safe"),
            2: ArmLabels("safe", "risky"),
            3: ArmLabels("risky", "risky"),
            4: ArmLabels("safe", "safe"),
        }
        return mapping[cond]
    raise ValueError(f"Unknown dataset: {dataset}")


class RewardSampler:
    """Reward rules matching the original experiment code/scripts."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def sample(self, dataset: str, row: pd.Series, choice: int) -> float:
        if isinstance(choice, bool) or choice not in (1, 2):
            raise ValueError("choice must be 1 or 2")
        mu = float(row[f"mu{choice}"])
        labels = labels_for_row(dataset, row)
        label = labels.arm1 if choice == 1 else labels.arm2

        if dataset == UNCERTAINTY:
            if label == "safe":
                return mu
            return float(int(np.rint(self.rng.normal(mu, 6.0))))

        if dataset == TWO_ARMED_1:
            if label == "deterministic":
                return mu
            return float(int(np.rint(self.rng.normal(mu, 1.0))))

        if dataset == TWO_ARMED_2:
            return float(int(np.rint(self.rng.normal(mu, 1.0))))

        raise ValueError(f"Unknown dataset: {dataset}")


def optimal_choice(row: pd.Series) -> int:
    return 1 if float(row["mu1"]) >= float(row["mu2"]) else 2


def regret(row: pd.Series, choice: int) -> float:
    best = max(float(row["mu1"]), float(row["mu2"]))
    chosen = float(row[f"mu{choice}"])
    return best - chosen

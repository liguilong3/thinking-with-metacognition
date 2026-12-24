from __future__ import annotations

from collections.abc import Iterable, Sequence

from .design import ARMS


def suffix_failure(
    choices: Sequence[str],
    optimal_arm: str,
    t: int,
) -> int:
    """Return 1 iff the optimal arm is absent from one-based rounds [t, T]."""
    if t < 1 or t > len(choices):
        raise ValueError("t must be within the observed trajectory")
    return int(all(choice != optimal_arm for choice in choices[t - 1 :]))


def suffix_failure_frequency(
    trajectories: Iterable[Sequence[str]],
    optimal_arm: str,
    t: int,
) -> float:
    values = [suffix_failure(choices, optimal_arm, t) for choices in trajectories]
    if not values:
        raise ValueError("At least one trajectory is required")
    return sum(values) / len(values)


def scaled_min_fraction(choices: Sequence[str]) -> float:
    """K * minimum final arm-selection fraction (paper's uniform-like proxy)."""
    if not choices:
        raise ValueError("At least one choice is required")
    counts = {arm: 0 for arm in ARMS}
    for choice in choices:
        if choice not in counts:
            raise ValueError(f"Unknown arm: {choice}")
        counts[choice] += 1
    return len(ARMS) * min(counts.values()) / len(choices)


def empirical_winners(
    counts: dict[str, int],
    reward_sums: dict[str, float],
) -> tuple[str, ...]:
    observed = [arm for arm in ARMS if counts[arm] > 0]
    if not observed:
        return ()
    means = {arm: reward_sums[arm] / counts[arm] for arm in observed}
    best = max(means.values())
    return tuple(arm for arm in observed if abs(means[arm] - best) <= 1e-12)

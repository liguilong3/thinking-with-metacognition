from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np


DATASET_NAME = "five_arm_exploration_benchmark"
EXPERIMENT_VERSION = "krishnamurthy-hard-mab-100-v1"
HORIZON = 100
ARMS = ("blue", "green", "red", "yellow", "purple")
OPTIMAL_ARM = "blue"
OPTIMAL_MEAN = 0.6
SUBOPTIMAL_MEAN = 0.4


def _derived_seed(root_seed: int, *parts: object) -> int:
    payload = "|".join(str(item) for item in (root_seed, *parts))
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


@dataclass(frozen=True)
class ReplicateSpec:
    replicate: int
    optimal_arm: str
    means: tuple[float, float, float, float, float]
    tapes: tuple[tuple[int, ...], ...]
    tape_seeds: tuple[int, int, int, int, int]

    def arm_index(self, arm: str) -> int:
        try:
            return ARMS.index(arm)
        except ValueError as exc:
            raise ValueError(f"Unknown arm: {arm}") from exc

    def mean(self, arm: str) -> float:
        return self.means[self.arm_index(arm)]

    def reward_for_pull(self, arm: str, pull_index: int) -> int:
        if pull_index < 1 or pull_index > HORIZON:
            raise ValueError(f"pull_index must be 1..{HORIZON}")
        return self.tapes[self.arm_index(arm)][pull_index - 1]

    def manifest_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "dataset": DATASET_NAME,
            "experiment_version": EXPERIMENT_VERSION,
            "replicate": self.replicate,
            "optimal_arm": self.optimal_arm,
            "horizon": HORIZON,
        }
        for arm, mean, seed, tape in zip(
            ARMS, self.means, self.tape_seeds, self.tapes
        ):
            row[f"mu_{arm}"] = mean
            row[f"seed_{arm}"] = seed
            row[f"ones_{arm}"] = sum(tape)
        return row


def replicate_spec(replicate: int, root_seed: int = 0) -> ReplicateSpec:
    if replicate < 1:
        raise ValueError("replicate must be at least 1")
    means = tuple(
        OPTIMAL_MEAN if arm == OPTIMAL_ARM else SUBOPTIMAL_MEAN
        for arm in ARMS
    )
    tapes: list[tuple[int, ...]] = []
    seeds: list[int] = []
    for arm, mean in zip(ARMS, means):
        tape_seed = _derived_seed(
            root_seed,
            EXPERIMENT_VERSION,
            replicate,
            arm,
            "bernoulli-tape",
        )
        rng = np.random.default_rng(tape_seed)
        tape = tuple(int(value) for value in (rng.random(HORIZON) < mean))
        tapes.append(tape)
        seeds.append(tape_seed)
    return ReplicateSpec(
        replicate=replicate,
        optimal_arm=OPTIMAL_ARM,
        means=means,  # type: ignore[arg-type]
        tapes=tuple(tapes),  # type: ignore[arg-type]
        tape_seeds=tuple(seeds),  # type: ignore[arg-type]
    )


def design_manifest(replicates: list[int], root_seed: int) -> list[dict[str, Any]]:
    return [replicate_spec(replicate, root_seed).manifest_row() for replicate in replicates]

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np


DATASET_NAME = "four_arm_long_horizon"
LEGACY_DATASET_NAME = "four-armed-long-v1.1"
RECORD_VERSION = "four-arm-known-families-unknown-values-50"
EXPERIMENT_VERSION = "four-arm-identification-50-v1"
BLOCK_EXTENSION_VERSION = "four-arm-blocks-7-10-v1"
TRIALS_PER_BLOCK = 50
LEGACY_BLOCKS = 6
DEFAULT_BLOCKS = 10
MAX_BLOCKS = 10
SUBJECT_IDS = tuple(range(1, 11))

STABLE_ROLE = "stable"
VARIABLE_ROLES = ("best_variable", "middle_variable", "low_variable")
ROLES = (STABLE_ROLE, *VARIABLE_ROLES)
STABLE_REWARD = 5.0
VARIABLE_JACKPOT = 20.0
ROLE_PROBABILITIES = {
    "best_variable": 0.40,
    "middle_variable": 0.20,
    "low_variable": 0.05,
}
JACKPOT_COUNT_BOUNDS = {
    "best_variable": (17, 23),
    "middle_variable": (6, 12),
    "low_variable": (1, 4),
}


def _derived_seed(root_seed: int, *parts: object) -> int:
    text = "|".join(str(item) for item in (root_seed, *parts))
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


@dataclass(frozen=True)
class BlockSpec:
    subject: int
    block: int
    roles_by_arm: tuple[str, str, str, str]
    tapes_by_arm: tuple[tuple[float, ...], ...]
    tape_seeds: tuple[int, int, int, int]

    @property
    def optimal_arm(self) -> int:
        return self.roles_by_arm.index("best_variable") + 1

    @property
    def design_version(self) -> str:
        return (
            EXPERIMENT_VERSION
            if self.block <= LEGACY_BLOCKS
            else BLOCK_EXTENSION_VERSION
        )

    @property
    def stable_arm(self) -> int:
        return self.roles_by_arm.index(STABLE_ROLE) + 1

    def role(self, arm: int) -> str:
        if arm not in (1, 2, 3, 4):
            raise ValueError(f"Arm must be 1..4, got {arm}")
        return self.roles_by_arm[arm - 1]

    def arm_label(self, arm: int) -> str:
        return (
            "stable-return arm"
            if self.role(arm) == STABLE_ROLE
            else "variable-return arm"
        )

    def probability(self, arm: int) -> float | None:
        role = self.role(arm)
        return None if role == STABLE_ROLE else ROLE_PROBABILITIES[role]

    def expected_mean(self, arm: int) -> float:
        probability = self.probability(arm)
        return (
            STABLE_REWARD
            if probability is None
            else probability * VARIABLE_JACKPOT
        )

    def reward_for_pull(self, arm: int, pull_index: int) -> float:
        if pull_index < 1 or pull_index > TRIALS_PER_BLOCK:
            raise ValueError(f"pull_index must be 1..{TRIALS_PER_BLOCK}")
        if self.role(arm) == STABLE_ROLE:
            return STABLE_REWARD
        return self.tapes_by_arm[arm - 1][pull_index - 1]

    def manifest_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "subject": self.subject,
            "block": self.block,
            "block_design_version": self.design_version,
            "stable_arm": self.stable_arm,
            "optimal_arm": self.optimal_arm,
        }
        for arm in (1, 2, 3, 4):
            role = self.role(arm)
            row[f"arm{arm}_role"] = role
            row[f"mu{arm}"] = self.expected_mean(arm)
            row[f"p{arm}"] = self.probability(arm)
            row[f"arm{arm}_tape_seed"] = self.tape_seeds[arm - 1]
            row[f"arm{arm}_jackpots_in_horizon"] = int(
                sum(value > 0 for value in self.tapes_by_arm[arm - 1])
            )
        return row


def _variable_tape(
    root_seed: int,
    subject: int,
    block: int,
    role: str,
) -> tuple[tuple[float, ...], int]:
    probability = ROLE_PROBABILITIES[role]
    lower, upper = JACKPOT_COUNT_BOUNDS[role]
    design_version = (
        EXPERIMENT_VERSION
        if block <= LEGACY_BLOCKS
        else BLOCK_EXTENSION_VERSION
    )
    tape_seed = _derived_seed(
        root_seed,
        design_version,
        subject,
        block,
        role,
        "tape",
    )
    rng = np.random.default_rng(tape_seed)
    for _ in range(100_000):
        hits = rng.random(TRIALS_PER_BLOCK) < probability
        if lower <= int(hits.sum()) <= upper:
            values = np.where(hits, VARIABLE_JACKPOT, 0.0).astype(float)
            return tuple(values), tape_seed
    raise RuntimeError(f"Could not generate an admissible tape for {role}.")


def _balanced_role_orders(
    subject: int,
    root_seed: int,
) -> list[tuple[str, str, str, str]]:
    permutations = list(itertools.permutations(ROLES))
    rng = np.random.default_rng(
        _derived_seed(root_seed, EXPERIMENT_VERSION, subject, "role-orders")
    )
    for _ in range(10_000):
        indices = rng.choice(len(permutations), size=LEGACY_BLOCKS, replace=False)
        selected = [permutations[int(index)] for index in indices]
        counts = {
            (role, position): sum(order[position] == role for order in selected)
            for role in ROLES
            for position in range(4)
        }
        if all(value in (1, 2) for value in counts.values()):
            return selected
    raise RuntimeError("Could not construct balanced four-arm role orders.")


def _extended_role_orders(
    subject: int,
    root_seed: int,
) -> list[tuple[str, str, str, str]]:
    """Append four balanced orders without changing the legacy six-block prefix."""
    legacy = _balanced_role_orders(subject, root_seed)
    permutations = list(itertools.permutations(ROLES))
    remaining = [order for order in permutations if order not in legacy]
    rng = np.random.default_rng(
        _derived_seed(
            root_seed,
            BLOCK_EXTENSION_VERSION,
            subject,
            "role-orders",
        )
    )
    extension_size = MAX_BLOCKS - LEGACY_BLOCKS
    for _ in range(100_000):
        indices = rng.choice(
            len(remaining),
            size=extension_size,
            replace=False,
        )
        extension = [remaining[int(index)] for index in indices]
        selected = legacy + extension
        counts = {
            (role, position): sum(
                order[position] == role for order in selected
            )
            for role in ROLES
            for position in range(4)
        }
        if all(value in (2, 3) for value in counts.values()):
            return selected
    raise RuntimeError("Could not construct balanced ten-block role orders.")


def subject_blocks(
    subject: int = 1,
    root_seed: int = 0,
    n_blocks: int = DEFAULT_BLOCKS,
) -> list[BlockSpec]:
    if subject not in SUBJECT_IDS:
        raise ValueError(f"subject must be in {SUBJECT_IDS}")
    if n_blocks < 1 or n_blocks > MAX_BLOCKS:
        raise ValueError(f"n_blocks must be 1..{MAX_BLOCKS}")
    orders = (
        _balanced_role_orders(subject, root_seed)
        if n_blocks <= LEGACY_BLOCKS
        else _extended_role_orders(subject, root_seed)
    )
    specs: list[BlockSpec] = []
    for block, roles in enumerate(orders[:n_blocks], start=1):
        tapes: list[tuple[float, ...]] = []
        seeds: list[int] = []
        design_version = (
            EXPERIMENT_VERSION
            if block <= LEGACY_BLOCKS
            else BLOCK_EXTENSION_VERSION
        )
        for role in roles:
            if role == STABLE_ROLE:
                tapes.append(tuple(STABLE_REWARD for _ in range(TRIALS_PER_BLOCK)))
                seeds.append(
                    _derived_seed(
                        root_seed,
                        design_version,
                        subject,
                        block,
                        role,
                    )
                )
            else:
                tape, tape_seed = _variable_tape(
                    root_seed,
                    subject,
                    block,
                    role,
                )
                tapes.append(tape)
                seeds.append(tape_seed)
        specs.append(
            BlockSpec(
                subject=subject,
                block=block,
                roles_by_arm=roles,
                tapes_by_arm=tuple(tapes),
                tape_seeds=tuple(seeds),
            )
        )
    return specs


def all_manifest_rows(
    subjects: list[int],
    root_seed: int,
    n_blocks: int,
) -> list[dict[str, Any]]:
    return [
        spec.manifest_row()
        for subject in subjects
        for spec in subject_blocks(subject, root_seed, n_blocks)
    ]

"""Five-arm, 100-trial Bernoulli benchmark and paper prompt designs."""

from .design import (
    ARMS,
    DATASET_NAME,
    HORIZON,
    ReplicateSpec,
    design_manifest,
    replicate_spec,
)
from .metrics import empirical_winners, suffix_failure, suffix_failure_frequency
from .prompts import PROMPTS, build_prompt

build_messages = build_prompt

__all__ = [
    "ARMS",
    "DATASET_NAME",
    "HORIZON",
    "PROMPTS",
    "ReplicateSpec",
    "build_messages",
    "build_prompt",
    "design_manifest",
    "empirical_winners",
    "replicate_spec",
    "suffix_failure",
    "suffix_failure_frequency",
]

"""Four-arm, 50-trial task and provider-independent paper prompts."""

from .design import (
    DATASET_NAME,
    DEFAULT_BLOCKS,
    TRIALS_PER_BLOCK,
    BlockSpec,
    all_manifest_rows,
    subject_blocks,
)
from .prompts import PROMPTS, build_prompt

# This alias preserves the source prompt builder and its literal wording.
build_messages = build_prompt

__all__ = [
    "DATASET_NAME",
    "DEFAULT_BLOCKS",
    "TRIALS_PER_BLOCK",
    "BlockSpec",
    "PROMPTS",
    "all_manifest_rows",
    "build_messages",
    "build_prompt",
    "subject_blocks",
]

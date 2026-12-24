"""Block configurations only. No participant choices or rewards."""

from importlib.resources import files

import numpy as np
import pandas as pd

from ...constants import TWO_ARM_SETTINGS


def normalize_templates(templates: pd.DataFrame, setting: str) -> pd.DataFrame:
    """Return one checked row per subject/block, ignoring source choice/reward.

    Accept block-level templates or complete 10-trial source templates. The
    public runner always generates its own ten choices and rewards per block.
    """
    if setting not in TWO_ARM_SETTINGS:
        raise ValueError("Templates are only used for setting1/setting2/setting3")
    required = ["subject", "block", "mu1", "mu2"]
    if setting == "setting3":
        required.append("cond")
    missing = set(required) - set(templates.columns)
    if missing or templates.empty:
        raise ValueError(f"Nonempty templates require columns: {required}")
    cols = required + (["trial"] if "trial" in templates else [])
    frame = templates[cols].copy()
    if frame.isna().any().any():
        raise ValueError("Template fields cannot be missing")
    for column in cols:
        if frame[column].map(lambda x: isinstance(x, (bool, np.bool_))).any():
            raise ValueError(f"Template {column} cannot contain booleans")
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"Template {column} must be finite")
    for column in ["subject", "block"] + (["cond"] if setting == "setting3" else []):
        if not (frame[column] == np.floor(frame[column])).all() or (frame[column] < 1).any():
            raise ValueError(f"Template {column} must be a positive integer")
        frame[column] = frame[column].astype(int)
    if setting == "setting3" and not frame.cond.isin([1, 2, 3, 4]).all():
        raise ValueError("cond must be 1=RS, 2=SR, 3=RR, or 4=SS")
    if setting == "setting1" and not (frame.mu2 == 0).all():
        raise ValueError("The setting1 paper preset requires deterministic mu2=0")
    for _, group in frame.groupby(["subject", "block"], sort=False):
        if (group[required].nunique() != 1).any():
            raise ValueError("Means and arm types must be constant within each block")
        if "trial" in frame:
            if sorted(group.trial.tolist()) != list(range(1, 11)):
                raise ValueError("Per-trial templates must contain exactly trials 1..10 per block")
        elif len(group) != 1:
            raise ValueError("Duplicate block-level templates")
    return frame[required].drop_duplicates().sort_values(["subject", "block"]).reset_index(drop=True)


def load_templates(setting: str) -> pd.DataFrame:
    """Read only the experimental design, never a sequence of actions."""
    if setting not in TWO_ARM_SETTINGS:
        raise ValueError("Schedules are available for setting1, setting2 and setting3")
    resource = files(__package__).joinpath("schedules").joinpath(f"{setting}.csv")
    with resource.open("rb") as source:
        return pd.read_csv(source)

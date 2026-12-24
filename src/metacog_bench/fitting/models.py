"""Offline, human-referenced cognitive choice models for the two-arm settings.

Adapted from the experiment's ``metacog_bandit/models.py``. The observer is
fixed; human observations define shared predictor scaling, not its parameters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .kalman import kalman_2018, kalman_uncertainty_2019
from .probit import fit_probit_bounded

GROUP_COLUMNS = ["setting", "agent_id", "prompt"]
PREDICTORS = ("V", "RU", "VTU")
PRIMARY_MODELS = {"setting1": "Hybrid", "setting2": "Hybrid", "setting3": "VTURU"}
MODEL_PREDICTORS = {"Hybrid": ("VTU", "RU"), "VTURU": ("V", "RU", "VTU")}
REFERENCE_VERSION = "human-feature-reference-v1"


def _validate_trials(trials: pd.DataFrame) -> pd.DataFrame:
    required = {*GROUP_COLUMNS, "block", "trial", "choice", "reward"}
    missing = required - set(trials.columns)
    if missing:
        raise ValueError(f"Missing trial columns: {', '.join(sorted(missing))}")
    if trials.empty:
        raise ValueError("At least one trial is required.")
    out = trials.copy().reset_index(drop=True)
    for column in GROUP_COLUMNS:
        if out[column].isna().any():
            raise ValueError(f"{column} must not contain missing values.")
        out[column] = out[column].astype(str)
        if out[column].str.strip().eq("").any():
            raise ValueError(f"{column} must not be blank.")
    unknown = set(out["setting"]) - set(PRIMARY_MODELS)
    if unknown:
        raise ValueError("Cognitive fitting supports only setting1, setting2, and setting3.")
    for column in ["block", "trial", "choice"]:
        if out[column].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{column} must contain integers, not booleans.")
        values = pd.to_numeric(out[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{column} must contain finite integers.")
        out[column] = values.astype(int)
    if (out["block"] < 1).any() or not out["trial"].between(1, 10).all():
        raise ValueError("Blocks must be positive; two-arm trial indices must be in 1..10.")
    if not out["choice"].isin([1, 2]).all():
        raise ValueError("Two-arm choices must be 1 or 2.")
    if out["reward"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Rewards must be numeric, not booleans.")
    out["reward"] = pd.to_numeric(out["reward"], errors="coerce")
    if not np.isfinite(out["reward"].to_numpy(dtype=float)).all():
        raise ValueError("Rewards must be finite; missing outcomes cannot update the observer.")
    if out.duplicated([*GROUP_COLUMNS, "block", "trial"]).any():
        raise ValueError("Duplicate trial keys within a setting/agent/prompt/block.")
    setting3 = out["setting"].eq("setting3")
    if setting3.any():
        if "cond" not in out:
            raise ValueError("setting3 requires cond: 1=RS, 2=SR, 3=RR, 4=SS.")
        if out.loc[setting3, "cond"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError("setting3 cond must contain integers, not booleans.")
        cond = pd.to_numeric(out.loc[setting3, "cond"], errors="coerce")
        if not cond.isin([1, 2, 3, 4]).all():
            raise ValueError("setting3 cond must be one of 1, 2, 3, 4.")
        out.loc[setting3, "cond"] = cond.astype(int)
        counts = out.loc[setting3].groupby([*GROUP_COLUMNS, "block"])["cond"].nunique()
        if (counts != 1).any():
            raise ValueError("setting3 cond must remain constant within each block.")
    return out.sort_values([*GROUP_COLUMNS, "block", "trial"]).reset_index(drop=True)


def build_features(trials: pd.DataFrame) -> pd.DataFrame:
    """Return raw pre-choice beliefs and features, sorted by participant/block/trial.

    Histories are independent for every setting/agent/prompt and reset at each
    block. Missing trial numbers are allowed (e.g., after human RT filtering),
    but only the supplied observations update the observer.
    """
    validated = _validate_trials(trials)
    frames = []
    for (setting, _, _), group in validated.groupby(GROUP_COLUMNS, sort=False):
        if setting == "setting3":
            latents = kalman_uncertainty_2019(group)
        else:
            prior = (10.0, 0.0) if setting == "setting1" else (100.0, 100.0)
            latents = kalman_2018(group, (10.0, *prior))
        out = group.copy()
        out[["m1", "m2", "s1", "s2"]] = latents[["m1", "m2", "s1", "s2"]]
        out["V"] = out["m1"] - out["m2"]
        out["RU"] = np.sqrt(out["s1"].clip(lower=0)) - np.sqrt(out["s2"].clip(lower=0))
        out["TU"] = np.sqrt((out["s1"] + out["s2"]).clip(lower=0))
        out["VTU"] = out["V"] / out["TU"].replace(0, np.nan)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def _filter_human_trials(trials: pd.DataFrame) -> pd.DataFrame:
    out = _validate_trials(trials)
    two = out["setting"].isin(["setting1", "setting2"])
    keep = pd.Series(True, index=out.index)
    if two.any():
        if "RT" not in out:
            raise ValueError("Paper filtering for setting1/2 requires RT in milliseconds.")
        rt = pd.to_numeric(out.loc[two, "RT"], errors="coerce")
        if not np.isfinite(rt.to_numpy(dtype=float)).all() or (rt < 0).any():
            raise ValueError("RT must contain finite, nonnegative milliseconds.")
        keep.loc[two] = rt < 20000
    three = out["setting"].eq("setting3")
    if three.any():
        for column in ["mu1", "mu2"]:
            if column not in out:
                raise ValueError("Paper filtering for setting3 requires mu1 and mu2.")
            values = pd.to_numeric(out.loc[three, column], errors="coerce")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"{column} must be finite for setting3 human filtering.")
            out.loc[three, column] = values
        subset = out.loc[three].copy()
        best = np.where(subset["mu1"] >= subset["mu2"], 1, 2)
        subset["correct"] = subset["choice"].to_numpy() == best
        accuracy = subset.groupby(["setting", "agent_id"])["correct"].transform("mean")
        keep.loc[three] = accuracy >= 0.55
    filtered = out.loc[keep].copy()
    if filtered.empty:
        raise ValueError("No human observations remain after paper filters.")
    return filtered


def calibrate_reference(human_trials: pd.DataFrame, *, apply_paper_filters: bool = False) -> dict:
    """Build a JSON-serializable shared human standardizer, with no raw records.

    The caller explicitly supplies human data; this function cannot certify
    provenance. Do not pass LLM data when making paper-comparable coefficients.
    """
    source = _filter_human_trials(human_trials) if apply_paper_filters else human_trials
    features = build_features(source)
    settings = {}
    for setting, group in features.groupby("setting", sort=False):
        stats = {}
        for column in PREDICTORS:
            values = group[column].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                raise ValueError(f"No finite human reference values for {setting}/{column}.")
            mean, std = float(np.mean(values)), float(np.std(values, ddof=0))
            constant = bool(std < 1e-12)
            stats[column] = {
                "mean": mean,
                "std": std,
                "safe_std": 1.0 if constant else std,
                "n": len(values),
                "constant": constant,
            }
        settings[str(setting)] = {"n_trials": len(group), "predictors": stats}
    return {
        "version": REFERENCE_VERSION,
        "source": "human",
        "ddof": 0,
        "paper_filters_applied": bool(apply_paper_filters),
        "settings": settings,
    }


def standardize_features(features: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Apply an existing human standardizer; never estimate it from model data."""
    if not isinstance(reference, dict) or reference.get("version") != REFERENCE_VERSION:
        raise ValueError("A reference from calibrate_reference is required.")
    if reference.get("source") != "human" or reference.get("ddof") != 0:
        raise ValueError("Expected a human reference with population standard deviations (ddof=0).")
    out = features.copy()
    for setting in out["setting"].unique():
        try:
            stats = reference["settings"][setting]["predictors"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing human reference for {setting}.") from exc
        mask = out["setting"].eq(setting)
        for column in PREDICTORS:
            try:
                entry = stats[column]
                mean, std, safe_std = (
                    float(entry["mean"]),
                    float(entry["std"]),
                    float(entry["safe_std"]),
                )
                count = int(entry["n"])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Malformed human reference for {setting}/{column}.") from exc
            if (
                not np.isfinite([mean, std, safe_std]).all()
                or std < 0
                or safe_std <= 0
                or count < 1
            ):
                raise ValueError(f"Invalid human reference for {setting}/{column}.")
            expected_scale = 1.0 if std < 1e-12 else std
            if not np.isclose(safe_std, expected_scale, rtol=1e-12, atol=0):
                raise ValueError(f"Inconsistent scale for {setting}/{column}.")
            out.loc[mask, column] = (out.loc[mask, column] - mean) / safe_std
    return out


def fit_trials(trials: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Fit each primary model separately per setting/agent/prompt.

    Returns one row per coefficient, with shared fit diagnostics repeated.
    Bounds are [-10, 10], no intercept or ridge is fitted. Undefined fits yield
    NaN coefficients, never zeros. Four-/five-arm tasks are not supported.
    """
    features = standardize_features(build_features(trials), reference)
    return _fit_features(features)


def _fit_features(features: pd.DataFrame) -> pd.DataFrame:
    """Fit already standardized predictors, preserving the original estimator."""
    rows = []
    for (setting, agent_id, prompt), group in features.groupby(GROUP_COLUMNS, sort=False):
        model = PRIMARY_MODELS[setting]
        columns = MODEL_PREDICTORS[model]
        x = group[list(columns)].to_numpy(dtype=float)
        y = (group["choice"].to_numpy() == 1).astype(float)
        valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
        result = fit_probit_bounded(x, y, beta_bound=10.0, ridge=0.0)
        if not valid.any():
            status = "no_valid_trials"
        elif np.unique(y[valid]).size < 2:
            status = "constant_choices"
        elif np.linalg.matrix_rank(x[valid]) < len(columns):
            status = "rank_deficient"
        else:
            status = "ok" if result.converged else "not_converged"
        for column, beta in zip(columns, result.beta):
            rows.append(
                {
                    "setting": setting,
                    "agent_id": agent_id,
                    "prompt": prompt,
                    "model": model,
                    "feature": column,
                    "beta": float(beta),
                    "n_trials": len(group),
                    "n_valid": int(valid.sum()),
                    "loglike": result.loglike,
                    "bic": result.bic,
                    "converged": result.converged,
                    "iterations": result.iterations,
                    "hit_bound": result.hit_bound,
                    "beta_bound": 10.0,
                    "status": status,
                }
            )
    return pd.DataFrame(rows)

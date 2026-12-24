"""Participant fits and trial-position contributions for a single two-arm run."""

import numpy as np
import pandas as pd

from .models import (
    PREDICTORS,
    _fit_features,
    build_features,
    standardize_features,
)


def _within_run(features):
    """Construct a common exploratory scale over all conditions in this run."""
    scaled = features.copy()
    stats = {}
    for key in PREDICTORS:
        values = features[key].dropna().to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f"No finite scale for {key}")
        mean, std = float(values.mean()), float(values.std(ddof=0))
        scale = std if std >= 1e-12 else 1.0
        scaled[key] = (features[key] - mean) / scale
        stats[key] = {"mean": mean, "std": std, "safe_std": scale, "n": len(values)}
    return scaled, stats


def diagnose(trials: pd.DataFrame, reference: dict | None):
    """Separate a participant's coefficients from time-varying evidence.

    The net value term in Setting 3 is a signed sum before taking magnitude.
    State-dependent shares use the raw-zero baseline and normalize AFTER
    averaging magnitudes over blocks at each trial position.
    """
    if trials.setting.nunique() != 1 or trials.agent_id.nunique() != 1:
        raise ValueError("Diagnose one participant and one setting at a time")
    task = trials.setting.iloc[0]
    raw = build_features(trials)
    if reference is None:
        scaled, stats = _within_run(raw)
        source = "within_run"
    else:
        scaled = standardize_features(raw, reference)
        stats = reference["settings"][task]["predictors"]
        source = "human_reference"
    fits = _fit_features(scaled)
    fits["scale"] = source
    curves = []
    for prompt, part in scaled.groupby("prompt", sort=False):
        fit = fits[fits.prompt == prompt]
        beta = fit.set_index("feature").beta
        # Do not interpret unidentifiable coefficients or failed optimization.
        usable = fit.status.eq("ok").all()
        terms = {}
        for feature in beta.index:
            coefficient = beta[feature] if usable else np.nan
            terms[feature] = coefficient * part[feature]
            terms["state_" + feature] = (
                coefficient * raw.loc[part.index, feature] / stats[feature]["safe_std"]
            )
        frame = part[["trial"]].copy()
        for prefix in ("", "state_"):
            value = terms[prefix + "VTU"]
            if "V" in beta.index:
                value = value + terms[prefix + "V"]
            frame[prefix + "value_abs"] = value.abs()
            frame[prefix + "ru_abs"] = terms[prefix + "RU"].abs()
        frame["more_uncertain_choice"] = (
            (
                ((part.choice == 1) & (raw.loc[part.index, "RU"] > 0))
                | ((part.choice == 2) & (raw.loc[part.index, "RU"] < 0))
            )
            .astype(float)
            .where(raw.loc[part.index, "RU"].abs() > 1e-12)
        )
        curve = frame.groupby("trial").mean()
        curve["n_uncertainty_eligible"] = frame.groupby("trial").more_uncertain_choice.count()
        total = curve.state_value_abs + curve.state_ru_abs
        curve["value_share"] = curve.state_value_abs / total.where(total > 0)
        curve["ru_share"] = 1 - curve.value_share
        curve["prompt"] = prompt
        curves.append(curve.reset_index())
    return fits, pd.concat(curves, ignore_index=True), {"source": source, "predictors": stats}

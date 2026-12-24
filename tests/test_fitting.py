"""Synthetic method checks; no experimental or human records are bundled."""

import copy
import json
import math

import numpy as np
import pandas as pd
import pytest

from metacog_bench.fitting import (
    build_features,
    calibrate_reference,
    fit_trials,
    standardize_features,
)
from metacog_bench.fitting.probit import fit_probit_bounded


def trials(setting="setting2", agent="synthetic", prompt="native", blocks=2):
    rows = []
    for block in range(1, blocks + 1):
        for trial in range(1, 11):
            rows.append(
                {
                    "setting": setting,
                    "agent_id": agent,
                    "prompt": prompt,
                    "block": block,
                    "trial": trial,
                    "choice": 1 + (trial % 3 == 0),
                    "reward": float((trial * 3 + block) % 7 - 2),
                    "cond": 1 + (block % 4),
                    "RT": 500,
                    "mu1": 2.0,
                    "mu2": 0.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "setting,prior", [("setting1", (10, 0)), ("setting2", (100, 100)), ("setting3", (100, 100))]
)
def test_prechoice_and_block_reset(setting, prior):
    source = trials(setting)
    observed = build_features(source)
    first = observed[observed.trial == 1]
    assert (first[["m1", "m2"]] == 0).all().all()
    assert (first.s1 == prior[0]).all() and (first.s2 == prior[1]).all()
    modified = source.copy()
    modified.loc[modified.trial == 5, "reward"] = 9999
    changed = build_features(modified)
    np.testing.assert_allclose(
        observed.loc[observed.trial <= 5, ["m1", "m2", "s1", "s2"]],
        changed.loc[changed.trial <= 5, ["m1", "m2", "s1", "s2"]],
    )
    assert not np.allclose(
        observed.loc[observed.trial == 6, "m1"], changed.loc[changed.trial == 6, "m1"]
    )


def test_fixed_observation_variances():
    a = build_features(trials("setting1"))
    assert a.iloc[1].s1 == 5.0
    assert a.iloc[1].m1 == trials("setting1").iloc[0].reward / 2
    b = build_features(trials("setting2"))
    assert b.iloc[1].s1 == pytest.approx(100 * 10 / 110)
    c_source = trials("setting3")
    c_source["cond"] = 1
    c = build_features(c_source)
    assert c.iloc[1].s1 == pytest.approx(100 * 16 / 116)
    c_source["cond"] = 2
    c = build_features(c_source)
    assert c.iloc[1].s1 == pytest.approx(100 * 0.00001 / 100.00001)


def test_prompt_agent_setting_histories_do_not_mix():
    a = trials(prompt="native")
    b = trials(prompt="meta_mc")
    b["reward"] = b.reward + 100
    c = trials(agent="second")
    d = trials(setting="setting1")
    combined = pd.concat([a, b, c, d], ignore_index=True).sample(frac=1, random_state=5)
    features = build_features(combined)
    for source in [a, b, c, d]:
        row = source.iloc[0]
        subset = features[
            (features.setting == row.setting)
            & (features.agent_id == row.agent_id)
            & (features.prompt == row.prompt)
        ]
        pd.testing.assert_frame_equal(
            subset.reset_index(drop=True), build_features(source), check_dtype=False
        )


def test_shared_scaler_does_not_refit_to_llm():
    human = trials(prompt="human")
    reference = calibrate_reference(human)
    frozen = copy.deepcopy(reference)
    json.dumps(reference, allow_nan=False)
    llm = trials()
    llm["reward"] = llm.reward * 20
    raw = build_features(llm)
    standardized = standardize_features(raw, reference)
    for column in ["V", "RU", "VTU"]:
        stats = reference["settings"]["setting2"]["predictors"][column]
        np.testing.assert_allclose(
            standardized[column], (raw[column] - stats["mean"]) / stats["safe_std"]
        )
    assert reference == frozen
    assert abs(standardized.V.mean()) > 1
    with pytest.raises(ValueError, match="reference"):
        fit_trials(llm, None)
    with pytest.raises(ValueError, match="Missing human reference"):
        fit_trials(trials("setting1"), reference)


def test_primary_fit_and_diagnostics():
    source = pd.concat([trials(s) for s in ["setting1", "setting2", "setting3"]], ignore_index=True)
    reference = calibrate_reference(source.assign(prompt="human"))
    result = fit_trials(source, reference)
    assert len(result) == 7
    assert set(result[result.setting == "setting3"].feature) == {"V", "RU", "VTU"}
    assert set(result[result.setting == "setting1"].feature) == {"VTU", "RU"}
    assert result.beta.between(-10, 10).all()
    assert (result.n_valid == 20).all()
    assert np.isfinite(result.loglike).all() and np.isfinite(result.bic).all()


def test_constant_choice_and_boundary_fits():
    source = trials()
    reference = calibrate_reference(source)
    source["choice"] = 1
    result = fit_trials(source, reference)
    assert result.beta.isna().all()
    assert (result.status == "constant_choices").all()
    assert not result.converged.any()
    result = fit_probit_bounded(np.array([[-0.01], [0.01]]), np.array([0, 1]))
    assert result.beta[0] == pytest.approx(10)
    assert result.hit_bound


def test_probit_counts_only_finite_rows_in_bic():
    result = fit_probit_bounded(np.array([[-1], [1], [np.nan]]), np.array([0, 1, 0]))
    assert result.bic == pytest.approx(-2 * result.loglike + math.log(2))
    empty = fit_probit_bounded(np.full((2, 1), np.nan), np.array([0, 1]))
    assert np.isnan(empty.beta).all() and not empty.converged


def test_human_filters_are_opt_in():
    source = trials("setting1", prompt="human")
    source.loc[source.index[0], "RT"] = 20000
    full = calibrate_reference(source)
    filtered = calibrate_reference(source, apply_paper_filters=True)
    assert full["settings"]["setting1"]["n_trials"] == 20
    assert filtered["settings"]["setting1"]["n_trials"] == 19
    with pytest.raises(ValueError, match="RT"):
        calibrate_reference(source.drop(columns="RT"), apply_paper_filters=True)
    good = trials("setting3", agent="good", prompt="human")
    bad = trials("setting3", agent="bad", prompt="human")
    bad["choice"] = 2
    filtered = calibrate_reference(pd.concat([good, bad]), apply_paper_filters=True)
    assert filtered["settings"]["setting3"]["n_trials"] == 20


@pytest.mark.parametrize(
    "column,value",
    [
        ("choice", 3),
        ("trial", 0),
        ("trial", 1.5),
        ("block", 0),
        ("reward", np.nan),
        ("setting", "four_arm_long_horizon"),
    ],
)
def test_reject_invalid_trials(column, value):
    source = trials()
    source[column] = source[column].astype(object)
    source.loc[source.index[0], column] = value
    with pytest.raises(ValueError):
        build_features(source)


def test_duplicate_and_changing_condition_rejected():
    source = trials("setting3")
    with pytest.raises(ValueError, match="Duplicate"):
        build_features(pd.concat([source, source.iloc[[0]]]))
    source.loc[source.index[1], "cond"] = 4
    with pytest.raises(ValueError, match="constant"):
        build_features(source)


@pytest.mark.parametrize("column", ["block", "trial", "choice", "cond", "reward"])
@pytest.mark.parametrize("boolean", [True, np.bool_(True)])
def test_booleans_not_silently_coerced_to_numbers(column, boolean):
    source = trials("setting3")
    source[column] = source[column].astype(object)
    source.loc[source.index[0], column] = boolean
    with pytest.raises(ValueError, match="booleans"):
        build_features(source)


def test_malformed_reference_rejected():
    source = trials()
    reference = calibrate_reference(source)
    reference["settings"]["setting2"]["predictors"]["V"]["safe_std"] = 0
    with pytest.raises(ValueError, match="Invalid human reference"):
        fit_trials(source, reference)

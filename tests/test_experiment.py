"""Offline contract tests for the user-facing API, schedules and reports."""

import io
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from metacog_bench import ChatModel, compare, evaluate, load_templates, preview_prompt
from metacog_bench.adapters import MockAgent, ResponseError, parse_response
from metacog_bench.cli import main
from metacog_bench.constants import CORE_PROMPTS, FIVE_ARM, FOUR_ARM, HORIZONS, SETTINGS
from metacog_bench.fitting import build_features, calibrate_reference, fit_trials
from metacog_bench.runner import ModelCallError
from metacog_bench.tasks.five_arm_exploration_benchmark import replicate_spec
from metacog_bench.tasks.two_arm import normalize_templates


@pytest.mark.parametrize(
    "task,participants,blocks",
    [
        ("setting1", 45, 20),
        ("setting2", 44, 20),
        ("setting3", 46, 30),
    ],
)
def test_configurations_have_no_observations(task, participants, blocks):
    schedules = load_templates(task)
    allowed = {"subject", "block", "mu1", "mu2"}
    if task == "setting3":
        allowed.add("cond")
    assert set(schedules) == allowed
    assert len(schedules) == participants * blocks
    assert schedules.groupby("subject").size().eq(blocks).all()
    assert len(normalize_templates(schedules, task)) == len(schedules)


@pytest.mark.parametrize("task", SETTINGS)
def test_matched_offline_report(task, tmp_path):
    run = evaluate("mock", task=task, blocks=2)
    assert run.metadata["kind"] == "offline_mock"
    assert len(run.trials) == 6 * HORIZONS[task]
    output = tmp_path / "demo"
    report = compare(run, output=output)
    assert set(report.summary.prompt) == set(CORE_PROMPTS)
    assert report.contrasts.delta.dropna().eq(0).all()
    assert report.fits.empty == (task in (FOUR_ARM, FIVE_ARM))
    assert report.curves.groupby("prompt").size().eq(HORIZONS[task]).all()
    assert not (output / "trials.csv").exists()
    assert "Simulated choices" in (output / "report.html").read_text()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["decisions"] == len(run.trials)
    with pytest.raises(FileExistsError):
        report.save(output)


def test_every_copyable_prompt_matches_the_builder():
    root = Path(__file__).resolve().parents[1]
    render = run_path(str(root / "tools/render_prompts.py"))["pages"]
    for path, expected in render():
        assert (root / "prompts" / path).read_text(encoding="utf-8") == expected


@pytest.mark.parametrize("task", SETTINGS)
def test_native_preview_and_runtime_match(task):
    observations = []

    def answer(messages):
        observations.append(messages)
        return "<Answer>green</Answer>" if task == FIVE_ARM else '{"choice": 1}'

    result = evaluate(answer, task=task, prompts="native", blocks=1)
    assert observations[0] == preview_prompt(task, "native")
    history = result.trials.iloc[:2].to_dict(orient="records")
    assert observations[2] == preview_prompt(task, "native", history=history)
    assert "root_seed" not in str(observations) and "optimal_choice" not in str(observations)


def test_paper_cases_use_distinct_seeds_and_preserve_pull_sequences():
    run = evaluate("mock", task=FIVE_ARM, prompts="native", paper_cases=True)
    assert run.trials.root_seed.nunique() == 10
    assert set(run.trials.replicate) == {1}
    for (seed, arm), group in run.trials.groupby(["root_seed", "choice"]):
        spec = replicate_spec(1, root_seed=int(seed))
        assert group.reward.tolist() == [
            spec.reward_for_pull(arm, i + 1) for i in range(len(group))
        ]


@pytest.mark.parametrize(
    "options",
    [
        {"prompts": ["native", "native"]},
        {"prompts": ["native", "k24"]},
        {"prompts": []},
        {"task": "setting1", "blocks": 21},
        {"task": FOUR_ARM, "blocks": 11},
        {"task": FIVE_ARM, "paper_cases": True, "blocks": 1},
        {"blocks": 2, "max_calls": 59},
        {"subject": 999},
    ],
)
def test_preflight_before_model_calls(options):
    def never_called(messages):
        pytest.fail("Model was called before validating the full design")

    with pytest.raises(ValueError):
        evaluate(never_called, **options)


def test_no_hidden_information_or_cross_prompt_memory():
    requests = []

    def infer(messages):
        requests.append(messages)
        return {"choice": 1, "debug": "hidden"}

    run = evaluate(infer, prompts=["native"], blocks=2)
    assert len(requests) == 20
    assert all(len(items) == 2 for items in requests)
    assert requests[10][1]["content"].count("None.") == 1
    assert "mu1" not in str(requests) and "hidden" not in str(requests)
    assert "debug" not in run.trials


def test_chat_adapter_transmits_only_allowed_fields(monkeypatch):
    model = ChatModel(
        "fixture",
        "https://server.example/v1/chat/completions",
        api_key="example",
        options={"max_tokens": 200},
        temperature=0,
    )
    sent = []

    def open_request(req, timeout):
        sent.append(json.loads(req.data))
        return io.BytesIO(
            b'{"choices":[{"message":{"content":"{\\"choice\\":1}","reasoning":"omitted"}}]}'
        )

    monkeypatch.setattr(model._client, "open", open_request)
    run = evaluate(model, prompts="native", blocks=1)
    assert len(sent) == 10
    assert sent[0]["messages"] == preview_prompt("setting3", "native")
    assert set(sent[0]) == {"messages", "model", "temperature", "stream", "max_tokens"}
    assert "example" not in json.dumps(run.metadata)
    assert "omitted" not in run.trials.to_csv()
    assert run.metadata["model"] == "fixture"
    with pytest.raises(ValueError):
        ChatModel("model", "https://example.org", options={"messages": []})


def test_budget_and_error_context_do_not_leak_provider_output():
    def failing(messages):
        raise RuntimeError("private details")

    with pytest.raises(ModelCallError, match="block 1, trial 1") as error:
        evaluate(failing, prompts="native", blocks=1)
    assert "private details" not in str(error.value)
    with pytest.raises(ResponseError):
        parse_response("<Answer>green</Answer><Answer>blue</Answer>", FIVE_ARM, "native")


def test_run_and_reference_scales_are_separate():
    run = evaluate("mock", blocks=8, seed=35)
    observed = compare(run)
    assert observed.metadata["scale"]["source"] == "within_run"
    assert set(observed.fits.scale) == {"within_run"}
    # Synthetic fixture exercising the calibration code path.
    fixture = run.trials[run.trials.prompt == "native"].assign(prompt="human")
    reference = calibrate_reference(fixture)
    anchored = compare(run, reference=reference)
    assert anchored.metadata["scale"]["source"] == "human_reference"
    pd.testing.assert_frame_equal(
        anchored.fits.drop(columns="scale"), fit_trials(run.trials, reference)
    )
    assert observed.contributions.query("trial == 1").value_share.isna().all()
    assert "scale" not in run.metadata
    with pytest.raises(ValueError, match="reference"):
        compare(run, reference=observed.metadata["scale"])


def test_signed_value_terms_are_combined_before_absolute_value():
    run = evaluate("mock", prompts="native", blocks=12)
    report = compare(run)
    raw = build_features(run.trials)
    stats = report.metadata["scale"]["predictors"]
    beta = report.fits.set_index("feature").beta

    def term(key):
        return beta[key] * (raw[key] - stats[key]["mean"]) / stats[key]["safe_std"]

    expected = (term("V") + term("VTU")).abs().groupby(raw.trial).mean()
    np.testing.assert_allclose(expected, report.contributions.value_abs)


def test_constant_choices_do_not_imply_zero_sensitivity_or_zero_exploration():
    run = evaluate(
        lambda m: {"choice": 1}, prompts="native", blocks=1, model_id="<script>injected()</script>"
    )
    report = compare(run)
    assert report.fits.status.eq("constant_choices").all()
    assert report.fits.beta.isna().all()
    assert report.summary.non_greedy.isna().all() and report.summary.coverage.iloc[0] == 0
    assert report.contributions.value_share.isna().all()
    assert "No eligible observations" in report.html()
    assert "<script>injected()" not in report.html()


def test_true_ties_excluded_from_performance_and_lock_in():
    schedule = pd.DataFrame([{"subject": 1, "block": 1, "mu1": 0, "mu2": 0}])
    run = evaluate("mock", task="setting1", templates=schedule, blocks=1)
    report = compare(run)
    assert report.summary.optimal_eligible.eq(0).all()
    assert report.summary.late_single_inferior.isna().all()
    assert report.curves.optimal.isna().all()


def test_different_policies_generate_paired_deltas():
    schedule = pd.DataFrame([{"subject": 1, "block": 1, "mu1": 4, "mu2": 0, "cond": 4}])

    def policy(messages):
        if "Before choosing" in messages[1]["content"]:
            return {**MockAgent("setting3", "meta_m")([]), "choice": 1}
        return {"choice": 2}

    run = evaluate(policy, templates=schedule, blocks=1)
    report = compare(run)
    assert report.summary.late_single_inferior.tolist() == [1, 0, 0]
    assert report.contrasts.query("metric == 'cumulative_reward'").delta.eq(40).all()
    assert report.contrasts.query("metric == 'late_optimal_rate'").delta.eq(1).all()
    assert report.contrasts.query("metric == 'early_non_empirical_greedy_rate'").pairs.eq(0).all()
    run.trials.loc[run.trials.prompt == "meta_m", "root_seed"] = 4
    with pytest.raises(ValueError, match="Mismatched"):
        compare(run)


def test_cli_plan_and_demo(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("METACOG_ENDPOINT", raising=False)
    main(["run", "--plan", "--blocks", "4"])
    assert "120 model calls" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["run", "--plan", "--prompts", "k24"])
    output = tmp_path / "offline"
    main(["demo", "--output", str(output), "--save-trials", "--blocks", "1"])
    assert (output / "report.html").exists()
    assert len(pd.read_csv(output / "trials.csv")) == 30
    with pytest.raises(SystemExit):
        main(["demo", "--output", str(output)])

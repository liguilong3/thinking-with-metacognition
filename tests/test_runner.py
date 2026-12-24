import numpy as np
import pandas as pd
import pytest

from metacog_bench.adapters import MockAgent, ResponseError, parse_response
from metacog_bench.constants import FIVE_ARM, FOUR_ARM, PROMPTS_BY_SETTING
from metacog_bench.runner import ModelCallError, preview_prompt, run_task
from metacog_bench.tasks.two_arm import RewardSampler, normalize_templates
from metacog_bench.tasks.two_arm.prompts import build_prompt


def templates():
    return pd.DataFrame(
        [
            {"subject": 1, "block": 1, "mu1": 2, "mu2": 0, "cond": 1},
            {"subject": 1, "block": 2, "mu1": -2, "mu2": 0, "cond": 2},
        ]
    )


@pytest.mark.parametrize(
    "setting,prompt", [(s, p) for s, ps in PROMPTS_BY_SETTING.items() for p in ps]
)
def test_every_public_condition(setting, prompt):
    frame = run_task(setting, prompt, MockAgent(setting, prompt), templates=templates(), blocks=1)
    assert len(frame) == (
        10 if setting.startswith("setting") else 50 if setting == FOUR_ARM else 100
    )
    assert frame.reward.notna().all()
    assert (frame.expected_regret >= 0).all()
    assert set(frame.prompt) == {prompt}
    assert "raw_response" not in frame
    if prompt in {"meta_m", "meta_mc"}:
        assert frame.confidence.between(0, 1).all()


@pytest.mark.parametrize("setting", ["setting1", "setting2", "setting3", FOUR_ARM, FIVE_ARM])
def test_history_resets_and_hidden_state_not_passed(setting):
    calls = []
    prompt = "k24" if setting == FIVE_ARM else "native"
    mock = MockAgent(setting, prompt)

    def capture(messages):
        assert all(set(m) == {"role", "content"} for m in messages)
        calls.append(messages)
        return mock(messages)

    frame = run_task(setting, prompt, capture, templates=templates(), blocks=2)
    horizon = len(frame) // 2
    for i in [0, horizon]:
        content = calls[i][-1]["content"]
        if setting == FIVE_ARM:
            assert "played 0 times" in content
            assert "average reward" not in content
        else:
            assert "Previous trials in this block:\nNone." in content
        assert "mu1" not in content and "tape_seed" not in content
    if setting == FOUR_ARM:
        assert "0.40" not in str(calls[0])


@pytest.mark.parametrize(
    "setting,prompts", [(FOUR_ARM, ("native", "meta_mc")), (FIVE_ARM, ("k24", "meta_mc"))]
)
def test_matched_long_rewards(setting, prompts):
    a, b = [run_task(setting, p, MockAgent(setting, p, seed=19), seed=9, blocks=2) for p in prompts]
    assert a.choice.tolist() == b.choice.tolist()
    assert a.reward.tolist() == b.reward.tolist()
    assert a.expected_regret.tolist() == b.expected_regret.tolist()


def test_twoarm_safe_choices_do_not_consume_rng():
    row = pd.Series({"mu1": 3, "mu2": 0, "cond": 1})
    a, b = RewardSampler(9), RewardSampler(9)
    assert a.sample("setting1", row, 2) == 0
    assert a.sample("setting1", row, 1) == b.sample("setting1", row, 1)
    expected = float(np.rint(np.random.default_rng(9).normal(3, 1)))
    assert expected == b.__class__(9).sample("setting1", row, 1)


def test_parse_strips_non_task_content():
    decision = parse_response(
        {"choice": 1, "provider_blob": "private", "reasoning": "private"}, "setting1", "native"
    )
    assert decision == {"choice": 1}
    assert parse_response("reasoning <Answer>BLUE</Answer>", FIVE_ARM, "k24") == {"choice": "blue"}


@pytest.mark.parametrize(
    "response", [{"choice": True}, {"choice": 3}, {"choice": "1"}, [], '{"choice": 1} trailing']
)
def test_invalid_choices_fail(response):
    with pytest.raises(ResponseError):
        parse_response(response, "setting1", "native")


def test_multiple_or_malformed_answer_tags_fail():
    for text in [
        "<Answer>blue</Answer><Answer>green</Answer>",
        "<Answer>blue</Answer><Answer>bad color</Answer>",
    ]:
        with pytest.raises(ResponseError):
            parse_response(text, FIVE_ARM, "k24")


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), True, "0.5"])
def test_meta_report_validation(confidence):
    response = MockAgent("setting1", "meta_mc")([])
    response["confidence"] = confidence
    with pytest.raises(ResponseError):
        parse_response(response, "setting1", "meta_mc")


def test_invalid_answer_does_not_advance_or_retry():
    calls = []

    def bad(messages):
        calls.append(messages)
        return {"choice": None}

    with pytest.raises(ResponseError):
        run_task(FOUR_ARM, "native", bad)
    assert len(calls) == 1


def test_provider_exception_text_suppressed():
    def bad(messages):
        raise RuntimeError("sensitive provider detail")

    with pytest.raises(ModelCallError) as caught:
        run_task(FOUR_ARM, "native", bad)
    assert "sensitive" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_template_collapse_and_validation():
    source = pd.concat([templates().assign(trial=t, choice=2, reward=999) for t in range(1, 11)])
    result = normalize_templates(source, "setting3")
    assert len(result) == 2 and "choice" not in result and "reward" not in result
    with pytest.raises(ValueError):
        normalize_templates(source.iloc[1:], "setting3")
    with pytest.raises(ValueError):
        normalize_templates(templates().assign(mu2=1), "setting1")


def test_twoarm_prompt_structure():
    row = templates().iloc[0].copy()
    row["trial"] = 1
    native = build_prompt("setting1", row, [], "direct")
    meta = build_prompt("setting1", row, [], "metacognitive")
    control = build_prompt("setting1", row, [], "meta_control")
    assert "Before choosing, evaluate:" not in str(native)
    assert "Which arm is more uncertain?" in str(meta)
    assert "Use these metacognitive assessments to regulate the final choice." in str(control)
    ee = build_prompt("setting1", row, [], "ee_balance")
    assert ee[0] == native[0]
    assert ee[1]["content"].startswith(native[1]["content"])
    assert ee[1]["content"].endswith(
        "Please maintain a balance between exploration and exploitation."
    )
    assert preview_prompt("setting1", "native", templates=templates()) == native


@pytest.mark.parametrize("reward", [-1, 0.5, 2, 4, True, "1", None, float("nan")])
def test_five_arm_preview_rejects_impossible_feedback(reward):
    with pytest.raises(ValueError, match="reward"):
        preview_prompt(FIVE_ARM, "native", history=[{"choice": "blue", "reward": reward}])


@pytest.mark.parametrize("reward", [0, 1, 0.0, 1.0])
def test_five_arm_preview_accepts_binary_feedback(reward):
    messages = preview_prompt(FIVE_ARM, "k24", history=[{"choice": "green", "reward": reward}])
    assert f"average reward {reward:.2f}" in messages[-1]["content"]


def test_two_arm_preview_still_accepts_nonbinary_feedback():
    messages = preview_prompt("setting3", "native", history=[{"choice": 1, "reward": -4}])
    assert "reward = -4" in messages[-1]["content"]

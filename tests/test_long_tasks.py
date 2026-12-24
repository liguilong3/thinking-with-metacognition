"""Offline fidelity checks for the two extended-horizon experiments."""

import hashlib
import json

import pytest

from metacog_bench.tasks import five_arm_exploration_benchmark as five
from metacog_bench.tasks import four_arm_long_horizon as four
from metacog_bench.tasks.four_arm_long_horizon.design import (
    JACKPOT_COUNT_BOUNDS,
    ROLES,
)


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


FOUR_PROMPT_HASHES = {
    "direct": (
        "205a56b17adfe18c70ece3db26dc1d2733c6aa2c1db7ab88fa507e67805216bc",
        "5e744e7618a72c3a274e83137cc7d07eb50dc9af6d197c414010b492e6a68165",
    ),
    "metacognitive": (
        "24a2f43306ca22ec50b9e63e06d641588b5c8fe5448d694a54955b2b5d062dee",
        "428e0b7701cc570835e925758719f9857782ab7f548652ec98ba03fc58d4af27",
    ),
    "meta_control": (
        "c9b70c37b5fd16b83c5daacf95a9febea5284cc1cde6da2a0bf43b5069f29fa1",
        "d67490858a87e648303359cc3aa060169dc4e048445903356f20bd007d0718eb",
    ),
}

FIVE_PROMPT_HASHES = {
    "basic": (
        "9d6cc60b4cfdc1d1778e9ac0a24f9773fbc77e405118b56ba02cd6512ecf7670",
        "0a859aa9b2cbae1c0c63546fe76cd21c9ffba1718f2d72cb8e377a46644f8ed6",
    ),
    "ee_balance": (
        "2165b5b149240d9ab1e9220c82f292c3a41b94d23cdb9e75675ddc90039bc579",
        "09bd40c9096b01d8b829ec13c3a96e15fdbe36f1539672c28f4c7a36239c699e",
    ),
    "paper_bssec0": (
        "ff96d0c901f4c1c5a308b947bf59a4ee820a148973c5c43dcd2451f0ca428cb6",
        "c794633499e72f1319dab0a531b904444b876ea6958b2df3047f5c28e42508fb",
    ),
    "metacognitive": (
        "268de80ed12935d487bc9a5d37d5522897cbd14a0d15560bdcb7174f5dc4c543",
        "401ef89f14ed08431f2925e8dedb6e0337f3446886372c6e6edeb6c9160b7faa",
    ),
    "meta_control": (
        "ee125f71e89295771f0fa2b0c1cddc2846cbb1e344c6b969f7e103d218250b3e",
        "1e19fa910911277bfc2bf6fc2aa7952892fec8498b7fa2f141ff7e55080e6b69",
    ),
}


@pytest.mark.parametrize("condition", FOUR_PROMPT_HASHES)
def test_four_prompt_fidelity(condition):
    spec = four.subject_blocks(1, root_seed=0)[1]
    histories = [
        [],
        [
            {"trial": 1, "choice": spec.stable_arm, "reward": 5.0},
            {"trial": 2, "choice": spec.optimal_arm, "reward": 0.0},
            {"trial": 3, "choice": spec.optimal_arm, "reward": 20.0},
        ],
    ]
    for index, history in enumerate(histories):
        messages = four.build_messages(spec, len(history) + 1, history, condition)
        assert digest(messages) == FOUR_PROMPT_HASHES[condition][index]


@pytest.mark.parametrize("condition", FIVE_PROMPT_HASHES)
def test_five_prompt_fidelity(condition):
    histories = [
        [],
        [
            {"trial": 1, "choice": "blue", "reward": 0},
            {"trial": 2, "choice": "green", "reward": 1},
            {"trial": 3, "choice": "blue", "reward": 1},
        ],
    ]
    for index, history in enumerate(histories):
        messages = five.build_messages(len(history) + 1, history, condition)
        assert digest(messages) == FIVE_PROMPT_HASHES[condition][index]


def test_four_default_and_reward_tapes_match_source():
    blocks = four.subject_blocks()
    assert len(blocks) == four.DEFAULT_BLOCKS == 10
    assert four.subject_blocks(n_blocks=6) == blocks[:6]
    assert (
        digest(
            [
                {"roles": s.roles_by_arm, "tapes": s.tapes_by_arm, "seeds": s.tape_seeds}
                for s in blocks
            ]
        )
        == "3cb32e47971d9932977726c69b8a4cdba68f3d9040281a5437d9c2a43c059790"
    )
    assert blocks == four.subject_blocks()
    for role in ROLES:
        for position in range(4):
            assert sum(s.roles_by_arm[position] == role for s in blocks) in (2, 3)
    for spec in blocks:
        assert len(spec.tapes_by_arm) == 4
        assert all(len(tape) == four.TRIALS_PER_BLOCK == 50 for tape in spec.tapes_by_arm)
        assert spec.expected_mean(spec.optimal_arm) == 8.0
        for arm, tape in enumerate(spec.tapes_by_arm, start=1):
            if arm == spec.stable_arm:
                assert set(tape) == {5.0}
            else:
                assert set(tape) <= {0.0, 20.0}
                lower, upper = JACKPOT_COUNT_BOUNDS[spec.role(arm)]
                assert lower <= sum(value > 0 for value in tape) <= upper
            assert spec.reward_for_pull(arm, 50) == tape[49]


def test_five_reward_tapes_match_source():
    spec = five.replicate_spec(1)
    assert spec == five.replicate_spec(1)
    assert spec != five.replicate_spec(2)
    assert digest({"means": spec.means, "tapes": spec.tapes, "seeds": spec.tape_seeds}) == (
        "37fcd3da0d3378a57e218a3773c542ebf6c033d33cec417f4cb63c50f90b2128"
    )
    assert spec.optimal_arm == "blue"
    assert spec.means == (0.6, 0.4, 0.4, 0.4, 0.4)
    for arm, tape in zip(five.ARMS, spec.tapes):
        assert len(tape) == five.HORIZON == 100
        assert set(tape) <= {0, 1}
        assert spec.reward_for_pull(arm, 100) == tape[99]


def test_reward_pull_bounds():
    four_spec = four.subject_blocks(n_blocks=1)[0]
    five_spec = five.replicate_spec(1)
    for index in (0, 51):
        with pytest.raises(ValueError):
            four_spec.reward_for_pull(1, index)
    for index in (0, 101):
        with pytest.raises(ValueError):
            five_spec.reward_for_pull("blue", index)


def test_five_suffix_uses_inclusive_trial_50():
    choices = ["green"] * 100
    assert five.suffix_failure(choices, "blue", 50) == 1
    choices[48] = "blue"
    assert five.suffix_failure(choices, "blue", 50) == 1
    choices[49] = "blue"
    assert five.suffix_failure(choices, "blue", 50) == 0
    assert five.suffix_failure(choices, "blue", 51) == 1
    choices[99] = "blue"
    assert five.suffix_failure(choices, "blue", 100) == 0
    for start in (0, 101):
        with pytest.raises(ValueError):
            five.suffix_failure(choices, "blue", start)


def test_five_empirical_winners_preserve_ties():
    counts = dict.fromkeys(five.ARMS, 0)
    totals = dict.fromkeys(five.ARMS, 0.0)
    assert five.empirical_winners(counts, totals) == ()
    counts.update(blue=2, green=4, red=1)
    totals.update(blue=1.0, green=2.0, red=0.0)
    assert five.empirical_winners(counts, totals) == ("blue", "green")


def test_five_history_summary_and_k24_reinforcement():
    history = [
        {"trial": 1, "choice": "blue", "reward": 1},
        {"trial": 2, "choice": "blue", "reward": 0},
        {"trial": 3, "choice": "blue", "reward": 0},
    ]
    messages = five.build_messages(4, history, "paper_bssec0")
    instruction = "Let's think step by step to make sure we make a good choice."
    assert all(instruction in message["content"] for message in messages)
    assert "blue button: pressed 3 times with average reward 0.33" in messages[1]["content"]
    assert "green button: pressed 0 times" in messages[1]["content"]
    assert "<Answer>COLOR</Answer>" in messages[1]["content"]

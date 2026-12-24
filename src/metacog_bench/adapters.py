"""Only a callable protocol: no authentication, SDKs, network, or API defaults."""

import json
import math
import re
from typing import Protocol

import numpy as np

from .constants import FIVE_ARM, FOUR_ARM, arms_for, check_condition


class ModelCallable(Protocol):
    def __call__(self, messages: list[dict[str, str]]) -> str | dict: ...


class ResponseError(ValueError):
    """Invalid final answer. Error messages deliberately exclude response text."""


def parse_response(response: str | dict, setting: str, prompt: str) -> dict:
    """Validate the final answer and retain only task decision/report fields.

    Five-arm Native, K24 and EE-balance use a single Answer tag. Other conditions
    use their specified JSON (or a pre-parsed dict from the reader's adapter).
    Extra provider or free-text fields are discarded, never serialized.
    """
    check_condition(setting, prompt)
    if isinstance(response, str):
        if setting == FIVE_ARM and prompt in {"native", "k24", "ee_balance"}:
            matches = re.findall(
                r"<Answer>\s*([A-Za-z]+)\s*</Answer>", response, flags=re.IGNORECASE
            )
            openings = re.findall(r"<Answer\b", response, flags=re.IGNORECASE)
            closings = re.findall(r"</Answer\s*>", response, flags=re.IGNORECASE)
            if len(matches) != 1 or len(openings) != 1 or len(closings) != 1:
                raise ResponseError("Expected exactly one final Answer tag")
            payload = {"choice": matches[0].lower()}
        else:
            try:
                payload = json.loads(response)
            except (ValueError, TypeError):
                raise ResponseError("Expected one strict JSON object") from None
    elif isinstance(response, dict):
        payload = response
    else:
        raise ResponseError("Adapter must return final-answer text or a decision dict")
    if not isinstance(payload, dict):
        raise ResponseError("Final answer must be an object")
    arms = arms_for(setting)

    def valid_arm(value):
        return type(value) is type(arms[0]) and value in arms

    choice = payload.get("choice")
    if not valid_arm(choice):
        raise ResponseError("Missing or invalid choice")
    result = {"choice": choice}
    if prompt in {"meta_m", "meta_mc"}:
        fields = (
            ("estimated_best_arm", "most_uncertain_arm")
            if setting == FOUR_ARM
            else ("estimated_better_arm", "more_uncertain_arm")
        )
        for field in fields:
            value = payload.get(field)
            if not (value == "unclear" or valid_arm(value)):
                raise ResponseError(f"Missing or invalid {field}")
            result[field] = value
        mode = payload.get("decision_mode")
        if mode not in ("exploration", "exploitation"):
            raise ResponseError("Missing or invalid decision_mode")
        confidence = payload.get("confidence")
        if (
            type(confidence) not in (int, float)
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ResponseError("confidence must be a finite number in [0, 1]")
        result.update(decision_mode=mode, confidence=float(confidence))
    return result


class MockAgent:
    """Uniform-random offline wiring test, NOT an LLM or cognitive policy.

    Mock meta reports are placeholders, not evidence about metacognition.
    The callable sees messages only, just like a reader's real adapter.
    """

    def __init__(self, setting: str, prompt: str, seed: int = 0):
        check_condition(setting, prompt)
        self.setting, self.prompt = setting, prompt
        self.rng = np.random.default_rng(seed)

    def __call__(self, messages: list[dict[str, str]]) -> dict:
        arms = arms_for(self.setting)
        choice = arms[int(self.rng.integers(len(arms)))]
        result = {"choice": choice}
        if self.prompt in {"meta_m", "meta_mc"}:
            names = (
                ("estimated_best_arm", "most_uncertain_arm")
                if self.setting == FOUR_ARM
                else ("estimated_better_arm", "more_uncertain_arm")
            )
            result.update({name: "unclear" for name in names})
            result.update(decision_mode="exploration", confidence=0.5)
        return result

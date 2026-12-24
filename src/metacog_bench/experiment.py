"""Run a matched prompt comparison without sharing history across conditions."""

import hashlib
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd

from . import __version__
from .adapters import MockAgent, ModelCallable
from .analysis import validate_trials
from .chat import ChatModel
from .constants import (
    CORE_PROMPTS,
    FIVE_ARM,
    FOUR_ARM,
    HORIZONS,
    PAPER_CASE_SEEDS,
    TWO_ARM_SETTINGS,
    check_condition,
)
from .runner import run_task
from .tasks.two_arm import normalize_templates
from .tasks.two_arm.templates import load_templates


@dataclass
class Evaluation:
    """The full local observations and a small, shareable run description."""

    trials: pd.DataFrame
    metadata: dict


@dataclass
class RunPlan:
    prompts: list[str]
    blocks: int
    decisions: int
    templates: pd.DataFrame | None


def plan_run(task, prompts, *, blocks, seed, subject, templates, paper_cases, max_calls):
    """Check every requested condition before making any calls."""
    if isinstance(prompts, str):
        prompts = [prompts]
    prompts = list(prompts)
    if not prompts or len(set(prompts)) != len(prompts):
        raise ValueError("Supply one or more distinct prompt IDs")
    for prompt in prompts:
        check_condition(task, prompt)
    if type(seed) is not int or seed < 0 or type(subject) is not int or subject <= 0:
        raise ValueError("Use a nonnegative integer seed and a positive integer subject")
    if type(paper_cases) is not bool:
        raise ValueError("paper_cases must be a boolean")
    if paper_cases and (task != FIVE_ARM or seed != 0 or blocks is not None):
        raise ValueError("paper_cases replaces seed and blocks on the five-arm benchmark")
    count = len(PAPER_CASE_SEEDS) if paper_cases else (4 if blocks is None else blocks)
    if type(count) is not int or count < 1:
        raise ValueError("blocks must be a positive integer")
    expected = count * HORIZONS[task] * len(prompts)
    if max_calls is not None and (type(max_calls) is not int or expected > max_calls):
        raise ValueError(f"This design needs {expected} calls, above max_calls={max_calls}")
    if task not in TWO_ARM_SETTINGS and templates is not None:
        raise ValueError("Only two-arm tasks accept templates")
    if task == FOUR_ARM and (count > 10 or subject > 10):
        raise ValueError("Four-arm design supports subjects and block counts 1–10")
    if task == FIVE_ARM and subject != 1:
        raise ValueError("Five-arm runs use case IDs, keep subject=1")
    if task in TWO_ARM_SETTINGS:
        design = normalize_templates(load_templates(task) if templates is None else templates, task)
        templates = design[design.subject == subject].head(count)
        if len(templates) != count:
            raise ValueError(f"Subject {subject} has fewer than {count} blocks in this schedule")
    return RunPlan(prompts, count, expected, templates)


def evaluate(
    model: ModelCallable | str,
    task: str = "setting3",
    prompts=CORE_PROMPTS,
    *,
    blocks: int | None = None,
    seed: int = 0,
    subject: int = 1,
    templates: pd.DataFrame | None = None,
    paper_cases: bool = False,
    model_id: str | None = None,
    model_version: str = "unspecified",
    thinking: str = "unspecified",
    max_calls: int | None = None,
) -> Evaluation:
    """Run one agent on matched blocks. The explicit string 'mock' runs offline.

    Default to four blocks, or all ten when paper_cases=True is selected.
    A callable only receives the messages for the current decision.
    """
    mock = isinstance(model, str) and model == "mock"
    if isinstance(model, MockAgent):
        # A single mock would share RNG state across prompt conditions.
        raise ValueError("Use model='mock' to configure a separate mock for each prompt")  # noqa: TRY004
    if not mock and not callable(model):
        raise ValueError("Pass a callable or the literal 'mock'")
    plan = plan_run(
        task,
        prompts,
        blocks=blocks,
        seed=seed,
        subject=subject,
        templates=templates,
        paper_cases=paper_cases,
        max_calls=max_calls,
    )
    prompts, count, expected = plan.prompts, plan.blocks, plan.decisions
    model_id = model_id or (model.name if isinstance(model, ChatModel) else "custom")
    if mock:
        model_id, model_version, thinking = "OFFLINE_MOCK", __version__, "not_applicable"
    if not all(isinstance(v, str) and v.strip() for v in (model_id, model_version, thinking)):
        raise ValueError("Model metadata fields must be nonempty strings")
    metadata = {
        "run_id": uuid4().hex,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "kind": "offline_mock" if mock else "model",
        "model": model_id,
        "model_version": model_version,
        "thinking": thinking,
        "temperature": model.temperature if isinstance(model, ChatModel) else None,
        "task": task,
        "subject": subject,
        "prompts": prompts,
        "blocks": count,
        "seed": None if paper_cases else seed,
        "horizon": HORIZONS[task],
        "decisions": expected,
    }
    if task in TWO_ARM_SETTINGS:
        metadata["schedule"] = "bundled" if templates is None else "custom"
        templates = plan.templates
        metadata["schedule_sha256"] = hashlib.sha256(
            templates.to_csv(index=False).encode()
        ).hexdigest()
    cases = PAPER_CASE_SEEDS if paper_cases else None
    if task == FIVE_ARM:
        metadata["cases"] = (
            [{"seed": s, "replicate": 1} for s in cases]
            if cases
            else [{"seed": seed, "replicate": i + 1} for i in range(count)]
        )
    frames = []
    for prompt in prompts:
        # Matching random choices in the smoke test avoids simulating a prompt effect.
        agent = MockAgent(task, prompt, seed) if mock else model
        frames.append(
            run_task(
                task,
                prompt,
                agent,
                agent_id=model_id,
                seed=seed,
                subject=subject,
                templates=templates,
                blocks=count,
                case_seeds=cases,
            )
        )
    trials = validate_trials(pd.concat(frames, ignore_index=True))
    trials["run_id"] = metadata["run_id"]
    if len(trials) != expected:
        raise ValueError("Incomplete evaluation")
    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    return Evaluation(trials, metadata)

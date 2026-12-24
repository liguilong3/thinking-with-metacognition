"""Compare exploration policies, inspect prompts or fit two-arm choices."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .adapters import MockAgent
from .analysis import KEYS, summarize_blocks, summarize_conditions, validate_trials
from .chat import ChatModel
from .comparison import compare
from .constants import CORE_PROMPTS, HORIZONS, PROMPT_MAP, SETTINGS, TWO_ARM_SETTINGS
from .experiment import evaluate, plan_run
from .runner import preview_prompt, run_task


def _load(path):
    return pd.read_csv(path) if path else None


def _write(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create: never silently replace reader files.
    with target.open("x", encoding="utf-8", newline="") as handle:
        if isinstance(value, pd.DataFrame):
            value.to_csv(handle, index=False)
        else:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")


def _study(args):
    reference = None
    if args.reference:
        if args.task not in TWO_ARM_SETTINGS:
            raise ValueError("Human reference scaling is only supported on two-arm tasks")
        from .fitting.models import PREDICTORS, standardize_features

        reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        check = pd.DataFrame([{"setting": args.task, **dict.fromkeys(PREDICTORS, 0.0)}])
        standardize_features(check, reference)
    offline = args.command == "demo"
    blocks = args.blocks
    if blocks is None and not args.paper_cases:
        blocks = 8 if offline else 1
    design = {
        "seed": args.seed,
        "subject": args.subject,
        "blocks": blocks,
        "templates": _load(args.templates),
        "paper_cases": args.paper_cases,
        "max_calls": args.max_calls,
    }
    if not offline and args.plan:
        plan = plan_run(args.task, args.prompts, **design)
        print(
            f"{plan.blocks} blocks × {HORIZONS[args.task]} trials × {len(args.prompts)} prompts = {plan.decisions} model calls"
        )
        return

    model = (
        "mock"
        if offline
        else ChatModel.from_env(temperature=args.temperature, timeout=args.timeout)
    )
    run = evaluate(
        model,
        task=args.task,
        prompts=args.prompts,
        model_version=args.model_version,
        thinking=args.thinking,
        **design,
    )
    report = compare(run, reference=reference)
    output = (
        Path(args.output)
        if args.output
        else Path("outputs") / (args.command + "-" + run.metadata["run_id"][:10])
    )
    page = report.save(output)
    if args.save_trials:
        _write(output / "trials.csv", run.trials)
    if offline:
        print("Offline mock only. Identical random decisions across prompts are intentional.")
    print("Report", page.resolve().as_uri())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("demo", "Generate a local report using a random agent"),
        ("run", "Run a model configured via METACOG_* or estimate call count"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--task", choices=SETTINGS, default="setting3")
        sub.add_argument("--prompts", nargs="+", choices=PROMPT_MAP, default=CORE_PROMPTS)
        sub.add_argument("--templates", help="Custom two-arm CSV schedule")
        sub.add_argument("--subject", type=int, default=1)
        sub.add_argument("--seed", type=int, default=0)
        group = sub.add_mutually_exclusive_group()
        group.add_argument("--blocks", type=int, help="Blocks per condition (demo 8, run 1)")
        group.add_argument("--paper-cases", action="store_true", help="Ten matched five-arm cases")
        sub.add_argument("--reference", help="Human scale JSON from calibrate (two arms only)")
        sub.add_argument("--output", help="Fresh report directory (default outputs/<run>)")
        sub.add_argument(
            "--save-trials", action="store_true", help="Also write local decisions to trials.csv"
        )
        sub.add_argument(
            "--max-calls",
            type=int,
            help="Fail before inference when the design exceeds this budget",
        )
        sub.add_argument("--model-version", default="unspecified", help="Recorded model version")
        sub.add_argument(
            "--thinking",
            default="unspecified",
            help="Record the configured mode without changing it",
        )
        if name == "run":
            sub.add_argument(
                "--plan", action="store_true", help="Print call count without network access"
            )
            sub.add_argument("--temperature", type=float)
            sub.add_argument("--timeout", type=float, default=90)
    for name in ("run-mock", "preview-prompt"):
        sub = commands.add_parser(name)
        sub.add_argument("--setting", choices=SETTINGS, required=True)
        sub.add_argument("--prompt", choices=PROMPT_MAP, required=True)
        sub.add_argument("--templates")
        sub.add_argument("--subject", type=int, default=1)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--output", required=name == "run-mock")
        if name == "preview-prompt":
            sub.add_argument("--history", help="JSON array of earlier choice and reward objects")
            sub.add_argument("--block", type=int, default=1)
        if name == "run-mock":
            sub.add_argument("--blocks", type=int)
    for name in ("validate", "summarize", "calibrate", "fit"):
        sub = commands.add_parser(name)
        sub.add_argument("--input", required=True)
        if name == "validate":
            sub.add_argument(
                "--allow-partial",
                action="store_true",
                help="Also accept incomplete blocks with consecutive trials starting at 1",
            )
        else:
            sub.add_argument("--output", required=True)
        if name == "summarize":
            sub.add_argument("--level", choices=("block", "condition"), default="condition")
        elif name == "calibrate":
            sub.add_argument("--apply-paper-filters", action="store_true")
        elif name == "fit":
            sub.add_argument("--reference", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "run" and args.plan:
            return _study(args)
        if getattr(args, "output", None) and Path(args.output).exists():
            raise ValueError("Output exists; choose a new path")
        if args.command in ("demo", "run"):
            return _study(args)
        if args.command in ("run-mock", "preview-prompt"):
            template = _load(args.templates)
            if args.command == "preview-prompt":
                history = json.loads(args.history) if args.history else []
                value = preview_prompt(
                    args.setting,
                    args.prompt,
                    seed=args.seed,
                    subject=args.subject,
                    templates=template,
                    history=history,
                    block=args.block,
                )
            else:
                value = run_task(
                    args.setting,
                    args.prompt,
                    MockAgent(args.setting, args.prompt, args.seed),
                    agent_id="OFFLINE_MOCK",
                    seed=args.seed,
                    subject=args.subject,
                    templates=template,
                    blocks=args.blocks,
                )
        else:
            frame = _load(args.input)
            if args.command == "validate":
                value = validate_trials(frame)
                counts = value.groupby(KEYS, sort=False).size()
                partial = sum(n < HORIZONS[key[0]] for key, n in counts.items())
                if partial and not args.allow_partial:
                    raise ValueError(
                        f"Incomplete blocks: {partial}. "
                        "Use --allow-partial to inspect unfinished trajectories."
                    )
                print(
                    f"Trials: {len(value)} | Complete blocks: {len(counts) - partial} | "
                    f"Partial blocks: {partial}"
                )
                return
            if args.command == "summarize":
                value = (summarize_blocks if args.level == "block" else summarize_conditions)(frame)
            elif args.command == "calibrate":
                from .fitting import calibrate_reference

                value = calibrate_reference(frame, apply_paper_filters=args.apply_paper_filters)
            else:
                from .fitting import fit_trials

                reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
                value = fit_trials(frame, reference)
        if args.output:
            _write(args.output, value)
            print("Output created. Review its contents before sharing.")
        else:
            print(json.dumps(value, indent=2, ensure_ascii=False))
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as exc:
        # Input errors may identify a local file but never include model outputs.
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()

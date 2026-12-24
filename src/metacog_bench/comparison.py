"""Matched comparisons and local analysis artifacts."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .analysis import block_metrics, trial_metrics
from .constants import HORIZONS, PHASES, TWO_ARM_SETTINGS
from .experiment import Evaluation


@dataclass
class Report:
    metadata: dict
    summary: pd.DataFrame
    blocks: pd.DataFrame
    curves: pd.DataFrame
    contrasts: pd.DataFrame
    fits: pd.DataFrame
    contributions: pd.DataFrame

    def html(self) -> str:
        """A standalone report suitable for local viewing or printing."""
        from .render import render

        return render(self)

    def save(self, output) -> Path:
        """Write only derived tables and a run manifest to a fresh directory."""
        target = Path(output)
        page = self.html()
        manifest = json.dumps(self.metadata, ensure_ascii=False, indent=2, allow_nan=False)
        target.mkdir(exist_ok=False, parents=True)
        for name in ("summary", "blocks", "curves", "contrasts", "fits", "contributions"):
            table = getattr(self, name)
            if not table.empty:
                table.to_csv(target / f"{name}.csv", index=False)
        (target / "manifest.json").write_text(manifest + "\n", encoding="utf-8")
        path = target / "report.html"
        path.write_text(page, encoding="utf-8")
        return path


def _check_pairing(data, metadata):
    task = metadata["task"]
    if set(data.setting) != {task} or set(data.agent_id) != {metadata["model"]}:
        raise ValueError("Expected one model, one template subject and one task")
    if set(data.run_id) != {metadata["run_id"]} or set(data.prompt) != set(metadata["prompts"]):
        raise ValueError("Mixed run IDs or missing prompt conditions")
    counts = data.groupby(["prompt", "block"]).size()
    if (
        len(data) != metadata["decisions"]
        or not counts.eq(HORIZONS[task]).all()
        or data.block.nunique() != metadata["blocks"]
    ):
        raise ValueError("Comparison requires matched complete blocks for every prompt")
    keys = ["subject", "root_seed", "optimal_choice"]
    if task in TWO_ARM_SETTINGS:
        keys.extend(["mu1", "mu2"])
        if task == "setting3":
            keys.append("cond")
    if "replicate" in data:
        keys.append("replicate")
    if data[keys].isna().any().any() or data.groupby("block")[keys].nunique().ne(1).any().any():
        raise ValueError("Mismatched task parameters across prompt conditions")


def _summary(metrics, blocks, prompts):
    """Pool eligible decisions within the participant and keep the counts."""
    early_end, late_start = PHASES[metrics.setting.iloc[0]]
    rows = []
    for prompt in prompts:
        group = metrics[metrics.prompt == prompt]
        by_block = blocks[blocks.prompt == prompt]
        early, late = group.trial <= early_end, group.trial >= late_start
        late_groups = group[late].groupby("block")
        # An observable outcome: repeating a single inferior arm for the entire late phase.
        locked = (late_groups.choice.nunique() == 1).astype(float)
        locked = (locked * (late_groups.is_optimal.max() == 0)).where(
            late_groups.is_optimal.count() > 0
        )
        row = {
            "prompt": prompt,
            "n_blocks": len(by_block),
            "coverage": by_block.full_coverage.mean(),
            "first_coverage": by_block.first_full_coverage_trial.mean(),
            "late_single_inferior": locked.mean(),
            "n_blocks_unique_optimum": int(locked.count()),
            "final_optimal": by_block.final_optimal.mean(),
            "cumulative_reward": by_block.cumulative_reward.mean(),
            "cumulative_regret": by_block.cumulative_regret.mean(),
        }
        parts = {"": group, "early_": group[early], "late_": group[late]}
        if late_start > early_end + 1:
            parts["middle_"] = group[~(early | late)]
        for prefix, part in parts.items():
            row[prefix + "non_greedy"] = part.non_empirical_greedy.mean()
            row[prefix + "eligible"] = part.non_empirical_greedy.count()
            row[prefix + "optimal"] = part.is_optimal.mean()
            row[prefix + "optimal_eligible"] = part.is_optimal.count()
        rows.append(row)
    return pd.DataFrame(rows)


def _paired(blocks, prompts):
    """Paired deltas for block-level outcomes. Missing pairs never become zero."""
    if "native" not in prompts:
        return pd.DataFrame()
    base = blocks[blocks.prompt == "native"].set_index("block")
    rows = []
    for prompt in prompts:
        if prompt == "native":
            continue
        other = blocks[blocks.prompt == prompt].set_index("block")
        for measure in (
            "full_coverage",
            "first_full_coverage_trial",
            "early_non_empirical_greedy_rate",
            "late_non_empirical_greedy_rate",
            "late_optimal_rate",
            "optimal_rate",
            "cumulative_reward",
            "cumulative_regret",
        ):
            delta = (other[measure] - base[measure]).dropna()
            rows.append(
                {
                    "prompt": prompt,
                    "baseline": "native",
                    "metric": measure,
                    "pairs": len(delta),
                    "delta": delta.mean(),
                    "higher": int((delta > 0).sum()),
                    "lower": int((delta < 0).sum()),
                    "tied": int((delta == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def compare(
    results: Evaluation,
    *,
    reference: dict | str | Path | None = None,
    output: str | Path | None = None,
) -> Report:
    """Compare paired prompt conditions. Optional human scaling applies to two arms only."""
    meta = results.metadata.copy()
    metrics = trial_metrics(results.trials)
    _check_pairing(metrics, meta)
    blocks = block_metrics(metrics)
    summary = _summary(metrics, blocks, meta["prompts"])
    curves = metrics.groupby(["prompt", "trial"], as_index=False).agg(
        coverage=("covered", "mean"),
        arms_covered=("arms_covered", "mean"),
        non_greedy=("non_empirical_greedy", "mean"),
        eligible=("non_empirical_greedy", "count"),
        optimal=("is_optimal", "mean"),
        optimal_eligible=("is_optimal", "count"),
        cumulative_reward=("cumulative_reward", "mean"),
        reward=("reward", "mean"),
        cumulative_regret=("cumulative_regret", "mean"),
    )
    contrasts = _paired(blocks, meta["prompts"])
    fits, contributions = pd.DataFrame(), pd.DataFrame()
    if meta["task"] in TWO_ARM_SETTINGS:
        if isinstance(reference, (str, Path)):
            reference = json.loads(Path(reference).read_text(encoding="utf-8"))
        from .fitting.diagnostics import diagnose

        fits, contributions, meta["scale"] = diagnose(metrics, reference)
    elif reference is not None:
        raise ValueError("A human scaling reference applies only to two-arm tasks")
    report = Report(meta, summary, blocks, curves, contrasts, fits, contributions)
    if output is not None:
        report.save(output)
    return report

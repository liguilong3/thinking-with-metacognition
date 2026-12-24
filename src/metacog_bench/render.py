"""Render a self-contained HTML report using only inline SVG and local styles."""

import math
from html import escape
from importlib.resources import files

import numpy as np
import pandas as pd

from .constants import FIVE_ARM, FOUR_ARM, PHASES

STYLES = {
    "native": ("Native", "#9d3333"),
    "meta_m": ("Meta-M", "#2a8c82"),
    "meta_mc": ("Meta-M+C", "#6f4a9e"),
    "k24": ("K24", "#6b7726"),
    "ee_balance": ("EE-balance", "#ae6c00"),
}
TASKS = {
    "setting1": "Two arms · Setting 1",
    "setting2": "Two arms · Setting 2",
    "setting3": "Two arms · Setting 3",
    FOUR_ARM: "Four arms · Long horizon",
    FIVE_ARM: "Five arms · Bernoulli",
}


def number(value, unit=""):
    if pd.isna(value):
        return "—"
    if unit == "%":
        return f"{100 * value:.1f}%"
    return f"{(0.0 if abs(value) < 0.005 else value):.2f}"


def label(prompt):
    title, color = STYLES[prompt]
    return f'<span class="series" style="--ink:{color}">{title}</span>'


def table(columns, rows):
    header = "".join(f'<th scope="col">{c}</th>' for c in columns)
    body = "".join(
        '<tr><th scope="row">'
        + row[0]
        + "</th>"
        + "".join(f"<td>{v}</td>" for v in row[1:])
        + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def chart(data, meta, metric, title, *, percent=True, count=None):
    """Draw gaps for missing estimates. Points always refer to the recorded trial."""
    n = meta["horizon"]
    left, top, width, height = 51, 12, 409, 147

    def x(t):
        return left + (t - 1) * width / (n - 1)

    values = data[metric].dropna()
    if values.empty:
        return f'<figure><figcaption>{title}</figcaption><p class="empty">No eligible observations</p></figure>'
    if percent:
        low, high = 0, 1
    else:
        low, high = min(0, values.min()), max(0, values.max())
        if low == high:
            high = 1
        step = 10 ** math.floor(math.log10(high - low))
        low, high = math.floor(low / step) * step, math.ceil(high / step) * step

    def y(v):
        return top + height * (high - v) / (high - low)

    svg = [f'<svg viewBox="0 0 476 195" role="img" aria-label="{title} by trial">']
    for v in np.linspace(low, high, 5):
        tick = f"{v:.0%}" if percent else f"{v:.3g}"
        svg.append(
            f'<path d="M{left} {y(v)}h{width}" class="grid"/><text x="42" y="{y(v) + 4}" text-anchor="end">{tick}</text>'
        )
    ticks = [1] + list(range(n // 5, n + 1, n // 5))
    for t in ticks:
        svg.append(f'<text text-anchor="middle" x="{x(t)}" y="179">{t}</text>')
    for t in sorted({PHASES[meta["task"]][0], PHASES[meta["task"]][1] - 1}):
        svg.append(f'<path d="M{x(t + 0.5)} {top}v{height}" class="cut"/>')
    series = [(p, data[data.prompt == p].set_index("trial")) for p in meta["prompts"]]
    tooltips = []
    for t in range(1, n + 1):
        lines = [f"Trial {t}"]
        for p, part in series:
            val = number(part.loc[t, metric], "%" if percent else "")
            detail = f" (n={int(part.loc[t, count])})" if count else ""
            lines.append(f"{STYLES[p][0]}  {val}{detail}")
        tooltips.append("&#10;".join(lines))
    for p, part in series:
        color = STYLES[p][1]
        line, circles, move = [], [], True
        for t, v in part[metric].items():
            if pd.isna(v):
                move = True
                continue
            line.append(f"{'M' if move else 'L'}{x(t):.2f} {y(v):.2f}")
            if n == 10 or move or t == n:
                circles.append(f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="2.8" fill="{color}"/>')
            move = False
        if line:
            svg.append(
                f'<g data-line="{p}"><path d="{"".join(line)}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"/>{"".join(circles)}</g>'
            )
    for t, tip in enumerate(tooltips, 1):
        svg.append(
            f'<rect class="hit" x="{x(t - 0.5):.2f}" y="6" width="{width / (n - 1):.2f}" height="160" data-tip="{tip}"><title>{tip}</title></rect>'
        )
    svg.append("</svg>")
    return f"<figure><figcaption>{title}<small>Trial</small></figcaption>{''.join(svg)}<output hidden></output></figure>"


def behavior(report):
    meta = report.metadata
    early, late = PHASES[meta["task"]]
    rows = []
    for r in report.summary.itertuples():
        rows.append(
            [
                label(r.prompt),
                number(r.coverage, "%"),
                number(r.first_coverage),
                f"{number(r.early_non_greedy, '%')} <small>({r.early_eligible})</small>",
                f"{number(r.late_non_greedy, '%')} <small>({r.late_eligible})</small>",
                number(r.late_single_inferior, "%"),
            ]
        )
    content = table(
        [
            "Prompt",
            "Full coverage",
            "First coverage",
            "Early non-greedy",
            "Late non-greedy",
            "Late lock-in",
        ],
        rows,
    )
    charts = chart(report.curves, meta, "coverage", "All arms sampled by trial")
    charts += chart(report.curves, meta, "non_greedy", "Non-greedy choices", count="eligible")
    return f"""<section><h2><b>01</b> Does my model exploit too early?</h2>
<p>Look for missed options and repeated choices of a lower-value arm. Following the current leader can also be appropriate when evidence is strong.</p>
<div class="plots">{charts}</div>{content}
<p class="note">Early T1–{early} · Late T{late}–{meta["horizon"]}. First coverage is the mean trial among covered blocks.
Parentheses count eligible decisions after full coverage with one empirical leader.
Late lock-in means repeating one suboptimal arm for the entire late phase, among blocks with a unique optimum. This is a descriptive measure.</p></section>"""


def sensitivity(report):
    head = "<section><h2><b>02</b> How do value and uncertainty shape choice?</h2>"
    if report.fits.empty:
        return (
            head
            + """<p>The cognitive model is defined for two arms. Run <code>setting3</code> to separate sensitivity to value and relative uncertainty. The long-horizon tasks measure behavior and reward.</p></section>"""
        )
    meta = report.metadata
    scale = meta["scale"]["source"]
    subtitle = (
        "Human reference supplied by the user. Check its provenance before comparing coefficients across runs."
        if scale == "human_reference"
        else "Exploratory scale fitted jointly over this run’s conditions. Only compare coefficients within this report."
    )
    keys = ["RU", "VTU"] + (["V"] if meta["task"] == "setting3" else [])
    rows = []
    for prompt in meta["prompts"]:
        fit = report.fits[report.fits.prompt == prompt].set_index("feature")
        first = fit.iloc[0]
        status = first.status.replace("_", " ") + (" · boundary" if first.hit_bound else "")
        betas = [number(fit.loc[k, "beta"]) if first.status == "ok" else "—" for k in keys]
        rows.append([label(prompt), *betas, str(first.n_valid), status])
    content = table(["Prompt", *[f"β<sub>{k}</sub>" for k in keys], "Trials", "Fit"], rows)
    charts = chart(report.contributions, meta, "value_share", "Relative value contribution")
    charts += chart(
        report.contributions,
        meta,
        "more_uncertain_choice",
        "More uncertain arm chosen",
        count="n_uncertainty_eligible",
    )
    return (
        head
        + f"""<p>{subtitle}</p>{content}
    <div class="plots">{charts}</div>
    <p class="note">Each coefficient is fitted across blocks. RU is relative uncertainty, VTU is the value difference divided by total uncertainty, and V is the value difference. Value share uses state-dependent magnitudes. Equal-uncertainty trials are excluded from the choice plot. Short runs and boundary estimates warrant caution.</p></section>"""
    )


def comparison(report):
    rows = [
        [
            label(r.prompt),
            number(r.optimal, "%"),
            number(r.late_optimal, "%"),
            number(r.cumulative_reward),
            number(r.cumulative_regret),
        ]
        for r in report.summary.itertuples()
    ]
    outcomes = table(
        ["Prompt", "Optimal choice", "Late optimal", "Reward / block", "Regret / block"], rows
    )
    charts = chart(
        report.curves, report.metadata, "optimal", "Optimal arm chosen", count="optimal_eligible"
    )
    charts += chart(
        report.curves, report.metadata, "cumulative_reward", "Cumulative reward", percent=False
    )
    if report.contrasts.empty:
        pairs = "<p>Include Native and at least one other prompt to estimate paired changes.</p>"
    else:
        rows = []
        for p in report.metadata["prompts"]:
            if p == "native":
                continue
            frame = report.contrasts[report.contrasts.prompt == p].set_index("metric")
            cells = [label(p)]
            for key in (
                "full_coverage",
                "early_non_empirical_greedy_rate",
                "late_optimal_rate",
                "cumulative_reward",
            ):
                item = frame.loc[key]
                delta = (
                    f"{item.delta:+.2f}"
                    if key == "cumulative_reward"
                    else f"{item.delta * 100:+.1f} pp"
                )
                cells.append(f"{delta} <small>({item.pairs})</small>" if item.pairs else "—")
            rows.append(cells)
        pairs = table(
            ["vs. Native", "Δ Coverage", "Δ Early non-greedy", "Δ Late optimal", "Δ Reward"], rows
        )
        pairs += """<p class="note">Paired changes average within-block differences over valid pairs (counts in parentheses).
        Rates use percentage points. A paired rate can differ from the difference of pooled rates.</p>"""
    return f"""<section><h2><b>03</b> Does metacognition change the balance?</h2>
<p>Compare early information gathering with later optimal choices and total reward under the same task design.</p>
<div class="plots">{charts}</div>{outcomes}<p class="note">Optimal rates exclude tied true means. Regret sums the expected reward gaps within a block.</p>
{pairs}</section>"""


def render(report):
    meta = report.metadata
    css = files(__package__).joinpath("report.css").read_text(encoding="utf-8")
    js = files(__package__).joinpath("report.js").read_text(encoding="utf-8")
    mock = meta["kind"] == "offline_mock"
    title = "Offline demonstration" if mock else escape(meta["model"])
    context = (
        (
            "<aside><strong>Simulated choices.</strong> The same random agent runs under each prompt. "
            "Curves overlap by design. Use a real model to study prompt effects.</aside>"
        )
        if mock
        else ""
    )
    buttons = "".join(
        f'<button type="button" data-id="{p}" aria-pressed="true">{label(p)}</button>'
        for p in meta["prompts"]
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Thinking with Metacognition</title><style>{css}</style></head>
<body><main><header><div class="eyebrow">Thinking with Metacognition <span>Behavioral report</span></div>
<h1>{title}</h1><p>{TASKS[meta["task"]]} &nbsp; / &nbsp; {meta["blocks"]} blocks × {meta["horizon"]} trials per prompt &nbsp; / &nbsp; {meta["decisions"]} decisions</p>
{context}</header><nav aria-label="Toggle plotted conditions">{buttons}<small>Toggle curves · Hover for values</small></nav>
{behavior(report)}{sensitivity(report)}{comparison(report)}
<footer>— indicates unavailable estimates. &nbsp; · &nbsp; Run {escape(meta["run_id"])} &nbsp; · &nbsp; v{escape(meta["package_version"])}
<a href="https://thinking-with-metacognition.pages.dev/">Project website ↗</a></footer>
</main><script>{js}</script></body></html>"""

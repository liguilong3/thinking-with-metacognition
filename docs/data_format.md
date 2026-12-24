# Inputs and local outputs

## What goes into the model?

Only the messages rendered by the task’s [prompt builder](../prompts/). The evaluator keeps the task seed, latent means, optimal arm and future outcomes outside the request. Five-arm prompts summarize observations per arm. The other tasks show chronological feedback from this block.

### Task schedules

The two-arm schedules contain one row per <code>subject,block</code>. All rows for the selected subject are sorted by block. The runner takes the requested prefix. Supply a CSV via <code>--templates</code> or a DataFrame via <code>templates=</code>. This illustrative Setting 3 design contains two blocks.

```csv
subject,block,mu1,mu2,cond
1,1,3,5,1
1,2,4,2,2
```

Use positive integer subject and block IDs, finite means and the [documented condition codes](tasks.md). In Setting 1, mu2 must be 0. Settings 1 and 2 omit cond. The loader also accepts a ten-row block with a trial column containing 1–10 exactly once and fixed task parameters throughout. Other columns are discarded. The long tasks generate designs from seeds.

## What stays on your machine?

<code>evaluate</code> returns an Evaluation with <code>trials</code> and <code>metadata</code>. <code>compare</code> returns a Report. Neither writes anything until you pass an output directory or call <code>report.save(path)</code>.

| Local file | Contents |
|:--|:--|
| <code>report.html</code> | Standalone interactive figures with tables and interpretation notes |
| <code>manifest.json</code> | Run ID, package and model metadata, seed or cases, conditions, design and fitted scale |
| <code>summary.csv</code> | Outcomes for each prompt within the run |
| <code>blocks.csv</code> | Per-block metrics, including counts and coverage |
| <code>curves.csv</code> | Means at each trial position and eligibility counts |
| <code>contrasts.csv</code> | Matched block changes when Native and other prompts are present |
| <code>fits.csv</code> | Two-arm coefficients and fit diagnostics |
| <code>contributions.csv</code> | Two-arm evidence contributions, shares and uncertainty-directed choices |

Output directories must be new. The CLI creates a unique directory under <code>outputs/</code> by default. Trial records are kept in memory unless you enable <code>--save-trials</code> or explicitly export <code>results.trials</code>. No automatic uploads occur.

## Trial schema

Each row contains a setting, agent ID, prompt, block, trial, choice and observed reward. The runner also records subject, root seed, optimal choice and expected regret. Two-arm rows include latent means and, for Setting 3, cond. Five-arm rows include replicate. When comparing multiple seeded cases, the pair of root seed and replicate identifies a case. The block index is unique within this run.

Use run ID to keep repeated runs separate. The analysis functions expect one row per <code>setting,agent_id,prompt,block,trial</code> and a contiguous sequence starting at 1. Keep one distinct agent ID per independent trajectory set if combining exported frames. Fit each participant separately across blocks. The runner strips provider payloads and reasoning text. Only task-specific judgments, decision mode and confidence are retained alongside the choice.

See [metric definitions](metrics.md) and [human calibration](fitting.md).

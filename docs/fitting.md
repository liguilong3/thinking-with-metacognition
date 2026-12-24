# Two-arm cognitive-model fitting

Fitting is available for `setting1`, `setting2`, and `setting3`, **not** the four-
or five-arm tasks. It characterizes sensitivity to value and uncertainty; it
does not classify every individual choice as exploration or exploitation.

The implementation adapts the original experiment's observer and bounded
probit code. It fits separate participant/agent × prompt models, not a
hierarchical mixed-effects regression.

## Two ways to set the scale

For an exploratory comparison, <code>compare(results)</code> estimates one mean and population SD per predictor across all prompt conditions of this run. The report labels this scale <code>within_run</code>. Changing the run or prompt set changes the scale. Avoid comparing these coefficients to the paper or to separately standardized runs.

For a common human reference, pass <code>compare(results, reference="human_reference.json")</code>. The low-level <code>fit_trials</code> function always requires this explicit reference. Only use the paper’s exact calibration and filters when interpreting estimates on its scale. A calibration defines predictor units. To compare with human behavior or coefficients, you also need an appropriate human baseline.

## Inputs and human reference

Supply a pandas DataFrame, or load your own CSV, with:

| Column | Meaning |
| --- | --- |
| `setting` | `setting1`, `setting2`, or `setting3` |
| `agent_id` | Independent participant/agent ID; preserve it across blocks |
| `prompt` | Condition name (use `human` for human reference observations) |
| `block`, `trial` | Positive block index and trial index 1–10 |
| `choice`, `reward` | Observed choice 1/2 and finite received reward |
| `cond` | Required for setting3: 1=RS, 2=SR, 3=RR, 4=SS |

Duplicate keys, invalid choices, missing outcomes, and changing `cond` within a
block are rejected. Rows may be unordered. Gaps in trial numbers are allowed;
only supplied observations update the observer. Do not concatenate independent
replicates under the same agent ID and block IDs.

The observer parameters are **fixed**. Human data supply one shared mean and
population standard deviation (`ddof=0`) for each predictor in each setting.
LLM conditions use that same reference. Human data are **not** used to estimate
the observer's prior or observation variances. This release includes neither
human observations nor a precomputed human reference; obtain data with the
appropriate permissions, or supply an approved aggregate reference.

```python
import json
import pandas as pd
from metacog_bench.fitting import calibrate_reference, fit_trials

human = pd.read_csv("data/human_trials.csv")  # Your canonical human observations
reference = calibrate_reference(human, apply_paper_filters=True)
# reference is JSON-serializable and contains aggregates, not trial records.
with open("human_reference.json", "x", encoding="utf-8") as stream:
    json.dump(reference, stream, indent=2, allow_nan=False)

llm_trials = pd.read_csv("outputs/my-run/trials.csv")  # From --save-trials
coefficients = fit_trials(llm_trials, reference)
```

The example above assumes the canonical columns listed in the table. Original
human files often contain `subject`, not `agent_id`, and have no `setting` or
`prompt` column. Convert those explicitly **before** calibration, for example:

```python
raw = pd.read_csv("original_human.csv")
human = raw.assign(
    agent_id="human_" + raw["subject"].astype(str),
    setting="setting1",  # Set setting2 or setting3 for the corresponding data.
    prompt="human",
)
reference = calibrate_reference(human, apply_paper_filters=True)
```

Keep the source `block`, `trial`, `choice`, `reward`, and required filtering
columns unchanged. For setting3 also retain `cond`. The loader does not infer
which setting a raw file represents or silently change participant IDs.

Never calibrate on LLM trials and label the result human-referenced. The code
requires an explicit reference, but cannot certify the provenance of data
supplied by a caller. For multiple settings, concatenate their human trial
tables before calibration. A reference must contain every setting being fitted.

`apply_paper_filters=True` applies the original human preprocessing before
building features:

- setting1/2: require `RT` in milliseconds and remove trials with RT ≥ 20,000.
- setting3: require `mu1` and `mu2`, and exclude participants whose true-best-arm
  accuracy is below 0.55. Equal means count arm 1 as best, following the source
  preprocessing.

These are human-reference filters only; `fit_trials` never applies performance
filtering to LLM trials. The default is `False` to avoid silently preprocessing
already-cleaned data. A setting entirely removed by filtering will not appear
in the resulting reference. Review excluded data before interpreting fits.

## Observer and predictors

Beliefs are recorded **before** each trial's choice/outcome, and reset at each
block. Prompt conditions and independent agents never share observer state.
Both prior means are zero.

| Setting | Prior variances | Observation variance |
| --- | --- | --- |
| setting1 | (10, 0) | 10 |
| setting2 | (100, 100) | 10 |
| setting3 | (100, 100) | Risky: 16; safe: 0.00001 |

The observer's variance is a modeling assumption, not the reward generator's
noise variance. In particular, setting3's generated risky rewards use SD 6;
the fitted observer retains observation variance 16 from the analysis.

For pre-choice means `m1,m2` and variances `s1,s2`:

- `V = m1 − m2`;
- `RU = sqrt(s1) − sqrt(s2)`;
- `TU = sqrt(s1 + s2)`;
- `VTU = V / TU`.

`build_features(trials)` returns these **unstandardized** values and beliefs.
`standardize_features(features, reference)` applies the fixed reference.
Near-constant human predictors (`std < 1e-12`) use scale 1 and are flagged in
the reference; they are not silently assigned an inferred LLM scale.

## Choice model and diagnostics

The response is 1 for choosing arm 1 and 0 for choosing arm 2. The primary
no-intercept probit models are `Hybrid` (`VTU`, `RU`) in setting1/2 and `VTURU`
(`V`, `RU`, `VTU`) in setting3. Maximum likelihood uses L-BFGS-B, zero initial
coefficients, bounds [−10, 10], and no ridge penalty. The implementation keeps
the source's numerical clipping (`eta` ±8; probabilities 1e−9 to 1−1e−9).

`fit_trials(trials, reference)` returns a long table with one row per
coefficient and columns including `feature`, `beta`, `n_trials`, `n_valid`,
`loglike`, `bic`, `converged`, `iterations`, `hit_bound`, and `status`.
Boundary fits remain in the output and are flagged. Constant-choice fits
produce NaN coefficients, not zero coefficients. Rank-deficient designs are
explicitly flagged and should not be treated as identified estimates.
Nonfinite feature rows are excluded from fitting and BIC uses `n_valid`, not
the original row count. No trial data or raw model responses are written by
these functions.

# Reading a report

Each report covers one model, one subject schedule and one task. Start with the three panels of <code>report.html</code>. The CSV files contain the underlying quantities for your run. Rates in CSV files are fractions. Percentages in the report are for display.

## 01 · Early commitment

**Coverage.** The coverage curve is the fraction of blocks in which all arms have been sampled by the end of trial *t*. First coverage averages the trial of the last new arm over covered blocks only. Always read these two numbers together.

**Non-greedy choices.** Reconstruct each arm’s empirical reward mean from earlier trials within this block. Every arm must already have been sampled. If the largest mean is unique within a tolerance of 10⁻¹², choosing a different arm counts as non-greedy. The decision that first completes coverage is ineligible. An eligible count of zero produces a missing rate. The model’s reported decision mode is stored separately.

**Late lock-in.** The report counts blocks in which the same strictly suboptimal arm is chosen throughout the late phase. It excludes blocks with tied true means. This descriptive diagnostic supplements the study measures. It cannot establish that an earlier decision was irrational.

| Task | Early | Middle | Late |
|---|---|---|---|
| Two arms | 1–5 | — | 6–10 |
| Four arms | 1–25 | — | 26–50 |
| Five arms | 1–20 | 21–50 | 51–100 |

The separate five-arm <code>suffix_failure_50</code> indicator means the optimal arm was absent throughout trials 50–100 inclusive. That window deliberately includes trial 50.

## 02 · Sensitivity and contributions

The [two-arm cognitive model](fitting.md) estimates one set of coefficients per agent and prompt across blocks. Trial-level variation comes from the evidence available before each decision.

- **Sensitivity** uses the fitted β coefficients on a common scale. Positive βRU favors the more uncertain arm, holding value predictors fixed. Correlated predictors, limited choices or boundary estimates can complicate interpretation.
- **Absolute contributions** use the magnitude of each signed coefficient × standardized predictor term. For Setting 3, add the signed V and VTU terms before taking the absolute value.
- **Relative shares** isolate the state-dependent terms. For each predictor X, use βX × X / SD(X), omitting the centering constant. Combine signed value terms as above, then average magnitudes across blocks at each trial position. Divide the mean value magnitude by the sum of the mean value and RU magnitudes. Zero total magnitude leaves both shares undefined. These shares describe model terms, not choice probabilities.
- **More uncertain arm chosen** compares pre-choice posterior standard deviations. Trials with equal uncertainties are excluded. This statistic describes an action without attributing intent.

Use the raw fit diagnostics for short, constant-choice or rank-deficient runs. The report suppresses coefficients and fitted curves when the fit status differs from <code>ok</code>. Finite estimates on the imposed bounds remain visible and flagged.

## 03 · Matched prompt changes

The optimal arm has the highest true mean. True-mean ties are excluded from optimal-choice rates. Empirical leadership uses observed rewards and can disagree with true optimality. Reward is realized cumulative reward per block. Cumulative pseudo-regret sums the true expected reward gaps for the chosen arms.

The main table pools eligible decisions **within this agent**. For coverage and cumulative outcomes it averages blocks. The pair table subtracts the Native block outcome from the guided outcome on the same block and then averages these changes over pairs with both values defined. Counts are metric-specific. For example, equal weighting of paired block rates can differ from pooling all eligible trials. Across runs, preserve the agent and model as distinct units.

The separate low-level <code>summarize_conditions</code> helper reports equal-block means as well as a pooled non-greedy rate. Curves in the report show unsmoothed means by trial position. They do not reproduce the rolling windows, bootstrap intervals or cross-model aggregation in the paper.

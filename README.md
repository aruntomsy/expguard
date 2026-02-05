# expguard

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18490952.svg)](https://doi.org/10.5281/zenodo.18490952)

expguard is an open-source **diagnostic framework** for detecting silent failures in online experiments,
particularly in complex marketplace and machine-learning–driven systems.


## Output formatting

`run_diagnostics(...)` returns a wide Pandas DataFrame intended for programmatic inspection (each check produces a
`status`, `summary`, and optional `detail_*` evidence fields). For human-readable output in notebooks, CLI runs, and
README examples, use `format_results` to render a compact view:

```python
from expguard.utils.formatting import format_results

results = run_diagnostics(df, experiment=exp, cfg=cfg)
print(format_results(results, mode="compact").to_string(index=False))
```

- `mode="compact"`: shows `check`, `status`, `summary`, plus a small set of check-specific headline stats.
- `mode="full"`: returns the original wide table (all `detail_*` columns).
- `mode="json"`: returns a dict keyed by check name (useful for logging).

expguard does **not** estimate causal effects or replace existing experimentation platforms.
Instead, it provides **early warning signals** that core experimental assumptions may be violated,
helping practitioners decide whether experiment results are reliable before acting on them.

## Data interface (experiment contract)

expguard operates on a **long-form experiment table** where each row represents an observation for a
single **randomization unit** under a single assigned experimental arm.

### Required inputs
- Randomization unit column (`Experiment.unit_col`)
- Assigned arm column (`Experiment.arm_col`)
- One or more numeric outcome metrics (`metric_cols`)

### Optional inputs
- Event timestamp (`ts_col`) → drift diagnostics
- Surface/channel (`surface_col`) → cannibalization diagnostics
- Grouping dimension (`group_col`) → interference diagnostics

Diagnostics whose required inputs are missing are **skipped by design**.

## Statistical checks used (high-level)

expguard uses simple, well-established statistical diagnostics to surface when core
experiment assumptions may be violated. These checks are intended as **reliability signals**
(not causal estimators):

- **Chi-squared goodness-of-fit (SRM):** compares observed arm counts to expected randomization
  ratios. A significant deviation suggests assignment or logging issues.
- **Population Stability Index (PSI) (drift):** measures how much a metric distribution shifts
  between early and late experiment segments. Higher PSI indicates meaningful drift.
- **Kolmogorov–Smirnov (KS) test (drift):** tests whether early and late samples are likely drawn
  from the same distribution. Low p-values indicate drift beyond random variation.
- **Cross-arm group correlation (interference):** detects coupling across arms at a group level
  (e.g., geo/market), which is consistent with interference or shared shocks.
- **Surface share-shift (cannibalization):** measures redistribution of outcomes across mutually
  exclusive surfaces/channels; large shifts can indicate reallocation rather than net lift.

expguard reports `pass`, `warn`, or `fail` based on conservative thresholds and includes supporting
statistics to guide investigation.

## License

MIT License

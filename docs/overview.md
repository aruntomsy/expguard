# expguard overview

expguard is a *diagnostic* framework. It does **not** estimate causal effects under interference or drift.
Instead, it provides **early warning signals** that common assumptions behind A/B tests may be violated.

## Data interface (contract)

expguard expects a **long-form** experiment table (a pandas DataFrame) where each row represents an
observation associated with a single **randomization unit** and a single assigned experimental arm.

### Required columns
- `unit_col` (randomization unit): e.g., `user_id`, `request_id`, `query_id`
- `arm_col` (assigned arm): e.g., `control`, `treatment`
- one or more numeric outcome metrics passed via `metric_cols`

### Optional columns (enable additional diagnostics)
- `ts_col` (event timestamp): enables drift and time-bucket regression checks
- `surface_col` (surface/channel): enables cannibalization diagnostics (structured interference)
- `group_col` (configured in `InterferenceConfig`): enables interference-by-group signals

If an optional column is missing, the corresponding diagnostic is **skipped by design**.

## Column mapping guide

| Concept | expguard field | Example column names |
|---|---|---|
| Randomization unit | `Experiment.unit_col` | `user_id`, `request_id`, `query_id` |
| Assignment arm | `Experiment.arm_col` | `arm`, `variant`, `bucket` |
| Event time | `Experiment.ts_col` | `event_time`, `request_ts` |
| Surface/channel | `Experiment.surface_col` / `CannibalizationConfig.surface_col` | `placement`, `channel` |
| Interference grouping | `InterferenceConfig.group_col` | `geo`, `market`, `seller_id` |

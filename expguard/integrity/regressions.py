from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from expguard.core.results import CheckResult

@dataclass(frozen=True)
class RegressionConfig:
    missingness_warn: float = 0.02
    missingness_fail: float = 0.05
    abrupt_drop_warn: float = 0.15  # relative drop in mean
    time_buckets: int = 10  # used if timestamp is available

def check_instrumentation_regressions(
    df: pd.DataFrame,
    arm_col: str,
    baseline_arm: str,
    treatment_arm: str,
    metric_cols: List[str],
    ts_col: Optional[str],
    cfg: RegressionConfig,
) -> CheckResult:
    details = {}
    # Missingness asymmetry
    miss = {}
    max_abs_diff = 0.0
    for m in metric_cols:
        base = df[df[arm_col] == baseline_arm][m]
        treat = df[df[arm_col] == treatment_arm][m]
        base_m = float(base.isna().mean())
        treat_m = float(treat.isna().mean())
        abs_diff = abs(treat_m - base_m)
        miss[m] = {"baseline_missing": base_m, "treatment_missing": treat_m, "abs_diff": abs_diff}
        max_abs_diff = max(max_abs_diff, abs_diff)
    details["missingness_by_metric"] = miss
    details["missingness_warn"] = cfg.missingness_warn
    details["missingness_fail"] = cfg.missingness_fail

    # Time bucket abrupt drops (optional)
    time_bucket_drops = {}
    if ts_col and ts_col in df.columns:
        d = df.copy()
        d = d.dropna(subset=[ts_col])
        if len(d) > 0:
            d = d.sort_values(ts_col)
            # bucket index
            idx = np.linspace(0, len(d), cfg.time_buckets + 1).astype(int)
            # compare first vs last bucket mean per arm for each metric
            for m in metric_cols:
                drops = {}
                for arm in [baseline_arm, treatment_arm]:
                    arm_df = d[d[arm_col] == arm]
                    if len(arm_df) < 10:
                        continue
                    arm_df = arm_df.sort_values(ts_col)
                    splits = np.linspace(0, len(arm_df), cfg.time_buckets + 1).astype(int)
                    first = arm_df.iloc[splits[0]:splits[1]][m].dropna()
                    last = arm_df.iloc[splits[-2]:splits[-1]][m].dropna()
                    if len(first) == 0 or len(last) == 0:
                        continue
                    first_mean = float(first.mean())
                    last_mean = float(last.mean())
                    rel = (last_mean - first_mean) / (abs(first_mean) + 1e-12)
                    drops[arm] = rel
                if drops:
                    time_bucket_drops[m] = drops
    details["time_bucket_drops"] = time_bucket_drops
    details["abrupt_drop_warn"] = cfg.abrupt_drop_warn

    # Determine status
    status = "pass"
    reasons = []
    if max_abs_diff >= cfg.missingness_fail:
        status = "fail"
        reasons.append(f"asymmetric missingness (max abs diff={max_abs_diff:.3f})")
    elif max_abs_diff >= cfg.missingness_warn and status != "fail":
        status = "warn"
        reasons.append(f"asymmetric missingness (max abs diff={max_abs_diff:.3f})")

    # abrupt drop check: if any arm has strong negative relative change
    max_drop = 0.0
    for m, dd in time_bucket_drops.items():
        for arm, rel in dd.items():
            max_drop = min(max_drop, float(rel))  # most negative
    if max_drop <= -cfg.abrupt_drop_warn:
        if status == "pass":
            status = "warn"
        reasons.append(f"abrupt negative shift over time (min rel={max_drop:.3f})")

    summary = "No strong instrumentation regression signals detected."
    if reasons:
        summary = "Instrumentation regression signals detected: " + "; ".join(reasons) + "."

    return CheckResult(
        name="instrumentation_regression",
        status=status,
        summary=summary,
        details=details,
    )

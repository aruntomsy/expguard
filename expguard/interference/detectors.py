from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from expguard.core.results import CheckResult
from expguard.utils.stats import safe_corr

@dataclass(frozen=True)
class InterferenceConfig:
    group_col: Optional[str] = None
    min_group_size: int = 100
    corr_threshold_warn: float = 0.10
    corr_threshold_fail: float = 0.25

def check_interference(
    df: pd.DataFrame,
    arm_col: str,
    baseline_arm: str,
    treatment_arm: str,
    metric_cols: List[str],
    cfg: InterferenceConfig,
) -> CheckResult:
    if not cfg.group_col:
        return CheckResult(
            name="interference",
            status="pass",
            summary="No group_col provided; interference check skipped.",
            details={"skipped": True},
        )
    gcol = cfg.group_col
    if gcol not in df.columns:
        return CheckResult(
            name="interference",
            status="pass",
            summary="group_col not in data; interference check skipped.",
            details={"skipped": True, "group_col": gcol},
        )

    # Ensure group sizes are adequate in both arms
    grouped = df.groupby([gcol, arm_col]).size().unstack(fill_value=0)
    if baseline_arm not in grouped.columns or treatment_arm not in grouped.columns:
        return CheckResult(
            name="interference",
            status="pass",
            summary="Missing arm(s) for interference check; skipped.",
            details={"skipped": True},
        )
    eligible_groups = grouped[(grouped[baseline_arm] >= cfg.min_group_size) & (grouped[treatment_arm] >= cfg.min_group_size)].index
    if len(eligible_groups) < 3:
        return CheckResult(
            name="interference",
            status="pass",
            summary="Insufficient eligible groups for interference check; skipped.",
            details={"skipped": True, "group_col": gcol, "n_groups": int(len(eligible_groups))},
        )

    details = {"group_col": gcol, "min_group_size": cfg.min_group_size}
    corrs_by_metric: Dict[str, float] = {}
    max_corr = -1.0

    for m in metric_cols:
        # group-level means per arm
        sub = df[df[gcol].isin(eligible_groups)][[gcol, arm_col, m]].copy()
        means = sub.groupby([gcol, arm_col])[m].mean().unstack()
        if baseline_arm not in means.columns or treatment_arm not in means.columns:
            continue
        c = safe_corr(means[baseline_arm].to_numpy(dtype=float), means[treatment_arm].to_numpy(dtype=float))
        corrs_by_metric[m] = c
        if not np.isnan(c):
            max_corr = max(max_corr, c)

    details["corrs_by_metric"] = corrs_by_metric
    details["max_corr"] = max_corr

    status = "pass"
    if max_corr >= cfg.corr_threshold_fail:
        status = "fail"
        summary = f"Strong cross-arm group correlation detected (max corr={max_corr:.3f}); interference likely."
    elif max_corr >= cfg.corr_threshold_warn:
        status = "warn"
        summary = f"Moderate cross-arm group correlation detected (max corr={max_corr:.3f}); interference possible."
    else:
        summary = "No strong interference signals detected."

    return CheckResult(name="interference", status=status, summary=summary, details=details)

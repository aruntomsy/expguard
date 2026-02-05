from dataclasses import dataclass
from typing import Dict, Optional, List
import numpy as np
import pandas as pd

from expguard.core.results import CheckResult

@dataclass(frozen=True)
class CannibalizationConfig:
    surface_col: Optional[str] = None  # Surface/channel identifier used to detect redistribution across surfaces
    share_shift_warn: float = 0.03
    share_shift_fail: float = 0.07
    min_surface_rows: int = 200

# Cannibalization rationale:
# - Cannibalization is a structured form of interference across mutually exclusive surfaces/channels.
# - Treatment may increase outcomes on one surface while decreasing them on another (redistribution).
# - Large surface share shifts with small net lift indicate reallocative effects worth investigation.
#
def check_cannibalization(
    df: pd.DataFrame,
    arm_col: str,
    baseline_arm: str,
    treatment_arm: str,
    metric: str,
    cfg: CannibalizationConfig,
) -> CheckResult:
    scol = cfg.surface_col
    if not scol:
        return CheckResult(
            name="cannibalization",
            status="pass",
            summary="No surface_col provided; cannibalization check skipped.",
            details={"skipped": True},
        )
    if scol not in df.columns:
        return CheckResult(
            name="cannibalization",
            status="pass",
            summary="surface_col not in data; cannibalization check skipped.",
            details={"skipped": True, "surface_col": scol},
        )

    # Compute per-surface deltas and share shifts
    d = df[[scol, arm_col, metric]].dropna()
    # Filter low-support surfaces
    support = d.groupby([scol, arm_col]).size().unstack(fill_value=0)
    keep = support[(support.get(baseline_arm, 0) >= cfg.min_surface_rows) & (support.get(treatment_arm, 0) >= cfg.min_surface_rows)].index
    d = d[d[scol].isin(keep)]
    if d[scol].nunique() < 2:
        return CheckResult(
            name="cannibalization",
            status="pass",
            summary="Insufficient eligible surfaces for cannibalization check; skipped.",
            details={"skipped": True, "surface_col": scol, "n_surfaces": int(d[scol].nunique())},
        )

    means = d.groupby([scol, arm_col])[metric].mean().unstack()
    if baseline_arm not in means.columns or treatment_arm not in means.columns:
        return CheckResult(
            name="cannibalization",
            status="pass",
            summary="Missing arm(s) for cannibalization check; skipped.",
            details={"skipped": True},
        )

    delta = (means[treatment_arm] - means[baseline_arm]).to_dict()
    net_lift = float((means[treatment_arm] - means[baseline_arm]).sum())

    # Surface "contribution share": normalize surface means by sum across surfaces per arm
    base_total = float(means[baseline_arm].sum())
    treat_total = float(means[treatment_arm].sum())
    base_share = (means[baseline_arm] / (base_total + 1e-12)).to_dict()
    treat_share = (means[treatment_arm] / (treat_total + 1e-12)).to_dict()
    share_shift = {k: float(abs(treat_share[k] - base_share[k])) for k in means.index}
    max_shift = float(max(share_shift.values()))
    top_surface = max(share_shift, key=lambda k: share_shift[k])

    details = {
        "metric": metric,
        "surface_col": scol,
        "net_lift": net_lift,
        "surface_delta": delta,
        "surface_share_shift": share_shift,
        "max_share_shift": max_shift,
        "top_shift_surface": str(top_surface),
    }

    status = "pass"
    if max_shift >= cfg.share_shift_fail:
        status = "fail"
        summary = f"Strong surface share shift detected (max shift={max_shift:.3f}). Net lift={net_lift:.4f}."
    elif max_shift >= cfg.share_shift_warn:
        status = "warn"
        summary = f"Moderate surface share shift detected (max shift={max_shift:.3f}). Net lift={net_lift:.4f}; check for cannibalization."
    else:
        summary = "No strong cannibalization signals detected."

    return CheckResult(name="cannibalization", status=status, summary=summary, details=details)

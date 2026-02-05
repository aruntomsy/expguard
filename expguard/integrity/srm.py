from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import pandas as pd

from expguard.utils.stats import chi_square_srm
from expguard.core.results import CheckResult

@dataclass(frozen=True)
class SRMConfig:
    p_warn: float = 0.01
    p_fail: float = 1e-4
    expected_split: Optional[Dict[str, float]] = None  # proportions by arm

def check_srm(df: pd.DataFrame, arm_col: str, arms: Tuple[str, ...], cfg: SRMConfig) -> CheckResult:
    counts = {a: int((df[arm_col] == a).sum()) for a in arms}
    chi2, p = chi_square_srm(counts, expected=cfg.expected_split)
    if p < cfg.p_fail:
        status = "fail"
    elif p < cfg.p_warn:
        status = "warn"
    else:
        status = "pass"
    summary = f"No SRM detected (p={p:.2e})." if status == "pass" else f"SRM detected (p={p:.2e})."
    return CheckResult(
        name="srm",
        status=status,
        summary=summary,
        details={
            "counts_by_arm": counts,
            "chi2_stat": chi2,
            "p_value": p,
            "p_warn": cfg.p_warn,
            "p_fail": cfg.p_fail,
        },
    )

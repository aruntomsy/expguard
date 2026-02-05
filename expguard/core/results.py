from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import pandas as pd

Status = str  # "pass" | "warn" | "fail"

@dataclass
class CheckResult:
    """Result of a single diagnostic check."""
    name: str
    status: Status
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)

@dataclass
class DiagnosticsResult:
    """Container for multiple diagnostic results."""
    experiment_id: str
    checks: List[CheckResult]

    def overall_status(self) -> Status:
        # Conservative aggregation: fail > warn > pass
        order = {"pass": 0, "warn": 1, "fail": 2}
        best = "pass"
        for c in self.checks:
            if order.get(c.status, 0) > order[best]:
                best = c.status
        return best

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for c in self.checks:
            row = {"check": c.name, "status": c.status, "summary": c.summary}
            for k, v in c.details.items():
                row[f"detail_{k}"] = v
            rows.append(row)
        return pd.DataFrame(rows)

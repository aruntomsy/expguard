import numpy as np
import pandas as pd
from expguard.drift.stability import DriftConfig, check_drift

def test_drift_skips_without_ts():
    df = pd.DataFrame({"revenue": np.random.randn(1000)})
    res = check_drift(df, ts_col=None, metric_cols=["revenue"], cfg=DriftConfig())
    assert res.details.get("skipped") is True

def test_drift_warns_with_shock():
    n = 2000
    ts = pd.to_datetime("2026-01-01") + pd.to_timedelta(np.concatenate([np.zeros(n//2), np.ones(n//2)]), unit="D")
    rev = np.concatenate([np.random.normal(0, 1, n//2), np.random.normal(1.0, 1, n//2)])
    df = pd.DataFrame({"ts": ts, "revenue": rev})
    res = check_drift(df, ts_col="ts", metric_cols=["revenue"], cfg=DriftConfig(psi_warn=0.05))
    assert res.status in ("warn", "fail")

import numpy as np
import pandas as pd
from expguard.utils.formatting import format_results

from expguard.core.experiment import Experiment
from expguard.orchestration.runner import run_diagnostics

def make_data(n=6000, seed=11):
    rng = np.random.default_rng(seed)
    # NOTE: 'unit_id' is treated as the randomization unit in this demo.
    unit_id = np.arange(n)
    arm = rng.choice(["control", "treatment"], size=n)
    day = rng.integers(0, 8, size=n)
    ts = pd.to_datetime("2026-01-01") + pd.to_timedelta(day, unit="D")

    noise = rng.normal(0, 0.2, size=n)
    revenue = 1.0 + noise

    # Introduce a temporal shock (drift) after day >= 4
    shock = (day >= 4).astype(float) * 0.25
    revenue = revenue + shock

    return pd.DataFrame({
        "unit_id": unit_id,
        "arm": arm,
        "ts": ts,
        "revenue": revenue,
    })

if __name__ == "__main__":
    df = make_data()
    exp = Experiment(experiment_id="demo_drift", unit_col="unit_id", arm_col="arm", ts_col="ts")
    res = run_diagnostics(exp, df, metric_cols=["revenue"])
    print(format_results(res, mode="compact").to_string(index=False))

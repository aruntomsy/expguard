import pandas as pd
from expguard.core.experiment import Experiment
from expguard.orchestration.runner import run_diagnostics

def test_runner_smoke():
    df = pd.DataFrame({
        "unit_id": [1,2,3,4],
        "arm": ["control","control","treatment","treatment"],
        "revenue": [1.0, 1.1, 1.2, 1.3],
    })
    exp = Experiment(experiment_id="x", unit_col="unit_id", arm_col="arm")
    res = run_diagnostics(exp, df, metric_cols=["revenue"])
    assert res.experiment_id == "x"
    assert len(res.checks) >= 1

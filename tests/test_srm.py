import pandas as pd
from expguard.integrity.srm import SRMConfig, check_srm

def test_srm_pass_balanced():
    df = pd.DataFrame({"arm": ["control"] * 500 + ["treatment"] * 500})
    res = check_srm(df, arm_col="arm", arms=("control", "treatment"), cfg=SRMConfig())
    assert res.status == "pass"

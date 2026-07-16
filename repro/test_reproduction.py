import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"


def s():
    return json.loads((OUT / "summary.json").read_text())


def test_c1_verified():
    assert s()["claim_1"] == "verified"


def test_c2_verified():
    assert s()["claim_2"] == "verified"


def test_c1_rate_near_one_over_sqrt_n():
    assert -0.62 < s()["median_slope"] < -0.42   # ~ -1/2


def test_c2_hardmax_degradation():
    assert s()["degradation"] > 0.20 and s()["slope_beta_max"] > -0.30

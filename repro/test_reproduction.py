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


def full():
    return json.loads((OUT / "full" / "full_summary.json").read_text())


def test_full_claim1_uses_analytic_multidimensional_references():
    claim = full()["claim_1"]
    assert claim["population_reference"] == "analytic (no Monte Carlo proxy)"
    assert claim["dimensions"] == [2, 8, 32]
    assert claim["distributions"] == ["hypercube", "hypersphere"]
    assert len(claim["cases"]) == 6
    assert claim["all_cases_near_minus_half"]
    assert -0.53 < claim["median_slope"] < -0.47


def test_full_claim2_matches_exact_hardmax_asymptotics():
    claim = full()["claim_2"]
    assert claim["max_n"] == 2 ** 24
    assert claim["trials_per_n"] == 200_000
    assert -0.57 < claim["gaussian_mean_abs_loglog_slope"] < -0.43
    assert -1.12 < claim["gaussian_mean_square_loglog_slope"] < -0.88
    assert 0.9 < claim["tail_mean_abs_ratio_to_exact_constant"] < 1.1
    assert 0.9 < claim["tail_mean_square_ratio_to_exact_constant"] < 1.1


def test_full_claim2_negative_control_was_executed():
    claim = full()["claim_2"]
    assert claim["compact_uniform_control_executed"] is True
    assert -0.55 < claim["compact_uniform_polynomial_n_slope"] < -0.45
    assert claim["softmax_to_hardmax_error_reduction"] > 20
    assert claim["claim_pass"] is True

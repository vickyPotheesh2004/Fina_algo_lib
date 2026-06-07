from fina_algo_lib.algorithms.valuation import (
    dcf_valuation,
    npv,
    scenario_analysis,
    sensitivity_1d,
    wacc,
)


def test_npv_wacc():
    assert round(npv(0.1, [-100, 60, 60]), 6) == round(4.132231404958667, 6)
    assert round(wacc(60, 40, 0.12, 0.08, 0.25), 6) == 0.096


def test_dcf_sensitivity_scenario():
    dcf = dcf_valuation([100, 110, 121], 0.1, 0.03)
    assert dcf > 1000
    assert sensitivity_1d(100, [-0.1, 0, 0.1]) == [90.0, 100, 110.00000000000001]
    s = scenario_analysis(
        {"revenue": 1000, "margin": 0.2},
        {"bull": {"margin": 0.25}, "bear": {"revenue": 900, "margin": 0.15}},
    )
    assert s["bull"] == 250
    assert s["bear"] == 135
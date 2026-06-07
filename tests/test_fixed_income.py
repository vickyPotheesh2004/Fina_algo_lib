from fina_algo_lib.algorithms.fixed_income import (
    bond_price,
    convexity,
    macaulay_duration,
    modified_duration,
    ytm_from_price,
)


def test_bond_price_and_ytm():
    price = bond_price(1000, 0.05, 0.05, 5)
    assert round(price, 6) == 1000.0
    y = ytm_from_price(price, 1000, 0.05, 5)
    assert round(y, 4) == 0.05


def test_duration_convexity():
    d = macaulay_duration(1000, 0.05, 0.06, 5)
    md = modified_duration(1000, 0.05, 0.06, 5)
    c = convexity(1000, 0.05, 0.06, 5)
    assert d > 0
    assert md > 0
    assert c > 0
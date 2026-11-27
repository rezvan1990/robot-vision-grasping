import pytest

from vggrasp.cost import estimate_cost


def test_cost_is_labeled_and_the_arithmetic_is_exact():
    out = estimate_cost(
        success_rate=0.5,
        seconds_per_pick=0.2,
        picks_per_shift=100,
        shifts_per_year=200,
        wage_per_hour=30,
        seconds_to_recover=20,
    )
    assert out["not_a_measurement"] is True
    assert out["failures_per_year"] == 100 * 200 * 0.5
    assert out["robot_hours_per_year"] == pytest.approx(100 * 200 * 0.2 / 3600)
    assert out["recovery_labor_usd"] == pytest.approx(100 * 200 * 0.5 * 20 / 3600 * 30)


def test_cost_rejects_a_rate_above_one():
    with pytest.raises(ValueError):
        estimate_cost(
            success_rate=1.2,
            seconds_per_pick=0.1,
            picks_per_shift=1,
            shifts_per_year=1,
            wage_per_hour=1,
            seconds_to_recover=1,
        )

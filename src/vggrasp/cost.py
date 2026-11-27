"""Parametric time and labor calculator.

The arithmetic is not a measurement. A measured success rate or a measured
seconds-per-pick may be passed in as inputs; the dollar figure and the
projected hours are what those inputs imply under the other numbers the
caller typed. Nothing here was observed in a plant.
"""

from __future__ import annotations


def estimate_cost(
    *,
    success_rate: float,
    seconds_per_pick: float,
    picks_per_shift: float,
    shifts_per_year: float,
    wage_per_hour: float,
    seconds_to_recover: float,
) -> dict:
    """Project robot time and recovery labor from inputs.

    ``success_rate`` and ``seconds_per_pick`` can be measurements from
    ``results/summary.json``. Every other argument is an assumption.
    The returned costs are labeled ``not_a_measurement``.
    """
    if not 0.0 <= success_rate <= 1.0:
        raise ValueError("success_rate must be between 0 and 1")
    if min(seconds_per_pick, picks_per_shift, shifts_per_year, wage_per_hour, seconds_to_recover) < 0:
        raise ValueError("time and money inputs must be non-negative")
    picks = float(picks_per_shift) * float(shifts_per_year)
    failures = picks * (1.0 - float(success_rate))
    robot_hours = picks * float(seconds_per_pick) / 3600.0
    recovery_hours = failures * float(seconds_to_recover) / 3600.0
    recovery_labor_usd = recovery_hours * float(wage_per_hour)
    return {
        "not_a_measurement": True,
        "label": "parametric estimate, not an observed cost or an observed duration",
        "inputs": {
            "success_rate": float(success_rate),
            "seconds_per_pick": float(seconds_per_pick),
            "picks_per_shift": float(picks_per_shift),
            "shifts_per_year": float(shifts_per_year),
            "wage_per_hour": float(wage_per_hour),
            "seconds_to_recover": float(seconds_to_recover),
        },
        "picks_per_year": picks,
        "failures_per_year": failures,
        "robot_hours_per_year": robot_hours,
        "recovery_hours_per_year": recovery_hours,
        "recovery_labor_usd": recovery_labor_usd,
    }

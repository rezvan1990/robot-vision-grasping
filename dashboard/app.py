"""Streamlit view of results/summary.json, plus the cost calculator.

The calculator is not a measurement. Rates shown above it are, when the
summary file is the one written by the benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from vggrasp.cost import estimate_cost

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary.json"


def _load():
    if not SUMMARY.exists():
        return None
    return json.loads(SUMMARY.read_text())


def main() -> None:
    st.set_page_config(page_title="Grasp trials", layout="wide")
    st.title("Pick trials")
    summary = _load()
    if summary is None:
        st.warning("No results/summary.json yet. Run python -m vggrasp.benchmark.")
        measured_rate = None
        measured_seconds = None
    else:
        st.caption(summary["success_definition"])
        rows = []
        for cell in summary["cells"]:
            rows.append(
                {
                    "method": cell["method"],
                    "clutter": cell["clutter"],
                    "camera": cell["camera"],
                    "noise_m": cell["noise_m"],
                    "successes": cell["successes"],
                    "trials": cell["trials"],
                    "rate": None if cell["rate"] is None else round(cell["rate"], 3),
                    "mean_seconds": None
                    if cell["mean_seconds"] is None
                    else round(cell["mean_seconds"], 3),
                }
            )
        st.dataframe(rows, use_container_width=True)
        st.subheader("Failure counts, main grid")
        st.json(summary.get("failures_main", {}))
        focus = next(
            (
                cell
                for cell in summary["cells"]
                if cell["method"] == "antipodal"
                and cell["clutter"] == 3
                and cell["camera"] == "overhead"
                and float(cell["noise_m"]) == 0.0
            ),
            None,
        )
        measured_rate = None if focus is None else focus["rate"]
        measured_seconds = None if focus is None else focus["mean_seconds"]
        if focus is not None:
            st.caption(
                "The form below starts from the antipodal, 3-object, overhead, "
                f"no-noise cell: {focus['successes']}/{focus['trials']} in "
                f"{focus['mean_seconds']:.3f} s. That rate is a measurement. "
                "The dollars are not."
            )

    st.header("Cost calculator — not a measurement")
    st.caption(
        "Projected hours and labor. Nothing here was observed in a plant. "
        "Economic fields are examples until you change them."
    )
    col1, col2, col3 = st.columns(3)
    rate = col1.number_input("Success rate", 0.0, 1.0, 0.5 if measured_rate is None else float(measured_rate))
    seconds = col2.number_input(
        "Seconds per pick",
        0.0,
        100.0,
        0.3 if measured_seconds is None else float(measured_seconds),
    )
    picks = col3.number_input("Picks per shift", 0.0, 100000.0, 200.0)
    shifts = col1.number_input("Shifts per year", 0.0, 1000.0, 250.0)
    wage = col2.number_input("Wage per hour (example)", 0.0, 1000.0, 25.0)
    recover = col3.number_input("Seconds to recover a miss (example)", 0.0, 3600.0, 30.0)
    estimate = estimate_cost(
        success_rate=float(rate),
        seconds_per_pick=float(seconds),
        picks_per_shift=float(picks),
        shifts_per_year=float(shifts),
        wage_per_hour=float(wage),
        seconds_to_recover=float(recover),
    )
    st.json(estimate)


main()

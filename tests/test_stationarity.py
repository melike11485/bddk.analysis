from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("statsmodels")

from stationarity import (  # noqa: E402
    apply_difference_plan,
    adf_report_frame,
    adf_test_series,
    fit_difference_plan,
    dfgls_test_series,
    kpss_test_series,
    pp_test_series,
    stationarity_consensus,
    zivot_andrews_test_series,
)


def test_adf_separates_stationary_ar1_from_random_walk() -> None:
    rng = np.random.default_rng(71)
    innovations = rng.normal(size=360)
    stationary = np.zeros(360)
    for index in range(1, len(stationary)):
        stationary[index] = 0.45 * stationary[index - 1] + innovations[index]
    random_walk = np.cumsum(rng.normal(size=360))

    stable_result = adf_test_series(
        pd.Series(stationary), transformation="level"
    )
    walk_result = adf_test_series(
        pd.Series(random_walk), transformation="level"
    )

    assert stable_result.stationary_at_alpha
    assert stable_result.p_value is not None and stable_result.p_value < 0.05
    assert not walk_result.stationary_at_alpha
    assert walk_result.p_value is not None and walk_result.p_value >= 0.05


def test_adf_report_handles_groups_and_constant_series() -> None:
    data = pd.DataFrame({
        "group": ["Kamu"] * 30 + ["Yabancı"] * 30,
        "constant": [1.0] * 60,
    })
    report = adf_report_frame(
        data,
        columns=["constant"],
        group_column="group",
    )
    assert report["group"].tolist() == ["Kamu", "Yabancı"]
    assert report["status"].eq("constant_series").all()


def test_kpss_complements_adf_and_consensus_requires_agreement() -> None:
    rng = np.random.default_rng(83)
    innovations = rng.normal(size=420)
    stationary = np.zeros(420)
    for index in range(1, len(stationary)):
        stationary[index] = 0.35 * stationary[index - 1] + innovations[index]
    random_walk = np.cumsum(rng.normal(size=420))

    stable_adf = adf_test_series(pd.Series(stationary))
    stable_kpss = kpss_test_series(pd.Series(stationary))
    walk_adf = adf_test_series(pd.Series(random_walk))
    walk_kpss = kpss_test_series(pd.Series(random_walk))

    assert stable_kpss.stationary_at_alpha
    assert stationarity_consensus(stable_adf, stable_kpss) == (
        True,
        True,
        "confirmed_stationary",
    )
    assert not walk_kpss.stationary_at_alpha
    assert stationarity_consensus(walk_adf, walk_kpss) == (
        False,
        True,
        "confirmed_nonstationary",
    )


def test_pp_dfgls_and_zivot_andrews_return_auditable_results() -> None:
    rng = np.random.default_rng(91)
    innovations = rng.normal(size=420)
    stationary = np.zeros(420)
    for index in range(1, len(stationary)):
        stationary[index] = 0.25 * stationary[index - 1] + innovations[index]

    pp = pp_test_series(pd.Series(stationary))
    dfgls = dfgls_test_series(pd.Series(stationary))
    za = zivot_andrews_test_series(pd.Series(stationary))

    assert pp.stationary_at_alpha and pp.p_value is not None
    assert dfgls.stationary_at_alpha and dfgls.p_value is not None
    assert za.p_value is not None
    assert za.break_index is not None


def test_difference_plan_is_fit_on_training_and_uses_true_second_difference() -> None:
    rng = np.random.default_rng(5)
    training = pd.DataFrame({"x": np.cumsum(np.cumsum(rng.normal(size=180)))})
    plan = fit_difference_plan(training.iloc[:140], columns=["x"])
    assert plan["x"].selected_on_observations <= 140
    assert plan["x"].difference_order in {1, 2}
    assert plan["x"].kpss_p_value is not None
    assert plan["x"].pp_p_value is not None
    assert plan["x"].dfgls_p_value is not None
    assert plan["x"].za_p_value is not None
    assert plan["x"].decision_status in {
        "confirmed_stationary",
        "confirmed_nonstationary",
        "conflict_break_or_trend",
        "inconclusive_low_power",
    }

    transformed = apply_difference_plan(training, plan)
    expected = training["x"].copy()
    for _ in range(plan["x"].difference_order):
        expected = expected.diff()
    pd.testing.assert_series_equal(transformed["x"], expected, check_names=False)

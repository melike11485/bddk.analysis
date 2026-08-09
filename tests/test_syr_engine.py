from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from syr_engine import (  # noqa: E402
    add_forward_target,
    add_lagged_features,
    decompose_syr_change,
    monthly_from_year_to_date,
)


def test_syr_decomposition_reconciles_exactly() -> None:
    result = decompose_syr_change(120, 1_000, 132, 1_100)
    reconstructed = result["capital_effect_pp"] + result["rwa_effect_pp"]
    assert abs(reconstructed - result["observed_change_pp"]) < 1e-12
    assert abs(result["reconciliation_error_pp"]) < 1e-12


def test_year_to_date_flow_resets_in_january() -> None:
    data = pd.DataFrame({
        "Kırılım": ["Kamu"] * 4,
        "Dönem": ["2025-11", "2025-12", "2026-01", "2026-02"],
        "Birikimli Kâr": [100, 145, 18, 42],
    })
    monthly = monthly_from_year_to_date(data, value_column="Birikimli Kâr")
    assert monthly.tolist() == [100, 45, 18, 24]


def test_lags_do_not_cross_group_boundaries() -> None:
    data = pd.DataFrame({
        "Kırılım": ["Kamu", "Kamu", "Yerli Özel", "Yerli Özel"],
        "Dönem": ["2026-01", "2026-02", "2026-01", "2026-02"],
        "Kur": [30.0, 31.0, 30.0, 31.0],
    })
    lagged = add_lagged_features(data, feature_columns=["Kur"], lags=[1])
    first_rows = lagged.groupby("Kırılım", sort=False).head(1)
    assert first_rows["Kur_lag1"].isna().all()
    assert lagged.groupby("Kırılım", sort=False).tail(1)["Kur_lag1"].tolist() == [30.0, 30.0]


def test_forward_target_uses_exact_calendar_horizon() -> None:
    data = pd.DataFrame({
        "Kırılım": ["Kamu", "Kamu", "Kamu"],
        "Dönem": ["2026-01", "2026-02", "2026-04"],
        "SYR": [15.0, 15.4, 16.2],
    })
    targeted = add_forward_target(
        data,
        value_column="SYR",
        horizon_months=2,
    )
    assert pd.isna(targeted.loc[0, "SYR_h2_future"])
    assert targeted.loc[1, "SYR_h2_future"] == 16.2
    assert abs(targeted.loc[1, "SYR_h2_change"] - 0.8) < 1e-12

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from banking_features import build_banking_features, pivot_bddk_long  # noqa: E402


def test_pivot_maps_bddk_labels_to_internal_keys() -> None:
    long = pd.DataFrame({
        "Dönem": ["2026-01", "2026-01"],
        "Kırılım": ["Kamu", "Kamu"],
        "Gösterge": [
            "Sermaye Yeterliliği Standart Rasyosu (%)",
            "Kredi / Mevduat Oranı (%)",
        ],
        "Değer": [18.5, 96.0],
    })
    wide = pivot_bddk_long(long)
    assert wide.loc[0, "syr"] == 18.5
    assert wide.loc[0, "loan_to_deposit_ratio"] == 96.0


def test_engineered_ratios_are_explicit_proxies() -> None:
    data = pd.DataFrame({
        "Dönem": ["2026-01", "2026-02"],
        "Kırılım": ["Kamu", "Kamu"],
        "syr": [12.0, 12.5],
        "legal_equity": [120.0, 137.5],
        "total_rwa": [1_000.0, 1_100.0],
        "credit_rwa": [850.0, 900.0],
        "market_rwa": [50.0, 70.0],
        "operational_rwa": [100.0, 130.0],
        "loans_total": [600.0, 660.0],
        "loans_fx": [180.0, 198.0],
        "npl": [18.0, 22.0],
        "npl_ratio": [3.2, 3.5],
        "stage2_allowance": [12.0, 15.0],
        "fx_net_position": [6.0, 5.5],
        "fx_net_position_equity": [5.0, 4.0],
        "deposits_total": [500.0, 550.0],
        "deposits_fx": [200.0, 231.0],
        "loan_to_deposit_ratio": [120.0, 120.0],
        "banks_debt": [50.0, 55.0],
        "repo_funding": [25.0, 20.0],
        "issued_securities": [25.0, 35.0],
    })
    featured = build_banking_features(data)
    latest = featured.iloc[-1]

    assert latest["syr_calculated_pct"] == 12.5
    assert latest["credit_rwa_share_pct"] == 100 * 900 / 1_100
    assert latest["deposit_dollarization_pct"] == 42.0
    assert latest["loan_to_deposit_calculated_pct"] == 120.0
    assert latest["stage2_allowance_to_loans_intensity_pct"] == 100 * 15 / 660
    assert "stage2_loan_share_pct" not in featured
    assert "lcr_pct" not in featured


def test_growth_uses_exact_month_and_never_crosses_groups() -> None:
    data = pd.DataFrame({
        "Dönem": [
            "2026-01", "2026-02", "2026-04",
            "2026-01", "2026-02", "2026-03",
        ],
        "Kırılım": ["Kamu"] * 3 + ["Yerli Özel"] * 3,
        "loans_total": [100.0, 110.0, 150.0, 1_000.0, 1_050.0, 1_155.0],
    })
    featured = build_banking_features(data)
    kamu = featured.loc[featured["Kırılım"].eq("Kamu")].reset_index(drop=True)
    private = featured.loc[
        featured["Kırılım"].eq("Yerli Özel")
    ].reset_index(drop=True)

    assert abs(kamu.loc[1, "loans_total_mom_pct"] - 10.0) < 1e-12
    assert pd.isna(kamu.loc[2, "loans_total_mom_pct"])
    assert abs(private.loc[2, "loans_total_mom_pct"] - 10.0) < 1e-12

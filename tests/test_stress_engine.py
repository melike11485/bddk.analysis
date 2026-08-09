from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PANEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANEL_DIR))

from stress_engine import run_capital_stress  # noqa: E402


def latest_balance_sheet() -> pd.Series:
    return pd.Series({
        "source_period": pd.Period("2026-06", freq="M"),
        "current_syr": 16.0,
        "total_loans": 1_000.0,
        "legal_equity": 160.0,
        "total_risk_exposure": 1_000.0,
        "credit_risk_exposure": 850.0,
        "market_risk_exposure": 50.0,
        "operational_risk_exposure": 100.0,
        "fx_position_ratio": -2.0,
        "npl_ratio": 3.0,
    })


def test_base_stress_reconciles_to_starting_syr() -> None:
    result = run_capital_stress(latest_balance_sheet(), segment="Sektör")
    base = result.scenario_results.set_index("Senaryo").loc["Baz"]
    assert np.isclose(base["Stresli SYR (%)"], 16.0)
    assert np.isclose(base["SYR değişimi (yp)"], 0.0)


def test_adverse_scenarios_reduce_capital_and_raise_rav() -> None:
    result = run_capital_stress(latest_balance_sheet(), segment="Kamu")
    scenarios = result.scenario_results.set_index("Senaryo")
    assert (
        scenarios.loc["Şiddetli olumsuz", "Stresli SYR (%)"]
        < scenarios.loc["Olumsuz", "Stresli SYR (%)"]
        < scenarios.loc["Baz", "Stresli SYR (%)"]
    )
    assert (
        scenarios.loc["Şiddetli olumsuz", "Stresli toplam RAV"]
        > scenarios.loc["Baz", "Stresli toplam RAV"]
    )
    adverse_bridge = result.capital_bridge.loc[
        result.capital_bridge["Senaryo"].eq("Olumsuz")
    ]
    assert adverse_bridge.loc[
        adverse_bridge["Köprü kalemi"].eq("İlave NPL kredi zararı"),
        "Etki",
    ].iloc[0] < 0

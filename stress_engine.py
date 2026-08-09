"""Şeffaf sermaye/RAV köprüsüyle deterministik SYR stres duyarlılıkları."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StressScenario:
    name: str
    fx_shock_pct: float
    rate_shock_bp: float
    npl_shock_pp: float
    credit_rav_growth_pct: float
    operational_rav_growth_pct: float
    loss_given_default_pct: float
    duration_years: float
    valuation_pass_through: float


DEFAULT_STRESS_SCENARIOS: tuple[StressScenario, ...] = (
    StressScenario(
        name="Baz",
        fx_shock_pct=0.0,
        rate_shock_bp=0.0,
        npl_shock_pp=0.0,
        credit_rav_growth_pct=0.0,
        operational_rav_growth_pct=0.0,
        loss_given_default_pct=45.0,
        duration_years=2.0,
        valuation_pass_through=0.15,
    ),
    StressScenario(
        name="Olumsuz",
        fx_shock_pct=25.0,
        rate_shock_bp=625.0,
        npl_shock_pp=1.5,
        credit_rav_growth_pct=5.0,
        operational_rav_growth_pct=3.0,
        loss_given_default_pct=45.0,
        duration_years=2.0,
        valuation_pass_through=0.15,
    ),
    StressScenario(
        name="Şiddetli olumsuz",
        fx_shock_pct=45.0,
        rate_shock_bp=1_100.0,
        npl_shock_pp=3.0,
        credit_rav_growth_pct=10.0,
        operational_rav_growth_pct=6.0,
        loss_given_default_pct=55.0,
        duration_years=2.5,
        valuation_pass_through=0.20,
    ),
)


@dataclass
class StressTestResult:
    segment: str
    period: pd.Period
    baseline_syr: float
    scenario_results: pd.DataFrame
    capital_bridge: pd.DataFrame
    rav_bridge: pd.DataFrame
    assumptions: pd.DataFrame


def _finite_nonnegative(row: pd.Series, column: str) -> float:
    value = float(pd.to_numeric(row.get(column), errors="coerce"))
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"Stres motoru için geçersiz {column}: {value}")
    return value


def run_capital_stress(
    latest: pd.Series,
    *,
    segment: str,
    scenarios: Sequence[StressScenario] = DEFAULT_STRESS_SCENARIOS,
    bddk_target_ratio: float = 12.0,
    basel_minimum_ratio: float = 8.0,
    npl_rav_multiplier: float = 2.0,
    market_fx_multiplier: float = 0.25,
) -> StressTestResult:
    """Kur, faiz ve NPL şoklarını sermaye ve RAV köprüsüne uygular.

    Bu fonksiyon düzenleyici sermaye hesabını taklit etmez. Her kanalın
    varsayımı görünür olan, yeniden üretilebilir bir top-down duyarlılıktır.
    """

    required = {
        "source_period",
        "current_syr",
        "total_loans",
        "legal_equity",
        "total_risk_exposure",
        "credit_risk_exposure",
        "market_risk_exposure",
        "operational_risk_exposure",
        "fx_position_ratio",
        "npl_ratio",
    }
    missing = required.difference(latest.index)
    if missing:
        raise ValueError(
            "Stres motoru için eksik alanlar: " + ", ".join(sorted(missing))
        )

    total_loans = _finite_nonnegative(latest, "total_loans")
    legal_equity = _finite_nonnegative(latest, "legal_equity")
    total_rav = _finite_nonnegative(latest, "total_risk_exposure")
    credit_rav = _finite_nonnegative(latest, "credit_risk_exposure")
    market_rav = _finite_nonnegative(latest, "market_risk_exposure")
    operational_rav = _finite_nonnegative(
        latest,
        "operational_risk_exposure",
    )
    if legal_equity == 0 or total_rav == 0:
        raise ValueError("Stres motorunda özkaynak ve toplam RAV pozitif olmalıdır")
    official_syr = float(latest["current_syr"])
    fx_position_ratio = float(latest["fx_position_ratio"])
    npl_ratio = float(latest["npl_ratio"])
    other_rav = max(total_rav - credit_rav - market_rav - operational_rav, 0.0)

    result_rows: list[dict[str, object]] = []
    capital_rows: list[dict[str, object]] = []
    rav_rows: list[dict[str, object]] = []
    assumption_rows: list[dict[str, object]] = []

    for scenario in scenarios:
        fx_capital_effect = (
            legal_equity
            * (fx_position_ratio / 100)
            * (scenario.fx_shock_pct / 100)
        )
        incremental_npl_loss = (
            total_loans
            * (scenario.npl_shock_pp / 100)
            * (scenario.loss_given_default_pct / 100)
        )
        interest_valuation_loss = (
            market_rav
            * (scenario.rate_shock_bp / 10_000)
            * scenario.duration_years
            * scenario.valuation_pass_through
        )
        stressed_capital = max(
            legal_equity
            + fx_capital_effect
            - incremental_npl_loss
            - interest_valuation_loss,
            0.0,
        )

        npl_rav_uplift = (
            scenario.npl_shock_pp / 100
        ) * npl_rav_multiplier
        stressed_credit_rav = credit_rav * (
            1
            + scenario.credit_rav_growth_pct / 100
            + npl_rav_uplift
        )
        stressed_market_rav = market_rav * (
            1
            + scenario.rate_shock_bp / 10_000 * scenario.duration_years
            + abs(scenario.fx_shock_pct) / 100 * market_fx_multiplier
        )
        stressed_operational_rav = operational_rav * (
            1 + scenario.operational_rav_growth_pct / 100
        )
        stressed_total_rav = (
            stressed_credit_rav
            + stressed_market_rav
            + stressed_operational_rav
            + other_rav
        )
        stressed_syr = (
            100 * stressed_capital / stressed_total_rav
            if stressed_total_rav > 0
            else np.nan
        )
        result_rows.append({
            "Senaryo": scenario.name,
            "Başlangıç SYR (%)": official_syr,
            "Stresli SYR (%)": stressed_syr,
            "SYR değişimi (yp)": stressed_syr - official_syr,
            "BDDK %12 tamponu (yp)": stressed_syr - bddk_target_ratio,
            "Basel %8 tamponu (yp)": stressed_syr - basel_minimum_ratio,
            "Stresli özkaynak": stressed_capital,
            "Stresli toplam RAV": stressed_total_rav,
            "BDDK hedef altı": stressed_syr < bddk_target_ratio,
            "Basel asgari altı": stressed_syr < basel_minimum_ratio,
        })
        capital_rows.extend([
            {
                "Senaryo": scenario.name,
                "Köprü kalemi": "Başlangıç yasal özkaynak",
                "Etki": legal_equity,
            },
            {
                "Senaryo": scenario.name,
                "Köprü kalemi": "Kur pozisyonu etkisi",
                "Etki": fx_capital_effect,
            },
            {
                "Senaryo": scenario.name,
                "Köprü kalemi": "İlave NPL kredi zararı",
                "Etki": -incremental_npl_loss,
            },
            {
                "Senaryo": scenario.name,
                "Köprü kalemi": "Faiz/değerleme zararı",
                "Etki": -interest_valuation_loss,
            },
            {
                "Senaryo": scenario.name,
                "Köprü kalemi": "Stresli özkaynak",
                "Etki": stressed_capital,
            },
        ])
        rav_rows.extend([
            {
                "Senaryo": scenario.name,
                "RAV kalemi": "Kredi riski",
                "Başlangıç": credit_rav,
                "Stresli": stressed_credit_rav,
            },
            {
                "Senaryo": scenario.name,
                "RAV kalemi": "Piyasa riski",
                "Başlangıç": market_rav,
                "Stresli": stressed_market_rav,
            },
            {
                "Senaryo": scenario.name,
                "RAV kalemi": "Operasyonel risk",
                "Başlangıç": operational_rav,
                "Stresli": stressed_operational_rav,
            },
            {
                "Senaryo": scenario.name,
                "RAV kalemi": "Diğer / mutabakat",
                "Başlangıç": other_rav,
                "Stresli": other_rav,
            },
        ])
        assumption_rows.append({
            "Senaryo": scenario.name,
            "Kur şoku (%)": scenario.fx_shock_pct,
            "Faiz şoku (bp)": scenario.rate_shock_bp,
            "NPL şoku (yp)": scenario.npl_shock_pp,
            "Kredi RAV hacim artışı (%)": scenario.credit_rav_growth_pct,
            "LGD (%)": scenario.loss_given_default_pct,
            "Süre vekili (yıl)": scenario.duration_years,
            "Değerleme geçişi": scenario.valuation_pass_through,
            "Başlangıç NPL (%)": npl_ratio,
        })

    return StressTestResult(
        segment=segment,
        period=pd.Period(latest["source_period"], freq="M"),
        baseline_syr=official_syr,
        scenario_results=pd.DataFrame(result_rows),
        capital_bridge=pd.DataFrame(capital_rows),
        rav_bridge=pd.DataFrame(rav_rows),
        assumptions=pd.DataFrame(assumption_rows),
    )

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_lab import (  # noqa: E402
    MODEL_ITEMS,
    TARGET_ITEM,
    _decumulate_ytd,
    _family_constrained_union,
    build_component_history,
    build_model_frame,
)


def synthetic_long() -> pd.DataFrame:
    periods = pd.period_range("2014-01", periods=30, freq="M")
    series: dict[str, np.ndarray] = {
        TARGET_ITEM: 16 + np.linspace(0, 1, len(periods)),
        "Toplam Krediler": 100 * (1.02 ** np.arange(len(periods))),
        "Yasal Özkaynak": np.linspace(160, 272, len(periods)),
        "Takipteki Alacaklar / Toplam Nakdi Krediler (%)": np.linspace(3, 2, len(periods)),
        "Takipteki Alacaklar Karşılığı / Brüt Takipteki Alacaklar (%)": np.linspace(70, 75, len(periods)),
        "YP Net Genel Pozisyon / Yasal Özkaynak (%)": np.linspace(-2, 1, len(periods)),
        "Kredi / Mevduat Oranı (%)": np.linspace(95, 102, len(periods)),
        "Likidite Yeterlilik Oranı · 1 Ay": np.linspace(120, 125, len(periods)),
        "Risk Ağırlıklı Kalemler Toplamı": np.linspace(1000, 1600, len(periods)),
        "Kredi Riskine Esas Tutar": np.linspace(850, 1350, len(periods)),
        "Piyasa Riskine Esas Tutar": np.linspace(50, 80, len(periods)),
        "Operasyonel Riske Esas Tutar": np.linspace(100, 170, len(periods)),
        "Mevduat (Katılım Fonu)": np.linspace(500, 900, len(periods)),
        "YP Mevduat / Katılım Fonu · Yurt İçi": np.linspace(150, 300, len(periods)),
        "Tüketici Kredileri": np.linspace(80, 140, len(periods)),
        "Kredi Kartları": np.linspace(30, 60, len(periods)),
        "Bankalara Borçlar": np.linspace(90, 160, len(periods)),
        "Repo İşlemlerinden Sağlanan Fonlar": np.linspace(40, 70, len(periods)),
        "İhraç Edilen Menkul Kıymetler": np.linspace(25, 45, len(periods)),
        "Bilanço İçi YP Yükümlülükler": np.linspace(300, 500, len(periods)),
        "Döviz Yükümlülükleri Toplamı": np.linspace(400, 650, len(periods)),
        "Dövize Endeksli Varlıklar": np.linspace(5, 12, len(periods)),
        "Döviz Varlıkları Toplamı": np.linspace(380, 600, len(periods)),
        "Risk Ağırlığı %100 Olan Kalemler": np.linspace(500, 850, len(periods)),
        "Risk Ağırlığı %150 Olan Kalemler": np.linspace(3, 6, len(periods)),
        "Risk Ağırlığı %200 Olan Kalemler": np.linspace(1, 3, len(periods)),
        "Beklenen Zarar Karşılıkları": np.linspace(20, 35, len(periods)),
        "Takipteki Alacaklar": np.linspace(25, 40, len(periods)),
        # BDDK Kar Zarar tablosu gibi yıl içi kümülatif (Ocak'ta sıfırlanır).
        "Dönem Net Karı (Zararı)": np.tile(
            np.arange(1, 13) * 10.0, 3
        )[: len(periods)],
        "Net Faiz (Kar Payı) Geliri (Gideri)": np.tile(
            np.arange(1, 13) * 15.0, 3
        )[: len(periods)],
    }
    rows = []
    for item in MODEL_ITEMS:
        for period, value in zip(periods, series[item]):
            rows.append({"Dönem": period, "Gösterge": item, "Değer": value})
    return pd.DataFrame(rows)


def test_build_model_frame_aligns_one_month_ahead_target() -> None:
    frame = build_model_frame(synthetic_long())
    assert len(frame) == 30
    assert frame.loc[0, "target_period"] == pd.Period("2014-02", freq="M")
    assert frame.loc[0, "target_syr"] == frame.loc[1, "current_syr"]
    assert frame.loc[0, "target_legal_equity"] == frame.loc[1, "legal_equity"]
    assert (
        frame.loc[0, "target_total_risk_exposure"]
        == frame.loc[1, "total_risk_exposure"]
    )
    assert (
        frame.loc[0, "target_credit_risk_exposure"]
        == frame.loc[1, "credit_risk_exposure"]
    )
    assert pd.isna(frame.iloc[-1]["target_delta"])
    assert pd.isna(frame.iloc[-1]["target_equity_growth"])
    assert pd.isna(frame.iloc[-1]["target_rav_growth"])
    assert pd.isna(frame.iloc[-1]["target_credit_rav_growth"])
    assert np.isclose(
        frame.loc[2, "target_drop_3m"],
        frame.loc[3, "current_syr"] - frame.loc[0, "current_syr"],
    )
    assert frame["realized_loan_growth_yoy"].notna().sum() == 18
    assert "npl_ratio_wma3" in frame
    assert "npl_ratio_ewma3" in frame
    assert "profitability_to_equity_ratio" in frame
    # Ocak'ta kümülatif kâr sıfırlanıp yeniden birikmeye başlar (bkz.
    # synthetic_long: her yıl 10,20,...,120 diye tekrar eder); ay 13
    # (2015-01, index 12) tek başına 10 birimlik akıştır.
    expected_ratio = 100 * 10.0 / frame.loc[11, "legal_equity"]
    assert np.isclose(frame.loc[12, "profitability_to_equity_ratio"], expected_ratio)


def test_decumulate_ytd_resets_every_january() -> None:
    periods = pd.period_range("2023-11", periods=5, freq="M")
    cumulative = pd.Series([80.0, 90.0, 15.0, 40.0, 70.0], index=periods)
    monthly = _decumulate_ytd(cumulative, period_index=periods)
    assert np.isclose(monthly.iloc[1], 10.0)  # 2023-12: 90-80
    assert np.isclose(monthly.iloc[2], 15.0)  # 2024-01: kümülatifin kendisi
    assert np.isclose(monthly.iloc[3], 25.0)  # 2024-02: 40-15
    assert np.isclose(monthly.iloc[4], 30.0)  # 2024-03: 70-40


def test_family_union_keeps_only_one_feature_per_family() -> None:
    selected = _family_constrained_union(
        ["npl_ratio", "fx_position_ratio"],
        ["npl_coverage", "loan_deposit_ratio"],
        family_by_feature={
            "npl_ratio": "quality",
            "npl_coverage": "quality",
            "fx_position_ratio": "fx",
            "loan_deposit_ratio": "funding",
        },
        fallback=["npl_ratio", "fx_position_ratio", "loan_deposit_ratio"],
    )
    assert len(selected) == 3
    assert len({"quality", "fx", "funding"}) == len(selected)


def test_component_decomposition_reconciles_ratio_change() -> None:
    frame = build_model_frame(synthetic_long())
    history = build_component_history(frame)
    valid = history.dropna(
        subset=[
            "Hesaplanan değişim (yp)",
            "İma edilen SYR (%)",
        ]
    )
    implied_change = valid["İma edilen SYR (%)"].diff().dropna()
    calculated = valid["Hesaplanan değişim (yp)"].iloc[1:]
    np.testing.assert_allclose(calculated, implied_change, atol=1e-10)

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("statsmodels")

from sarimax_engine import (  # noqa: E402
    FOURIER_FEATURE_COLUMNS,
    SARIMAXConfig,
    SEASONAL_PRODUCTION_MAX_PARAMS,
    add_monthly_fourier_terms,
    fit_resilient_sarimax,
    select_sarimax_order,
)


def synthetic_arx(row_count: int = 96) -> tuple[pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(18)
    x = rng.normal(size=row_count)
    y = np.zeros(row_count)
    for index in range(1, row_count):
        y[index] = 0.55 * y[index - 1] + 0.8 * x[index] + rng.normal(scale=0.2)
    return pd.Series(y), pd.DataFrame({"macro_lag1": x})


def test_resilient_sarimax_produces_finite_forecast() -> None:
    target, train_exog = synthetic_arx()
    result = fit_resilient_sarimax(
        target,
        horizon=3,
        train_exog=train_exog,
        future_exog=pd.DataFrame({"macro_lag1": [0.2, -0.1, 0.0]}),
        future_index=pd.period_range("2026-06", periods=3, freq="M"),
        config=SARIMAXConfig(order=(1, 0, 0), maxiter_lbfgs=100),
    )
    assert len(result.mean) == 3
    assert np.isfinite(result.mean).all()
    assert (result.lower <= result.upper).all()
    assert result.diagnostics["success"].any()


def test_resilient_sarimax_validates_future_exog_shape() -> None:
    target, train_exog = synthetic_arx()
    with pytest.raises(ValueError, match="satır sayısı"):
        fit_resilient_sarimax(
            target,
            horizon=3,
            train_exog=train_exog,
            future_exog=pd.DataFrame({"macro_lag1": [0.2, -0.1]}),
        )


def test_monthly_fourier_terms_match_known_calendar_points() -> None:
    frame = pd.DataFrame({
        "source_period": pd.PeriodIndex(
            ["2024-01", "2024-04", "2024-07", "2024-10"], freq="M"
        )
    })
    result = add_monthly_fourier_terms(frame, period_column="source_period")
    assert list(result.columns[-2:]) == list(FOURIER_FEATURE_COLUMNS)
    # Ocak (ay=1): açı = 2*pi*1/12 = 30 derece.
    np.testing.assert_allclose(result["fourier_sin_1"].iloc[0], np.sin(np.pi / 6))
    np.testing.assert_allclose(result["fourier_cos_1"].iloc[0], np.cos(np.pi / 6))
    # Nisan (ay=4): açı = 2*pi*4/12 = 120 derece.
    np.testing.assert_allclose(result["fourier_sin_1"].iloc[1], np.sin(2 * np.pi / 3))
    # Orijinal frame değişmez (kopya döner).
    assert "fourier_sin_1" not in frame.columns


def test_monthly_fourier_terms_rejects_non_positive_harmonics() -> None:
    frame = pd.DataFrame({"source_period": pd.PeriodIndex(["2024-01"], freq="M")})
    with pytest.raises(ValueError):
        add_monthly_fourier_terms(frame, harmonics=0)


def test_select_sarimax_order_tries_seasonality_on_more_than_one_order() -> None:
    """Mevsimsellik yalnız tek kazanan (p,d,q) üstünde değil, AIC'ye yakın
    ikinci bir mertebe üstünde de denenir (bkz. SEASONAL_SEARCH_TOP_ORDERS) --
    kazanana yakın AIC'li bir ikinci mertebe, mevsimsellikle birleşince daha
    iyi sonuç verebilir ve bu olmadan hiç denenmez.
    """

    rng = np.random.default_rng(7)
    n = 96
    month = np.arange(n) % 12
    seasonal_signal = np.sin(2 * np.pi * month / 12)
    y = np.zeros(n)
    for index in range(1, n):
        y[index] = (
            0.5 * y[index - 1] + 1.5 * seasonal_signal[index] + rng.normal(scale=0.1)
        )
    target = pd.Series(y)

    order, seasonal_order, order_search = select_sarimax_order(target)

    assert isinstance(order, tuple) and len(order) == 3
    assert isinstance(seasonal_order, tuple) and len(seasonal_order) == 4
    seasonal_rows = order_search.loc[
        order_search["seasonal_order"] != str((0, 0, 0, 0))
    ]
    assert seasonal_rows["order"].nunique() >= 2


def test_select_sarimax_order_never_deploys_rich_seasonal_order() -> None:
    """(1,1,1,12) gibi hem mevsimsel AR hem mevsimsel MA (P+Q>1) içeren
    adaylar tabloda görünüp AIC'siyle karşılaştırılabilmeli, ama üretime
    hiçbir zaman taşınmamalı: canlı A/B testinde bu aday seçildiğinde
    SARIMAX'ın gerçek geriye dönük MAE'si ~%45 kötüleşip Elastic Net'e
    kaybetmişti (~125 aylık örneklemde iki ekstra mevsimsel parametre
    AIC'de iyi görünüp genellemeyi bozuyor).
    """

    rng = np.random.default_rng(7)
    n = 96
    month = np.arange(n) % 12
    seasonal_signal = np.sin(2 * np.pi * month / 12)
    y = np.zeros(n)
    for index in range(1, n):
        y[index] = (
            0.5 * y[index - 1] + 1.5 * seasonal_signal[index] + rng.normal(scale=0.1)
        )
    target = pd.Series(y)

    _, seasonal_order, order_search = select_sarimax_order(target)

    assert seasonal_order[0] + seasonal_order[2] <= SEASONAL_PRODUCTION_MAX_PARAMS
    assert (order_search["seasonal_order"] == str((1, 1, 1, 12))).any()

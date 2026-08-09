"""Nedensel (yalnız geçmişe bakan) yumuşatma yardımcıları."""

from __future__ import annotations

import numpy as np
import pandas as pd


def causal_wma(series: pd.Series, *, window: int) -> pd.Series:
    """Yalnız mevcut ve geçmiş gözlemlerle doğrusal ağırlıklı ortalama üretir."""

    if window < 2:
        raise ValueError("WMA penceresi en az 2 olmalıdır")
    numeric = pd.to_numeric(series, errors="coerce")
    weights = np.arange(1, window + 1, dtype=float)
    return numeric.rolling(window=window, min_periods=window).apply(
        lambda values: float(np.dot(values, weights) / weights.sum()),
        raw=True,
    )


def causal_ewma(series: pd.Series, *, span: int) -> pd.Series:
    """Merkezlenmemiş EWMA üretir; hiçbir gelecek gözlemi kullanmaz."""

    if span < 2:
        raise ValueError("EWMA span değeri en az 2 olmalıdır")
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.ewm(
        span=span,
        adjust=False,
        min_periods=span,
    ).mean()

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mixed_frequency import causal_ewma, causal_wma  # noqa: E402


def test_causal_smoothing_uses_no_future_observations() -> None:
    base = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    changed_future = base.copy()
    changed_future.iloc[-1] = 500.0

    original_wma = causal_wma(base, window=3)
    changed_wma = causal_wma(changed_future, window=3)
    original_ewma = causal_ewma(base, span=3)
    changed_ewma = causal_ewma(changed_future, span=3)

    pd.testing.assert_series_equal(original_wma.iloc[:-1], changed_wma.iloc[:-1])
    pd.testing.assert_series_equal(original_ewma.iloc[:-1], changed_ewma.iloc[:-1])

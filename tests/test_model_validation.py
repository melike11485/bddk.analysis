from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_validation import split_temporal_holdout  # noqa: E402


def test_holdout_purges_targets_that_reach_test_period() -> None:
    data = pd.DataFrame({
        "Dönem": pd.period_range("2014-01", "2026-05", freq="M"),
        "value": range(149),
    })
    split = split_temporal_holdout(
        data,
        holdout_months=24,
        target_horizon_months=3,
    )
    assert split.holdout_start == pd.Period("2024-06", freq="M")
    assert split.development_last_period == pd.Period("2024-02", freq="M")
    assert split.purged["Dönem"].tolist() == [
        pd.Period("2024-03", freq="M"),
        pd.Period("2024-04", freq="M"),
        pd.Period("2024-05", freq="M"),
    ]
    assert len(split.holdout) == 24

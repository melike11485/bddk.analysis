from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

sklearn = pytest.importorskip("sklearn")

from feature_selection import (  # noqa: E402
    RFSelectionConfig,
    select_stable_rf_features,
)


def synthetic_monthly_data(row_count: int = 132) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    fx = rng.normal(0, 1, row_count)
    fx_duplicate = fx + rng.normal(0, 0.02, row_count)
    activity = rng.normal(0, 1, row_count)
    noise = rng.normal(0, 1, row_count)
    target = 1.8 * fx - 1.2 * activity + rng.normal(0, 0.15, row_count)
    return pd.DataFrame({
        "Dönem": pd.period_range("2015-01", periods=row_count, freq="M"),
        "target": target,
        "fx_lag1": fx,
        "fx_lag2": fx_duplicate,
        "activity_lag1": activity,
        "noise_lag1": noise,
    })


def test_rf_selector_keeps_at_most_one_feature_per_family() -> None:
    result = select_stable_rf_features(
        synthetic_monthly_data(),
        target_column="target",
        feature_columns=[
            "fx_lag1",
            "fx_lag2",
            "activity_lag1",
            "noise_lag1",
        ],
        family_by_feature={
            "fx_lag1": "fx",
            "fx_lag2": "fx",
            "activity_lag1": "activity",
            "noise_lag1": "noise",
        },
        period_column="Dönem",
        config=RFSelectionConfig(
            min_train_size=60,
            validation_size=12,
            step_size=12,
            n_estimators=160,
            permutation_repeats=12,
            min_samples_leaf=5,
            max_selected=5,
            random_state=11,
        ),
    )

    selected_families = {
        {
            "fx_lag1": "fx",
            "fx_lag2": "fx",
            "activity_lag1": "activity",
            "noise_lag1": "noise",
        }[feature]
        for feature in result.selected_features
    }
    assert len(selected_families) == len(result.selected_features)
    assert any(feature.startswith("fx_") for feature in result.selected_features)
    assert "activity_lag1" in result.selected_features
    assert len(result.fold_metrics) == 5
    assert result.fold_metrics["min_samples_leaf"].tolist() == [5, 6, 6, 7, 8]
    assert result.fold_metrics["purged_rows"].eq(1).all()
    assert (
        result.fold_metrics["train_latest_target_period"]
        < result.fold_metrics["validation_start_period"]
    ).all()
    assert result.selection_source == "smoothed_rf"
    assert "smoothed_importance_mae" in result.fold_importances


def test_smoothed_importance_is_trailing_and_never_uses_future_folds() -> None:
    result = select_stable_rf_features(
        synthetic_monthly_data(96),
        target_column="target",
        feature_columns=["fx_lag1", "activity_lag1"],
        family_by_feature={"fx_lag1": "fx", "activity_lag1": "activity"},
        config=RFSelectionConfig(
            min_train_size=60,
            validation_size=6,
            step_size=1,
            n_estimators=80,
            permutation_repeats=5,
            importance_smoothing_months=3,
            random_state=12,
        ),
    )
    fx_rows = result.fold_importances.query("feature == 'fx_lag1'").sort_values(
        "fold"
    )
    expected = fx_rows["importance_mae"].rolling(3, min_periods=1).mean()
    np.testing.assert_allclose(
        fx_rows["smoothed_importance_mae"].to_numpy(),
        expected.to_numpy(),
    )
    assert fx_rows["smoothing_window_folds"].eq(3).all()


def test_rf_selector_uses_family_constrained_economic_fallback() -> None:
    data = synthetic_monthly_data()
    data["constant"] = 1.0
    result = select_stable_rf_features(
        data,
        target_column="target",
        feature_columns=["constant"],
        family_by_feature={"constant": "expert"},
        fallback_features=["constant"],
        config=RFSelectionConfig(
            min_train_size=60,
            validation_size=12,
            step_size=12,
            n_estimators=40,
            permutation_repeats=4,
            min_positive_fold_share=1.0,
            random_state=31,
        ),
    )
    assert result.selection_source == "economic_fallback"
    assert result.selected_features == ["constant"]


def test_rf_selector_rejects_too_few_observations() -> None:
    with pytest.raises(ValueError, match="En az 73"):
        select_stable_rf_features(
            synthetic_monthly_data(70),
            target_column="target",
            feature_columns=["fx_lag1"],
            family_by_feature={"fx_lag1": "fx"},
            config=RFSelectionConfig(min_train_size=60, validation_size=12),
        )

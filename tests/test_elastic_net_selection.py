from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("sklearn")

from elastic_net_selection import (  # noqa: E402
    ElasticNetSelectionConfig,
    select_elastic_net_features,
)


def synthetic_data(row_count: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(88)
    fx = rng.normal(size=row_count)
    fx_correlated = fx + rng.normal(scale=0.03, size=row_count)
    quality = rng.normal(size=row_count)
    noise = rng.normal(size=row_count)
    target = 1.4 * fx - 0.9 * quality + rng.normal(scale=0.15, size=row_count)
    return pd.DataFrame({
        "target": target,
        "fx_l1": fx,
        "fx_l2": fx_correlated,
        "quality_l1": quality,
        "noise_l1": noise,
    })


def test_elastic_net_scaling_cv_and_family_constraint() -> None:
    result = select_elastic_net_features(
        synthetic_data(),
        target_column="target",
        feature_columns=["fx_l1", "fx_l2", "quality_l1", "noise_l1"],
        family_by_feature={
            "fx_l1": "fx",
            "fx_l2": "fx",
            "quality_l1": "quality",
            "noise_l1": "noise",
        },
        config=ElasticNetSelectionConfig(
            cv_splits=3,
            cv_test_size=12,
            alphas=(0.001, 0.01, 0.1),
            l1_ratios=(0.5, 0.9, 1.0),
        ),
    )
    selected_families = {
        {
            "fx_l1": "fx",
            "fx_l2": "fx",
            "quality_l1": "quality",
            "noise_l1": "noise",
        }[feature]
        for feature in result.selected_features
    }
    assert len(selected_families) == len(result.selected_features)
    assert any(feature.startswith("fx_") for feature in result.selected_features)
    assert "quality_l1" in result.selected_features
    assert result.best_cv_mae > 0
    assert result.selection_source == "elastic_net"


def test_elastic_net_rejects_cv_with_too_short_initial_train() -> None:
    with pytest.raises(ValueError, match="ilk eğitim"):
        select_elastic_net_features(
            synthetic_data(60),
            target_column="target",
            feature_columns=["fx_l1"],
            family_by_feature={"fx_l1": "fx"},
            config=ElasticNetSelectionConfig(cv_splits=3, cv_test_size=12),
        )

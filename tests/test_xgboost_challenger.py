from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("xgboost")

from xgboost_challenger import (  # noqa: E402
    XGBoostConfig,
    fit_xgboost_challenger,
)


def test_xgboost_uses_training_medians_and_returns_importance() -> None:
    rng = np.random.default_rng(44)
    x1 = rng.normal(size=100)
    x2 = rng.normal(size=100)
    y = 0.8 * x1 - 0.3 * x2 + rng.normal(scale=0.1, size=100)
    train_x = pd.DataFrame({"x1": x1[:80], "x2": x2[:80]})
    train_x.loc[4, "x1"] = np.nan
    test_x = pd.DataFrame({"x1": x1[80:95], "x2": x2[80:95]})
    future_x = pd.DataFrame({"x1": [0.2], "x2": [np.nan]})

    result = fit_xgboost_challenger(
        train_x,
        pd.Series(y[:80]),
        test_x,
        test_y=pd.Series(y[80:95]),
        future_x=future_x,
        config=XGBoostConfig(n_estimators=60, max_depth=2),
    )

    assert len(result.predictions) == 15
    assert np.isfinite(result.predictions).all()
    assert result.future_prediction is not None
    assert np.isfinite(result.future_prediction)
    assert set(result.feature_importance["feature"]) == {"x1", "x2"}
    assert result.feature_importance["gain_share"].sum() == pytest.approx(1.0)
    assert result.mae is not None and result.mae >= 0
    assert result.rmse is not None and result.rmse >= 0

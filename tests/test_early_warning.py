from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from early_warning import (  # noqa: E402
    fit_deterioration_early_warning,
    fit_logistic_early_warning,
)


def test_early_warning_refuses_to_invent_probability_without_events() -> None:
    development = pd.DataFrame({
        "x": np.linspace(-1, 1, 60),
        "target_syr": np.full(60, 16.0),
    })
    holdout = pd.DataFrame({
        "x": np.linspace(-0.5, 0.5, 12),
        "target_syr": np.full(12, 15.5),
    })
    result = fit_logistic_early_warning(
        development,
        holdout,
        feature_columns=["x"],
        threshold=12.0,
    )
    assert result.status == "insufficient_events"
    assert result.training_events == 0
    assert result.probabilities.isna().all()
    assert result.brier_score is None


def test_early_warning_fits_when_both_classes_are_observed() -> None:
    rng = np.random.default_rng(52)
    x = np.r_[rng.normal(-1, 0.2, 35), rng.normal(1, 0.2, 35)]
    development = pd.DataFrame({
        "x": x,
        "target_syr": np.where(x > 0, 11.0, 14.0),
    })
    holdout_x = np.array([-1.2, -0.8, 0.7, 1.1])
    holdout = pd.DataFrame({
        "x": holdout_x,
        "target_syr": np.where(holdout_x > 0, 11.2, 13.5),
    })
    result = fit_logistic_early_warning(
        development,
        holdout,
        feature_columns=["x"],
        threshold=12.0,
    )
    assert result.status == "fitted"
    assert result.probabilities.between(0, 1).all()
    assert result.brier_score is not None
    assert result.pr_auc is not None


def test_deterioration_warning_uses_three_month_drop_event() -> None:
    rng = np.random.default_rng(73)
    development_x = np.r_[
        rng.normal(-1, 0.2, 36),
        rng.normal(1, 0.2, 36),
    ]
    development = pd.DataFrame({
        "x": development_x,
        "target_drop_3m": np.where(development_x > 0, -1.4, -0.2),
    })
    holdout_x = np.array([-1.1, -0.7, 0.8, 1.2])
    holdout = pd.DataFrame({
        "x": holdout_x,
        "target_drop_3m": np.where(holdout_x > 0, -1.3, -0.1),
    })
    result = fit_deterioration_early_warning(
        development,
        holdout,
        feature_columns=["x"],
        drop_threshold_pp=1.0,
    )
    assert result.status == "fitted"
    assert result.training_events == 36
    assert result.event_definition == "SYR(t) − SYR(t−3) ≤ −1 yüzde-puan"
    assert result.brier_score is not None
    assert result.pr_auc is not None

"""Küçük aylık örneklem için sıkı düzenlenmiş XGBoost challenger."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


@dataclass(frozen=True)
class XGBoostConfig:
    """N≈149 için ağaçların gürültüyü ezberlemesini sınırlayan sabit ayarlar."""

    n_estimators: int = 180
    max_depth: int = 2
    learning_rate: float = 0.03
    min_child_weight: float = 8.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.5
    reg_lambda: float = 10.0
    random_state: int = 42


@dataclass
class XGBoostResult:
    predictions: pd.Series
    future_prediction: float | None
    feature_importance: pd.DataFrame
    mae: float | None
    rmse: float | None
    training_medians: pd.Series


def _numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )


def fit_xgboost_challenger(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    test_x: pd.DataFrame,
    *,
    test_y: pd.Series | None = None,
    future_x: pd.DataFrame | None = None,
    config: XGBoostConfig | None = None,
) -> XGBoostResult:
    """Eğitim medyanlarını yalnız geliştirme verisinde öğrenip challenger'ı kurar."""

    try:
        from xgboost import XGBRegressor
    except ImportError as exc:  # pragma: no cover - requirements bunu engeller.
        raise RuntimeError(
            "XGBoost kurulu değil. panel_server/requirements.txt bağımlılıklarını "
            "yeniden kurun."
        ) from exc

    config = config or XGBoostConfig()
    if train_x.empty or len(train_y) != len(train_x):
        raise ValueError("XGBoost eğitim hedefi ve matrisi aynı uzunlukta olmalıdır")
    if list(train_x.columns) != list(test_x.columns):
        raise ValueError("XGBoost eğitim ve test sütunları aynı sırada olmalıdır")
    if future_x is not None and list(train_x.columns) != list(future_x.columns):
        raise ValueError("XGBoost gelecek girdileri eğitim sütunlarıyla eşleşmelidir")

    numeric_train = _numeric_frame(train_x)
    numeric_test = _numeric_frame(test_x)
    medians = numeric_train.median(axis=0, skipna=True)
    if medians.isna().any():
        missing = medians[medians.isna()].index.tolist()
        raise ValueError(f"Tamamı eksik XGBoost girdileri: {', '.join(missing)}")
    numeric_train = numeric_train.fillna(medians)
    numeric_test = numeric_test.fillna(medians)
    numeric_future = (
        _numeric_frame(future_x).fillna(medians)
        if future_x is not None
        else None
    )

    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        min_child_weight=config.min_child_weight,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        reg_alpha=config.reg_alpha,
        reg_lambda=config.reg_lambda,
        random_state=config.random_state,
        n_jobs=1,
        verbosity=0,
    )
    model.fit(numeric_train, pd.to_numeric(train_y, errors="raise").astype(float))
    predictions = pd.Series(
        model.predict(numeric_test),
        index=test_x.index,
        name="xgboost_prediction",
        dtype=float,
    )

    booster_scores = model.get_booster().get_score(importance_type="gain")
    importance = pd.DataFrame({
        "feature": list(train_x.columns),
        "gain": [
            float(booster_scores.get(name, 0.0)) for name in train_x.columns
        ],
    })
    gain_total = float(importance["gain"].sum())
    importance["gain_share"] = (
        importance["gain"] / gain_total if gain_total > 0 else 0.0
    )
    importance = importance.sort_values(
        ["gain_share", "feature"], ascending=[False, True]
    ).reset_index(drop=True)

    mae: float | None = None
    rmse: float | None = None
    if test_y is not None:
        actual = pd.to_numeric(test_y, errors="raise").astype(float)
        if len(actual) != len(predictions):
            raise ValueError("XGBoost test hedefi ve tahmini aynı uzunlukta olmalıdır")
        mae = float(mean_absolute_error(actual, predictions))
        rmse = float(root_mean_squared_error(actual, predictions))

    future_prediction = (
        float(model.predict(numeric_future)[0])
        if numeric_future is not None and len(numeric_future) == 1
        else None
    )
    if numeric_future is not None and len(numeric_future) != 1:
        raise ValueError("Challenger gelecek tahmini için tam bir satır gerekir")

    return XGBoostResult(
        predictions=predictions,
        future_prediction=future_prediction,
        feature_importance=importance,
        mae=mae,
        rmse=rmse,
        training_medians=medians,
    )

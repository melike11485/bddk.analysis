"""SYR eşik olayı için veri yeterliliğini denetleyen lojistik erken uyarı."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class EarlyWarningResult:
    status: str
    message: str
    threshold: float
    training_events: int
    training_non_events: int
    holdout_events: int
    probabilities: pd.Series
    brier_score: float | None
    pr_auc: float | None
    coefficients: pd.DataFrame
    event_label: str = "BDDK hedef oranı ihlali"
    event_definition: str = "SYR < eşik"


def _fit_logistic_event(
    development: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    train_y: pd.Series,
    test_y: pd.Series,
    threshold: float,
    event_label: str,
    event_definition: str,
    min_class_observations: int,
) -> EarlyWarningResult:
    if min_class_observations < 3:
        raise ValueError("Her sınıf için en az 3 gözlem şartı konulmalıdır")

    train_y = pd.Series(train_y, index=development.index).astype(int)
    test_y = pd.Series(test_y, index=holdout.index).astype(int)
    events = int(train_y.sum())
    non_events = int(len(train_y) - events)
    empty_probabilities = pd.Series(
        np.nan, index=holdout.index, name="event_probability"
    )
    if min(events, non_events) < min_class_observations:
        return EarlyWarningResult(
            status="insufficient_events",
            message=(
                f"{event_label} için geliştirme döneminde {events} olay ve "
                f"{non_events} olay-dışı ay var. Lojistik model için her sınıfta "
                f"en az {min_class_observations} gözlem gerekir; olasılık üretilmedi."
            ),
            threshold=threshold,
            training_events=events,
            training_non_events=non_events,
            holdout_events=int(test_y.sum()),
            probabilities=empty_probabilities,
            brier_score=None,
            pr_auc=None,
            coefficients=pd.DataFrame(
                columns=["feature", "standardized_coefficient"]
            ),
            event_label=event_label,
            event_definition=event_definition,
        )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="liblinear",
                max_iter=2_000,
                random_state=42,
            ),
        ),
    ])
    pipeline.fit(development[list(feature_columns)], train_y)
    probability = pd.Series(
        pipeline.predict_proba(holdout[list(feature_columns)])[:, 1],
        index=holdout.index,
        name="event_probability",
    )
    # PR-AUC yalnız testte iki sınıf varsa karşılaştırılabilir.
    pr_auc = (
        float(average_precision_score(test_y, probability))
        if test_y.nunique() == 2
        else None
    )
    coefficients = pd.DataFrame({
        "feature": list(feature_columns),
        "standardized_coefficient": (
            pipeline.named_steps["model"].coef_.reshape(-1).astype(float)
        ),
    }).sort_values(
        "standardized_coefficient", key=lambda values: values.abs(), ascending=False
    )
    return EarlyWarningResult(
        status="fitted",
        message=(
            f"{event_label} olasılıkları yalnız geliştirme döneminde fit edilen "
            "lojistik modelden üretilmiştir."
        ),
        threshold=threshold,
        training_events=events,
        training_non_events=non_events,
        holdout_events=int(test_y.sum()),
        probabilities=probability,
        brier_score=float(brier_score_loss(test_y, probability)),
        pr_auc=pr_auc,
        coefficients=coefficients.reset_index(drop=True),
        event_label=event_label,
        event_definition=event_definition,
    )


def fit_logistic_early_warning(
    development: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    target_syr_column: str = "target_syr",
    threshold: float = 12.0,
    min_class_observations: int = 8,
) -> EarlyWarningResult:
    """Yeterli eşik olayı yoksa olasılık uydurmak yerine açıkça durur."""

    required = {target_syr_column, *feature_columns}
    missing = required.difference(development.columns).union(
        required.difference(holdout.columns)
    )
    if missing:
        raise ValueError(f"Erken uyarı için eksik sütunlar: {', '.join(sorted(missing))}")
    train_y = (
        pd.to_numeric(development[target_syr_column], errors="coerce") < threshold
    ).astype(int)
    test_y = (
        pd.to_numeric(holdout[target_syr_column], errors="coerce") < threshold
    ).astype(int)
    return _fit_logistic_event(
        development,
        holdout,
        feature_columns=feature_columns,
        train_y=train_y,
        test_y=test_y,
        threshold=threshold,
        event_label=f"BDDK %{threshold:g} hedef oranı ihlali",
        event_definition=f"SYR < %{threshold:g}",
        min_class_observations=min_class_observations,
    )


def fit_deterioration_early_warning(
    development: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    change_column: str = "target_drop_3m",
    drop_threshold_pp: float = 1.0,
    min_class_observations: int = 8,
) -> EarlyWarningResult:
    """Üç ayda belirgin SYR düşüşü için ikinci, veriyle eğitilebilir hedef."""

    required = {change_column, *feature_columns}
    missing = required.difference(development.columns).union(
        required.difference(holdout.columns)
    )
    if missing:
        raise ValueError(
            "Bozulma erken uyarısı için eksik sütunlar: "
            + ", ".join(sorted(missing))
        )
    if drop_threshold_pp <= 0:
        raise ValueError("SYR düşüş eşiği pozitif yüzde-puan olmalıdır")

    train_y = (
        pd.to_numeric(development[change_column], errors="coerce")
        <= -drop_threshold_pp
    ).astype(int)
    test_y = (
        pd.to_numeric(holdout[change_column], errors="coerce")
        <= -drop_threshold_pp
    ).astype(int)
    return _fit_logistic_event(
        development,
        holdout,
        feature_columns=feature_columns,
        train_y=train_y,
        test_y=test_y,
        threshold=drop_threshold_pp,
        event_label=f"Üç ayda ≥{drop_threshold_pp:g} yp SYR bozulması",
        event_definition=(
            f"SYR(t) − SYR(t−3) ≤ −{drop_threshold_pp:g} yüzde-puan"
        ),
        min_class_observations=min_class_observations,
    )

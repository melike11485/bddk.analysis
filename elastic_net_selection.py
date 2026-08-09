"""Dış eğitim penceresinde sızıntısız Elastic Net özellik seçimi."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ElasticNetSelectionConfig:
    cv_splits: int = 4
    cv_test_size: int = 12
    target_horizon_months: int = 1
    alphas: tuple[float, ...] = (
        0.001,
        0.003,
        0.01,
        0.03,
        0.1,
        0.3,
        1.0,
        3.0,
    )
    l1_ratios: tuple[float, ...] = (0.1, 0.5, 0.8, 0.95, 1.0)
    max_selected: int = 5
    coefficient_tolerance: float = 1e-8
    random_state: int = 42


@dataclass
class ElasticNetSelectionResult:
    selected_features: list[str]
    selection_source: str
    coefficients: pd.DataFrame
    best_alpha: float
    best_l1_ratio: float
    best_cv_mae: float
    cv_results: pd.DataFrame


def select_elastic_net_features(
    training_data: pd.DataFrame,
    *,
    target_column: str,
    feature_columns: Sequence[str],
    family_by_feature: Mapping[str, str],
    fallback_features: Sequence[str] = (),
    config: ElasticNetSelectionConfig | None = None,
) -> ElasticNetSelectionResult:
    """Ölçekleme ve hiperparametre seçimini yalnız eğitim penceresinde yapar.

    Bu fonksiyon bağımsız kilitli test dönemi üzerinde çağrılmamalıdır. Dış
    genişleyen pencere her adımda yalnız o tarihe kadarki eğitim çerçevesini
    buraya geçirir. StandardScaler her iç CV eğitim katında Pipeline içinde
    yeniden fit edilir.
    """

    config = config or ElasticNetSelectionConfig()
    if not 1 <= config.max_selected <= 5:
        raise ValueError("Elastic Net en fazla 5 değişken seçebilir")
    if config.target_horizon_months not in (1, 3, 6, 12):
        raise ValueError("Tahmin ufku 1, 3, 6 veya 12 ay olmalıdır")
    required = {target_column, *feature_columns}
    missing = required.difference(training_data.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")
    missing_family = set(feature_columns).difference(family_by_feature)
    if missing_family:
        raise ValueError(
            "Ailesi tanımlanmayan değişkenler: "
            + ", ".join(sorted(missing_family))
        )
    unknown_fallback = set(fallback_features).difference(feature_columns)
    if unknown_fallback:
        raise ValueError(
            "Aday havuzunda olmayan fallback değişkenleri: "
            + ", ".join(sorted(unknown_fallback))
        )

    prepared = training_data.loc[
        training_data[target_column].notna(),
        [target_column, *feature_columns],
    ].copy()
    if len(prepared) < 48:
        raise ValueError("Elastic Net seçimi için en az 48 hedef gözlemi gerekir")
    earliest_train = (
        len(prepared)
        - config.cv_splits * config.cv_test_size
        - config.target_horizon_months
    )
    if earliest_train < 24:
        raise ValueError(
            "İç zaman CV için yetersiz gözlem: ilk eğitim katı en az 24 ay olmalıdır"
        )

    splitter = TimeSeriesSplit(
        n_splits=config.cv_splits,
        test_size=config.cv_test_size,
        gap=config.target_horizon_months,
    )
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "model",
            ElasticNet(
                max_iter=20_000,
                tol=1e-7,
                selection="cyclic",
                random_state=config.random_state,
            ),
        ),
    ])
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "model__alpha": list(config.alphas),
            "model__l1_ratio": list(config.l1_ratios),
        },
        scoring="neg_mean_absolute_error",
        cv=splitter,
        refit=True,
        # N=149 düzeyinde paralel süreç açmanın kazancı yok denecek kadar azdır;
        # tek süreç ayrıca Panel/Airflow gibi kısıtlı ortamlarda semaphore
        # hatalarını ve gereksiz bellek çoğaltmasını önler.
        n_jobs=1,
        error_score="raise",
    )
    search.fit(
        prepared[list(feature_columns)],
        prepared[target_column].astype(float),
    )

    model = search.best_estimator_.named_steps["model"]
    coefficient_table = pd.DataFrame({
        "feature": list(feature_columns),
        "family": [family_by_feature[name] for name in feature_columns],
        "standardized_coefficient": model.coef_.astype(float),
    })
    coefficient_table["absolute_coefficient"] = coefficient_table[
        "standardized_coefficient"
    ].abs()
    coefficient_table = coefficient_table.sort_values(
        ["absolute_coefficient", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)
    nonzero = coefficient_table.loc[
        coefficient_table["absolute_coefficient"] > config.coefficient_tolerance
    ]
    selected = (
        nonzero.drop_duplicates("family", keep="first")
        .head(config.max_selected)["feature"]
        .tolist()
    )
    selection_source = "elastic_net"
    if not selected and fallback_features:
        selected = []
        used_families: set[str] = set()
        for feature in fallback_features:
            family = family_by_feature[feature]
            if family in used_families:
                continue
            selected.append(feature)
            used_families.add(family)
            if len(selected) >= config.max_selected:
                break
        selection_source = "economic_fallback"
    coefficient_table["selected"] = coefficient_table["feature"].isin(selected)

    cv_results = pd.DataFrame(search.cv_results_)[[
        "param_model__alpha",
        "param_model__l1_ratio",
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
    ]].rename(columns={
        "param_model__alpha": "alpha",
        "param_model__l1_ratio": "l1_ratio",
        "mean_test_score": "negative_mae",
        "std_test_score": "score_std",
        "rank_test_score": "rank",
    })
    cv_results["mae"] = -cv_results["negative_mae"]
    cv_results = cv_results.sort_values("rank").reset_index(drop=True)

    return ElasticNetSelectionResult(
        selected_features=selected,
        selection_source=selection_source,
        coefficients=coefficient_table,
        best_alpha=float(search.best_params_["model__alpha"]),
        best_l1_ratio=float(search.best_params_["model__l1_ratio"]),
        best_cv_mae=float(-search.best_score_),
        cv_results=cv_results,
    )

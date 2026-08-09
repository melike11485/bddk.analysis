"""Zaman sızıntısına dayanıklı Random Forest özellik taraması.

Fonksiyon tek bir banka grubu ve tek bir tahmin ufku için çalıştırılmalıdır.
Girdi veri seti son bağımsız test dönemi ayrıldıktan sonraki geliştirme
örneklemidir. Her iç pencerede model yalnız geçmişteki satırlarla eğitilir;
önem skoru hemen sonraki doğrulama bloğunda ölçülür.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


@dataclass(frozen=True)
class RFSelectionConfig:
    min_train_size: int = 60
    validation_size: int = 12
    step_size: int = 6
    n_estimators: int = 500
    max_depth: int = 3
    min_samples_leaf: int = 5
    min_samples_leaf_fraction: float = 0.07
    max_features: str | float | int = "sqrt"
    permutation_repeats: int = 30
    max_selected: int = 5
    min_positive_fold_share: float = 0.5
    importance_smoothing_months: int = 6
    target_horizon_months: int = 1
    random_state: int = 42


@dataclass
class RFSelectionResult:
    selected_features: list[str]
    selection_source: str
    summary: pd.DataFrame
    fold_importances: pd.DataFrame
    fold_metrics: pd.DataFrame


def _validate_inputs(
    data: pd.DataFrame,
    *,
    target_column: str,
    feature_columns: Sequence[str],
    family_by_feature: Mapping[str, str],
    config: RFSelectionConfig,
) -> None:
    required = {target_column, *feature_columns}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")
    missing_families = set(feature_columns).difference(family_by_feature)
    if missing_families:
        raise ValueError(
            "Ailesi tanımlanmayan değişkenler: "
            + ", ".join(sorted(missing_families))
        )
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns tekrarlı değişken içeremez")
    if config.min_train_size < 24:
        raise ValueError("İlk eğitim penceresi en az 24 ay olmalıdır")
    if config.validation_size < 3 or config.step_size < 1:
        raise ValueError("Doğrulama ve adım uzunlukları pozitif olmalıdır")
    if not 1 <= config.max_selected <= 5:
        raise ValueError("SARIMAX için en fazla 5 değişken seçilmelidir")
    if not 0 <= config.min_positive_fold_share <= 1:
        raise ValueError("min_positive_fold_share 0 ile 1 arasında olmalıdır")
    if not 0 <= config.min_samples_leaf_fraction <= 0.25:
        raise ValueError("min_samples_leaf_fraction 0 ile 0.25 arasında olmalıdır")
    if config.importance_smoothing_months < 1:
        raise ValueError("Önem puanı yumuşatma süresi en az 1 ay olmalıdır")
    if config.target_horizon_months not in (1, 3, 6, 12):
        raise ValueError("Tahmin ufku 1, 3, 6 veya 12 ay olmalıdır")


def _expanding_splits(
    row_count: int,
    *,
    min_train_size: int,
    validation_size: int,
    step_size: int,
    target_horizon_months: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    validation_start = min_train_size + target_horizon_months
    while validation_start + validation_size <= row_count:
        train_end = validation_start - target_horizon_months
        splits.append((
            np.arange(0, train_end),
            np.arange(validation_start, validation_start + validation_size),
        ))
        validation_start += step_size
    return splits


def _training_median_impute(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    medians = train.median(axis=0, skipna=True)
    usable = medians[medians.notna()].index.tolist()
    if not usable:
        raise ValueError("Eğitim penceresinde kullanılabilir açıklayıcı değişken yok")
    return (
        train[usable].fillna(medians[usable]),
        validation[usable].fillna(medians[usable]),
    )


def _circular_permutation_importance(
    model: RandomForestRegressor,
    validation_x: pd.DataFrame,
    validation_y: pd.Series,
    *,
    repeats: int,
    random_state: int,
) -> dict[str, float]:
    """Doğrulama bloğunda zaman yapısını kısmen koruyan önem skoru hesaplar."""

    if len(validation_x) < 3:
        raise ValueError("Permütasyon önemi için en az 3 doğrulama gözlemi gerekir")
    baseline = mean_absolute_error(validation_y, model.predict(validation_x))
    rng = np.random.default_rng(random_state)
    importances: dict[str, float] = {}
    for column in validation_x.columns:
        values = validation_x[column].to_numpy(copy=True)
        errors: list[float] = []
        for _ in range(repeats):
            shift = int(rng.integers(1, len(values)))
            permuted = validation_x.copy()
            permuted[column] = np.roll(values, shift)
            errors.append(
                mean_absolute_error(validation_y, model.predict(permuted))
            )
        importances[column] = float(np.mean(errors) - baseline)
    return importances


def select_stable_rf_features(
    data: pd.DataFrame,
    *,
    target_column: str,
    feature_columns: Sequence[str],
    family_by_feature: Mapping[str, str],
    period_column: str | None = None,
    fallback_features: Sequence[str] = (),
    config: RFSelectionConfig | None = None,
) -> RFSelectionResult:
    """İleri-zaman pencerelerinde kararlı, aile bazlı en fazla 5 özellik seçer.

    Önem skoru, bir değişkenin doğrulama bloğundaki değerleri dairesel
    kaydırıldığında MAE'nin ne kadar arttığıdır. Pozitif değer daha faydalı
    tahmin bilgisine işaret eder. Aynı ekonomik aileden yalnız en kararlı
    değişken/gecikme nihai listeye girebilir.
    """

    config = config or RFSelectionConfig()
    unknown_fallbacks = set(fallback_features).difference(feature_columns)
    if unknown_fallbacks:
        raise ValueError(
            "Aday havuzunda olmayan fallback değişkenleri: "
            + ", ".join(sorted(unknown_fallbacks))
        )
    _validate_inputs(
        data,
        target_column=target_column,
        feature_columns=feature_columns,
        family_by_feature=family_by_feature,
        config=config,
    )

    prepared = data.copy()
    if period_column is not None:
        if period_column not in prepared:
            raise ValueError(f"Eksik dönem sütunu: {period_column}")
        prepared = prepared.sort_values(period_column)
    prepared = prepared.loc[prepared[target_column].notna()].reset_index(drop=True)
    splits = _expanding_splits(
        len(prepared),
        min_train_size=config.min_train_size,
        validation_size=config.validation_size,
        step_size=config.step_size,
        target_horizon_months=config.target_horizon_months,
    )
    if not splits:
        needed = (
            config.min_train_size
            + config.target_horizon_months
            + config.validation_size
        )
        raise ValueError(
            f"En az {needed} hedef gözlemi gerekir; kullanılabilir gözlem: {len(prepared)}"
        )

    importance_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    for fold, (train_index, validation_index) in enumerate(splits, start=1):
        train = prepared.iloc[train_index]
        validation = prepared.iloc[validation_index]
        train_x, validation_x = _training_median_impute(
            train[list(feature_columns)],
            validation[list(feature_columns)],
        )
        train_y = train[target_column].astype(float)
        validation_y = validation[target_column].astype(float)
        dynamic_min_leaf = max(
            config.min_samples_leaf,
            int(np.ceil(config.min_samples_leaf_fraction * len(train_x))),
        )

        model = RandomForestRegressor(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_leaf=dynamic_min_leaf,
            max_features=config.max_features,
            random_state=config.random_state + fold,
            n_jobs=1,
        )
        model.fit(train_x, train_y)
        prediction = model.predict(validation_x)
        fold_mae = mean_absolute_error(validation_y, prediction)
        naive_value = float(train_y.iloc[-1])
        naive_mae = mean_absolute_error(
            validation_y, np.full(len(validation_y), naive_value)
        )
        metric_rows.append({
            "fold": fold,
            "train_end_index": int(train_index[-1]),
            "validation_start_index": int(validation_index[0]),
            "validation_end_index": int(validation_index[-1]),
            "purged_rows": int(
                validation_index[0] - train_index[-1] - 1
            ),
            "rf_mae": float(fold_mae),
            "naive_mae": float(naive_mae),
            "min_samples_leaf": dynamic_min_leaf,
        })
        if period_column is not None:
            train_source_period = pd.Period(
                train.iloc[-1][period_column], freq="M"
            )
            validation_start_period = pd.Period(
                validation.iloc[0][period_column], freq="M"
            )
            latest_train_target_period = (
                train_source_period + config.target_horizon_months
            )
            if latest_train_target_period >= validation_start_period:
                raise AssertionError(
                    "Eğitim hedefi doğrulama dönemine taşıyor; purge yetersiz"
                )
            metric_rows[-1].update({
                "train_latest_source_period": train_source_period,
                "train_latest_target_period": latest_train_target_period,
                "validation_start_period": validation_start_period,
            })

        importances = _circular_permutation_importance(
            model,
            validation_x,
            validation_y,
            repeats=config.permutation_repeats,
            random_state=config.random_state + 10_000 + fold,
        )
        for feature in feature_columns:
            importance_rows.append({
                "fold": fold,
                "feature": feature,
                "family": family_by_feature[feature],
                "importance_mae": importances.get(feature, np.nan),
                "was_available": feature in validation_x,
            })

    fold_importances = pd.DataFrame(importance_rows).sort_values(
        ["feature", "fold"]
    )
    # Takvim ayı cinsinden istenen yumuşatma süresini, kullanılan ileri-zaman
    # adımına göre fold sayısına çeviririz. Üretimde step_size=1 iken bu tam
    # olarak son 6 seçme tarihinin hareketli ortalamasıdır.
    smoothing_window_folds = max(
        1, ceil(config.importance_smoothing_months / config.step_size)
    )
    fold_importances["smoothed_importance_mae"] = (
        fold_importances.groupby("feature", sort=False)["importance_mae"]
        .transform(
            lambda values: values.rolling(
                window=smoothing_window_folds,
                min_periods=1,
            ).mean()
        )
    )
    fold_importances["smoothing_window_folds"] = smoothing_window_folds
    fold_importances = fold_importances.sort_values(
        ["fold", "feature"]
    ).reset_index(drop=True)
    available = fold_importances.loc[fold_importances["was_available"]].copy()
    summary = (
        available.groupby(["feature", "family"], as_index=False)
        .agg(
            mean_importance=("importance_mae", "mean"),
            median_importance=("importance_mae", "median"),
            positive_fold_share=("importance_mae", lambda value: (value > 0).mean()),
            mean_smoothed_importance=("smoothed_importance_mae", "mean"),
            median_smoothed_importance=("smoothed_importance_mae", "median"),
            positive_smoothed_fold_share=(
                "smoothed_importance_mae",
                lambda value: (value > 0).mean(),
            ),
            evaluated_folds=("importance_mae", "count"),
        )
        .sort_values(
            [
                "positive_smoothed_fold_share",
                "median_smoothed_importance",
                "mean_smoothed_importance",
            ],
            ascending=False,
        )
        .reset_index(drop=True)
    )
    summary["stable"] = (
        (
            summary["positive_smoothed_fold_share"]
            >= config.min_positive_fold_share
        )
        & (summary["median_smoothed_importance"] > 0)
    )

    stable = summary.loc[summary["stable"]].copy()
    best_per_family = stable.drop_duplicates("family", keep="first")
    selected = best_per_family.head(config.max_selected)["feature"].tolist()
    selection_source = "smoothed_rf"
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
    summary["selected"] = summary["feature"].isin(selected)

    return RFSelectionResult(
        selected_features=selected,
        selection_source=selection_source,
        summary=summary,
        fold_importances=fold_importances,
        fold_metrics=pd.DataFrame(metric_rows),
    )

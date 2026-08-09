"""SYR değişimini açıklamak için saf, test edilebilir hesaplama fonksiyonları.

Bu modül Panel arayüzünden bağımsızdır. Veri toplama tamamlandığında aynı
fonksiyonlar notebook, komut satırı testi veya Panel tarafından kullanılabilir.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def monthly_from_year_to_date(
    data: pd.DataFrame,
    *,
    value_column: str,
    period_column: str = "Dönem",
    group_columns: Sequence[str] = ("Kırılım",),
) -> pd.Series:
    """Yılbaşından bugüne biriken akımı aylık akıma dönüştürür.

    BDDK kâr/zarar kalemleri yıl içinde birikimli raporlandığı için ardışık
    fark alınır. Her yılın ilk gözlemi kendi değeri olarak korunur.
    """

    required = {value_column, period_column, *group_columns}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")

    prepared = data.copy()
    prepared[period_column] = prepared[period_column].map(pd.Period)
    prepared = prepared.sort_values([*group_columns, period_column])
    prepared["_year"] = prepared[period_column].map(lambda value: value.year)
    groups = [*group_columns, "_year"]
    monthly = prepared.groupby(groups, sort=False)[value_column].diff()
    first_in_year = prepared.groupby(groups, sort=False).cumcount().eq(0)
    monthly.loc[first_in_year] = prepared.loc[first_in_year, value_column]
    return monthly.reindex(data.index)


def decompose_syr_change(
    capital_start: float,
    rwa_start: float,
    capital_end: float,
    rwa_end: float,
) -> dict[str, float]:
    """SYR değişimini özkaynak ve RAV katkılarına tam olarak ayırır.

    İki olası hesaplama sırasının ortalaması (Shapley ayrıştırması) kullanılır.
    Böylece etkileşim keyfî biçimde tek tarafa yüklenmez ve iki katkının toplamı
    gözlenen SYR değişimine, yuvarlama dışında, tam olarak eşittir.
    """

    values = (capital_start, rwa_start, capital_end, rwa_end)
    if any(pd.isna(value) for value in values):
        raise ValueError("SYR ayrıştırması için dört değerin de dolu olması gerekir")
    if rwa_start <= 0 or rwa_end <= 0:
        raise ValueError("RAV değerleri sıfırdan büyük olmalıdır")

    syr_start = 100 * capital_start / rwa_start
    syr_end = 100 * capital_end / rwa_end

    capital_effect = 50 * (
        (capital_end - capital_start) / rwa_start
        + (capital_end - capital_start) / rwa_end
    )
    rwa_effect = 50 * (
        capital_start * (1 / rwa_end - 1 / rwa_start)
        + capital_end * (1 / rwa_end - 1 / rwa_start)
    )

    return {
        "syr_start_pct": syr_start,
        "syr_end_pct": syr_end,
        "observed_change_pp": syr_end - syr_start,
        "capital_effect_pp": capital_effect,
        "rwa_effect_pp": rwa_effect,
        "reconciliation_error_pp": (syr_end - syr_start) - capital_effect - rwa_effect,
    }


def decompose_syr_frame(
    data: pd.DataFrame,
    *,
    capital_column: str = "Yasal Özkaynak",
    rwa_column: str = "Risk Ağırlıklı Kalemler Toplamı",
    period_column: str = "Dönem",
    group_column: str = "Kırılım",
) -> pd.DataFrame:
    """Her banka grubu için ardışık aylık SYR katkılarını hesaplar."""

    required = {capital_column, rwa_column, period_column, group_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")

    prepared = data.copy()
    prepared[period_column] = prepared[period_column].map(pd.Period)
    prepared = prepared.sort_values([group_column, period_column])
    rows: list[dict[str, object]] = []
    for group, subset in prepared.groupby(group_column, sort=False):
        ordered = subset.sort_values(period_column)
        previous: dict[str, object] | None = None
        for current in ordered.to_dict("records"):
            if previous is not None:
                result = decompose_syr_change(
                    float(previous[capital_column]),
                    float(previous[rwa_column]),
                    float(current[capital_column]),
                    float(current[rwa_column]),
                )
                rows.append({
                    group_column: group,
                    period_column: current[period_column],
                    **result,
                })
            previous = current
    return pd.DataFrame(rows)


def add_lagged_features(
    data: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    lags: Sequence[int] = (1, 2, 3),
    group_column: str = "Kırılım",
    period_column: str = "Dönem",
) -> pd.DataFrame:
    """Zaman sırasını koruyarak gecikmeli açıklayıcı değişkenler üretir."""

    if any(lag <= 0 for lag in lags):
        raise ValueError("Gecikmeler pozitif tam sayı olmalıdır")
    required = {group_column, period_column, *feature_columns}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")

    prepared = data.copy()
    prepared[period_column] = prepared[period_column].map(pd.Period)
    prepared = prepared.sort_values([group_column, period_column])
    for feature in feature_columns:
        for lag in lags:
            prepared[f"{feature}_lag{lag}"] = prepared.groupby(
                group_column, sort=False
            )[feature].shift(lag)
    return prepared


def add_forward_target(
    data: pd.DataFrame,
    *,
    value_column: str,
    horizon_months: int,
    group_column: str = "Kırılım",
    period_column: str = "Dönem",
    output_column: str | None = None,
) -> pd.DataFrame:
    """Tam takvim ufkunda ileri değer ve değişim hedefi üretir.

    Satır bazlı ``shift`` kullanılmaz. Örneğin Mart verisi eksikse Ocak satırı
    için iki ay sonrası hedefi yanlışlıkla Nisan'a kaydırılmaz; hedef boş kalır.
    """

    if horizon_months <= 0:
        raise ValueError("Tahmin ufku pozitif tam ay olmalıdır")
    required = {value_column, group_column, period_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")

    result = data.copy()
    result[period_column] = result[period_column].map(pd.Period)
    if result.duplicated([group_column, period_column]).any():
        raise ValueError("Her kırılım ve dönem için yalnız bir hedef değeri olmalıdır")

    future_column = f"{value_column}_h{horizon_months}_future"
    change_column = output_column or f"{value_column}_h{horizon_months}_change"
    lookup = result[[group_column, period_column, value_column]].rename(
        columns={value_column: future_column}
    )
    result["_target_period"] = result[period_column] + horizon_months
    result = result.merge(
        lookup,
        how="left",
        left_on=[group_column, "_target_period"],
        right_on=[group_column, period_column],
        suffixes=("", "_matched"),
        validate="many_to_one",
    )
    matched_period_column = f"{period_column}_matched"
    result = result.drop(columns=["_target_period", matched_period_column])
    result[change_column] = result[future_column] - result[value_column]
    return result

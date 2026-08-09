"""Durağanlık tanısı için sızıntı güvenli ADF + KPSS otomasyonu.

ADF testinin sıfır hipotezi seride birim kök bulunduğudur. Testin sıfır
hipotezini reddedememesi, serinin kesin olarak durağan olmadığını kanıtlamaz.
KPSS testinin sıfır hipotezi ise serinin durağan olduğudur. Zıt hipotezli bu
iki test birlikte raporlanarak tek bir testin düşük gücünden doğabilecek
yanlış karar riski azaltılır.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from arch.unitroot import DFGLS, PhillipsPerron
from arch.utility.exceptions import InfeasibleTestException
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews


@dataclass(frozen=True)
class ADFResult:
    series: str
    transformation: str
    observations: int
    regression: str
    autolag: str | None
    test_statistic: float | None
    p_value: float | None
    used_lag: int | None
    critical_1pct: float | None
    critical_5pct: float | None
    critical_10pct: float | None
    stationary_at_alpha: bool
    alpha: float
    status: str
    note: str


@dataclass(frozen=True)
class KPSSResult:
    series: str
    transformation: str
    observations: int
    regression: str
    nlags: str | int
    test_statistic: float | None
    p_value: float | None
    used_lag: int | None
    critical_1pct: float | None
    critical_2_5pct: float | None
    critical_5pct: float | None
    critical_10pct: float | None
    stationary_at_alpha: bool
    alpha: float
    status: str
    note: str


@dataclass(frozen=True)
class UnitRootRobustnessResult:
    test: str
    series: str
    transformation: str
    observations: int
    test_statistic: float | None
    p_value: float | None
    used_lag: int | None
    stationary_at_alpha: bool
    alpha: float
    status: str
    note: str
    break_index: int | None = None


@dataclass(frozen=True)
class DifferencePlan:
    series: str
    difference_order: int
    selected_on_observations: int
    stationary_at_alpha: bool
    adf_p_value: float | None
    kpss_p_value: float | None
    pp_p_value: float | None
    dfgls_p_value: float | None
    za_p_value: float | None
    za_break_index: int | None
    tests_agree: bool | None
    decision_status: str
    status: str


def _finite_numeric(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    return numeric.dropna().astype(float)


def adf_test_series(
    series: pd.Series,
    *,
    series_name: str | None = None,
    transformation: str = "unspecified",
    alpha: float = 0.05,
    regression: str = "c",
    autolag: str | None = "AIC",
    maxlag: int | None = None,
    min_observations: int = 24,
) -> ADFResult:
    """Tek seriyi test eder; yetersiz/sabit serilerde hata yerine rapor döner."""

    if not 0 < alpha < 1:
        raise ValueError("alpha 0 ile 1 arasında olmalıdır")
    if regression not in {"c", "ct", "ctt", "n"}:
        raise ValueError("regression yalnız c, ct, ctt veya n olabilir")
    if autolag not in {"AIC", "BIC", "t-stat", None}:
        raise ValueError("autolag AIC, BIC, t-stat veya None olabilir")
    if min_observations < 12:
        raise ValueError("ADF için minimum gözlem sayısı en az 12 olmalıdır")

    values = _finite_numeric(series)
    name = series_name or str(series.name or "series")
    base = {
        "series": name,
        "transformation": transformation,
        "observations": len(values),
        "regression": regression,
        "autolag": autolag,
        "alpha": alpha,
    }
    if len(values) < min_observations:
        return ADFResult(
            **base,
            test_statistic=None,
            p_value=None,
            used_lag=None,
            critical_1pct=None,
            critical_5pct=None,
            critical_10pct=None,
            stationary_at_alpha=False,
            status="insufficient_data",
            note=f"En az {min_observations} sonlu gözlem gerekir.",
        )
    if values.nunique() <= 1 or np.isclose(values.std(ddof=0), 0.0):
        return ADFResult(
            **base,
            test_statistic=None,
            p_value=None,
            used_lag=None,
            critical_1pct=None,
            critical_5pct=None,
            critical_10pct=None,
            stationary_at_alpha=False,
            status="constant_series",
            note="Sabit veya sayısal olarak sabit seri ADF ile test edilemez.",
        )

    try:
        statistic, p_value, used_lag, _, critical, *_ = adfuller(
            values.to_numpy(),
            maxlag=maxlag,
            regression=regression,
            autolag=autolag,
        )
    except (ValueError, np.linalg.LinAlgError, OverflowError) as exc:
        return ADFResult(
            **base,
            test_statistic=None,
            p_value=None,
            used_lag=None,
            critical_1pct=None,
            critical_5pct=None,
            critical_10pct=None,
            stationary_at_alpha=False,
            status="test_failed",
            note=f"ADF hesaplanamadı: {exc}",
        )

    stationary = bool(p_value < alpha)
    return ADFResult(
        **base,
        test_statistic=float(statistic),
        p_value=float(p_value),
        used_lag=int(used_lag),
        critical_1pct=float(critical["1%"]),
        critical_5pct=float(critical["5%"]),
        critical_10pct=float(critical["10%"]),
        stationary_at_alpha=stationary,
        status="stationary" if stationary else "unit_root_not_rejected",
        note=(
            "Birim kök sıfır hipotezi reddedildi."
            if stationary
            else "Birim kök sıfır hipotezi reddedilemedi; alternatif dönüşüm "
            "ve yapısal kırılma kontrolü gerekir."
        ),
    )


def kpss_test_series(
    series: pd.Series,
    *,
    series_name: str | None = None,
    transformation: str = "unspecified",
    alpha: float = 0.05,
    regression: str = "c",
    nlags: str | int = "auto",
    min_observations: int = 24,
) -> KPSSResult:
    """Tek seriyi KPSS ile test eder; hataları denetlenebilir rapora çevirir."""

    if not 0 < alpha < 1:
        raise ValueError("alpha 0 ile 1 arasında olmalıdır")
    if regression not in {"c", "ct"}:
        raise ValueError("KPSS regression yalnız c veya ct olabilir")
    if not (
        nlags in {"auto", "legacy"}
        or isinstance(nlags, int) and nlags >= 0
    ):
        raise ValueError("KPSS nlags auto, legacy veya negatif olmayan tam sayı olabilir")
    if min_observations < 12:
        raise ValueError("KPSS için minimum gözlem sayısı en az 12 olmalıdır")

    values = _finite_numeric(series)
    name = series_name or str(series.name or "series")
    base = {
        "series": name,
        "transformation": transformation,
        "observations": len(values),
        "regression": regression,
        "nlags": nlags,
        "alpha": alpha,
    }
    if len(values) < min_observations:
        return KPSSResult(
            **base,
            test_statistic=None,
            p_value=None,
            used_lag=None,
            critical_1pct=None,
            critical_2_5pct=None,
            critical_5pct=None,
            critical_10pct=None,
            stationary_at_alpha=False,
            status="insufficient_data",
            note=f"En az {min_observations} sonlu gözlem gerekir.",
        )
    if values.nunique() <= 1 or np.isclose(values.std(ddof=0), 0.0):
        return KPSSResult(
            **base,
            test_statistic=None,
            p_value=None,
            used_lag=None,
            critical_1pct=None,
            critical_2_5pct=None,
            critical_5pct=None,
            critical_10pct=None,
            stationary_at_alpha=False,
            status="constant_series",
            note="Sabit veya sayısal olarak sabit seri KPSS ile test edilemez.",
        )

    try:
        with warnings.catch_warnings():
            # statsmodels, gerçek p-değeri tablonun dışında kaldığında sınır
            # değeri döndürür. Karar için bu sınır yeterlidir; UI'da p-değeri
            # kesin bir tahminmiş gibi yorumlanmamalıdır.
            warnings.simplefilter("ignore", InterpolationWarning)
            statistic, p_value, used_lag, critical = kpss(
                values.to_numpy(),
                regression=regression,
                nlags=nlags,
            )
    except (ValueError, np.linalg.LinAlgError, OverflowError) as exc:
        return KPSSResult(
            **base,
            test_statistic=None,
            p_value=None,
            used_lag=None,
            critical_1pct=None,
            critical_2_5pct=None,
            critical_5pct=None,
            critical_10pct=None,
            stationary_at_alpha=False,
            status="test_failed",
            note=f"KPSS hesaplanamadı: {exc}",
        )

    stationary = bool(p_value >= alpha)
    return KPSSResult(
        **base,
        test_statistic=float(statistic),
        p_value=float(p_value),
        used_lag=int(used_lag),
        critical_1pct=float(critical["1%"]),
        critical_2_5pct=float(critical["2.5%"]),
        critical_5pct=float(critical["5%"]),
        critical_10pct=float(critical["10%"]),
        stationary_at_alpha=stationary,
        status="stationary_not_rejected" if stationary else "stationarity_rejected",
        note=(
            "Durağanlık sıfır hipotezi reddedilemedi."
            if stationary
            else "Durağanlık sıfır hipotezi reddedildi."
        ),
    )


def stationarity_consensus(
    adf_result: ADFResult,
    kpss_result: KPSSResult,
) -> tuple[bool, bool | None, str]:
    """ADF ve KPSS sonucunu ortak, ihtiyatlı bir karara dönüştürür."""

    adf_usable = adf_result.p_value is not None
    kpss_usable = kpss_result.p_value is not None
    if adf_usable and kpss_usable:
        adf_stationary = adf_result.stationary_at_alpha
        kpss_stationary = kpss_result.stationary_at_alpha
        if adf_stationary and kpss_stationary:
            return True, True, "confirmed_stationary"
        if not adf_stationary and not kpss_stationary:
            return False, True, "confirmed_nonstationary"
        if adf_stationary:
            return False, False, "conflict_break_or_trend"
        return False, False, "inconclusive_low_power"

    if adf_usable:
        return (
            adf_result.stationary_at_alpha,
            None,
            "adf_only_stationary"
            if adf_result.stationary_at_alpha
            else "adf_only_nonstationary",
        )
    if kpss_usable:
        return (
            kpss_result.stationary_at_alpha,
            None,
            "kpss_only_stationary"
            if kpss_result.stationary_at_alpha
            else "kpss_only_nonstationary",
        )
    return False, None, "tests_unavailable"


def _unavailable_robustness_result(
    *,
    test: str,
    series_name: str,
    transformation: str,
    observations: int,
    alpha: float,
    status: str,
    note: str,
) -> UnitRootRobustnessResult:
    return UnitRootRobustnessResult(
        test=test,
        series=series_name,
        transformation=transformation,
        observations=observations,
        test_statistic=None,
        p_value=None,
        used_lag=None,
        stationary_at_alpha=False,
        alpha=alpha,
        status=status,
        note=note,
    )


def pp_test_series(
    series: pd.Series,
    *,
    series_name: str | None = None,
    transformation: str = "unspecified",
    alpha: float = 0.05,
    trend: str = "c",
    min_observations: int = 24,
) -> UnitRootRobustnessResult:
    """Phillips-Perron sağlamlık testini denetlenebilir sonuçla çalıştırır."""

    values = _finite_numeric(series)
    name = series_name or str(series.name or "series")
    if len(values) < min_observations:
        return _unavailable_robustness_result(
            test="PP",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="insufficient_data",
            note=f"En az {min_observations} sonlu gözlem gerekir.",
        )
    if values.nunique() <= 1 or np.isclose(values.std(ddof=0), 0.0):
        return _unavailable_robustness_result(
            test="PP",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="constant_series",
            note="Sabit seri PP ile test edilemez.",
        )
    try:
        result = PhillipsPerron(values, trend=trend)
        pvalue = result.pvalue
    except (
        ValueError,
        np.linalg.LinAlgError,
        OverflowError,
        InfeasibleTestException,
    ) as exc:
        return _unavailable_robustness_result(
            test="PP",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="test_failed",
            note=f"PP hesaplanamadı: {exc}",
        )
    stationary = bool(pvalue < alpha)
    return UnitRootRobustnessResult(
        test="PP",
        series=name,
        transformation=transformation,
        observations=len(values),
        test_statistic=float(result.stat),
        p_value=float(result.pvalue),
        used_lag=int(result.lags),
        stationary_at_alpha=stationary,
        alpha=alpha,
        status="stationary" if stationary else "unit_root_not_rejected",
        note="PP, heteroskedastisite ve seri korelasyon için sağlamlık kontrolüdür.",
    )


def dfgls_test_series(
    series: pd.Series,
    *,
    series_name: str | None = None,
    transformation: str = "unspecified",
    alpha: float = 0.05,
    trend: str = "c",
    min_observations: int = 24,
) -> UnitRootRobustnessResult:
    """Küçük örneklem gücü için DF-GLS sağlamlık testini çalıştırır."""

    values = _finite_numeric(series)
    name = series_name or str(series.name or "series")
    if len(values) < min_observations:
        return _unavailable_robustness_result(
            test="DF-GLS",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="insufficient_data",
            note=f"En az {min_observations} sonlu gözlem gerekir.",
        )
    if values.nunique() <= 1 or np.isclose(values.std(ddof=0), 0.0):
        return _unavailable_robustness_result(
            test="DF-GLS",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="constant_series",
            note="Sabit seri DF-GLS ile test edilemez.",
        )
    try:
        result = DFGLS(values, trend=trend)
        pvalue = result.pvalue
    except (
        ValueError,
        np.linalg.LinAlgError,
        OverflowError,
        InfeasibleTestException,
    ) as exc:
        return _unavailable_robustness_result(
            test="DF-GLS",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="test_failed",
            note=f"DF-GLS hesaplanamadı: {exc}",
        )
    stationary = bool(pvalue < alpha)
    return UnitRootRobustnessResult(
        test="DF-GLS",
        series=name,
        transformation=transformation,
        observations=len(values),
        test_statistic=float(result.stat),
        p_value=float(result.pvalue),
        used_lag=int(result.lags),
        stationary_at_alpha=stationary,
        alpha=alpha,
        status="stationary" if stationary else "unit_root_not_rejected",
        note="DF-GLS, küçük örneklemde ADF'nin güç kontrolüdür.",
    )


def zivot_andrews_test_series(
    series: pd.Series,
    *,
    series_name: str | None = None,
    transformation: str = "unspecified",
    alpha: float = 0.05,
    regression: str = "ct",
    autolag: str | None = "AIC",
    min_observations: int = 36,
) -> UnitRootRobustnessResult:
    """Tek içsel yapısal kırılmaya izin veren Zivot-Andrews testini çalıştırır."""

    values = _finite_numeric(series)
    name = series_name or str(series.name or "series")
    if len(values) < min_observations:
        return _unavailable_robustness_result(
            test="Zivot-Andrews",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="insufficient_data",
            note=f"En az {min_observations} sonlu gözlem gerekir.",
        )
    if values.nunique() <= 1 or np.isclose(values.std(ddof=0), 0.0):
        return _unavailable_robustness_result(
            test="Zivot-Andrews",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="constant_series",
            note="Sabit seri Zivot-Andrews ile test edilemez.",
        )
    try:
        statistic, p_value, _, used_lag, break_index = zivot_andrews(
            values.to_numpy(),
            regression=regression,
            autolag=autolag,
        )
    except (ValueError, np.linalg.LinAlgError, OverflowError) as exc:
        return _unavailable_robustness_result(
            test="Zivot-Andrews",
            series_name=name,
            transformation=transformation,
            observations=len(values),
            alpha=alpha,
            status="test_failed",
            note=f"Zivot-Andrews hesaplanamadı: {exc}",
        )
    stationary = bool(p_value < alpha)
    return UnitRootRobustnessResult(
        test="Zivot-Andrews",
        series=name,
        transformation=transformation,
        observations=len(values),
        test_statistic=float(statistic),
        p_value=float(p_value),
        used_lag=int(used_lag),
        stationary_at_alpha=stationary,
        alpha=alpha,
        status="break_stationary" if stationary else "unit_root_not_rejected",
        note=(
            "Tek içsel kırılma altında birim kök reddedildi."
            if stationary
            else "Tek içsel kırılmaya izin verilse de birim kök reddedilemedi."
        ),
        break_index=int(break_index),
    )


def adf_report_frame(
    data: pd.DataFrame,
    *,
    columns: Iterable[str],
    transformation_by_column: dict[str, str] | None = None,
    group_column: str | None = None,
    alpha: float = 0.05,
    regression: str = "c",
    autolag: str | None = "AIC",
    min_observations: int = 24,
) -> pd.DataFrame:
    """Birden çok değişkeni ve isteğe bağlı banka gruplarını raporlar."""

    columns = list(columns)
    missing = set(columns).difference(data.columns)
    if missing:
        raise ValueError(f"Eksik ADF sütunları: {', '.join(sorted(missing))}")
    if group_column is not None and group_column not in data:
        raise ValueError(f"Eksik grup sütunu: {group_column}")
    transformations = transformation_by_column or {}

    grouped = (
        data.groupby(group_column, sort=False, dropna=False)
        if group_column is not None
        else [(None, data)]
    )
    rows: list[dict[str, object]] = []
    for group, frame in grouped:
        for column in columns:
            result = adf_test_series(
                frame[column],
                series_name=column,
                transformation=transformations.get(column, "unspecified"),
                alpha=alpha,
                regression=regression,
                autolag=autolag,
                min_observations=min_observations,
            )
            row = asdict(result)
            if group_column is not None:
                row[group_column] = group
            rows.append(row)
    output = pd.DataFrame(rows)
    if group_column is not None:
        output = output[[group_column, *[c for c in output if c != group_column]]]
    return output


def fit_difference_plan(
    training_data: pd.DataFrame,
    *,
    columns: Iterable[str],
    alpha: float = 0.05,
    max_difference: int = 2,
    regression: str = "c",
    autolag: str | None = "AIC",
    kpss_regression: str = "c",
    kpss_nlags: str | int = "auto",
    min_observations: int = 24,
) -> dict[str, DifferencePlan]:
    """ADF + KPSS ile fark derecesini yalnız eğitim penceresinde seçer.

    Ekonomik olarak önceden tanımlanmış log-fark, yıllık büyüme ve spread
    dönüşümleri tercih edilmelidir. Bu otomasyon, aday dönüşüm hâlâ birim kök
    sinyali taşıyorsa denetlenebilir bir teknik fallback sağlar.
    """

    columns = list(columns)
    missing = set(columns).difference(training_data.columns)
    if missing:
        raise ValueError(
            f"Eksik fark planı sütunları: {', '.join(sorted(missing))}"
        )
    if max_difference not in (0, 1, 2):
        raise ValueError("max_difference yalnız 0, 1 veya 2 olabilir")

    plans: dict[str, DifferencePlan] = {}
    for column in columns:
        candidate = training_data[column].copy()
        final_result: ADFResult | None = None
        final_kpss: KPSSResult | None = None
        final_stationary = False
        final_agreement: bool | None = None
        final_decision = "tests_unavailable"
        final_pp: UnitRootRobustnessResult | None = None
        final_dfgls: UnitRootRobustnessResult | None = None
        final_za: UnitRootRobustnessResult | None = None
        chosen_order = 0
        for difference_order in range(max_difference + 1):
            if difference_order > 0:
                # Tekrarlı birinci fark: d=2 için Δ(ΔX). diff(periods=2)
                # kullanılmaz; o ifade ikinci fark değildir.
                candidate = candidate.diff()
            result = adf_test_series(
                candidate,
                series_name=column,
                transformation=f"difference_order_{difference_order}",
                alpha=alpha,
                regression=regression,
                autolag=autolag,
                min_observations=min_observations,
            )
            kpss_result = kpss_test_series(
                candidate,
                series_name=column,
                transformation=f"difference_order_{difference_order}",
                alpha=alpha,
                regression=kpss_regression,
                nlags=kpss_nlags,
                min_observations=min_observations,
            )
            joint_stationary, tests_agree, decision_status = (
                stationarity_consensus(result, kpss_result)
            )
            pp_result = pp_test_series(
                candidate,
                series_name=column,
                transformation=f"difference_order_{difference_order}",
                alpha=alpha,
                min_observations=min_observations,
            )
            dfgls_result = dfgls_test_series(
                candidate,
                series_name=column,
                transformation=f"difference_order_{difference_order}",
                alpha=alpha,
                min_observations=min_observations,
            )
            za_result = zivot_andrews_test_series(
                candidate,
                series_name=column,
                transformation=f"difference_order_{difference_order}",
                alpha=alpha,
                min_observations=max(36, min_observations),
            )
            final_result = result
            final_kpss = kpss_result
            final_pp = pp_result
            final_dfgls = dfgls_result
            final_za = za_result
            final_stationary = joint_stationary
            final_agreement = tests_agree
            final_decision = decision_status
            chosen_order = difference_order
            if joint_stationary:
                break
            if (
                result.status in {"constant_series", "test_failed"}
                and kpss_result.status in {"constant_series", "test_failed"}
            ):
                break
        assert final_result is not None
        assert final_kpss is not None
        assert final_pp is not None
        assert final_dfgls is not None
        assert final_za is not None
        plans[column] = DifferencePlan(
            series=column,
            difference_order=chosen_order,
            selected_on_observations=final_result.observations,
            stationary_at_alpha=final_stationary,
            adf_p_value=final_result.p_value,
            kpss_p_value=final_kpss.p_value,
            pp_p_value=final_pp.p_value,
            dfgls_p_value=final_dfgls.p_value,
            za_p_value=final_za.p_value,
            za_break_index=final_za.break_index,
            tests_agree=final_agreement,
            decision_status=final_decision,
            status=final_result.status,
        )
    return plans


def apply_difference_plan(
    data: pd.DataFrame,
    plan: Mapping[str, DifferencePlan],
) -> pd.DataFrame:
    """Eğitimde seçilen fark planını kronolojik tam çerçeveye uygular.

    Fonksiyon satır silmez; fark nedeniyle oluşan ilk NaN değerlerini korur.
    Böylece çağıran kod eğitim/doğrulama tarihlerini yanlışlıkla kaydırmaz.
    """

    missing = set(plan).difference(data.columns)
    if missing:
        raise ValueError(
            f"Planın istediği eksik sütunlar: {', '.join(sorted(missing))}"
        )
    transformed = data.copy()
    for column, instruction in plan.items():
        values = pd.to_numeric(data[column], errors="coerce")
        for _ in range(instruction.difference_order):
            values = values.diff()
        transformed[column] = values
    return transformed

"""Yakınsama doğrulamalı SARIMAX ve güvenli yedek tahminler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.statespace.sarimax import SARIMAX


# Kütüphane bağımlılıklarının (numpy/statsmodels) API değişikliği
# uyarıları model yakınsamasıyla ilgisizdir; tanı tablosunda gösterilen
# "warnings" yalnız sayısal/yakınsama uyarılarını yansıtsın diye elenir.
_NON_CONVERGENCE_WARNING_CATEGORIES = (
    DeprecationWarning,
    FutureWarning,
    PendingDeprecationWarning,
)


def _convergence_relevant_warnings(records) -> list[str]:
    return [
        str(item.message)
        for item in records
        if not issubclass(item.category, _NON_CONVERGENCE_WARNING_CATEGORIES)
    ]


@dataclass(frozen=True)
class SARIMAXConfig:
    order: tuple[int, int, int] = (1, 0, 1)
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0)
    trend: str | None = "c"
    maxiter_lbfgs: int = 200
    maxiter_powell: int = 300
    alpha: float = 0.05
    standardize_exog: bool = True


@dataclass
class ForecastResult:
    mean: pd.Series
    lower: pd.Series
    upper: pd.Series
    model_name: str
    converged: bool
    attempt: str
    diagnostics: pd.DataFrame


def _as_series(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    if numeric.isna().any() or not np.isfinite(numeric).all():
        raise ValueError("Hedef seride eksik veya sonsuz değer bulunamaz")
    if len(numeric) < 24:
        raise ValueError("SARIMAX eğitiminde en az 24 aylık hedef gerekir")
    return numeric


def _prepare_exog(
    train_exog: pd.DataFrame | None,
    future_exog: pd.DataFrame | None,
    *,
    horizon: int,
    standardize: bool,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    if train_exog is None:
        if future_exog is not None:
            raise ValueError("Eğitim dışsal matrisi olmadan gelecek dışsal veri verilmez")
        return None, None
    if future_exog is None:
        raise ValueError("SARIMAX dışsal değişkenleri için gelecek patikası gerekir")
    if list(train_exog.columns) != list(future_exog.columns):
        raise ValueError("Eğitim ve gelecek dışsal sütunları aynı sırada olmalıdır")
    if len(future_exog) != horizon:
        raise ValueError("Gelecek dışsal matrisinin satır sayısı ufka eşit olmalıdır")

    train = train_exog.apply(pd.to_numeric, errors="coerce")
    future = future_exog.apply(pd.to_numeric, errors="coerce")
    medians = train.median(axis=0, skipna=True)
    if medians.isna().any():
        missing = medians[medians.isna()].index.tolist()
        raise ValueError(f"Tamamı eksik dışsal sütunlar: {', '.join(missing)}")
    train = train.fillna(medians)
    future = future.fillna(medians)
    if not np.isfinite(train.to_numpy()).all() or not np.isfinite(
        future.to_numpy()
    ).all():
        raise ValueError("Dışsal matriste sonsuz değer bulunamaz")
    if standardize:
        # Scaler yalnız eğitim penceresine fit edilir. Gelecek/test bilgisi
        # ortalama ve standart sapma hesabına hiçbir zaman girmez.
        scaler = StandardScaler()
        train_values = scaler.fit_transform(train)
        future_values = scaler.transform(future)
        train = pd.DataFrame(train_values, index=train.index, columns=train.columns)
        future = pd.DataFrame(
            future_values, index=future.index, columns=future.columns
        )
    return train, future


def _attempts(config: SARIMAXConfig) -> list[dict[str, object]]:
    return [
        {
            "name": "strict_lbfgs",
            "order": config.order,
            "seasonal_order": config.seasonal_order,
            "method": "lbfgs",
            "maxiter": config.maxiter_lbfgs,
            "enforce_stationarity": True,
            "enforce_invertibility": True,
            "concentrate_scale": False,
        },
        {
            "name": "relaxed_lbfgs",
            "order": config.order,
            "seasonal_order": config.seasonal_order,
            "method": "lbfgs",
            "maxiter": config.maxiter_lbfgs,
            "enforce_stationarity": False,
            "enforce_invertibility": False,
            "concentrate_scale": True,
        },
        {
            "name": "relaxed_powell",
            "order": config.order,
            "seasonal_order": config.seasonal_order,
            "method": "powell",
            "maxiter": config.maxiter_powell,
            "enforce_stationarity": False,
            "enforce_invertibility": False,
            "concentrate_scale": True,
        },
        {
            "name": "simple_ar1_lbfgs",
            "order": (1, 0, 0),
            "seasonal_order": (0, 0, 0, 0),
            "method": "lbfgs",
            "maxiter": config.maxiter_lbfgs,
            "enforce_stationarity": False,
            "enforce_invertibility": True,
            "concentrate_scale": True,
        },
    ]


def _prediction_intervals(
    prediction: object,
    *,
    alpha: float,
    index: pd.Index,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mean = pd.Series(np.asarray(prediction.predicted_mean), index=index, dtype=float)
    interval = np.asarray(prediction.conf_int(alpha=alpha))
    lower = pd.Series(interval[:, 0], index=index, dtype=float)
    upper = pd.Series(interval[:, 1], index=index, dtype=float)
    return mean, lower, upper


def _fallback_forecast(
    target: pd.Series,
    *,
    horizon: int,
    index: pd.Index,
    alpha: float,
    diagnostics: list[dict[str, object]],
) -> ForecastResult:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fitted = AutoReg(target, lags=1, trend="ct").fit()
            prediction = fitted.get_prediction(
                start=len(target), end=len(target) + horizon - 1
            )
            mean = pd.Series(np.asarray(prediction.predicted_mean), index=index)
            interval = np.asarray(prediction.conf_int(alpha=alpha))
            diagnostics.append({
                "attempt": "autoreg_ar1",
                "success": True,
                "converged": True,
                "message": "SARIMAX başarısız; AutoReg AR(1) kullanıldı.",
            })
            return ForecastResult(
                mean=mean,
                lower=pd.Series(interval[:, 0], index=index),
                upper=pd.Series(interval[:, 1], index=index),
                model_name="AutoReg AR(1)",
                converged=True,
                attempt="autoreg_ar1",
                diagnostics=pd.DataFrame(diagnostics),
            )
    except Exception as exc:
        diagnostics.append({
            "attempt": "autoreg_ar1",
            "success": False,
            "converged": False,
            "message": str(exc),
        })

    last = float(target.iloc[-1])
    residual_scale = float(target.diff().dropna().std(ddof=1))
    if not np.isfinite(residual_scale):
        residual_scale = 0.0
    steps = np.arange(1, horizon + 1, dtype=float)
    width = 1.96 * residual_scale * np.sqrt(steps)
    mean = pd.Series(np.full(horizon, last), index=index)
    diagnostics.append({
        "attempt": "naive_last_value",
        "success": True,
        "converged": True,
        "message": "Son değer ve rassal-yürüyüş belirsizlik bandı kullanıldı.",
    })
    return ForecastResult(
        mean=mean,
        lower=pd.Series(mean.to_numpy() - width, index=index),
        upper=pd.Series(mean.to_numpy() + width, index=index),
        model_name="Naive last value",
        converged=True,
        attempt="naive_last_value",
        diagnostics=pd.DataFrame(diagnostics),
    )


def fit_resilient_sarimax(
    target: pd.Series,
    *,
    horizon: int,
    train_exog: pd.DataFrame | None = None,
    future_exog: pd.DataFrame | None = None,
    future_index: pd.Index | None = None,
    config: SARIMAXConfig | None = None,
) -> ForecastResult:
    """SARIMAX denemelerini sırayla çalıştırır ve yalnız gerçek yakınsamayı kabul eder."""

    if horizon < 1:
        raise ValueError("Tahmin ufku en az 1 olmalıdır")
    config = config or SARIMAXConfig()
    target = _as_series(target)
    index = future_index if future_index is not None else pd.RangeIndex(horizon)
    if len(index) != horizon:
        raise ValueError("future_index uzunluğu tahmin ufkuna eşit olmalıdır")
    train_x, future_x = _prepare_exog(
        train_exog,
        future_exog,
        horizon=horizon,
        standardize=config.standardize_exog,
    )
    if train_x is not None and len(train_x) != len(target):
        raise ValueError("Hedef ve eğitim dışsal matrisi aynı uzunlukta olmalıdır")

    diagnostics: list[dict[str, object]] = []
    for attempt in _attempts(config):
        name = str(attempt["name"])
        caught: list[str] = []
        try:
            with warnings.catch_warnings(record=True) as records:
                warnings.simplefilter("always")
                model = SARIMAX(
                    target,
                    exog=train_x,
                    order=attempt["order"],
                    seasonal_order=attempt["seasonal_order"],
                    trend=config.trend,
                    enforce_stationarity=bool(attempt["enforce_stationarity"]),
                    enforce_invertibility=bool(attempt["enforce_invertibility"]),
                    concentrate_scale=bool(attempt["concentrate_scale"]),
                    hamilton_representation=False,
                    missing="raise",
                )
                fitted = model.fit(
                    disp=False,
                    method=str(attempt["method"]),
                    maxiter=int(attempt["maxiter"]),
                    cov_type="approx",
                )
                caught = _convergence_relevant_warnings(records)
            mle_converged = bool(fitted.mle_retvals.get("converged", False))
            convergence_warning = any(
                issubclass(item.category, ConvergenceWarning) for item in records
            )
            finite_params = bool(np.isfinite(np.asarray(fitted.params)).all())
            accepted = mle_converged and not convergence_warning and finite_params
            diagnostics.append({
                "attempt": name,
                "success": accepted,
                "converged": mle_converged,
                "finite_params": finite_params,
                "warnings": " | ".join(caught),
                "message": "accepted" if accepted else "yakınsama kabul edilmedi",
            })
            if not accepted:
                continue
            prediction = fitted.get_forecast(steps=horizon, exog=future_x)
            mean, lower, upper = _prediction_intervals(
                prediction, alpha=config.alpha, index=index
            )
            if not np.isfinite(
                np.concatenate([mean.to_numpy(), lower.to_numpy(), upper.to_numpy()])
            ).all():
                diagnostics[-1]["success"] = False
                diagnostics[-1]["message"] = "Tahmin veya güven aralığı sonlu değil"
                continue
            return ForecastResult(
                mean=mean,
                lower=lower,
                upper=upper,
                model_name="SARIMAX",
                converged=True,
                attempt=name,
                diagnostics=pd.DataFrame(diagnostics),
            )
        except Exception as exc:
            diagnostics.append({
                "attempt": name,
                "success": False,
                "converged": False,
                "finite_params": False,
                "warnings": " | ".join(caught),
                "message": f"{type(exc).__name__}: {exc}",
            })
    return _fallback_forecast(
        target,
        horizon=horizon,
        index=index,
        alpha=config.alpha,
        diagnostics=diagnostics,
    )


def add_monthly_fourier_terms(
    frame: pd.DataFrame,
    *,
    period_column: str = "source_period",
    harmonics: int = 1,
) -> pd.DataFrame:
    """Aylık ekonomik veriye uygun, sabit-maliyetli yıllık mevsimsellik ekler.

    Mevsimsel SARIMA terimleri (P,D,Q,12) veri kaybına (fark alma) ve
    ek AR/MA parametrelerine ihtiyaç duyar; küçük örneklemde AIC marjı
    (bkz. SEASONAL_AIC_MARGIN) çoğu zaman bunları reddeder ve model salt
    ARIMA'ya döner. Fourier terimleri aynı yıllık döngüyü yalnızca
    `2*harmonics` sabit katsayıyla, fark almadan ve seçim/AIC'ye tabi
    olmadan yakalar; bu yüzden SARIMAX'ın dışsal değişkenlerine her
    zaman eklenir, Elastic Net/RF seçimine rakip bir aday olarak
    sunulmaz.
    """

    if harmonics < 1:
        raise ValueError("harmonics en az 1 olmalıdır")
    result = frame.copy()
    month = pd.PeriodIndex(result[period_column], freq="M").month.to_numpy(
        dtype=float
    )
    for k in range(1, harmonics + 1):
        angle = 2 * np.pi * k * month / 12
        result[f"fourier_sin_{k}"] = np.sin(angle)
        result[f"fourier_cos_{k}"] = np.cos(angle)
    return result


FOURIER_FEATURE_COLUMNS: tuple[str, ...] = ("fourier_sin_1", "fourier_cos_1")


CANDIDATE_ORDERS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 1),
    (2, 0, 1),
    (1, 0, 2),
    (1, 1, 1),
    (2, 1, 1),
    (2, 0, 0),
)

# Aylık veri için yıllık mevsimsellik (12 ay) adayları. (0,0,0,0)
# mevsimsellik yok anlamına gelir ve her zaman aday kümesinde kalır;
# diğerleri yalnız en iyi (p,d,q) bulunduktan sonra o mertebenin üstüne
# denenir (tam çapraz çarpım yerine iki aşamalı arama, maliyeti sınırlı
# tutar). 24 aylık aday kaldırıldı: ~150 aylık örneklemde yalnızca ~6
# tam iki-yıllık çevrim kalıyor, bu da geliştirme penceresinde AIC'yi
# iyileştirse bile 24 aylık kilitli testte genellemeyi bozma riski
# taşıyor (bkz. SEASONAL_AIC_MARGIN).
CANDIDATE_SEASONAL_ORDERS: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 0, 0),
    (1, 0, 0, 12),
    (0, 0, 1, 12),
    (1, 1, 0, 12),
    (1, 1, 1, 12),
)

# Mevsimsel bir aday yalnızca mevsimsiz en iyi mertebeye göre AIC'yi bu
# marj kadar iyileştirirse kabul edilir; ufak/gürültü kaynaklı AIC
# farkları fazladan parametreyi haklı çıkarmaz. 4, Burnham & Anderson'ın
# "considerably less support" eşiğidir.
SEASONAL_AIC_MARGIN: float = 4.0

# (1,1,1,12) gibi hem mevsimsel AR hem mevsimsel MA (P+Q>1) içeren
# adaylar tabloya yazılır ve AIC'leri gösterilir, ama üretime hiç
# taşınmaz: canlı A/B karşılaştırmasında (2,1,1) ile birlikte
# (1,1,1,12) seçildiğinde toplam RAV ve kredi riski hedeflerinde SARIMAX
# MAE'si 387k/352k'dan 561k/515k'ya kötüleşip Elastic Net'e kaybetti --
# ~125 aylık eğitim penceresinde iki ekstra mevsimsel parametre AIC'de
# iyi görünüp genellemeyi bozuyor. SEASONAL_AIC_MARGIN bunu tek başına
# engellemiyor çünkü marj yalnız AIC farkına bakar, parametre sayısının
# örneklem büyüklüğüne göre güvenilirliğine bakmaz.
SEASONAL_PRODUCTION_MAX_PARAMS: int = 1

# Mevsimsellik yalnız tek kazanan (p,d,q) üstünde değil, mevsimsiz AIC'ye
# göre en iyi bu kadar mertebe üstünde denenir. Kazanana yakın AIC'li bir
# ikinci mertebe, mevsimsellikle birleşince daha iyi sonuç verebilir; tam
# çapraz çarpım yerine bu sınırlı genişletme maliyeti makul tutar.
SEASONAL_SEARCH_TOP_ORDERS: int = 2


def _fit_sarimax_candidate(
    series: pd.Series,
    *,
    train_exog: pd.DataFrame | None,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    trend: str | None,
    enforce: bool,
) -> tuple[bool, float, list[str]]:
    """Tek bir (order, seasonal_order, enforce) adayını dener; (kabul, aic, hata) döner."""

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        model = SARIMAX(
            series,
            exog=train_exog,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=enforce,
            enforce_invertibility=enforce,
            concentrate_scale=not enforce,
            missing="raise",
        )
        fitted = model.fit(
            disp=False, method="lbfgs", maxiter=200, cov_type="approx"
        )
    mle_converged = bool(fitted.mle_retvals.get("converged", False))
    convergence_warning = any(
        issubclass(item.category, ConvergenceWarning) for item in records
    )
    finite_params = bool(np.isfinite(np.asarray(fitted.params)).all())
    accepted = (
        mle_converged
        and not convergence_warning
        and finite_params
        and np.isfinite(fitted.aic)
    )
    aic = float(fitted.aic) if np.isfinite(fitted.aic) else np.nan
    return accepted, aic, _convergence_relevant_warnings(records)


def select_sarimax_order(
    target: pd.Series,
    *,
    exog: pd.DataFrame | None = None,
    candidate_orders: Sequence[tuple[int, int, int]] = CANDIDATE_ORDERS,
    candidate_seasonal_orders: Sequence[
        tuple[int, int, int, int]
    ] = CANDIDATE_SEASONAL_ORDERS,
    trend: str | None = "c",
    default_order: tuple[int, int, int] = (1, 0, 1),
    default_seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
    standardize_exog: bool = True,
) -> tuple[tuple[int, int, int], tuple[int, int, int, int], pd.DataFrame]:
    """Yalnız geliştirme penceresinde AIC'ye göre SARIMAX mertebesi seçer.

    İki aşamalı: önce mevsimsellik olmadan en iyi (p,d,q) bulunur, sonra
    o mertebenin üstüne 12/24 aylık mevsimsel adaylar denenir. Kilitli
    test hiçbir zaman bu karara girmez; seçilen mertebe tüm walk-forward
    fold'larında ve gelecek tahmininde sabit kullanılır. Hiçbir aday
    yakınsamazsa default değerlere düşer.
    """
    series = _as_series(target)
    train_exog: pd.DataFrame | None = None
    if exog is not None:
        prepared = exog.apply(pd.to_numeric, errors="coerce")
        medians = prepared.median(axis=0, skipna=True)
        prepared = prepared.fillna(medians)
        if standardize_exog:
            scaler = StandardScaler()
            prepared = pd.DataFrame(
                scaler.fit_transform(prepared),
                index=prepared.index,
                columns=prepared.columns,
            )
        train_exog = prepared

    rows: list[dict[str, object]] = []
    best_order = default_order
    best_aic = np.inf
    # (order, mevsimsiz AIC) ikilileri; kabul edilen tüm adaylar, AIC'ye göre
    # artan sırayla. Yalnız tek kazananın üstüne mevsimsellik denemek, o
    # kazanana yakın AIC'li bir ikinci adayın mevsimsellikle daha da iyi
    # sonuç verebileceği ihtimalini gözden kaçırabilir; bu yüzden en iyi
    # `SEASONAL_SEARCH_TOP_ORDERS` mevsimsiz mertebe de 2. aşamaya taşınır.
    accepted_orders: list[tuple[tuple[int, int, int], float]] = []

    # 1. aşama: mevsimsellik yok, (p,d,q) taraması.
    for order in candidate_orders:
        for enforce in (True, False):
            try:
                accepted, aic, _ = _fit_sarimax_candidate(
                    series,
                    train_exog=train_exog,
                    order=order,
                    seasonal_order=(0, 0, 0, 0),
                    trend=trend,
                    enforce=enforce,
                )
                rows.append({
                    "order": str(order),
                    "seasonal_order": str((0, 0, 0, 0)),
                    "enforce_stationarity": enforce,
                    "accepted": accepted,
                    "aic": aic,
                })
                if accepted:
                    accepted_orders.append((order, aic))
                    if aic < best_aic:
                        best_aic = aic
                        best_order = order
                    break
            except Exception as exc:
                rows.append({
                    "order": str(order),
                    "seasonal_order": str((0, 0, 0, 0)),
                    "enforce_stationarity": enforce,
                    "accepted": False,
                    "aic": np.nan,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue

    # 2. aşama: mevsimsel adaylar en iyi `SEASONAL_SEARCH_TOP_ORDERS`
    # mevsimsiz mertebe üstünde denenir ve HEPSİ tabloya (şeffaflık için)
    # yazılır. Ancak üretimde kullanılacak mertebe yalnızca 1. aşamanın
    # tek kazananı (`champion_order`) olarak KİLİTLİDİR -- ikinci bir
    # adayın mevsimsellikle düşük AIC göstermesi, o mertebeyi üretime
    # taşımaz. Aksi halde geniş bir arama uzayında AIC'ye göre mertebe
    # DEĞİŞTİRMEK küçük örneklemde aşırı uyuma yol açar: canlı geriye
    # dönük testte champion_order sabitken SARIMAX naive'i açıkça
    # geçerken (RAV MAE 387k, kredi riski MAE 352k), arama ikinci
    # mertebeye kaydığında aynı hedeflerde MAE 561k/515k'ya çıkıp Elastic
    # Net'e kaybetti -- bkz. arşivlenmiş A/B karşılaştırması.
    accepted_orders.sort(key=lambda item: item[1])
    champion_order, champion_aic = best_order, best_aic
    top_orders = accepted_orders[:SEASONAL_SEARCH_TOP_ORDERS] or [
        (champion_order, champion_aic)
    ]
    best_seasonal_order = default_seasonal_order
    for candidate_order, seasonless_aic in top_orders:
        is_champion = candidate_order == champion_order
        for seasonal_order in candidate_seasonal_orders:
            if seasonal_order == (0, 0, 0, 0):
                continue
            for enforce in (True, False):
                try:
                    accepted, aic, _ = _fit_sarimax_candidate(
                        series,
                        train_exog=train_exog,
                        order=candidate_order,
                        seasonal_order=seasonal_order,
                        trend=trend,
                        enforce=enforce,
                    )
                    rows.append({
                        "order": str(candidate_order),
                        "seasonal_order": str(seasonal_order),
                        "enforce_stationarity": enforce,
                        "accepted": accepted,
                        "aic": aic,
                    })
                    if accepted:
                        seasonal_params = seasonal_order[0] + seasonal_order[2]
                        if (
                            is_champion
                            and seasonal_params <= SEASONAL_PRODUCTION_MAX_PARAMS
                            and aic < best_aic
                            and aic <= seasonless_aic - SEASONAL_AIC_MARGIN
                        ):
                            best_aic = aic
                            best_seasonal_order = seasonal_order
                        break
                except Exception as exc:
                    rows.append({
                        "order": str(candidate_order),
                        "seasonal_order": str(seasonal_order),
                        "enforce_stationarity": enforce,
                        "accepted": False,
                        "aic": np.nan,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    continue

    return best_order, best_seasonal_order, pd.DataFrame(rows)

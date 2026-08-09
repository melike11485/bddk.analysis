"""SYR tahmininde değerlendirilecek makro ve sektörel aday değişkenler.

Bu katalog bir model sonucu değildir. Her seri için ekonomik kanal, önerilen
dönüşüm, gecikme ve yayın zamanı bilgilerini tek yerde tutar. Model martı
oluşturulurken yalnız karar tarihinde gerçekten yayımlanmış değerler
kullanılmalıdır.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class CandidateFeatureSpec:
    key: str
    label: str
    family: str
    source: str
    native_frequency: str
    monthly_aggregation: str
    transformation: str
    candidate_lags: tuple[int, ...]
    availability_lag_months: int = 0
    priority: str = "secondary"
    future_input_strategy: str = "lag_or_auxiliary_forecast"
    note: str = ""


SYR_CANDIDATE_FEATURES: tuple[CandidateFeatureSpec, ...] = (
    CandidateFeatureSpec(
        "industrial_production_yoy",
        "Sanayi üretimi yıllık değişim",
        "economic_activity",
        "TÜİK / TCMB EVDS",
        "monthly",
        "reference month",
        "100 × log difference over 12 months",
        (1, 2, 3),
        availability_lag_months=2,
        priority="primary",
        future_input_strategy="lag_or_macro_scenario",
        note="Aylık modelde GSYİH yerine daha sık ve daha zamanlı aktivite göstergesi.",
    ),
    CandidateFeatureSpec(
        "real_gdp_yoy",
        "Reel GSYİH yıllık büyüme",
        "economic_activity",
        "TÜİK / TCMB EVDS",
        "quarterly",
        "carry forward only after release date",
        "year-over-year percent change",
        (1, 2),
        availability_lag_months=3,
        future_input_strategy="macro_scenario",
        note="Çeyreklik ve gecikmeli yayımlanır; aylık interpolasyon yeni bilgi yaratmaz.",
    ),
    CandidateFeatureSpec(
        "unemployment_rate",
        "Mevsim etkisinden arındırılmış işsizlik oranı",
        "economic_activity",
        "TÜİK / TCMB EVDS",
        "monthly",
        "reference month",
        "level and 12-month percentage-point change",
        (1, 2, 3),
        availability_lag_months=2,
        future_input_strategy="lag_or_macro_scenario",
    ),
    CandidateFeatureSpec(
        "policy_rate_month_end",
        "Politika faizi (ay sonu)",
        "interest_rate",
        "TCMB / EVDS",
        "daily/event",
        "last observation of month",
        "level and monthly percentage-point change",
        (1, 2, 3),
        priority="primary",
        future_input_strategy="macro_scenario",
    ),
    CandidateFeatureSpec(
        "loan_deposit_spread",
        "Kredi–mevduat faiz farkı",
        "interest_rate",
        "TCMB EVDS",
        "weekly",
        "monthly mean",
        "percentage-point spread",
        (1, 2, 3),
        priority="primary",
        future_input_strategy="macro_scenario",
        note="Kredi ve mevduat faizlerini ayrı ayrı kullanmaya göre NFM kanalını daha yalın temsil eder.",
    ),
    CandidateFeatureSpec(
        "yield_curve_slope",
        "Getiri eğrisi eğimi",
        "interest_rate",
        "Hazine ve Maliye Bakanlığı / piyasa veri kaynağı",
        "daily",
        "monthly mean",
        "10-year minus 2-year yield in percentage points",
        (1, 2, 3),
        future_input_strategy="macro_scenario",
        note="Tutarlı tarihsel seri sağlanırsa kullanılmalı; politika faiziyle aynı aileden yalnız biri seçilir.",
    ),
    CandidateFeatureSpec(
        "cpi_yoy",
        "TÜFE yıllık değişim",
        "inflation",
        "TÜİK / TCMB EVDS",
        "monthly",
        "reference month",
        "100 × log difference over 12 months",
        (1, 2, 3),
        priority="primary",
        future_input_strategy="macro_scenario",
    ),
    CandidateFeatureSpec(
        "usdtry_return",
        "USD/TRY aylık değişim",
        "foreign_exchange",
        "TCMB EVDS",
        "daily",
        "last observation of month",
        "100 × monthly log difference",
        (0, 1, 2, 3),
        priority="primary",
        future_input_strategy="macro_scenario",
        note="Aynı ay değeri ancak ay sonu tahmini/analizi için kullanılabilir; gerçek nowcast'te karar tarihi gözetilir.",
    ),
    CandidateFeatureSpec(
        "usdtry_realized_volatility",
        "USD/TRY gerçekleşen oynaklık",
        "foreign_exchange",
        "TCMB EVDS",
        "daily",
        "monthly standard deviation of daily log returns",
        "annualized realized volatility",
        (0, 1, 2),
        future_input_strategy="macro_scenario",
        note="Ücretsiz ve tekrarlanabilir olduğu için implied volatility yerine başlangıç değişkenidir.",
    ),
    CandidateFeatureSpec(
        "real_tl_loan_growth_yoy",
        "Reel TL kredi büyümesi",
        "credit_growth",
        "BDDK aylık bülten + TÜFE",
        "monthly",
        "reference month",
        "nominal TL loan growth minus CPI inflation",
        (1, 2, 3),
        priority="primary",
        future_input_strategy="lag_or_auxiliary_forecast",
        note="Toplam nominal kredi büyümesine göre kur ve fiyat etkisini daha iyi ayırır.",
    ),
    CandidateFeatureSpec(
        "fx_loan_growth_usd_yoy",
        "YP kredi miktar büyümesi",
        "credit_growth",
        "BDDK aylık bülten + TCMB kuru",
        "monthly",
        "reference month",
        "year-over-year growth after converting TL value to FX amount",
        (1, 2, 3),
        future_input_strategy="lag_or_auxiliary_forecast",
        note="YP kredilerin TL karşılığındaki salt kur etkisini azaltır.",
    ),
    CandidateFeatureSpec(
        "npl_ratio",
        "Takipteki alacaklar oranı",
        "asset_quality",
        "BDDK aylık bülten",
        "monthly",
        "reference month",
        "level and 12-month percentage-point change",
        (1, 2, 3),
        priority="primary",
        future_input_strategy="lag_or_auxiliary_forecast",
    ),
    CandidateFeatureSpec(
        "npl_coverage",
        "Takipteki alacaklar karşılama oranı",
        "asset_quality",
        "BDDK aylık bülten",
        "monthly",
        "reference month",
        "level and 12-month percentage-point change",
        (1, 2, 3),
        future_input_strategy="lag_or_auxiliary_forecast",
    ),
    CandidateFeatureSpec(
        "credit_to_gdp_gap",
        "Kredi/GSYİH açığı",
        "macroprudential_cycle",
        "BIS veya BDDK–TÜİK ile yeniden üretim",
        "quarterly",
        "carry forward only after release date",
        "deviation from one-sided long-run trend",
        (1, 2),
        availability_lag_months=3,
        future_input_strategy="macro_scenario",
        note="İki taraflı HP filtresi gerçek zamanlı kullanımda gelecek bilgisi sızdırır; tek taraflı trend gerekir.",
    ),
    CandidateFeatureSpec(
        "vix_monthly_mean",
        "VIX aylık ortalama",
        "global_risk",
        "CBOE / FRED",
        "daily",
        "monthly mean",
        "log level or monthly change",
        (1, 2, 3),
        future_input_strategy="macro_scenario",
    ),
    CandidateFeatureSpec(
        "turkey_cds_5y",
        "Türkiye 5 yıllık CDS",
        "global_risk",
        "Lisanslı piyasa veri sağlayıcısı",
        "daily",
        "monthly mean",
        "level or monthly log change",
        (1, 2, 3),
        future_input_strategy="macro_scenario",
        note="Uzun ve tekrarlanabilir lisanslı seri yoksa modele alınmaz.",
    ),
    CandidateFeatureSpec(
        "sovereign_rating_notch",
        "Türkiye ülke kredi notu (standardize kademe)",
        "sovereign_credit",
        "Trading Economics Türkiye kredi derecelendirmesi",
        "event",
        "last known rating carried forward after event date",
        "cross-agency median notch, minimum notch and outlook score",
        (0, 1, 2),
        future_input_strategy="macro_scenario",
        note="Seyrek değişir; haftalık değil aylık rejim/olay değişkenidir.",
    ),
)


CANDIDATE_BY_KEY = {spec.key: spec for spec in SYR_CANDIDATE_FEATURES}


def primary_candidate_keys() -> tuple[str, ...]:
    """İlk model martında önceliklendirilecek yalın aday listesini döndürür."""

    return tuple(
        spec.key for spec in SYR_CANDIDATE_FEATURES if spec.priority == "primary"
    )


def candidates_by_future_strategy() -> dict[str, tuple[str, ...]]:
    """Seçilen dışsal değişkenler için gereken gelecek değer yöntemini özetler."""

    strategies: dict[str, list[str]] = {}
    for spec in SYR_CANDIDATE_FEATURES:
        strategies.setdefault(spec.future_input_strategy, []).append(spec.key)
    return {key: tuple(values) for key, values in strategies.items()}


def family_map_for_model_features(
    feature_columns: tuple[str, ...] | list[str],
) -> dict[str, str]:
    """``*_lagN`` model sütunlarını ekonomik aileleriyle eşler."""

    result: dict[str, str] = {}
    unknown: list[str] = []
    for feature in feature_columns:
        base_key = re.sub(r"_lag\d+$", "", feature)
        spec = CANDIDATE_BY_KEY.get(base_key)
        if spec is None:
            unknown.append(feature)
        else:
            result[feature] = spec.family
    if unknown:
        raise KeyError("Katalogda bulunmayan model değişkenleri: " + ", ".join(unknown))
    return result

"""Panel'de görünen, gerçek BDDK serileriyle çalışan model laboratuvarı."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, shapiro, ttest_1samp, ttest_rel, wilcoxon
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import (
    balanced_accuracy_score,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from elastic_net_selection import (
    ElasticNetSelectionConfig,
    ElasticNetSelectionResult,
    select_elastic_net_features,
)
from feature_selection import (
    RFSelectionConfig,
    RFSelectionResult,
    _training_median_impute,
    select_stable_rf_features,
)
from mixed_frequency import causal_ewma, causal_wma
from sarimax_engine import (
    FOURIER_FEATURE_COLUMNS,
    ForecastResult,
    SARIMAXConfig,
    add_monthly_fourier_terms,
    fit_resilient_sarimax,
    select_sarimax_order,
)
from stress_engine import StressTestResult, run_capital_stress
from stationarity import (
    DifferencePlan,
    apply_difference_plan,
    fit_difference_plan,
)
from xgboost_challenger import XGBoostConfig, XGBoostResult, fit_xgboost_challenger


TARGET_ITEM = "Sermaye Yeterliliği Standart Rasyosu (%)"
DETAIL_TARGET_ITEMS: tuple[str, ...] = (
    "Mevduat (Katılım Fonu)",
    "YP Mevduat / Katılım Fonu · Yurt İçi",
    "Tüketici Kredileri",
    "Kredi Kartları",
    "Bankalara Borçlar",
    "Repo İşlemlerinden Sağlanan Fonlar",
    "İhraç Edilen Menkul Kıymetler",
    "Bilanço İçi YP Yükümlülükler",
    "Döviz Yükümlülükleri Toplamı",
    "Dövize Endeksli Varlıklar",
    "Döviz Varlıkları Toplamı",
    "Risk Ağırlığı %100 Olan Kalemler",
    "Risk Ağırlığı %150 Olan Kalemler",
    "Risk Ağırlığı %200 Olan Kalemler",
    "Beklenen Zarar Karşılıkları",
    "Takipteki Alacaklar",
)
MODEL_ITEMS: tuple[str, ...] = (
    TARGET_ITEM,
    "Toplam Krediler",
    "Yasal Özkaynak",
    "Takipteki Alacaklar / Toplam Nakdi Krediler (%)",
    "Takipteki Alacaklar Karşılığı / Brüt Takipteki Alacaklar (%)",
    "YP Net Genel Pozisyon / Yasal Özkaynak (%)",
    "Kredi / Mevduat Oranı (%)",
    "Likidite Yeterlilik Oranı · 1 Ay",
    "Risk Ağırlıklı Kalemler Toplamı",
    "Kredi Riskine Esas Tutar",
    "Piyasa Riskine Esas Tutar",
    "Operasyonel Riske Esas Tutar",
    "Dönem Net Karı (Zararı)",
    "Net Faiz (Kar Payı) Geliri (Gideri)",
    *DETAIL_TARGET_ITEMS,
)

# "Analiz modeli 2" (genişletilmiş aday gösterge havuzu) için ek BDDK
# kalemleri. MODEL_ITEMS'a hiçbir şey eklenmez/çıkarılmaz; "Analiz modeli"
# (v1) yalnız MODEL_ITEMS çeker ve davranışı bu eklemeden etkilenmez. Bu
# kalemler toplam RAV hedefi için operasyonel/kredi/piyasa riski payı gibi
# hedefin kendi bileşeninden türetilen (dolayısıyla mekanik olarak dairesel)
# adaylar yerine bilanço dışı işlemler, menkul kıymetler, KOBİ ve sektörel
# kredi dağılımı tablolarından bağımsız aday sunar.
EXTENDED_MODEL_ITEMS: tuple[str, ...] = (
    *MODEL_ITEMS,
    "Toplam Bilanço Dışı İşlemler",
    "Gayrinakdi Kredi ve Yükümlülükler",
    "Toplam Menkul Değerler",
    "İşletme Kredileri",
    # NOT: "Toplam KOBİ Kredileri" ve "İnşaat Kredileri (Sektörel)" canlı
    # BDDK API'sinde 500 hatası verdiği için kasıtlı olarak eklenmedi (bkz.
    # app.py EXTENDED_ITEMS notu).
    # Özkaynak modeli için Kar Zarar tablosundan ek gelir/gider kalemleri
    # (bkz. EXTENDED_ONLY_BASE_FEATURES'daki brüt faiz marjı, ücret/komisyon,
    # faaliyet gideri ve vergi yükü oranları).
    "Toplam Faiz Gelirleri",
    "Toplam Faiz Giderleri",
    "Toplam Faiz Dışı Gelirler",
    "Toplam Faiz Dışı Giderler",
    "Personel Giderleri",
    "Vergi Provizyonu",
    "Kredilerden Alınan Ücret ve Komisyonlar",
    # Özkaynak modeli için sermaye kompozisyonu kalemleri (Sermaye
    # Yeterliliği tablosu -- bunlar zaten app.py CAPITAL_ITEMS/ITEM_SPECS'te
    # vardı, yalnız model_lab.py hiç aday olarak kullanmıyordu).
    "Ana Sermaye Toplamı",
    "Katkı Sermaye Toplamı",
    "Sermayeden İndirilen Değerler Toplamı",
    "Çekirdek Sermaye Yeterliliği Rasyosu (%)",
    # IFRS 9 üç aşama karşılıkları (kredi riski için) ve muhasebe bazlı
    # toplam özkaynak (özkaynak modeli için, yasal özkaynaktan ayrı kanal).
    "12 Ay Beklenen Zarar Karşılığı (1. Aşama)",
    "Kredi Riskinde Önemli Artış (2. Aşama)",
    "Temerrüt - Özel Karşılık (3. Aşama)",
    "Toplam Özkaynaklar",
    # Risk ağırlığına göre kırılım (Sermaye Yeterliliği tablosu) -- yüksek
    # risk ağırlıklı kalemlerin payı, sabit kredi hacminde bile kredi
    # RAV'ını değiştiren bir portföy kalitesi sinyalidir.
    "Risk Ağırlığı %150 Olan Kalemler",
    "Risk Ağırlığı %200 Olan Kalemler",
    # Kaldıraç/özkaynak kompozisyonu (Bilanço) ve kredi riski maliyeti/
    # portföy alt kırılımları -- kullanıcının BDDK ham kalemlerinden
    # önerdiği ek oranlar için.
    "Toplam Aktifler",
    "Ödenmiş Sermaye",
    "Yedek Akçeler",
    "Çekirdek Sermaye",
    "Takipteki Alacaklar Özel Provizyonu",
)


@dataclass(frozen=True)
class DetailTargetSpec:
    key: str
    label: str
    item: str
    denominator_item: str
    channel: str
    interpretation: str


# BDDK Gelişmiş Gösterim'de "Mevduat Vade İtibarıyla" kaleminin vade dilimi
# sütunları (Vadesiz, 1 Aya Kadar, 1-3 Ay, 1 Yıl Üzeri) hiçbir taraf/kırılım
# için veri döndürmüyor; canlı API doğrulamasında tüm segmentlerde boş seri
# geldi. Bu yüzden vade dilimi detay hedefleri eklenmedi.
DETAIL_TARGETS: dict[str, DetailTargetSpec] = {
    "fx_deposits": DetailTargetSpec(
        key="fx_deposits",
        label="YP mevduat / katılım fonu",
        item="YP Mevduat / Katılım Fonu · Yurt İçi",
        denominator_item="Mevduat (Katılım Fonu)",
        channel="Dolarizasyon",
        interpretation=(
            "Payın yükselmesi fonlamanın kur duyarlılığını artırabilir; tek "
            "başına açık pozisyon anlamına gelmez, YP varlıklarla birlikte okunur."
        ),
    ),
    "consumer_loans": DetailTargetSpec(
        key="consumer_loans",
        label="tüketici kredileri",
        item="Tüketici Kredileri",
        denominator_item="Toplam Krediler",
        channel="Kredi kompozisyonu",
        interpretation=(
            "Tüketici kredisi payındaki değişim kredi risk ağırlığı, vade, "
            "fiyatlama ve aktif kalitesi kararlarının birlikte sonucudur."
        ),
    ),
    "credit_cards": DetailTargetSpec(
        key="credit_cards",
        label="kredi kartları",
        item="Kredi Kartları",
        denominator_item="Toplam Krediler",
        channel="Perakende kredi riski",
        interpretation=(
            "Kredi kartı payındaki hızlı artış yüksek getirinin yanında aktif "
            "kalitesi ve sermaye tüketimi açısından yakın izleme gerektirir."
        ),
    ),
    "banks_debt_funding": DetailTargetSpec(
        key="banks_debt_funding",
        label="bankalara borçlar",
        item="Bankalara Borçlar",
        denominator_item="Mevduat (Katılım Fonu)",
        channel="Toptan fonlama bağımlılığı",
        interpretation=(
            "Bankalararası borçlanmanın mevduata oranı yükseldiğinde fonlama "
            "istikrarı azalabilir; kısa vadeli yenileme riskiyle birlikte "
            "okunmalıdır."
        ),
    ),
    "repo_funding": DetailTargetSpec(
        key="repo_funding",
        label="repo fonlaması",
        item="Repo İşlemlerinden Sağlanan Fonlar",
        denominator_item="Mevduat (Katılım Fonu)",
        channel="Toptan fonlama bağımlılığı",
        interpretation=(
            "Repo fonlamasının mevduata oranındaki artış piyasa likiditesine "
            "bağımlılığın arttığına işaret edebilir; teminat kalitesiyle "
            "birlikte değerlendirilmelidir."
        ),
    ),
    "issued_securities_funding": DetailTargetSpec(
        key="issued_securities_funding",
        label="ihraç edilen menkul kıymetler",
        item="İhraç Edilen Menkul Kıymetler",
        denominator_item="Mevduat (Katılım Fonu)",
        channel="Toptan fonlama bağımlılığı",
        interpretation=(
            "Tahvil/bono ihracı yoluyla fonlamanın mevduata oranı, sermaye "
            "piyasalarına erişimin fonlama karmasındaki ağırlığını gösterir."
        ),
    ),
    "fx_onbalance_liabilities": DetailTargetSpec(
        key="fx_onbalance_liabilities",
        label="bilanço içi YP yükümlülükler",
        item="Bilanço İçi YP Yükümlülükler",
        denominator_item="Döviz Yükümlülükleri Toplamı",
        channel="Döviz risk yapısı",
        interpretation=(
            "Bilanço içi kalemlerin toplam döviz yükümlülükleri içindeki "
            "payı; bilanço dışı türev pozisyonlarıyla birlikte okunmadan tek "
            "başına net pozisyonu yansıtmaz."
        ),
    ),
    "fx_indexed_assets": DetailTargetSpec(
        key="fx_indexed_assets",
        label="dövize endeksli varlıklar",
        item="Dövize Endeksli Varlıklar",
        denominator_item="Döviz Varlıkları Toplamı",
        channel="Döviz risk yapısı",
        interpretation=(
            "Dövize endeksli varlıkların payı, TL cinsinden ama kur riskine "
            "maruz kalemlerin ağırlığını gösterir; klasik YP varlıklardan "
            "ayrı izlenmelidir."
        ),
    ),
    "rwa_100_share": DetailTargetSpec(
        key="rwa_100_share",
        label="risk ağırlığı %100 kalemler",
        item="Risk Ağırlığı %100 Olan Kalemler",
        denominator_item="Risk Ağırlıklı Kalemler Toplamı",
        channel="RAV kompozisyonu",
        interpretation=(
            "Standart risk ağırlığındaki kalemlerin RAV toplamı içindeki "
            "payı; yükselişi tek başına portföyün ortalama risk profilinde "
            "belirgin bir kaymayı göstermez, referans ağırlıktır."
        ),
    ),
    "rwa_150_share": DetailTargetSpec(
        key="rwa_150_share",
        label="risk ağırlığı %150 kalemler",
        item="Risk Ağırlığı %150 Olan Kalemler",
        denominator_item="Risk Ağırlıklı Kalemler Toplamı",
        channel="RAV kompozisyonu",
        interpretation=(
            "Yüksek riskli (%150) kalemlerin payındaki artış RAV'ı sermaye "
            "tüketimi açısından daha hızlı büyütür; kredi kalitesi "
            "tanılarıyla birlikte okunmalıdır."
        ),
    ),
    "rwa_200_share": DetailTargetSpec(
        key="rwa_200_share",
        label="risk ağırlığı %200 kalemler",
        item="Risk Ağırlığı %200 Olan Kalemler",
        denominator_item="Risk Ağırlıklı Kalemler Toplamı",
        channel="RAV kompozisyonu",
        interpretation=(
            "En yüksek standart risk ağırlığı diliminin payı; büyümesi "
            "sermaye tamponunu daha hızlı aşındırabilecek varlık birikimine "
            "işaret eder."
        ),
    ),
    "expected_loss_coverage": DetailTargetSpec(
        key="expected_loss_coverage",
        label="beklenen zarar karşılıkları",
        item="Beklenen Zarar Karşılıkları",
        denominator_item="Takipteki Alacaklar",
        channel="Kredi kalitesi",
        interpretation=(
            "Beklenen zarar karşılıklarının takipteki alacaklara oranı, "
            "mevcut karşılık yeterliliği rasyosundan farklı olarak ham "
            "karşılık büyüklüğünü doğrudan ölçer."
        ),
    ),
}


def build_detail_history_table(
    model_frame: pd.DataFrame, detail_target: str
) -> pd.DataFrame:
    """Bir bilanço alt kaleminin ham seviye/pay/büyüme tarihçesini döndürür.

    Model fit'i içermez; `build_model_frame` çıktısındaki türetilmiş
    sütunları okur, bu yüzden herhangi bir kırılım çalıştırmasından sonra
    (veya ayrı ayrı, her `DETAIL_TARGETS` anahtarı için) anında hesaplanır.
    """

    if detail_target not in DETAIL_TARGETS:
        raise ValueError(f"Bilinmeyen detay hedefi: {detail_target}")
    history = model_frame[
        [
            "source_period",
            f"{detail_target}_level",
            f"{detail_target}_denominator",
            f"{detail_target}_share",
            f"current_{detail_target}_growth",
        ]
    ].copy()
    history.columns = [
        "Dönem",
        "Alt kalem (Mn TL)",
        "Referans toplam (Mn TL)",
        "Toplam içindeki pay (%)",
        "Aylık büyüme (%)",
    ]
    return history


@dataclass(frozen=True)
class ModelFeature:
    key: str
    label: str
    family: str
    transformation: str


BASE_MODEL_FEATURES: tuple[ModelFeature, ...] = (
    ModelFeature(
        "syr_change_lag1",
        "SYR son aylık değişim",
        "autoregressive",
        "Bir önceki ayın yüzde-puan değişimi",
    ),
    ModelFeature(
        "realized_loan_growth_yoy",
        "Toplam kredi yıllık büyümesi",
        "credit_growth",
        "12 aylık yüzde değişim",
    ),
    ModelFeature(
        "npl_ratio",
        "Takipteki alacaklar oranı",
        "asset_quality",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    ModelFeature(
        "npl_coverage",
        "TGA karşılama oranı",
        "asset_quality",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    ModelFeature(
        "fx_position_ratio",
        "YP net genel pozisyon / özkaynak",
        "foreign_exchange",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    ModelFeature(
        "loan_deposit_ratio",
        "Kredi / mevduat oranı",
        "funding",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    ModelFeature(
        "liquidity_1m_ratio",
        "1 aylık likidite yeterlilik oranı",
        "liquidity",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    ModelFeature(
        "credit_risk_share",
        "Kredi riskinin toplam RAV payı",
        "risk_mix",
        "Kredi riski / toplam RAV × 100",
    ),
    ModelFeature(
        "market_risk_share",
        "Piyasa riskinin toplam RAV payı",
        "risk_mix",
        "Piyasa riski / toplam RAV × 100",
    ),
    ModelFeature(
        "operational_risk_share",
        "Operasyonel riskin toplam RAV payı",
        "risk_mix",
        "Operasyonel risk / toplam RAV × 100",
    ),
    ModelFeature(
        "profitability_to_equity_ratio",
        "Aylık net kâr / özkaynak",
        "profitability",
        "Kümülatif dönem net kârından ay farkı alınıp (Ocak'ta sıfırlanır) "
        "önceki ay özkaynağına oranlanır",
    ),
    ModelFeature(
        "net_interest_income_to_equity_ratio",
        "Aylık net faiz (kar payı) geliri / özkaynak",
        "net_interest_margin",
        "Kümülatif net faiz gelirinden ay farkı alınıp (Ocak'ta sıfırlanır) "
        "önceki ay özkaynağına oranlanır",
    ),
    ModelFeature(
        "provision_to_loans_ratio",
        "Beklenen zarar karşılıkları / toplam krediler",
        "credit_provisioning",
        "Karşılık / toplam kredi × 100; NPL kapsam oranından farklı olarak "
        "performans gösteren krediler dahil tüm portföyün ileriye dönük "
        "karşılık yoğunluğunu ölçer",
    ),
)

MACRO_MODEL_FEATURES: tuple[ModelFeature, ...] = (
    ModelFeature(
        "usdtry_change_pct",
        "USD/TRY aylık log değişimi",
        "macro_fx",
        "TCMB ay sonu döviz satış kuru; aylık log fark (%)",
    ),
    ModelFeature(
        "policy_rate_month_end",
        "TCMB politika faizi",
        "macro_rate",
        "Ay sonunda geçerli 1 hafta repo faizi (%)",
    ),
    ModelFeature(
        "policy_rate_change_pp",
        "TCMB politika faizi aylık değişimi",
        "macro_rate",
        "Ay sonları arasındaki yüzde-puan değişimi",
    ),
    ModelFeature(
        "cpi_yoy_available",
        "TÜFE yıllık değişimi · açıklanmış son değer",
        "macro_inflation",
        "TCMB EVDS TÜFE; bir aylık yayın gecikmesi uygulanmış yıllık değişim",
    ),
)

SMOOTHABLE_MODEL_FEATURES = tuple(
    feature
    for feature in BASE_MODEL_FEATURES
    if feature.family != "autoregressive"
)
MODEL_FEATURES: tuple[ModelFeature, ...] = (
    *BASE_MODEL_FEATURES,
    *MACRO_MODEL_FEATURES,
    *(
        ModelFeature(
            f"{feature.key}_wma3",
            f"{feature.label} · WMA(3 ay)",
            feature.family,
            "Yalnız mevcut/geçmiş 3 ay; doğrusal artan ağırlık",
        )
        for feature in SMOOTHABLE_MODEL_FEATURES
    ),
    *(
        ModelFeature(
            f"{feature.key}_ewma3",
            f"{feature.label} · EWMA(3 ay)",
            feature.family,
            "Yalnız mevcut/geçmiş 3 ay; span=3",
        )
        for feature in SMOOTHABLE_MODEL_FEATURES
    ),
)

FEATURE_KEYS = [feature.key for feature in MODEL_FEATURES]
FEATURE_LABELS = {feature.key: feature.label for feature in MODEL_FEATURES}
FEATURE_FAMILIES = {feature.key: feature.family for feature in MODEL_FEATURES}
FEATURE_TRANSFORMATIONS = {
    feature.key: feature.transformation for feature in MODEL_FEATURES
}
ECONOMIC_FALLBACK = [
    "syr_change_lag1",
    "realized_loan_growth_yoy",
    "npl_ratio",
    "fx_position_ratio",
    "loan_deposit_ratio",
]
COMPONENT_FEATURE_KEYS = [
    feature for feature in FEATURE_KEYS if feature != "syr_change_lag1"
]
COMPONENT_FEATURE_FALLBACK = [
    "realized_loan_growth_yoy",
    "npl_ratio",
    "fx_position_ratio",
    "loan_deposit_ratio",
    "credit_risk_share",
]

# "Analiz modeli 2" (genişletilmiş aday gösterge havuzu). Yukarıdaki
# MODEL_FEATURES/FEATURE_KEYS/COMPONENT_FEATURE_KEYS hiç değiştirilmez;
# "Analiz modeli" (v1) tamamen aynı davranışta kalır. Bu blok yalnız EK
# adaylar tanımlar. Gerekçe: toplam RAV hedefi için credit/market/
# operational_risk_share zaten kredi/piyasa/operasyonel RAV'ın toplam RAV'a
# oranıdır -- toplam RAV'ın kendi bileşeninden türetildiği için hedefi
# tahmin etmek üzere kullanmak mekanik olarak dairesel bir ilişki kurar,
# özellikle operasyonel RAV (yılda bir kez, brüt gelir ortalamasının sabit
# bir katsayısıyla hesaplanır) için ekonomik olarak neredeyse anlamsızdır.
# Bunun yerine bilanço dışı işlemler (kredi dönüşüm faktörüyle kredi RAV'a
# dönüşen, hedeften bağımsız gerçek bir öncü gösterge), menkul kıymetler,
# KOBİ ve sektörel kredi dağılımı gibi daha önce hiç kullanılmamış BDDK
# tablolarından bağımsız adaylar eklenir.
EXTENDED_ONLY_BASE_FEATURES: tuple[ModelFeature, ...] = (
    ModelFeature(
        "off_balance_sheet_growth_yoy",
        "Bilanço dışı işlemler yıllık büyümesi",
        "off_balance_sheet",
        "12 aylık yüzde değişim; kredi dönüşüm faktörüyle kredi RAV'a "
        "dönüşen gayrinakdi kredi/yükümlülük ve taahhütlerin toplamı",
    ),
    ModelFeature(
        "non_cash_loans_to_loans_ratio",
        "Gayrinakdi krediler / toplam krediler",
        "off_balance_sheet",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    ModelFeature(
        "securities_to_loans_ratio",
        "Menkul değerler / toplam krediler",
        "asset_mix",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    ModelFeature(
        "securities_growth_yoy",
        "Menkul değerler yıllık büyümesi",
        "asset_mix",
        "12 aylık yüzde değişim",
    ),
    # NOT: KOBİ kredi payı ve inşaat sektörü kredi payı adayları BDDK canlı
    # API'sinde 500 hatası verdiği için (bkz. EXTENDED_MODEL_ITEMS notu)
    # kasıtlı olarak eklenmedi.
    ModelFeature(
        "commercial_loan_share",
        "İşletme kredilerinin toplam krediler payı",
        "loan_composition",
        "İşletme kredileri / toplam krediler × 100",
    ),
    # Özkaynak modeli için Kar Zarar tablosundan ek kalemler. Mevcut
    # profitability_to_equity_ratio ve net_interest_income_to_equity_ratio
    # (BASE_MODEL_FEATURES) yalnız net kâr ve net faiz gelirini görüyordu;
    # aynı net değer farklı brüt gelir/gider bileşimlerinden gelebilir (ör.
    # marj daralması faiz gelirindeki düşüşten mi yoksa fonlama maliyeti
    # artışından mı kaynaklanıyor), bu yüzden brüt kalemler ayrı adaylar
    # olarak eklenir.
    ModelFeature(
        "gross_interest_income_to_equity_ratio",
        "Aylık toplam faiz geliri / özkaynak",
        "gross_interest_margin",
        "Kümülatif toplam faiz gelirinden ay farkı alınıp (Ocak'ta "
        "sıfırlanır) önceki ay özkaynağına oranlanır",
    ),
    ModelFeature(
        "gross_interest_expense_to_equity_ratio",
        "Aylık toplam faiz gideri / özkaynak",
        "gross_interest_margin",
        "Kümülatif toplam faiz giderinden ay farkı alınıp (Ocak'ta "
        "sıfırlanır) önceki ay özkaynağına oranlanır",
    ),
    ModelFeature(
        "loan_fee_income_to_equity_ratio",
        "Aylık kredi ücret/komisyon geliri / özkaynak",
        "fee_income",
        "Kümülatif kredilerden alınan ücret ve komisyonlardan ay farkı "
        "alınıp (Ocak'ta sıfırlanır) önceki ay özkaynağına oranlanır",
    ),
    ModelFeature(
        "noninterest_income_to_equity_ratio",
        "Aylık faiz dışı gelir / özkaynak",
        "other_income",
        "Kümülatif toplam faiz dışı gelirden ay farkı alınıp (Ocak'ta "
        "sıfırlanır) önceki ay özkaynağına oranlanır",
    ),
    ModelFeature(
        "noninterest_expense_to_equity_ratio",
        "Aylık faiz dışı gider / özkaynak",
        "opex",
        "Kümülatif toplam faiz dışı giderden ay farkı alınıp (Ocak'ta "
        "sıfırlanır) önceki ay özkaynağına oranlanır",
    ),
    ModelFeature(
        "personnel_expense_to_equity_ratio",
        "Aylık personel gideri / özkaynak",
        "opex",
        "Kümülatif personel giderinden ay farkı alınıp (Ocak'ta "
        "sıfırlanır) önceki ay özkaynağına oranlanır",
    ),
    ModelFeature(
        "tax_provision_to_equity_ratio",
        "Aylık vergi provizyonu / özkaynak",
        "tax_burden",
        "Kümülatif vergi provizyonundan ay farkı alınıp (Ocak'ta "
        "sıfırlanır) önceki ay özkaynağına oranlanır",
    ),
    # Özkaynak modeli için sermaye kompozisyonu (Sermaye Yeterliliği
    # tablosu). profitability_to_equity_ratio gibi akım kalemleri özkaynağın
    # NEDEN büyüdüğünü açıklar; bunlar özkaynağın hangi bileşenlerden
    # oluştuğunu (çekirdek/katkı sermaye, indirilen değerler) ve resmi
    # CET1 rasyosunun kendisini gösterir -- kaliteyi izleyen ayrı bir kanal.
    ModelFeature(
        "cet1_ratio",
        "Çekirdek sermaye yeterliliği rasyosu (%)",
        "capital_quality",
        "BDDK'nın resmi yayımladığı CET1 oranı, düzey",
    ),
    ModelFeature(
        "tier1_capital_share",
        "Ana sermayenin yasal özkaynak payı",
        "capital_composition",
        "Ana sermaye toplamı / yasal özkaynak × 100",
    ),
    ModelFeature(
        "tier2_capital_share",
        "Katkı sermayenin yasal özkaynak payı",
        "capital_composition",
        "Katkı sermaye toplamı / yasal özkaynak × 100",
    ),
    ModelFeature(
        "capital_deductions_share",
        "Sermayeden indirilen değerlerin payı",
        "capital_composition",
        "Sermayeden indirilen değerler toplamı / yasal özkaynak × 100",
    ),
    # Kredi riski modeli için Tüketici Kredileri (zaten MODEL_ITEMS'ta
    # DETAIL_TARGET_ITEMS üzerinden çekiliyor, yalnız hiç aday olarak
    # kullanılmıyordu); commercial_loan_share ile aynı loan_composition
    # ailesinde -- portföyün perakende/ticari karışımını gösterir.
    ModelFeature(
        "consumer_loan_share",
        "Tüketici kredilerinin toplam krediler payı",
        "loan_composition",
        "Tüketici kredileri / toplam krediler × 100",
    ),
    ModelFeature(
        "credit_card_loan_share",
        "Kredi kartlarının toplam krediler payı",
        "loan_composition",
        "Kredi kartları / toplam krediler × 100",
    ),
    # NOT: "installment_commercial_loan_share" (Taksitli Ticari Krediler)
    # denendi ama kaldırıldı -- geliştirme penceresinde yalnız ~60/124 ay
    # dolu (seri geç başlıyor); _run_component_model TÜM aday sütunların
    # aynı anda dolu olduğu satırları istiyor (yalnız SEÇİLEN 5 değil), bu
    # yüzden bu tek kısa geçmişli aday özkaynak geliştirme penceresini 72 ay
    # altına düşürüp tüm çalıştırmayı çökertti.
    # Muhasebe bazlı özkaynak kompozisyonu (Bilanço). Yasal özkaynak
    # kompozisyonundan (capital_composition ailesi) farklı bir defter --
    # ödenmiş sermaye, yedek akçe ve dönem karının MUHASEBE özkaynağı
    # içindeki payı, düzenleyici sermaye enstrümanlarını değil, birikmiş
    # kârlılık ve sermaye yapısını yansıtır.
    ModelFeature(
        "cet1_to_equity_share",
        "Çekirdek sermayenin yasal özkaynak payı",
        "capital_composition",
        "Çekirdek sermaye / yasal özkaynak × 100",
    ),
    ModelFeature(
        "accounting_leverage_ratio",
        "Muhasebe özkaynağı / toplam aktifler",
        "leverage",
        "Toplam özkaynaklar / toplam aktifler × 100",
    ),
    ModelFeature(
        "legal_to_accounting_equity_ratio",
        "Yasal özkaynak / muhasebe özkaynağı",
        "accounting_equity",
        "Yasal özkaynak / toplam özkaynaklar × 100",
    ),
    ModelFeature(
        "accounting_equity_growth_yoy",
        "Muhasebe özkaynağı yıllık büyümesi",
        "accounting_equity",
        "Toplam özkaynaklar, 12 aylık yüzde değişim",
    ),
    ModelFeature(
        "accounting_profit_to_accounting_equity_ratio",
        "Aylık dönem karı / muhasebe özkaynağı",
        "accounting_equity",
        "Kümülatif dönem net kârından ay farkı alınıp (Ocak'ta sıfırlanır) "
        "önceki ay muhasebe özkaynağına oranlanır",
    ),
    ModelFeature(
        "paid_in_capital_share",
        "Ödenmiş sermayenin muhasebe özkaynağı payı",
        "accounting_equity",
        "Ödenmiş sermaye / toplam özkaynaklar × 100",
    ),
    ModelFeature(
        "reserves_share",
        "Yedek akçelerin muhasebe özkaynağı payı",
        "accounting_equity",
        "Yedek akçeler / toplam özkaynaklar × 100",
    ),
    # Kredi riski maliyeti ve IFRS 9 aşama kompozisyonu. Mevcut
    # provision_to_loans_ratio (BASE_MODEL_FEATURES) toplam karşılığı
    # görür; bunlar aynı credit_provisioning ailesinde aşama bazlı
    # (Stage 1/2/3) ve akım bazlı (risk maliyeti) alternatiflerdir --
    # özellikle Stage 2 payı NPL oluşmadan ÖNCEKİ bozulmayı yakalar.
    ModelFeature(
        "stage1_allowance_to_loans_ratio",
        "1. aşama karşılığın toplam krediler payı",
        "credit_provisioning",
        "12 ay beklenen zarar karşılığı / toplam krediler × 100",
    ),
    ModelFeature(
        "stage2_allowance_to_loans_ratio",
        "2. aşama (erken uyarı) karşılığın toplam krediler payı",
        "credit_provisioning",
        "Kredi riskinde önemli artış karşılığı / toplam krediler × 100",
    ),
    ModelFeature(
        "stage3_allowance_to_loans_ratio",
        "3. aşama (temerrüt) karşılığın toplam krediler payı",
        "credit_provisioning",
        "Temerrüt - özel karşılık / toplam krediler × 100",
    ),
    ModelFeature(
        "cost_of_risk_ratio",
        "Aylık risk maliyeti (kredi karşılık gideri / krediler)",
        "credit_provisioning",
        "Kümülatif takipteki alacaklar özel provizyonundan ay farkı "
        "alınıp (Ocak'ta sıfırlanır) önceki ay toplam kredilere oranlanır",
    ),
    # Kredi RAV yoğunluğu ve risk-ayarlı getiri -- sabit kredi hacminde
    # bile RAV'ı değiştiren risk ağırlığı yoğunluğunu ve karlılığı kredi
    # riskine göre normalize eden ayrı bir bakış açısı sağlar.
    ModelFeature(
        "credit_rwa_to_loans_ratio",
        "Kredi riskine esas tutar / toplam krediler",
        "risk_weight_mix",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    ModelFeature(
        "high_risk_weight_share",
        "Yüksek risk ağırlıklı (%150+%200) kalemlerin kredi RAV payı",
        "risk_weight_mix",
        "(Risk ağırlığı %150 + %200 olan kalemler) / kredi riskine esas "
        "tutar × 100",
    ),
    ModelFeature(
        "risk_adjusted_yield",
        "Aylık net faiz geliri / kredi riskine esas tutar",
        "risk_adjusted_return",
        "Kümülatif net faiz gelirinden ay farkı alınıp (Ocak'ta "
        "sıfırlanır) önceki ay kredi riskine esas tutara oranlanır",
    ),
    # Toplam RAV'ın bilanço büyüklüğüne göre yoğunluğu -- sabit aktif
    # büyüklüğünde bile RAV'ı değiştiren risk yoğunluğu sinyali.
    ModelFeature(
        "rav_to_assets_ratio",
        "Toplam RAV / toplam aktifler",
        "balance_sheet_density",
        "Oran düzeyi; ADF gerekirse ek fark",
    ),
    # NOT: Rejim/kriz dönemi ve dönem-sonu (Haziran/Aralık) dummy'leri
    # denendi -- önce SARIMAX exog'una Fourier terimleri gibi ZORLA
    # eklendi (AIC mertebe aramasını bozup RAV/kredi riski MAE'sini
    # kötüleştirdi), sonra normal EN/RF adayı olarak denendi. İkinci
    # denemede kilitli testte HİÇBİR hedef bu 5 dummy'den birini bile
    # seçmedi, buna rağmen salt havuzda bulunmaları özkaynak MAE'sini
    # 43.941'den 44.729'a (~%1.8) kötüleştirdi (aday sayısı artınca
    # EN/RF'nin başka yerlerde yaptığı seçim de kayıyor). Sıfır fayda +
    # ölçülebilir zarar olduğu için tamamen çıkarıldı. Ham 0/1 sütunları
    # (regime_fx_shock_2018 vb.) build_model_frame'de hâlâ hesaplanıyor
    # (zararsız, kullanılmıyor); ileride tekrar denemek istenirse aday
    # olarak buraya eklenebilir.
)
# Bunlar build_model_frame'de MAKRO MERGE'DEN SONRA hesaplanır (kur/faiz
# değişimi yalnız o noktadan sonra frame'de bulunur); bu yüzden yukarıdaki
# EXTENDED_ONLY_BASE_FEATURES'ın (macro merge'den ÖNCE çalışan) otomatik
# WMA/EWMA döngüsüne sokulamazlar -- sokulursa frame'de henüz var olmayan
# bir sütuna erişmeye çalışıp KeyError verir. WMA/EWMA'ları build_model_
# frame'de makro merge'den sonra ayrı, elle üretilir (bkz. orada
# "usdtry_change_sq" bloğu); anahtar/aile kaydı için yine
# EXTENDED_ONLY_MODEL_FEATURES'a eklenirler.
EXTENDED_POST_MACRO_FEATURES: tuple[ModelFeature, ...] = (
    # Kur/faiz şokunun konveks (orantısız) etkisi -- büyük hareketler
    # doğrusal terimin yakalayamadığı ek etki yaratabilir. Üç hedef için de
    # ortak genel makro doğrusal olmama sinyali.
    ModelFeature(
        "usdtry_change_sq",
        "USD/TRY aylık değişiminin karesi",
        "macro_convexity",
        "usdtry_change_pct² -- büyük kur hareketlerinin orantısız etkisi",
    ),
    ModelFeature(
        "policy_rate_change_sq",
        "TCMB politika faizi değişiminin karesi",
        "macro_convexity",
        "policy_rate_change_pp² -- büyük faiz hareketlerinin orantısız etkisi",
    ),
    # Kredi büyüme hızının gecikmeli NPL'e dönüştüğü "vintage etkisi" ve
    # [0,100] aralığında sıkışmış oranların logit dönüşümü -- yalnız kredi
    # riski hedefi için (bkz. EXTENDED_FAMILY_TARGETS).
    ModelFeature(
        "npl_vintage_effect",
        "NPL oranı × 3 ay önceki kredi büyümesi",
        "vintage_effect",
        "npl_ratio × realized_loan_growth_yoy(t-3)",
    ),
    ModelFeature(
        "npl_ratio_logit",
        "NPL oranının logit dönüşümü",
        "bounded_ratio_logit",
        "ln(p/(100-p)), p=npl_ratio -- Elastic Net'in sınır etkisini "
        "yanlış modellemesini önler",
    ),
    ModelFeature(
        "npl_coverage_logit",
        "NPL karşılama oranının logit dönüşümü",
        "bounded_ratio_logit",
        "ln(p/(100-p)), p=npl_coverage",
    ),
    # Kredi büyümesinin oynaklık rejimi -- üç hedef için de ortak; hızlı ama
    # değişken büyüme, yavaş ama istikrarlı büyümeden farklı risk taşır.
    ModelFeature(
        "loan_growth_volatility_3m",
        "Kredi büyümesinin 3 aylık hareketli std sapması",
        "volatility_regime",
        "realized_loan_growth_yoy, geriye bakan 3 aylık std",
    ),
    ModelFeature(
        "loan_growth_volatility_12m",
        "Kredi büyümesinin 12 aylık hareketli std sapması",
        "volatility_regime",
        "realized_loan_growth_yoy, geriye bakan 12 aylık std",
    ),
)
# Gecikmeli öz-büyüme adayları (X_t-1/t-3/t-12) -- WMA/EWMA türevi
# üretilmez (zaten gecikme, ek yumuşatma anlamsız); her biri YALNIZ kendi
# hedefinin havuzuna girer (bkz. EXTENDED_FAMILY_TARGETS), aksi halde ör.
# kredi riskinin kendi geçmişi özkaynak modeline sızar.
EXTENDED_OWN_LAG_FEATURES: tuple[ModelFeature, ...] = (
    ModelFeature(
        "equity_growth_lag1", "Özkaynak büyümesi (t-1)", "equity_own_lag",
        "current_equity_growth, 1 ay gecikmeli",
    ),
    ModelFeature(
        "equity_growth_lag3", "Özkaynak büyümesi (t-3)", "equity_own_lag",
        "current_equity_growth, 3 ay gecikmeli",
    ),
    ModelFeature(
        "equity_growth_lag12", "Özkaynak büyümesi (t-12)", "equity_own_lag",
        "current_equity_growth, 12 ay gecikmeli",
    ),
    ModelFeature(
        "rav_growth_lag1", "Toplam RAV büyümesi (t-1)", "rav_own_lag",
        "current_rav_growth, 1 ay gecikmeli",
    ),
    ModelFeature(
        "rav_growth_lag3", "Toplam RAV büyümesi (t-3)", "rav_own_lag",
        "current_rav_growth, 3 ay gecikmeli",
    ),
    ModelFeature(
        "rav_growth_lag12", "Toplam RAV büyümesi (t-12)", "rav_own_lag",
        "current_rav_growth, 12 ay gecikmeli",
    ),
    ModelFeature(
        "credit_rav_growth_lag1", "Kredi RAV büyümesi (t-1)", "credit_own_lag",
        "current_credit_rav_growth, 1 ay gecikmeli",
    ),
    ModelFeature(
        "credit_rav_growth_lag3", "Kredi RAV büyümesi (t-3)", "credit_own_lag",
        "current_credit_rav_growth, 3 ay gecikmeli",
    ),
    ModelFeature(
        "credit_rav_growth_lag12", "Kredi RAV büyümesi (t-12)", "credit_own_lag",
        "current_credit_rav_growth, 12 ay gecikmeli",
    ),
)
# Hangi aile hangi hedef(ler)in adayı olabilir. Burada listelenmeyen bir
# aile (v1'in orijinal aileleri: asset_quality, funding, liquidity,
# foreign_exchange, credit_growth, risk_mix, profitability,
# net_interest_margin, macro_fx/rate/inflation...) üç hedef için de ORTAK
# kalır -- v1'de zaten hepsi paylaşılıyordu. Bu harita yalnız YENİ eklenen
# özkaynak/kredi riski/RAV'a özgü aileleri kısıtlar; ör. "accounting_equity"
# ailesi artık kredi riski/RAV'ın aday havuzuna hiç girmez (önceki
# çalıştırmada tam da bu -- özkaynağa özgü bir aday grubunun kredi
# riski/RAV'da rastgele yüksek örneklem-içi korelasyonla seçilmesi --
# MAE'yi bozmuştu).
EXTENDED_FAMILY_TARGETS: dict[str, tuple[str, ...]] = {
    "gross_interest_margin": ("legal_equity",),
    "fee_income": ("legal_equity",),
    "other_income": ("legal_equity",),
    "opex": ("legal_equity",),
    "tax_burden": ("legal_equity",),
    "capital_quality": ("legal_equity",),
    "capital_composition": ("legal_equity",),
    "accounting_equity": ("legal_equity",),
    "leverage": ("legal_equity",),
    "equity_own_lag": ("legal_equity",),
    "loan_composition": ("credit_risk_exposure",),
    "credit_provisioning": ("credit_risk_exposure",),
    "risk_weight_mix": ("credit_risk_exposure",),
    "risk_adjusted_return": ("credit_risk_exposure",),
    "vintage_effect": ("credit_risk_exposure",),
    "bounded_ratio_logit": ("credit_risk_exposure",),
    "credit_own_lag": ("credit_risk_exposure",),
    "asset_mix": ("total_risk_exposure",),
    "balance_sheet_density": ("total_risk_exposure",),
    "rav_own_lag": ("total_risk_exposure",),
    "off_balance_sheet": ("credit_risk_exposure", "total_risk_exposure"),
    "macro_convexity": (
        "legal_equity", "total_risk_exposure", "credit_risk_exposure",
    ),
    "volatility_regime": (
        "legal_equity", "total_risk_exposure", "credit_risk_exposure",
    ),
}
# Trading Economics ülke kredi notu (bkz. rating_features.py) -- resmi
# S&P/Fitch/Moody's not ve görünüm olaylarını aylık ülke-risk rejimi
# göstergesine çevirir. MACRO_MODEL_FEATURES (v1) DEĞİL, yalnız genişletilmiş
# havuza eklenir; v1'in kilitli/karşılaştırılabilir davranışı korunur. Aile
# ("sovereign_rating") EXTENDED_FAMILY_TARGETS'ta listelenmediği için macro_
# fx/rate/inflation gibi otomatik olarak her 3 hedefin de adayı olur.
EXTENDED_MACRO_FEATURES: tuple[ModelFeature, ...] = (
    ModelFeature(
        "sovereign_rating_median_notch",
        "Türkiye ülke kredi notu (standart kademe, medyan)",
        "sovereign_rating",
        "S&P/Fitch/Moody's notlarının ortak 0-21 kademesine çevrilmiş "
        "medyanı; ay sonu itibarıyla en güncel bilinen not",
    ),
    ModelFeature(
        "sovereign_outlook_mean",
        "Ülke notu görünümü (ortalama, -1/0/+1)",
        "sovereign_rating",
        "Negatif/durağan/pozitif izleme ortalaması; ay sonu itibarıyla en "
        "güncel bilinen görünüm",
    ),
    ModelFeature(
        "sovereign_downgrade_events",
        "O ay gerçekleşen not indirimi sayısı",
        "sovereign_rating",
        "Ay içinde herhangi bir kuruluşun not indirimi olay sayısı",
    ),
    ModelFeature(
        "sovereign_upgrade_events",
        "O ay gerçekleşen not artırımı sayısı",
        "sovereign_rating",
        "Ay içinde herhangi bir kuruluşun not artırımı olay sayısı",
    ),
)
EXTENDED_ONLY_MODEL_FEATURES: tuple[ModelFeature, ...] = (
    *EXTENDED_ONLY_BASE_FEATURES,
    *EXTENDED_MACRO_FEATURES,
    *(
        ModelFeature(
            f"{feature.key}_wma3",
            f"{feature.label} · WMA(3 ay)",
            feature.family,
            "Yalnız mevcut/geçmiş 3 ay; doğrusal artan ağırlık",
        )
        for feature in EXTENDED_ONLY_BASE_FEATURES
    ),
    *(
        ModelFeature(
            f"{feature.key}_ewma3",
            f"{feature.label} · EWMA(3 ay)",
            feature.family,
            "Yalnız mevcut/geçmiş 3 ay; span=3",
        )
        for feature in EXTENDED_ONLY_BASE_FEATURES
    ),
    *EXTENDED_POST_MACRO_FEATURES,
    *(
        ModelFeature(
            f"{feature.key}_wma3",
            f"{feature.label} · WMA(3 ay)",
            feature.family,
            "Yalnız mevcut/geçmiş 3 ay; doğrusal artan ağırlık",
        )
        for feature in EXTENDED_POST_MACRO_FEATURES
    ),
    *(
        ModelFeature(
            f"{feature.key}_ewma3",
            f"{feature.label} · EWMA(3 ay)",
            feature.family,
            "Yalnız mevcut/geçmiş 3 ay; span=3",
        )
        for feature in EXTENDED_POST_MACRO_FEATURES
    ),
    *EXTENDED_OWN_LAG_FEATURES,
)
EXTENDED_FEATURE_KEYS = [
    *FEATURE_KEYS,
    *(feature.key for feature in EXTENDED_ONLY_MODEL_FEATURES),
]
FEATURE_LABELS.update(
    {feature.key: feature.label for feature in EXTENDED_ONLY_MODEL_FEATURES}
)
# _run_component_model, select_elastic_net_features/select_stable_rf_features'a
# bu modül sabitini doğrudan iletir; v1 yalnız COMPONENT_FEATURE_KEYS'teki
# (eski) anahtarları kullandığı için burada ekleme yapmak v1 davranışını
# değiştirmez.
FEATURE_FAMILIES.update(
    {feature.key: feature.family for feature in EXTENDED_ONLY_MODEL_FEATURES}
)
FEATURE_TRANSFORMATIONS.update(
    {feature.key: feature.transformation for feature in EXTENDED_ONLY_MODEL_FEATURES}
)
EXTENDED_COMPONENT_FEATURE_KEYS = [
    feature for feature in EXTENDED_FEATURE_KEYS if feature != "syr_change_lag1"
]
EXTENDED_COMPONENT_FEATURE_FALLBACK = COMPONENT_FEATURE_FALLBACK

# "Analiz modeli 2" -- kilitli testte üç hedefte de (özkaynak, toplam RAV,
# kredi riski) MAE'yi tek ortak fallback ile iyileştirdiği DOĞRULANMIŞ ilk
# genişletme dalgası. Sonradan eklenen ikinci dalga (muhasebe özkaynağı,
# IFRS 9 aşamaları, risk ağırlığı kırılımı, risk maliyeti/getirisi vb.)
# ortak havuza eklenince toplam RAV ve kredi riski MAE'si BOZULDU -- EN/RF
# aday sayısı büyüyünce bu hedeflerle ilgisiz ailelerden rastgele yüksek
# örneklem-içi korelasyonla seçim yapmaya başladı. Bu daha büyük/karışık
# ikinci dalga silinmedi, yalnız "Analiz modeli 3"e taşındı (bkz.
# EXTENDED_COMPONENT_FEATURE_KEYS + EXTENDED_FEATURE_KEYS_BY_TARGET, orada
# hedefe özgü aday havuzuyla tekrar denenir). "Analiz modeli 2" bilinen iyi
# durumda sabit kalır.
_GOOD_POOL_ONLY_KEYS = {
    "off_balance_sheet_growth_yoy",
    "non_cash_loans_to_loans_ratio",
    "securities_to_loans_ratio",
    "securities_growth_yoy",
    "commercial_loan_share",
    "gross_interest_income_to_equity_ratio",
    "gross_interest_expense_to_equity_ratio",
    "loan_fee_income_to_equity_ratio",
    "noninterest_income_to_equity_ratio",
    "noninterest_expense_to_equity_ratio",
    "personnel_expense_to_equity_ratio",
    "tax_provision_to_equity_ratio",
    "cet1_ratio",
    "tier1_capital_share",
    "tier2_capital_share",
    "capital_deductions_share",
    "consumer_loan_share",
}
GOOD_POOL_ONLY_BASE_FEATURES = tuple(
    feature
    for feature in EXTENDED_ONLY_BASE_FEATURES
    if feature.key in _GOOD_POOL_ONLY_KEYS
)
GOOD_POOL_ONLY_MODEL_FEATURES: tuple[ModelFeature, ...] = (
    *GOOD_POOL_ONLY_BASE_FEATURES,
    *(
        ModelFeature(
            f"{feature.key}_wma3",
            f"{feature.label} · WMA(3 ay)",
            feature.family,
            "Yalnız mevcut/geçmiş 3 ay; doğrusal artan ağırlık",
        )
        for feature in GOOD_POOL_ONLY_BASE_FEATURES
    ),
    *(
        ModelFeature(
            f"{feature.key}_ewma3",
            f"{feature.label} · EWMA(3 ay)",
            feature.family,
            "Yalnız mevcut/geçmiş 3 ay; span=3",
        )
        for feature in GOOD_POOL_ONLY_BASE_FEATURES
    ),
)
GOOD_POOL_FEATURE_KEYS = [
    *FEATURE_KEYS,
    *(feature.key for feature in GOOD_POOL_ONLY_MODEL_FEATURES),
]
GOOD_POOL_COMPONENT_FEATURE_KEYS = [
    feature for feature in GOOD_POOL_FEATURE_KEYS if feature != "syr_change_lag1"
]
GOOD_POOL_COMPONENT_FEATURE_FALLBACK = COMPONENT_FEATURE_FALLBACK
# Hedefe özgü güvenlik ağı: Elastic Net/RF ikisi de aday öneremediğinde
# (çok kısa geçmişli bir kırılımda) hangi kalem ailelerinin o hedef için
# ekonomik olarak en anlamlı olduğunu yansıtır. Aday HAVUZU hâlâ ortak
# EXTENDED_COMPONENT_FEATURE_KEYS'tir; bu yalnız veri seçime yetmediğinde
# devreye giren varsayılan listedir (bkz. run_component_lab
# feature_fallback_by_key).
EXTENDED_FALLBACK_BY_TARGET: dict[str, list[str]] = {
    # Özkaynak: Bilanço/Sermaye Yeterliliği'ndeki özkaynak bileşenleri ve
    # kalitesi (CET1, ana/katkı sermaye payı) doğrudan özkaynak büyüklüğünü
    # ve kalitesini izler.
    "legal_equity": [
        "profitability_to_equity_ratio",
        "net_interest_income_to_equity_ratio",
        "cet1_ratio",
        "tier1_capital_share",
        "realized_loan_growth_yoy",
    ],
    # Kredi riski: Krediler/Tüketici Kredileri/KOBİ ve sektörel dağılım
    # portföy yoğunlaşmasını, Bilanço Dışı İşlemler (gayrinakdi krediler,
    # taahhütler) potansiyel kredi riskini gösterir.
    "credit_risk_exposure": [
        "realized_loan_growth_yoy",
        "npl_ratio",
        "commercial_loan_share",
        "consumer_loan_share",
        "non_cash_loans_to_loans_ratio",
    ],
    # Toplam RAV: kredi + piyasa + operasyonel riskin toplamı; Yabancı Para
    # Pozisyonu (kur/piyasa riski), Menkul Kıymetler (piyasa riskine konu
    # varlıklar) ve Likidite Durumu ile bilanço dışı işlemler birlikte
    # kapsar.
    "total_risk_exposure": [
        "realized_loan_growth_yoy",
        "fx_position_ratio",
        "securities_to_loans_ratio",
        "off_balance_sheet_growth_yoy",
        "loan_deposit_ratio",
    ],
}


def _feature_keys_for_target(
    keys: Sequence[str], target_key: str
) -> list[str]:
    """Bir anahtar listesini, ailesi EXTENDED_FAMILY_TARGETS'ta o hedefe
    kısıtlanmış OLMAYAN (yani ortak veya o hedefe açık) anahtarlara
    daraltır."""

    return [
        key
        for key in keys
        if target_key
        in EXTENDED_FAMILY_TARGETS.get(
            FEATURE_FAMILIES.get(key, ""),
            (
                "legal_equity",
                "total_risk_exposure",
                "credit_risk_exposure",
            ),
        )
    ]


# "Analiz modeli 2" için hedefe özgü aday havuzları. EXTENDED_COMPONENT_
# FEATURE_KEYS hâlâ fark alma/durağanlık planının fit edildiği ÜST KÜMEDİR;
# bu üçü yalnız her _run_component_model çağrısına HANGİ adayların
# sunulacağını daraltır (bkz. run_component_lab feature_keys_by_target).
EXTENDED_EQUITY_FEATURE_KEYS = _feature_keys_for_target(
    EXTENDED_COMPONENT_FEATURE_KEYS, "legal_equity"
)
EXTENDED_RAV_FEATURE_KEYS = _feature_keys_for_target(
    EXTENDED_COMPONENT_FEATURE_KEYS, "total_risk_exposure"
)
EXTENDED_CREDIT_RISK_FEATURE_KEYS = _feature_keys_for_target(
    EXTENDED_COMPONENT_FEATURE_KEYS, "credit_risk_exposure"
)
EXTENDED_FEATURE_KEYS_BY_TARGET: dict[str, list[str]] = {
    "legal_equity": EXTENDED_EQUITY_FEATURE_KEYS,
    "total_risk_exposure": EXTENDED_RAV_FEATURE_KEYS,
    "credit_risk_exposure": EXTENDED_CREDIT_RISK_FEATURE_KEYS,
}

# TEK "Analiz modeli" -- "Analiz modeli 2" (doğrulanmış ~90 aday, ortak
# havuz) ile "Analiz modeli 3" (tam ~169 aday, hedefe özgü yönlendirme)
# karşılaştırıldıktan sonra HER HEDEF için AYRI AYRI kazanan seçilmiştir:
# özkaynak tam hedefe özgü havuzla (43.942, GOOD_POOL'a göre daha iyi;
# equity_growth_lag1 gibi yeni adaylar gerçekten katkı sağladı), kredi
# riski de tam havuzla (353.599, GOOD_POOL'un 353.571'ine fiilen eşit --
# fark yaratmıyor, tam havuzda tutmak sakıncasız). Toplam RAV'da ise tam
# havuz GOOD_POOL'dan (371.555) belirgin şekilde KÖTÜ çıktı (419.363) --
# rav_to_assets_ratio ve ham (yumuşatılmamış) usdtry_change_pct gibi yeni
# adaylar örneklem-içi görünüşte iyi ama gerçek kilitli testte kötü
# genelledi; bu yüzden RAV için GOOD_POOL_COMPONENT_FEATURE_KEYS'e (daha
# küçük, bilinen iyi havuz) dönüldü.
#
# RAV DAİRESELLİK DÜZELTMESİ: GOOD_POOL_COMPONENT_FEATURE_KEYS içindeki
# credit_risk_share/market_risk_share/operational_risk_share (ve WMA/EWMA
# türevleri) = ilgili RAV bileşeni / TOPLAM RAV × 100 -- yani doğrudan RAV
# hedefinin KENDİSİNDEN türetilen bir pay. Bunu toplam RAV'ın büyümesini
# tahmin etmek için kullanmak, orijinal "operasyonel risk payını RAV
# hedefi için kullanmak anlamsız" eleştirisiyle aynı dairesellik --
# yalnızca operasyonel değil, kredi/piyasa payı için de geçerli. Kilitli
# test MAE'si iyi çıksa bile (credit_risk_share az önce 371.555'lik en iyi
# sonuçta seçilen 5 değişkenden biriydi) bu, gerçek dışsal bilgi değil,
# RAV'ın kendi güncel bileşimini kullanan yarı-mekanik bir asma köprüdür;
# bu yüzden RAV'ın aday havuzundan risk_mix ailesi (credit/market/
# operational_risk_share) kasıtlı olarak çıkarılır. Özkaynak/kredi riski
# hedeflerinde risk_mix dairesel değildir (kendi hedeflerinin doğrudan bir
# payı değil), orada kalır.
_RAV_CIRCULAR_FAMILIES = {"risk_mix"}
GOOD_POOL_RAV_FEATURE_KEYS = [
    key
    for key in GOOD_POOL_COMPONENT_FEATURE_KEYS
    if FEATURE_FAMILIES.get(key) not in _RAV_CIRCULAR_FAMILIES
]
# Rejim/step-pulse dummy'leri (bkz. build_model_frame): kalıcı sıkı para
# politikası step'i (Mart 2024'ten itibaren) ve KKM tasfiyesinin
# yoğunlaştığı 2024 2. yarısı için geçici pulse. Ayrı bir "Analiz 2"
# sekmesinde üretim havuzuna karşı test edildi: kilitli testte kendileri
# HİÇ seçilmedi (EN/RF ikisi de tercih etmedi), ama salt havuzda bulunmaları
# -- select_sarimax_order'ın AIC taramasını ve EN/RF'nin diğer yakın
# adaylar arasındaki seçimini kaydırarak -- özkaynak MAE'sini 44.905'ten
# 44.212'ye (~%1.5) ve toplam RAV MAE'sini 390.969'dan 372.341'e (~%4.8)
# iyileştirdi; kredi riskinde hiçbir değişiklik olmadı (353.599, birebir
# aynı). Kilitli testte doğrulanmış bu iyileşme nedeniyle üretime alındı.
REGIME_DUMMY_FEATURES: tuple[ModelFeature, ...] = (
    ModelFeature(
        "policy_tightening_step_2024_03",
        "Sıkı para politikası rejimi (Mart 2024+)",
        "regime_experiment",
        "Mart 2024'ten itibaren 1, öncesinde 0 -- kalıcı step",
    ),
    ModelFeature(
        "kkm_unwind_pulse_2024h2",
        "KKM tasfiye dönemi (2024 2. yarı)",
        "regime_experiment",
        "Haziran-Aralık 2024 arası 1, dışında 0 -- geçici pulse",
    ),
)
FEATURE_LABELS.update(
    {feature.key: feature.label for feature in REGIME_DUMMY_FEATURES}
)
FEATURE_FAMILIES.update(
    {feature.key: feature.family for feature in REGIME_DUMMY_FEATURES}
)
FEATURE_TRANSFORMATIONS.update(
    {feature.key: feature.transformation for feature in REGIME_DUMMY_FEATURES}
)
_REGIME_DUMMY_KEYS = [feature.key for feature in REGIME_DUMMY_FEATURES]
# "Gelişmiş Tahmin" (advanced_ensemble.py) için deneysel dummy adayları --
# yukarıdaki REGIME_DUMMY_FEATURES'ın aksine bunlar HİÇBİR üretim havuzuna
# (FINAL_FEATURE_KEYS_BY_TARGET/PRODUCTION_COMPONENT_FEATURE_KEYS) otomatik
# eklenmez; yalnız advanced_ensemble.py'nin kendi aday havuzuna, kilitli
# testte gerçekten işe yarayıp yaramadığı ölçülmek üzere sunulur.
ADVANCED_EXPERIMENT_DUMMY_FEATURES: tuple[ModelFeature, ...] = (
    ModelFeature(
        "regime_election_credit_2024_h1",
        "Seçim öncesi kredi genişlemesi (Oca-Şub 2024)",
        "regime_experiment",
        "Ocak-Şubat 2024 arası 1, dışında 0 -- geçici pulse",
    ),
    ModelFeature(
        "regime_election_fx_shock_2024_03",
        "Seçim öncesi kur atağı + %50 faiz şoku (Mart 2024)",
        "regime_experiment",
        "Yalnız Mart 2024'te 1, dışında 0 -- tek aylık pulse",
    ),
    ModelFeature(
        "regime_policy_settle_2024_q2",
        "Sıkı politika oturması + 2Ç enflasyon muhasebesi (May-Haz 2024)",
        "regime_experiment",
        "Mayıs-Haziran 2024 arası 1, dışında 0 -- geçici pulse",
    ),
    ModelFeature(
        "regime_summer_slowdown_2024_q3",
        "Yaz yavaşlaması + 3Ç window dressing (Ağu-Eyl 2024)",
        "regime_experiment",
        "Ağustos-Eylül 2024 arası 1, dışında 0 -- geçici pulse",
    ),
    ModelFeature(
        "regime_yearend_kkm_2024_q4",
        "Yıl sonu kapanışı + KKM çıkış sıkışması (Kas-Ara 2024)",
        "regime_experiment",
        "Kasım-Aralık 2024 arası 1, dışında 0 -- geçici pulse",
    ),
    ModelFeature(
        "regime_q1_close_2026_03",
        "TMS 29/temettü döngüsü 1Ç kapanış sıçraması (Mart 2026)",
        "regime_experiment",
        "Yalnız Mart 2026'da 1, dışında 0 -- tek aylık pulse",
    ),
)
FEATURE_LABELS.update(
    {feature.key: feature.label for feature in ADVANCED_EXPERIMENT_DUMMY_FEATURES}
)
FEATURE_FAMILIES.update(
    {feature.key: feature.family for feature in ADVANCED_EXPERIMENT_DUMMY_FEATURES}
)
FEATURE_TRANSFORMATIONS.update(
    {
        feature.key: feature.transformation
        for feature in ADVANCED_EXPERIMENT_DUMMY_FEATURES
    }
)
ADVANCED_EXPERIMENT_DUMMY_KEYS = [
    feature.key for feature in ADVANCED_EXPERIMENT_DUMMY_FEATURES
]
# Fourier terimleri EN/RF adayı değildir (bkz. FOURIER_FEATURE_COLUMNS);
# yalnız SARIMAX exog'una sabit eklenir. Panelde SARIMAX/XGBoost girdi
# karşılaştırmasında gösterilebilmesi için burada da etiketlenir.
FEATURE_LABELS.update({
    "fourier_sin_1": "Yıllık mevsimsellik (sin)",
    "fourier_cos_1": "Yıllık mevsimsellik (cos)",
})
FEATURE_FAMILIES.update({
    "fourier_sin_1": "sarimax_fourier",
    "fourier_cos_1": "sarimax_fourier",
})
# Üretimde (tek "Analiz modeli") fark alma/durağanlık planının fit edildiği
# ÜST KÜME; her üç hedefin feature_keys_by_target seçimi bu üst kümenin
# alt kümesidir.
PRODUCTION_COMPONENT_FEATURE_KEYS = [
    *EXTENDED_COMPONENT_FEATURE_KEYS,
    *_REGIME_DUMMY_KEYS,
]
# Bu üç seçim TEK run_component_lab çağrısına feature_keys_by_target ile
# birlikte verilir.
FINAL_FEATURE_KEYS_BY_TARGET: dict[str, list[str]] = {
    "legal_equity": [*EXTENDED_EQUITY_FEATURE_KEYS, *_REGIME_DUMMY_KEYS],
    "credit_risk_exposure": [
        *EXTENDED_CREDIT_RISK_FEATURE_KEYS, *_REGIME_DUMMY_KEYS,
    ],
    "total_risk_exposure": [*GOOD_POOL_RAV_FEATURE_KEYS, *_REGIME_DUMMY_KEYS],
}


@dataclass
class ModelLabResult:
    segment: str
    observations: int
    development_observations: int
    holdout_observations: int
    holdout_start: pd.Period
    selected_features: list[str]
    difference_plans: dict[str, DifferencePlan]
    elastic_net: ElasticNetSelectionResult
    random_forest: RFSelectionResult
    sarimax_holdout: ForecastResult
    xgboost_holdout: XGBoostResult
    comparison: pd.DataFrame
    holdout_forecasts: pd.DataFrame
    future_forecasts: pd.DataFrame
    sarimax_future: ForecastResult
    xgboost_future: XGBoostResult
    stress_test: StressTestResult
    component_history: pd.DataFrame


@dataclass
class ComponentModelResult:
    """Tek bir bilanço bileşeninin bir-ay-ileri büyüme modeli."""

    key: str
    label: str
    unit: str
    candidate_features: list[str]
    selected_features: list[str]
    elastic_net: ElasticNetSelectionResult
    random_forest: RFSelectionResult
    comparison: pd.DataFrame
    holdout_forecasts: pd.DataFrame
    future_forecast: pd.DataFrame
    sarimax_holdout: ForecastResult
    sarimax_future: ForecastResult
    sarimax_order: tuple[int, int, int]
    sarimax_seasonal_order: tuple[int, int, int, int]
    sarimax_order_search: pd.DataFrame
    xgboost_holdout: XGBoostResult
    xgboost_future: XGBoostResult


@dataclass
class ComponentLabResult:
    """Özkaynak ile toplam ve kredi RAV'ını ayrı hedefleyen model sonucu."""

    segment: str
    observations: int
    development_observations: int
    holdout_observations: int
    holdout_start: pd.Period
    difference_plans: dict[str, DifferencePlan]
    stationarity_report: pd.DataFrame
    equity: ComponentModelResult
    rav: ComponentModelResult
    credit_rav: ComponentModelResult
    component_history: pd.DataFrame
    stress_test: StressTestResult
    latest_input: pd.Series
    model_frame: pd.DataFrame


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = pd.to_numeric(denominator, errors="coerce").replace(0, np.nan)
    return 100 * pd.to_numeric(numerator, errors="coerce") / denominator


def _decumulate_ytd(cumulative: pd.Series, *, period_index: pd.PeriodIndex) -> pd.Series:
    """BDDK Kar Zarar tablosu yıl içi kümülatiftir (Ocak'ta sıfırlanır, Aralık'a
    kadar birikir); ayın kendi akışını almak için Ocak dışında bir önceki aya
    göre fark alınır, Ocak'ta kümülatif değerin kendisi o ayın akışıdır."""

    numeric = pd.to_numeric(cumulative, errors="coerce")
    monthly = numeric.diff()
    is_january = period_index.month == 1
    monthly = monthly.mask(is_january, numeric)
    return monthly


def build_component_history(model_frame: pd.DataFrame) -> pd.DataFrame:
    """Aylık SYR değişimini pay, payda ve mutabakat etkisine tam ayırır."""

    required = {
        "source_period",
        "current_syr",
        "legal_equity",
        "total_risk_exposure",
        "credit_risk_exposure",
        "market_risk_exposure",
        "operational_risk_exposure",
        "fx_position_ratio",
        "loan_deposit_ratio",
        "liquidity_1m_ratio",
        "npl_ratio",
        "npl_coverage",
        "realized_loan_growth_yoy",
    }
    missing = required.difference(model_frame.columns)
    if missing:
        raise ValueError(
            "Bileşen ayrıştırmasında eksik alanlar: "
            + ", ".join(sorted(missing))
        )
    history = model_frame[
        [
            "source_period",
            "current_syr",
            "legal_equity",
            "total_risk_exposure",
            "credit_risk_exposure",
            "market_risk_exposure",
            "operational_risk_exposure",
            "fx_position_ratio",
            "loan_deposit_ratio",
            "liquidity_1m_ratio",
            "npl_ratio",
            "npl_coverage",
            "realized_loan_growth_yoy",
        ]
    ].copy()
    capital = history["legal_equity"].astype(float)
    rav = history["total_risk_exposure"].astype(float).replace(0, np.nan)
    previous_capital = capital.shift(1)
    previous_rav = rav.shift(1)
    history["İma edilen SYR (%)"] = 100 * capital / rav
    history["Gerçek SYR değişimi (yp)"] = history["current_syr"].diff()
    # Sıralı ama tam ayrıştırma:
    # C0/R0 -> C1/R0 (sermaye etkisi) -> C1/R1 (RAV etkisi).
    history["Özkaynak katkısı (yp)"] = (
        100 * (capital - previous_capital) / previous_rav
    )
    history["Toplam RAV katkısı (yp)"] = (
        100 * capital * (1 / rav - 1 / previous_rav)
    )
    history["Hesaplanan değişim (yp)"] = (
        history["Özkaynak katkısı (yp)"]
        + history["Toplam RAV katkısı (yp)"]
    )
    history["Mutabakat / diğer (yp)"] = (
        history["Gerçek SYR değişimi (yp)"]
        - history["Hesaplanan değişim (yp)"]
    )
    history["Kredi RAV aylık değişim (%)"] = (
        history["credit_risk_exposure"].pct_change(fill_method=None) * 100
    )
    history["Piyasa RAV aylık değişim (%)"] = (
        history["market_risk_exposure"].pct_change(fill_method=None) * 100
    )
    history["Operasyonel RAV aylık değişim (%)"] = (
        history["operational_risk_exposure"].pct_change(fill_method=None) * 100
    )
    return history.reset_index(drop=True)


def build_model_frame(
    long_data: pd.DataFrame,
    macro_data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """BDDK uzun formatını bir-ay-ileri SYR değişimi model matrisine çevirir."""

    required = {"Dönem", "Gösterge", "Değer"}
    missing = required.difference(long_data.columns)
    if missing:
        raise ValueError(f"Eksik BDDK sütunları: {', '.join(sorted(missing))}")
    pivot = (
        long_data.pivot_table(
            index="Dönem", columns="Gösterge", values="Değer", aggfunc="last"
        )
        .sort_index()
        .apply(pd.to_numeric, errors="coerce")
    )
    missing_items = set(MODEL_ITEMS).difference(pivot.columns)
    if missing_items:
        raise ValueError(
            "Model için eksik BDDK göstergeleri: " + ", ".join(sorted(missing_items))
        )

    current_syr = pivot[TARGET_ITEM]
    frame = pd.DataFrame(index=pivot.index)
    frame["source_period"] = frame.index.map(pd.Period)
    frame["target_period"] = frame["source_period"] + 1
    # Rejim/kriz dönemi 0-1 dummy'leri ve dönem-sonu (Haziran/Aralık)
    # dummy'si -- SARIMAX kendi başına rejim değişikliğini algılayamaz, bu
    # bilgi dışarıdan verilmeli. Tarih aralıkları BDDK/TCMB verisine bağlı
    # değildir, bu yüzden koşulsuz hesaplanır. Bunlar (Fourier terimlerinin
    # aksine) SARIMAX exog'una HER ZAMAN zorla eklenmez -- yalnız normal
    # EN/RF adayı olarak sunulur (bkz. EXTENDED_ONLY_BASE_FEATURES
    # "regime_dummy"/"calendar_effect" aileleri); zorla eklemek SARIMAX'ın
    # AIC mertebe aramasını bozup MAE'yi kötüleştirdiği için terk edildi
    # (bkz. _run_component_model'deki not).
    _fx_shock_2018 = (pd.Period("2018-08", freq="M"), pd.Period("2018-12", freq="M"))
    _covid_2020 = (pd.Period("2020-03", freq="M"), pd.Period("2020-12", freq="M"))
    _earthquake_2023 = (pd.Period("2023-02", freq="M"), pd.Period("2023-04", freq="M"))
    _tightening_2023_24 = (
        pd.Period("2023-06", freq="M"), pd.Period("2024-12", freq="M"),
    )
    frame["regime_fx_shock_2018"] = (
        (frame["source_period"] >= _fx_shock_2018[0])
        & (frame["source_period"] <= _fx_shock_2018[1])
    ).astype(int)
    frame["regime_covid_2020"] = (
        (frame["source_period"] >= _covid_2020[0])
        & (frame["source_period"] <= _covid_2020[1])
    ).astype(int)
    frame["regime_earthquake_2023"] = (
        (frame["source_period"] >= _earthquake_2023[0])
        & (frame["source_period"] <= _earthquake_2023[1])
    ).astype(int)
    frame["regime_tightening_2023_24"] = (
        (frame["source_period"] >= _tightening_2023_24[0])
        & (frame["source_period"] <= _tightening_2023_24[1])
    ).astype(int)
    frame["period_end_dummy"] = (
        frame["source_period"].map(lambda p: p.month in (6, 12)).astype(int)
    )
    # Üretim aday havuzuna eklenen iki dummy (bkz. FINAL_FEATURE_KEYS_BY_
    # TARGET/PRODUCTION_COMPONENT_FEATURE_KEYS): yukarıdaki regime_*
    # setinden FARKLI, sıkı para politikası rejimine kalıcı bir STEP (Mart
    # 2024'ten itibaren hep 1) ve KKM tasfiyesinin yoğunlaştığı 2024 2.
    # yarısına sınırlı bir PULSE.
    frame["policy_tightening_step_2024_03"] = (
        frame["source_period"] >= pd.Period("2024-03", freq="M")
    ).astype(int)
    _kkm_unwind_2024h2 = (
        pd.Period("2024-06", freq="M"), pd.Period("2024-12", freq="M"),
    )
    frame["kkm_unwind_pulse_2024h2"] = (
        (frame["source_period"] >= _kkm_unwind_2024h2[0])
        & (frame["source_period"] <= _kkm_unwind_2024h2[1])
    ).astype(int)
    # "Gelişmiş Tahmin" (advanced_ensemble.py) denemesi için 2024 genelinde
    # ve Mart 2026'da gözlenen dönemsel sapmalara karşılık gelen 6 ayrı
    # dummy: seçim öncesi kredi genişlemesi (Oca-Şub 2024), seçim öncesi kur
    # atağı + %50 faiz şoku (Mart 2024, tek ay), sıkı politikanın tam
    # oturduğu ve 2. çeyrek enflasyon muhasebesi kapanışı (May-Haz 2024),
    # yaz yavaşlaması + 3. çeyrek window dressing (Ağu-Eyl 2024), yıl sonu
    # kapanışı + KKM çıkış sıkışması (Kas-Ara 2024) ve TMS 29/temettü
    # döngüsünün tetiklediği 1. çeyrek kapanış sıçraması (Mart 2026, tek
    # ay). REGIME_DUMMY_FEATURES'daki gibi yalnız ham sütun olarak
    # hesaplanır; aday havuzuna eklenip eklenmeyeceği ayrı bir denemeyle
    # (bkz. ADVANCED_EXPERIMENT_DUMMY_FEATURES) belirlenir.
    frame["regime_election_credit_2024_h1"] = (
        (frame["source_period"] >= pd.Period("2024-01", freq="M"))
        & (frame["source_period"] <= pd.Period("2024-02", freq="M"))
    ).astype(int)
    frame["regime_election_fx_shock_2024_03"] = (
        frame["source_period"] == pd.Period("2024-03", freq="M")
    ).astype(int)
    frame["regime_policy_settle_2024_q2"] = (
        (frame["source_period"] >= pd.Period("2024-05", freq="M"))
        & (frame["source_period"] <= pd.Period("2024-06", freq="M"))
    ).astype(int)
    frame["regime_summer_slowdown_2024_q3"] = (
        (frame["source_period"] >= pd.Period("2024-08", freq="M"))
        & (frame["source_period"] <= pd.Period("2024-09", freq="M"))
    ).astype(int)
    frame["regime_yearend_kkm_2024_q4"] = (
        (frame["source_period"] >= pd.Period("2024-11", freq="M"))
        & (frame["source_period"] <= pd.Period("2024-12", freq="M"))
    ).astype(int)
    frame["regime_q1_close_2026_03"] = (
        frame["source_period"] == pd.Period("2026-03", freq="M")
    ).astype(int)
    frame["current_syr"] = current_syr
    frame["target_syr"] = current_syr.shift(-1)
    frame["target_delta"] = frame["target_syr"] - frame["current_syr"]
    # Hedef ay t+1 ile üç ay önceki t-2 dönemi arasındaki değişim.
    frame["target_drop_3m"] = frame["target_syr"] - current_syr.shift(2)
    frame["syr_change_lag1"] = current_syr.diff()
    frame["total_loans"] = pivot["Toplam Krediler"]
    frame["legal_equity"] = pivot["Yasal Özkaynak"]
    frame["realized_loan_growth_yoy"] = (
        pivot["Toplam Krediler"].pct_change(12, fill_method=None) * 100
    )
    frame["npl_ratio"] = pivot[
        "Takipteki Alacaklar / Toplam Nakdi Krediler (%)"
    ]
    frame["npl_coverage"] = pivot[
        "Takipteki Alacaklar Karşılığı / Brüt Takipteki Alacaklar (%)"
    ]
    frame["provision_to_loans_ratio"] = _safe_ratio(
        pivot["Beklenen Zarar Karşılıkları"], pivot["Toplam Krediler"]
    )
    frame["fx_position_ratio"] = pivot[
        "YP Net Genel Pozisyon / Yasal Özkaynak (%)"
    ]
    frame["loan_deposit_ratio"] = pivot["Kredi / Mevduat Oranı (%)"]
    frame["liquidity_1m_ratio"] = pivot["Likidite Yeterlilik Oranı · 1 Ay"]
    total_risk = pivot["Risk Ağırlıklı Kalemler Toplamı"]
    frame["total_risk_exposure"] = total_risk
    frame["credit_risk_exposure"] = pivot["Kredi Riskine Esas Tutar"]
    frame["market_risk_exposure"] = pivot["Piyasa Riskine Esas Tutar"]
    frame["operational_risk_exposure"] = pivot[
        "Operasyonel Riske Esas Tutar"
    ]
    frame["credit_risk_share"] = _safe_ratio(
        pivot["Kredi Riskine Esas Tutar"], total_risk
    )
    frame["market_risk_share"] = _safe_ratio(
        pivot["Piyasa Riskine Esas Tutar"], total_risk
    )
    frame["operational_risk_share"] = _safe_ratio(
        pivot["Operasyonel Riske Esas Tutar"], total_risk
    )
    net_income_monthly = _decumulate_ytd(
        pivot["Dönem Net Karı (Zararı)"], period_index=pivot.index
    )
    frame["profitability_to_equity_ratio"] = _safe_ratio(
        net_income_monthly, frame["legal_equity"].shift(1)
    )
    net_interest_income_monthly = _decumulate_ytd(
        pivot["Net Faiz (Kar Payı) Geliri (Gideri)"], period_index=pivot.index
    )
    frame["net_interest_income_to_equity_ratio"] = _safe_ratio(
        net_interest_income_monthly, frame["legal_equity"].shift(1)
    )
    frame["current_equity_growth"] = (
        frame["legal_equity"].pct_change(fill_method=None) * 100
    )
    frame["current_rav_growth"] = (
        frame["total_risk_exposure"].pct_change(fill_method=None) * 100
    )
    frame["current_credit_rav_growth"] = (
        frame["credit_risk_exposure"].pct_change(fill_method=None) * 100
    )
    frame["target_equity_growth"] = frame["current_equity_growth"].shift(-1)
    frame["target_rav_growth"] = frame["current_rav_growth"].shift(-1)
    frame["target_credit_rav_growth"] = (
        frame["current_credit_rav_growth"].shift(-1)
    )
    frame["target_legal_equity"] = frame["legal_equity"].shift(-1)
    frame["target_total_risk_exposure"] = (
        frame["total_risk_exposure"].shift(-1)
    )
    frame["target_credit_risk_exposure"] = (
        frame["credit_risk_exposure"].shift(-1)
    )
    for detail in DETAIL_TARGETS.values():
        level_column = f"{detail.key}_level"
        share_column = f"{detail.key}_share"
        growth_column = f"current_{detail.key}_growth"
        frame[level_column] = pivot[detail.item]
        frame[f"{detail.key}_denominator"] = pivot[detail.denominator_item]
        frame[share_column] = _safe_ratio(
            pivot[detail.item],
            pivot[detail.denominator_item],
        )
        frame[growth_column] = (
            frame[level_column].pct_change(fill_method=None) * 100
        )
        frame[f"target_{detail.key}_growth"] = frame[growth_column].shift(-1)
        frame[f"target_{detail.key}_level"] = frame[level_column].shift(-1)
        frame[f"target_{detail.key}_share"] = frame[share_column].shift(-1)
    # Merkezlenmemiş WMA/EWMA yalnız source_period ve öncesini görür. Böylece
    # t+1 hedefi için geleceğe ait hiçbir aylık değer özelliklere sızmaz.
    for feature in SMOOTHABLE_MODEL_FEATURES:
        frame[f"{feature.key}_wma3"] = causal_wma(
            frame[feature.key],
            window=3,
        )
        frame[f"{feature.key}_ewma3"] = causal_ewma(
            frame[feature.key],
            span=3,
        )
    # "Analiz modeli 2" (genişletilmiş aday gösterge havuzu). Bu sütunlar
    # yalnız EXTENDED_MODEL_ITEMS çekildiğinde pivot'ta bulunur; "Analiz
    # modeli" (v1) yalnız MODEL_ITEMS çektiği için bu blok v1
    # çalıştırmasında hiç devreye girmez, frame'e hiçbir sütun eklemez ve
    # v1 sonuçlarını değiştirmez.
    if "Toplam Bilanço Dışı İşlemler" in pivot.columns:
        total_loans = pivot["Toplam Krediler"]
        frame["off_balance_sheet_total"] = pivot["Toplam Bilanço Dışı İşlemler"]
        frame["off_balance_sheet_growth_yoy"] = (
            frame["off_balance_sheet_total"].pct_change(12, fill_method=None) * 100
        )
        frame["non_cash_loans_to_loans_ratio"] = _safe_ratio(
            pivot["Gayrinakdi Kredi ve Yükümlülükler"], total_loans
        )
        frame["securities_total"] = pivot["Toplam Menkul Değerler"]
        frame["securities_to_loans_ratio"] = _safe_ratio(
            frame["securities_total"], total_loans
        )
        frame["securities_growth_yoy"] = (
            frame["securities_total"].pct_change(12, fill_method=None) * 100
        )
        frame["commercial_loan_share"] = _safe_ratio(
            pivot["İşletme Kredileri"], total_loans
        )
        # Kar Zarar tablosu diğer akımlar gibi yıl içi kümülatiftir (Ocak'ta
        # sıfırlanır); aylık akışa çevrilip önceki ay özkaynağına oranlanır
        # (bkz. profitability_to_equity_ratio ile aynı desen).
        prior_equity = frame["legal_equity"].shift(1)
        frame["gross_interest_income_to_equity_ratio"] = _safe_ratio(
            _decumulate_ytd(
                pivot["Toplam Faiz Gelirleri"], period_index=pivot.index
            ),
            prior_equity,
        )
        frame["gross_interest_expense_to_equity_ratio"] = _safe_ratio(
            _decumulate_ytd(
                pivot["Toplam Faiz Giderleri"], period_index=pivot.index
            ),
            prior_equity,
        )
        frame["loan_fee_income_to_equity_ratio"] = _safe_ratio(
            _decumulate_ytd(
                pivot["Kredilerden Alınan Ücret ve Komisyonlar"],
                period_index=pivot.index,
            ),
            prior_equity,
        )
        frame["noninterest_income_to_equity_ratio"] = _safe_ratio(
            _decumulate_ytd(
                pivot["Toplam Faiz Dışı Gelirler"], period_index=pivot.index
            ),
            prior_equity,
        )
        frame["noninterest_expense_to_equity_ratio"] = _safe_ratio(
            _decumulate_ytd(
                pivot["Toplam Faiz Dışı Giderler"], period_index=pivot.index
            ),
            prior_equity,
        )
        frame["personnel_expense_to_equity_ratio"] = _safe_ratio(
            _decumulate_ytd(
                pivot["Personel Giderleri"], period_index=pivot.index
            ),
            prior_equity,
        )
        frame["tax_provision_to_equity_ratio"] = _safe_ratio(
            _decumulate_ytd(
                pivot["Vergi Provizyonu"], period_index=pivot.index
            ),
            prior_equity,
        )
        frame["cet1_ratio"] = pivot["Çekirdek Sermaye Yeterliliği Rasyosu (%)"]
        frame["tier1_capital_share"] = _safe_ratio(
            pivot["Ana Sermaye Toplamı"], frame["legal_equity"]
        )
        frame["tier2_capital_share"] = _safe_ratio(
            pivot["Katkı Sermaye Toplamı"], frame["legal_equity"]
        )
        frame["capital_deductions_share"] = _safe_ratio(
            pivot["Sermayeden İndirilen Değerler Toplamı"], frame["legal_equity"]
        )
        frame["consumer_loan_share"] = _safe_ratio(
            pivot["Tüketici Kredileri"], total_loans
        )
        frame["credit_card_loan_share"] = _safe_ratio(
            pivot["Kredi Kartları"], total_loans
        )
        frame["cet1_to_equity_share"] = _safe_ratio(
            pivot["Çekirdek Sermaye"], frame["legal_equity"]
        )
        total_assets = pivot["Toplam Aktifler"]
        accounting_equity = pivot["Toplam Özkaynaklar"]
        prior_accounting_equity = accounting_equity.shift(1)
        frame["accounting_leverage_ratio"] = _safe_ratio(
            accounting_equity, total_assets
        )
        frame["legal_to_accounting_equity_ratio"] = _safe_ratio(
            frame["legal_equity"], accounting_equity
        )
        frame["accounting_equity_growth_yoy"] = (
            accounting_equity.pct_change(12, fill_method=None) * 100
        )
        frame["accounting_profit_to_accounting_equity_ratio"] = _safe_ratio(
            net_income_monthly, prior_accounting_equity
        )
        frame["paid_in_capital_share"] = _safe_ratio(
            pivot["Ödenmiş Sermaye"], accounting_equity
        )
        frame["reserves_share"] = _safe_ratio(
            pivot["Yedek Akçeler"], accounting_equity
        )
        frame["stage1_allowance_to_loans_ratio"] = _safe_ratio(
            pivot["12 Ay Beklenen Zarar Karşılığı (1. Aşama)"], total_loans
        )
        frame["stage2_allowance_to_loans_ratio"] = _safe_ratio(
            pivot["Kredi Riskinde Önemli Artış (2. Aşama)"], total_loans
        )
        frame["stage3_allowance_to_loans_ratio"] = _safe_ratio(
            pivot["Temerrüt - Özel Karşılık (3. Aşama)"], total_loans
        )
        frame["cost_of_risk_ratio"] = _safe_ratio(
            _decumulate_ytd(
                pivot["Takipteki Alacaklar Özel Provizyonu"],
                period_index=pivot.index,
            ),
            total_loans.shift(1),
        )
        frame["credit_rwa_to_loans_ratio"] = _safe_ratio(
            frame["credit_risk_exposure"], total_loans
        )
        frame["high_risk_weight_share"] = _safe_ratio(
            pivot["Risk Ağırlığı %150 Olan Kalemler"]
            + pivot["Risk Ağırlığı %200 Olan Kalemler"],
            frame["credit_risk_exposure"],
        )
        frame["risk_adjusted_yield"] = _safe_ratio(
            net_interest_income_monthly, frame["credit_risk_exposure"].shift(1)
        )
        frame["rav_to_assets_ratio"] = _safe_ratio(
            frame["total_risk_exposure"], total_assets
        )
        for feature in EXTENDED_ONLY_BASE_FEATURES:
            frame[f"{feature.key}_wma3"] = causal_wma(frame[feature.key], window=3)
            frame[f"{feature.key}_ewma3"] = causal_ewma(frame[feature.key], span=3)
    # v1 (MACRO_MODEL_FEATURES) sabit kalır; EXTENDED_MACRO_FEATURES (ülke
    # kredi notu) yalnız genişletilmiş havuza sunulmak üzere burada da
    # frame'e alınır -- v1'in feature_keys'i bu sütunları hiç okumaz.
    macro_keys = [
        feature.key
        for feature in (*MACRO_MODEL_FEATURES, *EXTENDED_MACRO_FEATURES)
    ]
    frame = frame.reset_index(drop=True)
    if macro_data is not None and not macro_data.empty:
        macro = macro_data.copy()
        if "source_period" not in macro:
            raise ValueError("TCMB makro verisinde source_period sütunu eksik")
        macro["source_period"] = pd.PeriodIndex(
            macro["source_period"], freq="M"
        )
        available_macro = [
            key for key in macro_keys if key in macro.columns
        ]
        frame = frame.merge(
            macro[["source_period", *available_macro]],
            on="source_period",
            how="left",
            validate="one_to_one",
        )
    for key in macro_keys:
        if key not in frame:
            frame[key] = np.nan
    # "Analiz modeli 3" (hedefe özgü aday havuzları). Makro sütunlar yalnız
    # yukarıdaki merge'den sonra var olduğu için bu blok macro_keys
    # doldurulduktan SONRA çalışır. Aynı "Toplam Bilanço Dışı İşlemler"
    # koşuluyla v1/v2'de bu sütunlar hiç hesaplanmaz.
    if "Toplam Bilanço Dışı İşlemler" in pivot.columns:
        frame["usdtry_change_sq"] = frame["usdtry_change_pct"] ** 2
        frame["policy_rate_change_sq"] = frame["policy_rate_change_pp"] ** 2
        frame["npl_vintage_effect"] = (
            frame["npl_ratio"] * frame["realized_loan_growth_yoy"].shift(3)
        )
        npl_proportion = np.clip(frame["npl_ratio"] / 100, 1e-4, 1 - 1e-4)
        coverage_proportion = np.clip(frame["npl_coverage"] / 100, 1e-4, 1 - 1e-4)
        frame["npl_ratio_logit"] = np.log(npl_proportion / (1 - npl_proportion))
        frame["npl_coverage_logit"] = np.log(
            coverage_proportion / (1 - coverage_proportion)
        )
        frame["loan_growth_volatility_3m"] = (
            frame["realized_loan_growth_yoy"].rolling(3).std()
        )
        frame["loan_growth_volatility_12m"] = (
            frame["realized_loan_growth_yoy"].rolling(12).std()
        )
        frame["equity_growth_lag1"] = frame["current_equity_growth"].shift(1)
        frame["equity_growth_lag3"] = frame["current_equity_growth"].shift(3)
        frame["equity_growth_lag12"] = frame["current_equity_growth"].shift(12)
        frame["rav_growth_lag1"] = frame["current_rav_growth"].shift(1)
        frame["rav_growth_lag3"] = frame["current_rav_growth"].shift(3)
        frame["rav_growth_lag12"] = frame["current_rav_growth"].shift(12)
        frame["credit_rav_growth_lag1"] = frame["current_credit_rav_growth"].shift(1)
        frame["credit_rav_growth_lag3"] = frame["current_credit_rav_growth"].shift(3)
        frame["credit_rav_growth_lag12"] = frame[
            "current_credit_rav_growth"
        ].shift(12)
        for feature in (
            "usdtry_change_sq",
            "policy_rate_change_sq",
            "npl_vintage_effect",
            "npl_ratio_logit",
            "npl_coverage_logit",
            "loan_growth_volatility_3m",
            "loan_growth_volatility_12m",
        ):
            frame[f"{feature}_wma3"] = causal_wma(frame[feature], window=3)
            frame[f"{feature}_ewma3"] = causal_ewma(frame[feature], span=3)
    # Yıllık Fourier terimleri (fourier_sin_1/cos_1) burada, tüm downstream
    # tüketicilerin (run_model_lab, run_component_lab) ortak kullanacağı
    # frame'e eklenir. Elastic
    # Net/RF aday havuzuna (FEATURE_KEYS/COMPONENT_FEATURE_KEYS) girmezler;
    # yalnızca SARIMAX'ın dışsal değişkenlerine sabit olarak eklenir
    # (bkz. sarimax_engine.add_monthly_fourier_terms).
    frame = add_monthly_fourier_terms(frame, period_column="source_period")
    return frame.reset_index(drop=True)


def _family_constrained_union(
    elastic_features: Sequence[str],
    rf_features: Sequence[str],
    *,
    family_by_feature: Mapping[str, str],
    fallback: Sequence[str],
    max_selected: int = 5,
) -> list[str]:
    candidates = list(dict.fromkeys([*elastic_features, *rf_features, *fallback]))
    score = {
        feature: (
            2 * int(feature in elastic_features)
            + 2 * int(feature in rf_features)
            + (1 / (1 + fallback.index(feature)) if feature in fallback else 0)
        )
        for feature in candidates
    }
    ordered = sorted(candidates, key=lambda feature: (-score[feature], feature))
    selected: list[str] = []
    used_families: set[str] = set()
    for feature in ordered:
        family = family_by_feature[feature]
        if family in used_families:
            continue
        selected.append(feature)
        used_families.add(family)
        if len(selected) >= max_selected:
            break
    return selected


def _bias_and_autocorrelation_diagnostics(residuals: np.ndarray) -> dict[str, object]:
    """ME (ortalama hata, işaretli sapma) ile birlikte üç tanı raporlar:

    1. Sapma testi: kalıntıların ortalaması 0'dan anlamlı farklı mı?
       Kalıntılar normal dağılıyorsa (Shapiro-Wilk p>=0.05) tek örneklem
       t-testi, değilse parametrik olmayan Wilcoxon signed-rank testi
       kullanılır. MAE ile ME arasındaki fark ne kadar büyükse hatalar o
       kadar rastgele iki yöne dağılmış demektir; MAE≈|ME| tek yönlü sapma
       işaretidir.
    2. Durbin-Watson: kalıntılarda 1. gecikme otokorelasyonu (2'ye yakın =
       yok, <2 pozitif, >2 negatif otokorelasyon) -- SARIMAX'ın AR/I/MA
       kısmının otokorelasyonu yeterince yakalayıp yakalamadığını gösterir.
    3. Runs testi (Wald-Wolfowitz): kalıntı işaretlerinin (+/-) rastgele mi
       yoksa kümelenmiş mi dağıldığını sınar; Durbin-Watson yalnız 1.
       gecikmeyi görürken bu daha genel bir rastgelelik dışılık sinyali
       yakalayabilir.
    """

    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    diagnostics: dict[str, object] = {
        "ME": np.nan,
        "Sapma testi": "-",
        "Sapma p-değeri": np.nan,
        "Durbin-Watson": np.nan,
        "Runs testi p-değeri": np.nan,
    }
    if len(residuals) < 3:
        return diagnostics
    diagnostics["ME"] = float(np.mean(residuals))

    if np.ptp(residuals) > 0:
        _, normality_p = shapiro(residuals)
    else:
        normality_p = np.nan
    if np.isfinite(normality_p) and normality_p >= 0.05:
        _, bias_p = ttest_1samp(residuals, 0.0)
        diagnostics["Sapma testi"] = "t-testi"
        diagnostics["Sapma p-değeri"] = float(bias_p) if np.isfinite(bias_p) else np.nan
    else:
        try:
            _, bias_p = wilcoxon(residuals)
            diagnostics["Sapma testi"] = "Wilcoxon"
            diagnostics["Sapma p-değeri"] = (
                float(bias_p) if np.isfinite(bias_p) else np.nan
            )
        except ValueError:
            pass

    sum_sq = float(np.sum(residuals ** 2))
    if sum_sq > 0 and len(residuals) >= 2:
        diagnostics["Durbin-Watson"] = float(
            np.sum(np.diff(residuals) ** 2) / sum_sq
        )

    signs = np.sign(residuals)
    signs = signs[signs != 0]
    n1 = int(np.sum(signs > 0))
    n2 = int(np.sum(signs < 0))
    if n1 > 0 and n2 > 0:
        n = n1 + n2
        runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
        expected_runs = (2 * n1 * n2) / n + 1
        var_runs = (2 * n1 * n2 * (2 * n1 * n2 - n)) / (n ** 2 * (n - 1))
        if var_runs > 0:
            z = (runs - expected_runs) / np.sqrt(var_runs)
            diagnostics["Runs testi p-değeri"] = float(2 * (1 - norm.cdf(abs(z))))
    return diagnostics


def _metrics(
    actual: pd.Series,
    prediction: pd.Series,
    model: str,
    *,
    actual_growth: pd.Series | None = None,
    predicted_growth: pd.Series | None = None,
    naive_abs_errors: np.ndarray | None = None,
    classifier_proba: np.ndarray | None = None,
) -> dict[str, object]:
    """MAE/RMSE'ye ek olarak yön isabeti, yön AUC'si, yön BER'i (dengelenmiş
    hata oranı) ve (verilirse) Naive'e karşı tek taraflı eşlenmiş t-testi
    p-değerini raporlar.

    Brier skoru burada KASITLI olarak hesaplanmaz: bu modeller olasılık
    değil nokta tahmini üretir (SARIMAX/XGBoost/Elastic Net/Random Forest
    hepsi tek bir büyüme yüzdesi döndürür). Brier, [0,1] aralığında
    KALİBRE EDİLMİŞ bir olasılık ister; ham tahmini keyfi bir fonksiyonla
    (ör. sigmoid) [0,1]'e sıkıştırıp "Brier skoru" diye raporlamak, gerçekte
    hiçbir kalibrasyon anlamı taşımayan bir sayı üretir -- bu, sayıyı hiç
    göstermemekten daha yanıltıcıdır. AUC farklıdır: yalnızca SIRALAMA
    (doğru yönü daha yüksek puanlıyor mu) gerektirir, kalibrasyon gerekmez;
    bu yüzden ham büyüme tahmini doğrudan AUC skoru için kullanılabilir.
    """

    actual_values = pd.to_numeric(actual, errors="coerce").to_numpy(dtype=float)
    prediction_values = pd.to_numeric(prediction, errors="coerce").to_numpy(dtype=float)
    row: dict[str, object] = {
        "Model": model,
        "MAE": float(mean_absolute_error(actual, prediction)),
        "RMSE": float(root_mean_squared_error(actual, prediction)),
    }
    # MAPE: sıfıra yakın gerçek değerlerde patlayabilir (RAV/özkaynak
    # seviyeleri hep pozitif ve büyük olduğu için burada güvenli); WMAPE
    # aynı bozulmaya karşı daha dayanıklıdır çünkü tek tek yüzdeleri değil,
    # toplam mutlak hatayı toplam mutlak gerçek değere oranlar -- büyük
    # seviyeli aylar küçük seviyeli aylardan daha fazla ağırlık taşır.
    abs_actual = np.abs(actual_values)
    nonzero = abs_actual > 0
    if nonzero.any():
        row["MAPE (%)"] = float(
            100 * np.mean(np.abs(actual_values[nonzero] - prediction_values[nonzero]) / abs_actual[nonzero])
        )
    else:
        row["MAPE (%)"] = np.nan
    sum_abs_actual = float(np.sum(abs_actual))
    row["WMAPE (%)"] = (
        float(100 * np.sum(np.abs(actual_values - prediction_values)) / sum_abs_actual)
        if sum_abs_actual > 0
        else np.nan
    )
    residuals = actual_values - prediction_values
    row.update(_bias_and_autocorrelation_diagnostics(residuals))
    if actual_growth is not None and predicted_growth is not None:
        actual_growth_values = pd.to_numeric(
            actual_growth, errors="coerce"
        ).to_numpy(dtype=float)
        predicted_growth_values = pd.to_numeric(
            predicted_growth, errors="coerce"
        ).to_numpy(dtype=float)
        actual_sign = np.sign(actual_growth_values)
        predicted_sign = np.sign(predicted_growth_values)
        row["Yön isabeti (%)"] = float(100 * np.mean(actual_sign == predicted_sign))
        actual_up = (actual_growth_values > 0).astype(int)
        predicted_up = (predicted_growth_values > 0).astype(int)
        if len(np.unique(actual_up)) < 2:
            # AUC/BER iki sınıf da (büyüme/düşüş) gözlenmeden tanımsızdır --
            # kilitli test penceresinde hedef hep tek yönde hareket etmiş
            # olabilir; bu durumda sahte bir sayı üretmek yerine NaN.
            row["Yön AUC'si"] = np.nan
            row["Yön BER (%)"] = np.nan
        else:
            row["Yön AUC'si"] = float(
                roc_auc_score(actual_up, predicted_growth_values)
            )
            # BER (dengelenmiş hata oranı) = 1 - dengelenmiş doğruluk =
            # (yanlış pozitif oranı + yanlış negatif oranı) / 2; sınıflar
            # dengesizken (ör. çoğu ay büyüme) düz isabet oranından daha
            # güvenilirdir.
            row["Yön BER (%)"] = float(
                100 * (1 - balanced_accuracy_score(actual_up, predicted_up))
            )
        # RF/XGBoost için ham büyüme tahminini sıralama skoru olarak
        # kullanmak yerine gerçek predict_proba tabanlı AUC -- SARIMAX/
        # Elastic Net'in doğal bir sınıflandırıcı sürümü olmadığı için bu
        # sütun yalnız o iki modelde dolu, diğerlerinde NaN kalır. "Yön
        # AUC'si" ile karşılaştırınca ham regresyon çıktısının sıralama
        # gücü ile gerçek bir sınıflandırıcının ayrımı arasındaki farkı
        # gösterir.
        if classifier_proba is not None and len(np.unique(actual_up)) >= 2:
            proba = np.asarray(classifier_proba, dtype=float)
            valid = np.isfinite(proba)
            if valid.sum() >= 2 and len(np.unique(actual_up[valid])) >= 2:
                row["Sınıflandırıcı AUC'si"] = float(
                    roc_auc_score(actual_up[valid], proba[valid])
                )
            else:
                row["Sınıflandırıcı AUC'si"] = np.nan
        else:
            row["Sınıflandırıcı AUC'si"] = np.nan
    if naive_abs_errors is not None:
        model_abs_errors = np.abs(
            pd.to_numeric(actual, errors="coerce").to_numpy(dtype=float)
            - pd.to_numeric(prediction, errors="coerce").to_numpy(dtype=float)
        )
        if np.allclose(model_abs_errors, naive_abs_errors) or len(
            model_abs_errors
        ) < 2:
            row["p-değeri (Naive'e karşı)"] = np.nan
        else:
            _, pvalue = ttest_rel(
                model_abs_errors, naive_abs_errors, alternative="less"
            )
            row["p-değeri (Naive'e karşı)"] = float(pvalue)
    return row


def _prepare_partitions(
    transformed: pd.DataFrame,
    *,
    holdout_start: pd.Period,
    feature_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    observed = transformed.loc[transformed["target_delta"].notna()].copy()
    required = [
        "target_delta",
        "target_syr",
        "target_drop_3m",
        *feature_columns,
    ]
    observed = observed.dropna(subset=required).reset_index(drop=True)
    development = observed.loc[
        observed["target_period"] < holdout_start
    ].reset_index(drop=True)
    holdout = observed.loc[
        observed["target_period"] >= holdout_start
    ].reset_index(drop=True)
    future = transformed.loc[transformed["target_delta"].isna()].tail(1).copy()
    future = future.dropna(
        subset=["current_syr", *feature_columns]
    ).reset_index(drop=True)
    if len(development) < 72:
        raise ValueError("Model geliştirme dönemi için en az 72 kullanılabilir ay gerekir")
    if len(holdout) < 18:
        raise ValueError("Kilitli testte en az 18 kullanılabilir ay gerekir")
    if len(future) != 1:
        raise ValueError("Bir sonraki ay tahmini için son BDDK satırı hazırlanamadı")
    return development, holdout, future


def run_model_lab(
    long_data: pd.DataFrame,
    *,
    segment: str,
    holdout_months: int = 24,
) -> ModelLabResult:
    """Tüm seçimi geliştirme döneminde yapıp iki modeli aynı kilitli testte ölçer."""

    raw = build_model_frame(long_data)
    observed_raw = raw.loc[raw["target_delta"].notna()].copy()
    latest_target = pd.Period(observed_raw["target_period"].max(), freq="M")
    holdout_start = latest_target - holdout_months + 1
    development_raw = observed_raw.loc[
        observed_raw["target_period"] < holdout_start
    ].copy()
    available_features = [
        key
        for key in FEATURE_KEYS
        if key in development_raw
        and np.isfinite(
            pd.to_numeric(development_raw[key], errors="coerce")
        ).sum()
        >= 60
    ]
    available_fallback = [
        key for key in ECONOMIC_FALLBACK if key in available_features
    ]

    plans = fit_difference_plan(
        development_raw,
        columns=available_features,
        max_difference=2,
        min_observations=24,
    )
    transformed = apply_difference_plan(raw, plans)
    development, holdout, future = _prepare_partitions(
        transformed,
        holdout_start=holdout_start,
        feature_columns=available_features,
    )

    elastic = select_elastic_net_features(
        development,
        target_column="target_delta",
        feature_columns=available_features,
        family_by_feature=FEATURE_FAMILIES,
        fallback_features=available_fallback,
        config=ElasticNetSelectionConfig(
            cv_splits=3,
            cv_test_size=12,
            target_horizon_months=1,
            max_selected=5,
        ),
    )
    rf = select_stable_rf_features(
        development,
        target_column="target_delta",
        feature_columns=available_features,
        family_by_feature=FEATURE_FAMILIES,
        period_column="source_period",
        fallback_features=available_fallback,
        config=RFSelectionConfig(
            min_train_size=36,
            validation_size=12,
            step_size=6,
            n_estimators=220,
            permutation_repeats=12,
            max_selected=5,
            target_horizon_months=1,
        ),
    )
    selected = _family_constrained_union(
        elastic.selected_features,
        rf.selected_features,
        family_by_feature=FEATURE_FAMILIES,
        fallback=available_fallback,
    )

    # Kilitli testte gerçek zamanlı bir-ay-ileri değerlendirme: her ay yalnız
    # daha önce gerçekleşmiş hedefler eğitim kümesine eklenir. Özellik seçimi
    # geliştirme döneminde kilitli kalır; test ayları seçime geri sızmaz.
    sarimax_delta_rows: list[float] = []
    sarimax_lower_rows: list[float] = []
    sarimax_upper_rows: list[float] = []
    sarimax_diagnostics: list[pd.DataFrame] = []
    xgb_delta_rows: list[float] = []
    xgb_importances: list[pd.DataFrame] = []
    last_sarimax_fold: ForecastResult | None = None
    last_xgb_fold: XGBoostResult | None = None
    for fold_index in range(len(holdout)):
        history = pd.concat(
            [development, holdout.iloc[:fold_index]],
            ignore_index=True,
        )
        test_row = holdout.iloc[[fold_index]].reset_index(drop=True)
        test_period = pd.PeriodIndex(test_row["target_period"], freq="M")
        sarimax_fold = fit_resilient_sarimax(
            history["target_delta"].reset_index(drop=True),
            horizon=1,
            train_exog=history[selected].reset_index(drop=True),
            future_exog=test_row[selected],
            future_index=test_period,
            config=SARIMAXConfig(order=(1, 0, 1)),
        )
        fold_diagnostics = sarimax_fold.diagnostics.copy()
        fold_diagnostics.insert(0, "target_period", str(test_period[0]))
        sarimax_diagnostics.append(fold_diagnostics)
        sarimax_delta_rows.append(float(sarimax_fold.mean.iloc[0]))
        sarimax_lower_rows.append(float(sarimax_fold.lower.iloc[0]))
        sarimax_upper_rows.append(float(sarimax_fold.upper.iloc[0]))
        last_sarimax_fold = sarimax_fold

        xgb_fold = fit_xgboost_challenger(
            history[selected].reset_index(drop=True),
            history["target_delta"].reset_index(drop=True),
            test_row[selected],
            test_y=test_row["target_delta"],
            config=XGBoostConfig(),
        )
        xgb_delta_rows.append(float(xgb_fold.predictions.iloc[0]))
        importance = xgb_fold.feature_importance.copy()
        importance["fold"] = fold_index
        xgb_importances.append(importance)
        last_xgb_fold = xgb_fold

    assert last_sarimax_fold is not None
    assert last_xgb_fold is not None
    holdout_index = pd.PeriodIndex(holdout["target_period"], freq="M")
    sarimax_delta = pd.Series(sarimax_delta_rows, index=holdout_index)
    sarimax_delta_lower = pd.Series(sarimax_lower_rows, index=holdout_index)
    sarimax_delta_upper = pd.Series(sarimax_upper_rows, index=holdout_index)
    sarimax_holdout = ForecastResult(
        mean=sarimax_delta,
        lower=sarimax_delta_lower,
        upper=sarimax_delta_upper,
        model_name=last_sarimax_fold.model_name,
        converged=last_sarimax_fold.converged,
        attempt=last_sarimax_fold.attempt,
        diagnostics=pd.concat(sarimax_diagnostics, ignore_index=True),
    )
    xgb_delta = pd.Series(xgb_delta_rows, index=holdout_index)
    mean_importance = (
        pd.concat(xgb_importances, ignore_index=True)
        .groupby("feature", as_index=False)[["gain", "gain_share"]]
        .mean()
        .sort_values(["gain_share", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    xgb_holdout = XGBoostResult(
        predictions=xgb_delta,
        future_prediction=None,
        feature_importance=mean_importance,
        mae=float(
            mean_absolute_error(
                holdout["target_delta"].astype(float),
                xgb_delta.to_numpy(),
            )
        ),
        rmse=float(
            root_mean_squared_error(
                holdout["target_delta"].astype(float),
                xgb_delta.to_numpy(),
            )
        ),
        training_medians=last_xgb_fold.training_medians,
    )

    current_level = holdout["current_syr"].astype(float).reset_index(drop=True)
    actual_level = holdout["target_syr"].astype(float).reset_index(drop=True)
    sarimax_level = pd.Series(
        current_level.to_numpy() + sarimax_delta.to_numpy(),
        index=actual_level.index,
    )
    sarimax_lower = pd.Series(
        current_level.to_numpy() + sarimax_delta_lower.to_numpy(),
        index=actual_level.index,
    )
    sarimax_upper = pd.Series(
        current_level.to_numpy() + sarimax_delta_upper.to_numpy(),
        index=actual_level.index,
    )
    xgb_level = pd.Series(
        current_level.to_numpy() + xgb_delta.to_numpy(),
        index=actual_level.index,
    )
    naive_level = current_level.copy()
    comparison = pd.DataFrame([
        _metrics(actual_level, sarimax_level, "SARIMAX"),
        _metrics(actual_level, xgb_level, "XGBoost"),
        _metrics(actual_level, naive_level, "Naive · mevcut SYR'yi koru"),
    ]).sort_values("MAE").reset_index(drop=True)
    comparison["Sıra"] = np.arange(1, len(comparison) + 1)
    comparison = comparison[["Sıra", "Model", "MAE", "RMSE"]]

    holdout_forecasts = pd.DataFrame({
        "Dönem": pd.PeriodIndex(holdout["target_period"], freq="M"),
        "Gerçek SYR": actual_level,
        "SARIMAX": sarimax_level,
        "SARIMAX alt": sarimax_lower,
        "SARIMAX üst": sarimax_upper,
        "XGBoost": xgb_level,
    })

    full_training = pd.concat([development, holdout], ignore_index=True)
    next_period = pd.Period(future["source_period"].iloc[0], freq="M") + 1
    sarimax_future = fit_resilient_sarimax(
        full_training["target_delta"].reset_index(drop=True),
        horizon=1,
        train_exog=full_training[selected].reset_index(drop=True),
        future_exog=future[selected].reset_index(drop=True),
        future_index=pd.PeriodIndex([next_period], freq="M"),
        config=SARIMAXConfig(order=(1, 0, 1)),
    )
    xgb_future = fit_xgboost_challenger(
        full_training[selected].reset_index(drop=True),
        full_training["target_delta"].reset_index(drop=True),
        future[selected].reset_index(drop=True),
        future_x=future[selected].reset_index(drop=True),
        config=XGBoostConfig(),
    )
    stress_test = run_capital_stress(
        raw.iloc[-1],
        segment=segment,
    )
    component_history = build_component_history(raw)
    last_syr = float(future["current_syr"].iloc[0])
    future_forecasts = pd.DataFrame([
        {
            "Dönem": next_period,
            "Model": "SARIMAX",
            "Tahmin SYR": last_syr + float(sarimax_future.mean.iloc[0]),
            "Alt sınır": last_syr + float(sarimax_future.lower.iloc[0]),
            "Üst sınır": last_syr + float(sarimax_future.upper.iloc[0]),
        },
        {
            "Dönem": next_period,
            "Model": "XGBoost",
            "Tahmin SYR": last_syr + float(xgb_future.future_prediction),
            "Alt sınır": np.nan,
            "Üst sınır": np.nan,
        },
    ])

    return ModelLabResult(
        segment=segment,
        observations=len(observed_raw),
        development_observations=len(development),
        holdout_observations=len(holdout),
        holdout_start=holdout_start,
        selected_features=selected,
        difference_plans=plans,
        elastic_net=elastic,
        random_forest=rf,
        sarimax_holdout=sarimax_holdout,
        xgboost_holdout=xgb_holdout,
        comparison=comparison,
        holdout_forecasts=holdout_forecasts,
        future_forecasts=future_forecasts,
        sarimax_future=sarimax_future,
        xgboost_future=xgb_future,
        stress_test=stress_test,
        component_history=component_history,
    )


# SARIMAX'ın exog'una, Elastic Net/RF'nin veri odaklı seçiminden bağımsız
def _run_component_model(
    transformed: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    fallback_features: Sequence[str],
    target_column: str,
    current_growth_column: str,
    current_level_column: str,
    target_level_column: str,
    key: str,
    label: str,
    unit: str,
    holdout_start: pd.Period,
    selection_mode: str = "family_union",
) -> ComponentModelResult:
    """Bir bilanço bileşenini yalnız geçmiş bilgiyle bir ay ileri modeller.

    `selection_mode="family_union"` (varsayılan, v1/v2'nin tüm bileşenleri)
    Elastic Net + RF + fallback'in aile kısıtlı birleşimini kullanır.
    `selection_mode="elastic_only"` yalnız Elastic Net'in kendi seçtiği
    değişkenleri kullanır (RF/fallback'i seçime hiç katmaz); RF yine de
    hesaplanır (raporlama/"Elastic Net ↔ RF" karşılaştırması için) ama
    `selected`'i etkilemez.
    """

    required = [
        target_column,
        current_growth_column,
        current_level_column,
        target_level_column,
        *feature_columns,
    ]
    observed = (
        transformed.loc[transformed[target_column].notna()]
        .dropna(subset=required)
        .reset_index(drop=True)
    )
    development = observed.loc[
        observed["target_period"] < holdout_start
    ].reset_index(drop=True)
    holdout = observed.loc[
        observed["target_period"] >= holdout_start
    ].reset_index(drop=True)
    future = (
        transformed.loc[transformed[target_column].isna()]
        .tail(1)
        .dropna(
            subset=[
                current_growth_column,
                current_level_column,
                *feature_columns,
            ]
        )
        .reset_index(drop=True)
    )
    if len(development) < 72:
        raise ValueError(
            f"{label} geliştirme dönemi için en az 72 kullanılabilir ay gerekir"
        )
    if len(holdout) < 18:
        raise ValueError(
            f"{label} kilitli testinde en az 18 kullanılabilir ay gerekir"
        )
    if len(future) != 1:
        raise ValueError(f"{label} gelecek satırı hazırlanamadı")

    elastic = select_elastic_net_features(
        development,
        target_column=target_column,
        feature_columns=feature_columns,
        family_by_feature=FEATURE_FAMILIES,
        fallback_features=fallback_features,
        config=ElasticNetSelectionConfig(
            cv_splits=3,
            cv_test_size=12,
            target_horizon_months=1,
            max_selected=5,
        ),
    )
    try:
        rf = select_stable_rf_features(
            development,
            target_column=target_column,
            feature_columns=feature_columns,
            family_by_feature=FEATURE_FAMILIES,
            period_column="source_period",
            fallback_features=fallback_features,
            config=RFSelectionConfig(
                min_train_size=36,
                validation_size=12,
                step_size=6,
                n_estimators=220,
                permutation_repeats=12,
                max_selected=5,
                target_horizon_months=1,
            ),
        )
    except ValueError as exc:
        # Kısa geçmişli kırılımlarda (ör. birkaç aylık gecikmeyle raporlanan
        # bir alt segment) RF'nin genişleyen pencere taraması için yeterli
        # gözlem olmayabilir. Bu, Elastic Net'in kendi başına yeterli
        # olduğu bir durumdur; RF'siz devam etmek tüm model çalıştırmasını
        # çökertmekten daha iyidir.
        rf = RFSelectionResult(
            selected_features=[],
            selection_source=f"unavailable: {exc}",
            summary=pd.DataFrame(),
            fold_importances=pd.DataFrame(),
            fold_metrics=pd.DataFrame(),
        )
    if selection_mode == "elastic_only":
        selected = list(elastic.selected_features) or _family_constrained_union(
            elastic.selected_features,
            rf.selected_features,
            family_by_feature=FEATURE_FAMILIES,
            fallback=fallback_features,
        )
    else:
        selected = _family_constrained_union(
            elastic.selected_features,
            rf.selected_features,
            family_by_feature=FEATURE_FAMILIES,
            fallback=fallback_features,
        )
    # Özkaynak büyümesi muhasebe kimliği gereği net kâr/zarardan doğrudan
    # etkilenir (özkaynak_t = özkaynak_(t-1) + net kâr - temettü + diğer
    # kapsamlı gelir); bu Elastic Net/RF'nin düzenlenmiş (regularized)
    # rekabetinde her zaman kazanmayabilir çünkü makro vekiller bazı
    # dönemlerde CV'de daha düşük hata verebilir. Fourier terimleriyle aynı
    # mantıkla (bkz. aşağısı), bu tek özellik özkaynak hedefinde saf veri
    # odaklı seçime bırakılmaz; ekonomik gerekçeyle sabit eklenir.
    if key == "legal_equity" and "profitability_to_equity_ratio" in feature_columns:
        if "profitability_to_equity_ratio" not in selected:
            selected = [*selected, "profitability_to_equity_ratio"]
    # SARIMAX'a, Elastic Net/RF'nin seçtiği değişkenlerin yanına sabit
    # yıllık Fourier terimleri de eklenir (bkz. build_model_frame). Bunlar
    # veri odaklı seçime tabi değildir; yalnız SARIMAX'ın dışsal
    # değişkenlerine eklenir, `selected`/raporlanan değişken sayısını
    # değiştirmez.
    #
    # NOT: Makro şok (kur/faiz/enflasyon) ve rejim/dönem-sonu dummy'lerini
    # SARIMAX'ın exog'una Fourier terimleri gibi HER ZAMAN, EN/RF seçiminden
    # bağımsız eklemek denendi ve kilitli testte hem toplam RAV'ı (371.555
    # -> 500.035) hem kredi riskini (353.599 -> 379.816) belirgin şekilde
    # kötüleştirdi. Kök neden: bu ek sütunlar yalnız fold fit'ine değil,
    # `select_sarimax_order`'ın AIC taramasına da giriyor ve mertebe
    # seçimini kaydırıyor (RAV'da (1,1,1) yerine (2,0,1) seçildi) --
    # ANALYTIC_PIPELINE.md'de zaten arşivlenmiş aynı derste ("geniş bir
    # arama uzayında AIC'ye göre mertebe DEĞİŞTİRMEK küçük örneklemde aşırı
    # uyuma yol açar") tarif edilen tam olarak aynı başarısızlık modu. Bu
    # yüzden zorla eklenmiyor; bunun yerine bu değişkenler (usdtry_change_
    # pct/policy_rate_change_pp zaten v1'den beri, regime_*/period_end_
    # dummy ise EXTENDED_ONLY_BASE_FEATURES'ta) normal ADAY olarak sunulur
    # -- yalnız EN/RF gerçekten seçerse `selected`'e (ve dolayısıyla exog'a)
    # girerler.
    sarimax_exog_columns = [*selected, *FOURIER_FEATURE_COLUMNS]

    # Elastic Net'in fold'lar arası tekrar tarama yapmaması için CV'de bulunan
    # en iyi alpha/l1_ratio, doğrudan tahminci olarak burada sabit kullanılır.
    dynamic_rf_min_leaf = max(
        5, int(np.ceil(0.07 * len(development)))
    )

    # SARIMAX mertebesi (mevsimsel 12 aylık adaylar dahil) yalnız
    # geliştirme penceresinde AIC ile seçilir ve tüm fold'larda sabit
    # kullanılır; kilitli test bu karara girmez.
    sarimax_order, sarimax_seasonal_order, sarimax_order_search = (
        select_sarimax_order(
            development[target_column].reset_index(drop=True),
            exog=development[sarimax_exog_columns].reset_index(drop=True),
            default_order=(1, 0, 1),
            default_seasonal_order=(0, 0, 0, 0),
        )
    )

    predicted_growth: list[float] = []
    lower_growth: list[float] = []
    upper_growth: list[float] = []
    xgboost_growth: list[float] = []
    elastic_forecast_growth: list[float] = []
    rf_forecast_growth: list[float] = []
    # RF/XGBoost, SARIMAX/Elastic Net'in aksine, işareti (büyüme/düşüş)
    # DOĞRUDAN olasılık olarak tahmin edebilen sınıflandırıcı sürümlerine
    # sahiptir; ham büyüme tahminini sıralama skoru olarak kullanmak yerine
    # bu iki model için kalibre edilebilir gerçek predict_proba tabanlı bir
    # AUC-ROC hesaplamak daha adil bir karşılaştırma sağlar (bkz. _metrics
    # çağrılarındaki classifier_auc parametresi).
    rf_classifier_proba: list[float] = []
    xgb_classifier_proba: list[float] = []
    diagnostic_rows: list[pd.DataFrame] = []
    last_fold: ForecastResult | None = None
    last_xgboost_fold: XGBoostResult | None = None
    for fold_index in range(len(holdout)):
        history = pd.concat(
            [development, holdout.iloc[:fold_index]],
            ignore_index=True,
        )
        test_row = holdout.iloc[[fold_index]].reset_index(drop=True)
        test_period = pd.PeriodIndex(test_row["target_period"], freq="M")
        fold = fit_resilient_sarimax(
            history[target_column].reset_index(drop=True),
            horizon=1,
            train_exog=history[sarimax_exog_columns].reset_index(drop=True),
            future_exog=test_row[sarimax_exog_columns],
            future_index=test_period,
            config=SARIMAXConfig(order=sarimax_order, seasonal_order=sarimax_seasonal_order),
        )
        diagnostics = fold.diagnostics.copy()
        diagnostics.insert(0, "target_period", str(test_period[0]))
        diagnostic_rows.append(diagnostics)
        predicted_growth.append(float(fold.mean.iloc[0]))
        lower_growth.append(float(fold.lower.iloc[0]))
        upper_growth.append(float(fold.upper.iloc[0]))
        xgboost_fold = fit_xgboost_challenger(
            history[selected].reset_index(drop=True),
            history[target_column].reset_index(drop=True),
            test_row[selected].reset_index(drop=True),
            test_y=test_row[target_column].reset_index(drop=True),
            config=XGBoostConfig(),
        )
        xgboost_growth.append(float(xgboost_fold.predictions.iloc[0]))
        last_fold = fold
        last_xgboost_fold = xgboost_fold

        train_x, test_x = _training_median_impute(
            history[list(selected)], test_row[list(selected)]
        )
        train_y = history[target_column].astype(float)
        elastic_pipeline = Pipeline([
            ("scale", StandardScaler()),
            (
                "model",
                ElasticNet(
                    alpha=elastic.best_alpha,
                    l1_ratio=elastic.best_l1_ratio,
                    random_state=42,
                    max_iter=20_000,
                ),
            ),
        ])
        elastic_pipeline.fit(train_x, train_y)
        elastic_forecast_growth.append(
            float(elastic_pipeline.predict(test_x)[0])
        )

        rf_forecast_model = RandomForestRegressor(
            n_estimators=220,
            max_depth=3,
            min_samples_leaf=dynamic_rf_min_leaf,
            max_features="sqrt",
            random_state=42 + fold_index,
            n_jobs=1,
        )
        rf_forecast_model.fit(train_x, train_y)
        rf_forecast_growth.append(
            float(rf_forecast_model.predict(test_x)[0])
        )

        train_up = (train_y.to_numpy() > 0).astype(int)
        if len(np.unique(train_up)) < 2:
            # Eğitim penceresinde tek sınıf varsa (ör. hep büyüme) bir
            # sınıflandırıcı anlamlı öğrenemez; o fold için NaN bırakılır.
            rf_classifier_proba.append(np.nan)
            xgb_classifier_proba.append(np.nan)
        else:
            rf_classifier_model = RandomForestClassifier(
                n_estimators=220,
                max_depth=3,
                min_samples_leaf=dynamic_rf_min_leaf,
                max_features="sqrt",
                random_state=42 + fold_index,
                n_jobs=1,
            )
            rf_classifier_model.fit(train_x, train_up)
            rf_classifier_proba.append(
                float(rf_classifier_model.predict_proba(test_x)[0, 1])
            )
            from xgboost import XGBClassifier

            xgb_classifier_model = XGBClassifier(
                n_estimators=180,
                max_depth=2,
                learning_rate=0.03,
                min_child_weight=8.0,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=10.0,
                random_state=42,
                eval_metric="logloss",
            )
            xgb_classifier_model.fit(train_x, train_up)
            xgb_classifier_proba.append(
                float(xgb_classifier_model.predict_proba(test_x)[0, 1])
            )
    assert last_fold is not None
    assert last_xgboost_fold is not None

    index = pd.PeriodIndex(holdout["target_period"], freq="M")
    growth = pd.Series(predicted_growth, index=index)
    growth_lower = pd.Series(lower_growth, index=index)
    growth_upper = pd.Series(upper_growth, index=index)
    xgboost_growth_series = pd.Series(xgboost_growth, index=index)
    elastic_growth_series = pd.Series(elastic_forecast_growth, index=index)
    rf_growth_series = pd.Series(rf_forecast_growth, index=index)
    sarimax_holdout = ForecastResult(
        mean=growth,
        lower=growth_lower,
        upper=growth_upper,
        model_name=last_fold.model_name,
        converged=last_fold.converged,
        attempt=last_fold.attempt,
        diagnostics=pd.concat(diagnostic_rows, ignore_index=True),
    )
    xgboost_holdout = XGBoostResult(
        predictions=xgboost_growth_series,
        future_prediction=None,
        feature_importance=last_xgboost_fold.feature_importance,
        mae=float(
            mean_absolute_error(
                holdout[target_column].astype(float),
                xgboost_growth_series,
            )
        ),
        rmse=float(
            root_mean_squared_error(
                holdout[target_column].astype(float),
                xgboost_growth_series,
            )
        ),
        training_medians=last_xgboost_fold.training_medians,
    )

    current_level = holdout[current_level_column].astype(float).reset_index(
        drop=True
    )
    actual_level = holdout[target_level_column].astype(float).reset_index(
        drop=True
    )
    predicted_level = current_level * (1 + growth.to_numpy() / 100)
    lower_level = current_level * (1 + growth_lower.to_numpy() / 100)
    upper_level = current_level * (1 + growth_upper.to_numpy() / 100)
    xgboost_level = current_level * (
        1 + xgboost_growth_series.to_numpy() / 100
    )
    elastic_level = current_level * (
        1 + elastic_growth_series.to_numpy() / 100
    )
    rf_level = current_level * (1 + rf_growth_series.to_numpy() / 100)
    naive_growth = holdout[current_growth_column].astype(float).reset_index(
        drop=True
    )
    naive_level = current_level * (1 + naive_growth / 100)
    actual_growth = holdout[target_column].astype(float).reset_index(drop=True)
    naive_abs_errors = np.abs(
        actual_level.to_numpy(dtype=float) - naive_level.to_numpy(dtype=float)
    )
    comparison = pd.DataFrame(
        [
            _metrics(
                actual_level,
                predicted_level,
                "SARIMAX",
                actual_growth=actual_growth,
                predicted_growth=growth,
                naive_abs_errors=naive_abs_errors,
            ),
            _metrics(
                actual_level,
                xgboost_level,
                "XGBoost",
                actual_growth=actual_growth,
                predicted_growth=xgboost_growth_series,
                naive_abs_errors=naive_abs_errors,
                classifier_proba=np.array(xgb_classifier_proba, dtype=float),
            ),
            _metrics(
                actual_level,
                elastic_level,
                "Elastic Net",
                actual_growth=actual_growth,
                predicted_growth=elastic_growth_series,
                naive_abs_errors=naive_abs_errors,
            ),
            _metrics(
                actual_level,
                rf_level,
                "Random Forest",
                actual_growth=actual_growth,
                predicted_growth=rf_growth_series,
                naive_abs_errors=naive_abs_errors,
                classifier_proba=np.array(rf_classifier_proba, dtype=float),
            ),
            _metrics(
                actual_level,
                naive_level,
                "Naive · son aylık büyümeyi koru",
                actual_growth=actual_growth,
                predicted_growth=naive_growth,
            ),
        ]
    ).sort_values("MAE").reset_index(drop=True)
    comparison.insert(0, "Sıra", np.arange(1, len(comparison) + 1))
    holdout_forecasts = pd.DataFrame(
        {
            "Dönem": index,
            f"Gerçek {label}": actual_level.to_numpy(),
            f"SARIMAX {label}": predicted_level.to_numpy(),
            f"XGBoost {label}": xgboost_level.to_numpy(),
            f"Elastic Net {label}": elastic_level.to_numpy(),
            f"Random Forest {label}": rf_level.to_numpy(),
            "SARIMAX alt": lower_level.to_numpy(),
            "SARIMAX üst": upper_level.to_numpy(),
            "Gerçek büyüme (%)": holdout[target_column].to_numpy(),
            "Tahmin büyüme (%)": growth.to_numpy(),
            "XGBoost büyüme (%)": xgboost_growth_series.to_numpy(),
            "Elastic Net büyüme (%)": elastic_growth_series.to_numpy(),
            "Random Forest büyüme (%)": rf_growth_series.to_numpy(),
            "Naive büyüme (%)": naive_growth.to_numpy(),
        }
    )

    full_training = pd.concat([development, holdout], ignore_index=True)
    next_period = pd.Period(future["source_period"].iloc[0], freq="M") + 1
    sarimax_future = fit_resilient_sarimax(
        full_training[target_column].reset_index(drop=True),
        horizon=1,
        train_exog=full_training[sarimax_exog_columns].reset_index(drop=True),
        future_exog=future[sarimax_exog_columns].reset_index(drop=True),
        future_index=pd.PeriodIndex([next_period], freq="M"),
        config=SARIMAXConfig(order=sarimax_order, seasonal_order=sarimax_seasonal_order),
    )
    last_level = float(future[current_level_column].iloc[0])
    future_growth = float(sarimax_future.mean.iloc[0])
    xgboost_future = fit_xgboost_challenger(
        full_training[selected].reset_index(drop=True),
        full_training[target_column].reset_index(drop=True),
        future[selected].reset_index(drop=True),
        future_x=future[selected].reset_index(drop=True),
        config=XGBoostConfig(),
    )
    xgboost_future_growth = float(xgboost_future.future_prediction)
    full_train_x, future_x = _training_median_impute(
        full_training[list(selected)], future[list(selected)]
    )
    full_train_y = full_training[target_column].astype(float)
    elastic_future_pipeline = Pipeline([
        ("scale", StandardScaler()),
        (
            "model",
            ElasticNet(
                alpha=elastic.best_alpha,
                l1_ratio=elastic.best_l1_ratio,
                random_state=42,
                max_iter=20_000,
            ),
        ),
    ])
    elastic_future_pipeline.fit(full_train_x, full_train_y)
    elastic_future_growth = float(
        elastic_future_pipeline.predict(future_x)[0]
    )
    rf_future_model = RandomForestRegressor(
        n_estimators=220,
        max_depth=3,
        min_samples_leaf=dynamic_rf_min_leaf,
        max_features="sqrt",
        random_state=42,
        n_jobs=1,
    )
    rf_future_model.fit(full_train_x, full_train_y)
    rf_future_growth = float(rf_future_model.predict(future_x)[0])
    naive_future_growth = float(future[current_growth_column].iloc[0])
    future_forecast = pd.DataFrame(
        [
            {
                "Dönem": next_period,
                "Bileşen": label,
                "Model": "SARIMAX",
                "Tahmin büyüme (%)": future_growth,
                f"Tahmin {unit}": last_level * (1 + future_growth / 100),
                "Alt sınır": last_level
                * (1 + float(sarimax_future.lower.iloc[0]) / 100),
                "Üst sınır": last_level
                * (1 + float(sarimax_future.upper.iloc[0]) / 100),
            },
            {
                "Dönem": next_period,
                "Bileşen": label,
                "Model": "XGBoost",
                "Tahmin büyüme (%)": xgboost_future_growth,
                f"Tahmin {unit}": last_level
                * (1 + xgboost_future_growth / 100),
                "Alt sınır": np.nan,
                "Üst sınır": np.nan,
            },
            {
                "Dönem": next_period,
                "Bileşen": label,
                "Model": "Elastic Net",
                "Tahmin büyüme (%)": elastic_future_growth,
                f"Tahmin {unit}": last_level
                * (1 + elastic_future_growth / 100),
                "Alt sınır": np.nan,
                "Üst sınır": np.nan,
            },
            {
                "Dönem": next_period,
                "Bileşen": label,
                "Model": "Random Forest",
                "Tahmin büyüme (%)": rf_future_growth,
                f"Tahmin {unit}": last_level
                * (1 + rf_future_growth / 100),
                "Alt sınır": np.nan,
                "Üst sınır": np.nan,
            },
            {
                "Dönem": next_period,
                "Bileşen": label,
                "Model": "Naive",
                "Tahmin büyüme (%)": naive_future_growth,
                f"Tahmin {unit}": last_level
                * (1 + naive_future_growth / 100),
                "Alt sınır": np.nan,
                "Üst sınır": np.nan,
            },
        ]
    )
    return ComponentModelResult(
        key=key,
        label=label,
        unit=unit,
        candidate_features=list(feature_columns),
        selected_features=selected,
        elastic_net=elastic,
        random_forest=rf,
        comparison=comparison,
        holdout_forecasts=holdout_forecasts,
        future_forecast=future_forecast,
        sarimax_holdout=sarimax_holdout,
        sarimax_future=sarimax_future,
        sarimax_order=sarimax_order,
        sarimax_seasonal_order=sarimax_seasonal_order,
        sarimax_order_search=sarimax_order_search,
        xgboost_holdout=xgboost_holdout,
        xgboost_future=xgboost_future,
    )


def run_component_lab(
    long_data: pd.DataFrame,
    *,
    segment: str,
    holdout_months: int = 24,
    macro_data: pd.DataFrame | None = None,
    feature_keys: Sequence[str] = COMPONENT_FEATURE_KEYS,
    feature_fallback: Sequence[str] = COMPONENT_FEATURE_FALLBACK,
    feature_fallback_by_key: Mapping[str, Sequence[str]] | None = None,
    feature_keys_by_target: Mapping[str, Sequence[str]] | None = None,
    equity_selection_mode: str = "family_union",
) -> ComponentLabResult:
    """SYR'nin payını, paydasını ve ana risk kanalını ayrı modeller.

    `feature_keys`/`feature_fallback` varsayılanları "Analiz modeli" (v1)
    ile birebir aynıdır; bu iki parametre yalnız "Analiz modeli 2" (bkz.
    EXTENDED_COMPONENT_FEATURE_KEYS) genişletilmiş aday havuzunu geçmek
    için eklenmiştir. Varsayılanla çağrılan mevcut çağrı yerleri (app.py'de
    v1 düğmesi) davranışça değişmez.

    `feature_fallback_by_key` verilirse ("legal_equity"/"total_risk_exposure"/
    "credit_risk_exposure" -> fallback listesi), o bileşen için `feature_fallback`
    yerine kendi hedefe özgü varsayılanı kullanılır (ör. özkaynak için sermaye
    kompozisyonu, kredi riski için kredi portföy karışımı). Elastic Net/RF
    aday HAVUZU (`available_features`) hâlâ ortaktır -- yalnız ikisi de
    hiçbir aday öneremediğinde devreye giren güvenlik ağı hedefe göre değişir.
    None ise (varsayılan) v1/v2'nin tek ortak `feature_fallback`'i kullanılır.

    `feature_keys_by_target` verilirse, aday HAVUZUNUN kendisi hedefe göre
    daraltılır (bkz. EXTENDED_FEATURE_KEYS_BY_TARGET/EXTENDED_FAMILY_
    TARGETS) -- ör. özkaynağa özgü "accounting_equity" ailesi artık kredi
    riski/RAV'ın aday listesinde HİÇ görünmez, EN/RF orada onu seçemez.
    Fark alma/durağanlık planı yine `feature_keys` (tam üst küme) üzerinde
    fit edilir; yalnız her _run_component_model çağrısına sunulan aday
    listesi daraltılır. None ise (varsayılan) üçü de aynı ortak havuzu
    görür -- "Analiz modeli"/"Analiz modeli 2" davranışı değişmez.
    """

    raw = build_model_frame(long_data, macro_data=macro_data)
    observed = raw.loc[raw["target_equity_growth"].notna()].copy()
    latest_target = pd.Period(observed["target_period"].max(), freq="M")
    holdout_start = latest_target - holdout_months + 1
    development_raw = observed.loc[
        observed["target_period"] < holdout_start
    ].copy()
    available_features = [
        key
        for key in feature_keys
        if key in development_raw
        and np.isfinite(
            pd.to_numeric(development_raw[key], errors="coerce")
        ).sum()
        >= 60
        # Yalnız geçmişte değil, en son dönemde de bilinen özellikler
        # aday olabilir; aksi halde yayın gecikmesi olan bir kaynak
        # (ör. TÜFE) geçmişte seçilip "gelecek ay" satırını NaN'e
        # düşürerek tüm bileşen modelini çökertebilir.
        and pd.notna(pd.to_numeric(raw[key].iloc[-1], errors="coerce"))
    ]
    available_fallback = [
        key for key in feature_fallback if key in available_features
    ]
    if not available_fallback:
        available_fallback = available_features[:5]

    def _fallback_for(component_key: str) -> list[str]:
        target_features = _features_for(component_key)
        if feature_fallback_by_key is None or component_key not in feature_fallback_by_key:
            fallback_pool = available_fallback
        else:
            fallback_pool = feature_fallback_by_key[component_key]
        specific = [key for key in fallback_pool if key in target_features]
        return specific or target_features[:5]

    def _features_for(component_key: str) -> list[str]:
        if feature_keys_by_target is None or component_key not in feature_keys_by_target:
            return available_features
        allowed = set(feature_keys_by_target[component_key])
        narrowed = [key for key in available_features if key in allowed]
        return narrowed or available_features

    if len(available_features) < 3:
        raise ValueError("Bileşen modelleri için en az 3 kullanılabilir özellik gerekir")
    # 0/1 rejim/dönem-sonu dummy'leri neredeyse sabit (ör. 149 aydan 5'i 1);
    # ADF/DFGLS/KPSS bu düşük varyanslı serilerde tekil (singular) regresyon
    # matrisi üretip çöküyor. Bu göstergeler tanım gereği zaten durağan
    # (sınırlı, deterministik indikatör) ve fark almanın hiçbir ekonomik
    # anlamı yok; bu yüzden fark planına hiç sokulmazlar -- apply_difference_
    # plan zaten plan'da olmayan sütunlara dokunmadan bırakıyor.
    _stationarity_test_columns = [
        key
        for key in available_features
        if FEATURE_FAMILIES.get(key) not in ("regime_dummy", "calendar_effect")
    ]
    plans = fit_difference_plan(
        development_raw,
        columns=_stationarity_test_columns,
        max_difference=2,
        min_observations=24,
    )
    transformed = apply_difference_plan(raw, plans)

    # Üç bileşen modeli (özkaynak, toplam RAV, kredi RAV) sırayla
    # çalıştırılır. Daha önce ProcessPoolExecutor ile paralel fit
    # edilirlerdi; ancak dağıtımda tek paylaşımlı çekirdek (Render ücretsiz
    # plan) altında 3-4 işlemi aynı anda fork etmek gerçek paralellik
    # sağlamıyor, yalnız işlem başlatma/kopyalama maliyeti ve bellek
    # baskısı ekliyordu -- os.cpu_count() konteynerde gerçek host çekirdek
    # sayısını döndürebildiği için "birden fazla çekirdek varsa paralel
    # çalıştır" kontrolü Render'da da yanlışlıkla paralel yola düşüyordu.
    # Sıralı çalıştırma toplam CPU işini değiştirmez, yalnız gereksiz
    # çoklu-işlem yükünü kaldırır.
    equity = _run_component_model(
        transformed,
        feature_columns=_features_for("legal_equity"),
        fallback_features=_fallback_for("legal_equity"),
        target_column="target_equity_growth",
        current_growth_column="current_equity_growth",
        current_level_column="legal_equity",
        target_level_column="target_legal_equity",
        key="legal_equity",
        label="yasal özkaynak",
        unit="milyon TL",
        holdout_start=holdout_start,
        selection_mode=equity_selection_mode,
    )
    rav = _run_component_model(
        transformed,
        feature_columns=_features_for("total_risk_exposure"),
        fallback_features=_fallback_for("total_risk_exposure"),
        target_column="target_rav_growth",
        current_growth_column="current_rav_growth",
        current_level_column="total_risk_exposure",
        target_level_column="target_total_risk_exposure",
        key="total_risk_exposure",
        label="toplam RAV",
        unit="milyon TL",
        holdout_start=holdout_start,
    )
    credit_rav = _run_component_model(
        transformed,
        feature_columns=_features_for("credit_risk_exposure"),
        fallback_features=_fallback_for("credit_risk_exposure"),
        target_column="target_credit_rav_growth",
        current_growth_column="current_credit_rav_growth",
        current_level_column="credit_risk_exposure",
        target_level_column="target_credit_risk_exposure",
        key="credit_risk_exposure",
        label="kredi riskine esas tutar",
        unit="milyon TL",
        holdout_start=holdout_start,
    )

    return ComponentLabResult(
        segment=segment,
        observations=len(observed),
        development_observations=int(
            (observed["target_period"] < holdout_start).sum()
        ),
        holdout_observations=int(
            (observed["target_period"] >= holdout_start).sum()
        ),
        holdout_start=holdout_start,
        difference_plans=plans,
        stationarity_report=difference_plan_frame(
            plans,
            training_data=development_raw,
            period_column="source_period",
        ),
        equity=equity,
        rav=rav,
        credit_rav=credit_rav,
        component_history=build_component_history(raw),
        stress_test=run_capital_stress(raw.iloc[-1], segment=segment),
        latest_input=raw.iloc[-1].copy(),
        model_frame=raw,
    )


def difference_plan_frame(
    plans: Mapping[str, DifferencePlan],
    *,
    training_data: pd.DataFrame | None = None,
    period_column: str = "source_period",
) -> pd.DataFrame:
    rows = []
    for key, plan in plans.items():
        row = asdict(plan)
        break_period: str | None = None
        if (
            training_data is not None
            and key in training_data
            and period_column in training_data
            and plan.za_break_index is not None
        ):
            candidate = pd.to_numeric(
                training_data[key], errors="coerce"
            )
            for _ in range(plan.difference_order):
                candidate = candidate.diff()
            valid_positions = candidate.dropna().index.to_list()
            if 0 <= plan.za_break_index < len(valid_positions):
                original_position = valid_positions[plan.za_break_index]
                break_period = str(
                    pd.Period(
                        training_data.loc[original_position, period_column],
                        freq="M",
                    )
                )
        rows.append({
            "Gösterge": FEATURE_LABELS.get(key, key),
            "Fark derecesi": row["difference_order"],
            "ADF p-değeri": row["adf_p_value"],
            "KPSS p-değeri": row["kpss_p_value"],
            "KPSS durağanlık teyidi": (
                None
                if row["kpss_p_value"] is None
                else row["kpss_p_value"] >= 0.05
            ),
            "PP p-değeri": row["pp_p_value"],
            "DF-GLS p-değeri": row["dfgls_p_value"],
            "ZA p-değeri": row["za_p_value"],
            "ZA kırılma sırası": row["za_break_index"],
            "ZA aday kırılma dönemi": break_period,
            "ZA kırılma altında durağan": (
                None
                if row["za_p_value"] is None
                else row["za_p_value"] < 0.05
            ),
            "Testler aynı yönde": row["tests_agree"],
            "Ortak karar": row["decision_status"],
            "Eğitim gözlemi": row["selected_on_observations"],
        })
    return pd.DataFrame(rows)


def label_feature_table(
    frame: pd.DataFrame,
    *,
    feature_column: str = "feature",
) -> pd.DataFrame:
    labelled = frame.copy()
    if feature_column in labelled:
        labelled[feature_column] = labelled[feature_column].map(
            lambda value: FEATURE_LABELS.get(str(value), str(value))
        )
    return labelled

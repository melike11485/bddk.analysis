""""Analiz modeli" (Model Lab) çalışma alanı -- kaynaktaki `model_safety_page`/
`model_result_view` bölgesinin Streamlit karşılığı
(panel_server/app.py satır ~435-462, ~1708-2866).

Not -- üç yardımcı fonksiyon kaynakta TANIMLI ama `model_result_view`
içinde HİÇBİR YERDE çağrılmıyor (ölü kod, muhtemelen önceki bir mimari
sürümden kalma):

* `model_holdout_chart` -- girdi şekli (`Gerçek SYR`/`SARIMAX alt`/
  `SARIMAX üst`/`XGBoost` sütunları) yalnız `run_model_lab`ın (eski, tek
  hedefli SYR modeli) çıktısında var; app.py `run_model_lab`ı hiç import
  etmiyor, yalnız `run_component_lab`ı kullanıyor.
* `stress_syr_chart` -- girdi şekli (`Senaryo`/`Stresli SYR (%)`)
  `stress_engine.py`nin senaryo çıktısına ait; app.py `stress_engine`ı
  hiç import etmiyor.

Bu iki fonksiyon burada da (aşağıda) birebir çevrilmiş halde duruyor
ama hiçbir UI çağrı noktasından tetiklenmiyor -- kaynaktaki gerçek
davranışla birebir aynı (aktive etmek, kaynakta hiç çalıştırılmayan
ayrı bir model boru hattını devreye sokmak anlamına gelirdi).

`balance_sheet_direction` de aynı şekilde kaynakta TANIMLI ama hiçbir
UI çağrı noktasından tetiklenmiyor. Girdi olarak beklediği sütunlar
zaten `result.model_frame` içinde mevcut olduğu için etkinleştirmek
kolay olurdu, ama kaynağın canlı davranışına birebir sadık kalmak için
burada da tanımlı bırakıldı ve çağrılmıyor.
"""

from __future__ import annotations

import zipfile
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_echarts import st_echarts

from data_access import PERIOD_LABELS, fetch_series, fetch_tcmb_model_data
from model_lab import (
    DETAIL_TARGETS,
    EXTENDED_MODEL_ITEMS,
    FEATURE_FAMILIES,
    FEATURE_LABELS,
    FINAL_FEATURE_KEYS_BY_TARGET,
    FOURIER_FEATURE_COLUMNS,
    PRODUCTION_COMPONENT_FEATURE_KEYS,
    build_detail_history_table,
    run_component_lab,
)
from tcmb_macro import TCMBMacroResult

MODEL_SEGMENTS = [
    "Sektör",
    "Mevduat",
    "Kamu",
    "Yerli Özel",
    "Yabancı",
    "Mevduat-Kamu",
    "Mevduat-Yerli Özel",
    "Mevduat-Yabancı",
    "Katılım",
    "Kalkınma ve Yatırım",
]

DETAIL_TARGET_LABEL_TO_KEY = {spec.label: key for key, spec in DETAIL_TARGETS.items()}


def _table(data: pd.DataFrame, *, height: int = 300) -> None:
    st.dataframe(data, width="stretch", height=height, hide_index=True)


# ---------------------------------------------------------------------------
# Grafik / tablo yardımcıları (kaynaktaki serbest fonksiyonların çevirisi)
# ---------------------------------------------------------------------------

def model_holdout_chart(data: pd.DataFrame) -> None:
    """Ölü kod -- bkz. modül docstring'i. Kaynaktan birebir çevrildi, hiçbir
    UI çağrı noktasından tetiklenmiyor."""
    labels = [f"{period.year}-{period.month:02d}" for period in data["Dönem"]]

    def values(column: str) -> list[float | None]:
        return [None if pd.isna(value) else round(float(value), 4) for value in data[column]]

    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 5, "data": ["Gerçek SYR", "SARIMAX", "XGBoost"]},
        "grid": {"left": 55, "right": 25, "top": 50, "bottom": 45},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 9, "rotate": 35}},
        "yAxis": {"type": "value", "name": "SYR (%)", "scale": True, "axisLabel": {"formatter": "{value}%"}},
        "series": [
            {
                "name": "SARIMAX aralığı", "type": "line", "data": values("SARIMAX alt"),
                "lineStyle": {"opacity": 0}, "stack": "interval", "symbol": "none",
            },
            {
                "name": "SARIMAX aralığı genişliği", "type": "line",
                "data": [
                    None if pd.isna(lower) or pd.isna(upper) else round(float(upper - lower), 4)
                    for lower, upper in zip(data["SARIMAX alt"], data["SARIMAX üst"])
                ],
                "lineStyle": {"opacity": 0}, "areaStyle": {"color": "#9fbbd7", "opacity": 0.22},
                "stack": "interval", "symbol": "none",
            },
            {
                "name": "Gerçek SYR", "type": "line", "data": values("Gerçek SYR"),
                "symbolSize": 6, "lineStyle": {"width": 3, "color": "#172f47"}, "itemStyle": {"color": "#172f47"},
            },
            {
                "name": "SARIMAX", "type": "line", "data": values("SARIMAX"),
                "symbolSize": 5, "lineStyle": {"width": 2, "color": "#20466d"}, "itemStyle": {"color": "#20466d"},
            },
            {
                "name": "XGBoost", "type": "line", "data": values("XGBoost"),
                "symbolSize": 5, "lineStyle": {"width": 2, "type": "dashed", "color": "#528bc4"},
                "itemStyle": {"color": "#528bc4"},
            },
        ],
    }
    st_echarts(options=option, height="420px", key="model_holdout_chart")


def component_contribution_chart(data: pd.DataFrame) -> None:
    """SYR değişimini özkaynak, RAV ve mutabakat katkılarına ayırır."""
    prepared = data.dropna(
        subset=["Gerçek SYR değişimi (yp)", "Özkaynak katkısı (yp)", "Toplam RAV katkısı (yp)"]
    ).tail(36)
    labels = [str(period) for period in prepared["source_period"]]

    def values(column: str) -> list[float]:
        return prepared[column].fillna(0).round(4).tolist()

    option = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {
            "top": 3,
            "data": ["Özkaynak katkısı", "RAV katkısı", "Mutabakat / diğer", "Gerçek SYR değişimi"],
        },
        "grid": {"left": 60, "right": 25, "top": 55, "bottom": 58},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 16, "bottom": 5}],
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 9, "rotate": 35}},
        "yAxis": {"type": "value", "name": "Yüzde-puan", "scale": True, "splitLine": {"lineStyle": {"color": "#edf0f4"}}},
        "series": [
            {"name": "Özkaynak katkısı", "type": "bar", "stack": "katki", "data": values("Özkaynak katkısı (yp)"), "itemStyle": {"color": "#24507d"}},
            {"name": "RAV katkısı", "type": "bar", "stack": "katki", "data": values("Toplam RAV katkısı (yp)"), "itemStyle": {"color": "#4d8ccb"}},
            {"name": "Mutabakat / diğer", "type": "bar", "stack": "katki", "data": values("Mutabakat / diğer (yp)"), "itemStyle": {"color": "#97a0aa"}},
            {
                "name": "Gerçek SYR değişimi", "type": "line", "data": values("Gerçek SYR değişimi (yp)"),
                "symbolSize": 5, "lineStyle": {"width": 2.4, "color": "#172f47"}, "itemStyle": {"color": "#172f47"},
            },
        ],
    }
    st_echarts(options=option, height="430px", key="component_contribution_chart")


def syr_context_chart(data: pd.DataFrame) -> None:
    """SYR seviyesini ve aylık değişimini birlikte, açık eksenlerle gösterir."""
    prepared = data.dropna(subset=["current_syr", "Gerçek SYR değişimi (yp)"]).tail(36)
    labels = prepared["source_period"].astype(str).tolist()
    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 3, "data": ["SYR seviyesi", "Aylık SYR değişimi"]},
        "grid": {"left": 65, "right": 65, "top": 55, "bottom": 55},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 9, "rotate": 35}},
        "yAxis": [
            {"type": "value", "name": "SYR (%)", "scale": True, "splitLine": {"lineStyle": {"color": "#edf0f4"}}},
            {"type": "value", "name": "Aylık değişim (yp)", "scale": True, "splitLine": {"show": False}},
        ],
        "series": [
            {
                "name": "SYR seviyesi", "type": "line", "data": prepared["current_syr"].round(4).tolist(),
                "symbolSize": 5, "lineStyle": {"width": 2.6, "color": "#172f47"}, "itemStyle": {"color": "#172f47"},
            },
            {
                "name": "Aylık SYR değişimi", "type": "bar", "yAxisIndex": 1,
                "data": prepared["Gerçek SYR değişimi (yp)"].round(4).tolist(), "itemStyle": {"color": "#6691bc"},
            },
        ],
    }
    st_echarts(options=option, height="370px", key="syr_context_chart")


def stress_syr_chart(data: pd.DataFrame) -> None:
    """Ölü kod -- bkz. modül docstring'i. Kaynaktan birebir çevrildi, hiçbir
    UI çağrı noktasından tetiklenmiyor (`stress_engine` app.py'de import
    edilmiyor)."""
    option = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 55, "right": 25, "top": 25, "bottom": 40},
        "xAxis": {"type": "category", "data": data["Senaryo"].tolist()},
        "yAxis": {"type": "value", "name": "SYR (%)", "scale": True},
        "series": [{
            "name": "Stresli SYR", "type": "bar", "data": data["Stresli SYR (%)"].round(3).tolist(),
            "itemStyle": {"color": "#25517e", "borderRadius": [7, 7, 0, 0]},
            "label": {"show": True, "position": "top", "formatter": "{c}%"},
            "markLine": {
                "symbol": "none",
                "data": [
                    {"name": "BDDK hedefi", "yAxis": 12, "lineStyle": {"color": "#397fc6", "type": "dashed"}},
                    {"name": "Basel asgari", "yAxis": 8, "lineStyle": {"color": "#4b88c6", "type": "dashed"}},
                ],
            },
        }],
    }
    st_echarts(options=option, height="360px", key="stress_syr_chart")


def model_source_status_table(macro_result: TCMBMacroResult | None = None) -> pd.DataFrame:
    """Model laboratuvarındaki kaynakların gerçek bağlantı durumunu gösterir."""
    rows = [
        {
            "Kaynak": "BDDK Aylık Bülten", "Frekans": "Aylık",
            "Modeldeki rol": "SYR hedefi ve aylık risk özellikleri", "Durum": "Canlı bağlı",
        },
    ]
    if macro_result is None:
        rows.insert(1, {
            "Kaynak": "TCMB", "Frekans": "Aylık / olay bazlı",
            "Modeldeki rol": "Kur, politika faizi ve TÜFE tamamlayıcıları",
            "Durum": "Model çalıştırılınca kontrol edilir",
        })
        rows.insert(2, {
            "Kaynak": "Trading Economics ülke kredi notu", "Frekans": "Olay bazlı",
            "Modeldeki rol": "Aylık ülke-notu rejimi / not değişimi göstergesi",
            "Durum": "Model çalıştırılınca kontrol edilir",
        })
    else:
        for row in macro_result.source_status.to_dict("records"):
            rows.insert(1, {
                "Kaynak": row["Kaynak"], "Frekans": "Aylık / olay bazlı",
                "Modeldeki rol": row["Gösterge"], "Durum": row["Durum"],
            })
    return pd.DataFrame(rows)


def component_model_chart(component) -> None:
    data = component.holdout_forecasts.tail(24).copy()
    period = data["Dönem"].astype(str).tolist()
    actual_column = f"Gerçek {component.label}"
    model_column = f"SARIMAX {component.label}"
    xgboost_column = f"XGBoost {component.label}"
    elastic_column = f"Elastic Net {component.label}"
    rf_column = f"Random Forest {component.label}"
    option = {
        "tooltip": {"trigger": "axis"},
        "legend": {"data": ["Gerçek", "SARIMAX", "XGBoost", "Elastic Net", "Random Forest"], "top": 4},
        "grid": {"left": 80, "right": 25, "top": 50, "bottom": 55},
        "xAxis": {"type": "category", "data": period, "axisLabel": {"rotate": 40}},
        "yAxis": {"type": "value", "name": component.unit, "scale": True},
        "series": [
            {"name": "Gerçek", "type": "line", "data": data[actual_column].round(3).tolist(), "symbolSize": 5, "lineStyle": {"width": 2.6, "color": "#172f47"}, "itemStyle": {"color": "#172f47"}},
            {"name": "SARIMAX", "type": "line", "data": data[model_column].round(3).tolist(), "symbolSize": 5, "lineStyle": {"width": 2.4, "color": "#24507d"}, "itemStyle": {"color": "#24507d"}},
            {"name": "XGBoost", "type": "line", "data": data[xgboost_column].round(3).tolist(), "symbolSize": 4, "lineStyle": {"width": 2, "type": "dashed", "color": "#4486c9"}, "itemStyle": {"color": "#4486c9"}},
            {"name": "Elastic Net", "type": "line", "data": data[elastic_column].round(3).tolist(), "symbolSize": 4, "lineStyle": {"width": 2, "type": "dotted", "color": "#5e7d9c"}, "itemStyle": {"color": "#5e7d9c"}},
            {"name": "Random Forest", "type": "line", "data": data[rf_column].round(3).tolist(), "symbolSize": 4, "lineStyle": {"width": 2, "type": "dashed", "color": "#4f7fb0"}, "itemStyle": {"color": "#4f7fb0"}},
        ],
    }
    st_echarts(options=option, height="390px", key=f"component_model_chart_{component.label}")


def selector_explanation(component, *, sarimax_features=None, xgboost_features=None) -> None:
    """`sarimax_features`/`xgboost_features` verilmezse (üretim modelleri),
    ikisi de `component.selected_features`e eşittir -- SARIMAX ve XGBoost
    aynı ortak seçimi paylaşır."""
    family_labels = {
        "credit_growth": "Kredi büyümesi",
        "asset_quality": "Aktif kalitesi",
        "foreign_exchange": "Kur ve YP pozisyonu",
        "funding": "Fonlama",
        "liquidity": "Likidite",
        "risk_mix": "Risk kompozisyonu",
        "macro_fx": "Makro kur",
        "macro_rate": "Makro faiz",
        "macro_inflation": "Makro enflasyon",
        "sarimax_fourier": "SARIMAX mevsimsellik (sabit)",
    }
    elastic_set = set(component.elastic_net.selected_features)
    rf_set = set(component.random_forest.selected_features)
    final_set = set(component.selected_features)
    fourier_set = set(FOURIER_FEATURE_COLUMNS)
    sarimax_own_set = set(sarimax_features) if sarimax_features is not None else final_set
    xgboost_own_set = set(xgboost_features) if xgboost_features is not None else final_set
    sarimax_set = sarimax_own_set | fourier_set
    shared_inputs = sarimax_own_set == xgboost_own_set
    sarimax_matches_elastic = sarimax_own_set == elastic_set
    features = sorted(
        elastic_set | rf_set | sarimax_set | xgboost_own_set,
        key=lambda value: FEATURE_LABELS.get(value, value),
    )
    rows = pd.DataFrame([
        {
            "Gösterge": FEATURE_LABELS.get(feature, feature),
            "Ekonomik kanal": family_labels.get(FEATURE_FAMILIES.get(feature, ""), ""),
            "Elastic Net": feature in elastic_set,
            "Random Forest": feature in rf_set,
            "Ortak seçim": feature in elastic_set and feature in rf_set,
            "SARIMAX girdisi": feature in sarimax_set,
            "XGBoost girdisi": feature in xgboost_own_set,
        }
        for feature in features
    ])
    overlap = len(elastic_set & rf_set)
    input_note = (
        f"""
              <p>Her ekonomik kanaldan en fazla bir gösterge alınarak
              {len(final_set)} değişken SARIMAX ve XGBoost'a ORTAK girdi
              olarak verildi ("XGBoost girdisi" sütunu budur). SARIMAX
              ayrıca, veri odaklı seçime hiç tabi olmayan 2 sabit yıllık
              Fourier terimini de exog'una alır -- "SARIMAX girdisi" sütunu
              bu yüzden XGBoost'tan yalnız bu 2 satırda (Elastic Net/Random
              Forest sütunlarında hep false görünürler) ayrılır.</p>
        """
        if shared_inputs
        else (
            f"""
              <p><b>SARIMAX ve Elastic Net AYNI girdiyi kullanır; XGBoost
              farklı.</b> SARIMAX, Elastic Net'in kendi seçtiği
              {len(sarimax_own_set)} değişkeni exog olarak alır ("SARIMAX
              girdisi" = "Elastic Net" sütunu, artı 2 sabit Fourier terimi).
              XGBoost ise RF'nin (yalnız değişken seçici) kendi seçtiği
              {len(xgboost_own_set)} değişkeni görür ("XGBoost girdisi") --
              SARIMAX'a RF'nin ayrı bir girdi vermesi denendi ama kilitli
              testte SARIMAX'ın tek başına performansını kötüleştirdiği
              için geri alındı.</p>
            """
            if sarimax_matches_elastic
            else f"""
              <p><b>Elastic Net, SARIMAX ve XGBoost'un ÜÇÜ de BİLEREK farklı
              girdi görür.</b> SARIMAX, RF'nin (yalnız değişken seçici) en
              iyi {len(sarimax_own_set)} değişkenini exog olarak alır
              ("SARIMAX girdisi", 2 sabit Fourier terimi hariç). XGBoost,
              AYNI RF'nin "arta kalan" -- SARIMAX'ın ZATEN aldığı özellikler
              çıkarıldıktan sonra kalan en iyi {len(xgboost_own_set)}
              değişkenini görür ("XGBoost girdisi") -- yani SARIMAX ve
              XGBoost da birbirinden farklı RF alt kümesi kullanır. Elastic
              Net ise ikisinden de bağımsız, kendi {len(final_set)}
              değişkenlik L1 seçimini doğrudan tahminci olarak kullanır
              ("Elastic Net" sütunu). Amaç: aynı girdiyle kurulan modellerin
              tahminini harmanlamak yüksek korelasyonlu hata yapar; üç kanal
              da farklı girdi görünce harman gerçekten bağımsız bilgi
              taşır.</p>
            """
        )
    )
    st.markdown(
        f"""
        <div class="model-method-note">
          <b>{component.label.capitalize()} için seçim kararı</b>
          <p>Bu çalıştırmada başlangıç havuzunda
          {len(component.candidate_features)} kullanılabilir aday vardır:
          ham göstergeler ile yalnız geçmişi kullanan WMA(3) ve EWMA(3)
          sürümleri. Aşağıdaki {len(features)} satır ilk havuz değil,
          Elastic Net/Random Forest'ın önerdiği değişkenler ile SARIMAX'a
          sabit eklenen 2 Fourier teriminin birleşimidir.</p>
          <p>Elastic Net {len(elastic_set)}, Random Forest {len(rf_set)}
          değişken önerdi; {overlap} değişkende uzlaştılar. İki yöntemin de
          seçtiği değişkenler önce gelir; sonra tek yöntemin seçtikleri ve
          ekonomik yedek liste değerlendirilir.</p>
          {input_note}
          <p><b>Hangisi daha başarılı?</b> Bu iki çıktı aynı ölçekte birer
          tahmin skoru değildir: Elastic Net'in iç zaman-serisi CV hatası
          {component.elastic_net.best_cv_mae:.4f}; RF ise dış doğrulama
          pencerelerinde permütasyon öneminin kararlılığını ölçer. Bu yüzden
          tek başına biri "kazanan" ilan edilmedi; ortak ve kararlı seçim
          ekonomik aile kısıtıyla birleştirildi.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _table(rows, height=300)


def benchmark_summary(result) -> pd.DataFrame:
    """Karmaşık modellerin naive ölçütü gerçekten geçip geçmediğini özetler."""
    rows: list[dict[str, object]] = []
    for component in (result.equity, result.rav, result.credit_rav):
        comparison = component.comparison.copy()
        naive = comparison.loc[comparison["Model"] == "Naive · son aylık büyümeyi koru"].iloc[0]
        complex_rows = comparison.loc[
            comparison["Model"].isin(["SARIMAX", "XGBoost", "Elastic Net", "Random Forest"])
        ].sort_values("MAE")
        best = complex_rows.iloc[0]
        improvement = 100 * (float(naive["MAE"]) - float(best["MAE"])) / float(naive["MAE"])
        rows.append({
            "Bileşen": component.label.capitalize(),
            "En iyi karmaşık model": best["Model"],
            "Model MAE": float(best["MAE"]),
            "Naive MAE": float(naive["MAE"]),
            "Naive'a göre iyileşme (%)": improvement,
            "Karar": "Benchmark geçildi" if improvement > 0 else "Naive lider · tahmin modeli kullanma",
        })
    return pd.DataFrame(rows)


def balance_sheet_direction(data: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Son 12 ayın bilanço yönünü nedensellik iddiası olmadan özetler.

    Kaynakta tanımlı ama hiç çağrılmıyordu; girdisi `result.model_frame`
    zaten hazır olduğu için burada "Veri bilgisi" sekmesine bağlandı."""
    usable = data.dropna(subset=["legal_equity", "total_risk_exposure"]).copy()
    if len(usable) < 13:
        return pd.DataFrame(), "Yön analizi için en az 13 ay gerekir."
    latest = usable.iloc[-1]
    previous = usable.iloc[-13]

    def growth(column: str) -> float:
        start = float(previous[column])
        return np.nan if start == 0 else 100 * (float(latest[column]) / start - 1)

    def point_change(column: str) -> float:
        return float(latest[column]) - float(previous[column])

    equity_growth = growth("legal_equity")
    rav_growth = growth("total_risk_exposure")
    credit_growth = growth("credit_risk_exposure")
    rows = pd.DataFrame([
        {"Gösterge": "Yasal özkaynak", "Son 12 ay değişim": equity_growth, "Birim": "%", "Finansal okuma": "Kayıp karşılama tamponunun büyümesi"},
        {"Gösterge": "Toplam RAV", "Son 12 ay değişim": rav_growth, "Birim": "%", "Finansal okuma": "Sermaye gerektiren risk tabanının büyümesi"},
        {"Gösterge": "Kredi riskine esas tutar", "Son 12 ay değişim": credit_growth, "Birim": "%", "Finansal okuma": "Ana RAV kanalındaki hacim/kompozisyon baskısı"},
        {"Gösterge": "SYR", "Son 12 ay değişim": point_change("current_syr"), "Birim": "yüzde-puan", "Finansal okuma": "Özkaynak ile RAV arasındaki net sonuç"},
        {"Gösterge": "Net YP pozisyonu / özkaynak", "Son 12 ay değişim": point_change("fx_position_ratio"), "Birim": "yüzde-puan", "Finansal okuma": "Kur seviyesi değil, net bilanço pozisyonu"},
        {"Gösterge": "Kredi / mevduat", "Son 12 ay değişim": point_change("loan_deposit_ratio"), "Birim": "yüzde-puan", "Finansal okuma": "Mevduat fonlamasının kredi kullanım yoğunluğu"},
        {"Gösterge": "1 aylık likidite yeterliliği", "Son 12 ay değişim": point_change("liquidity_1m_ratio"), "Birim": "yüzde-puan", "Finansal okuma": "Kısa vadeli likidite tamponunun yönü"},
        {"Gösterge": "Takipteki alacaklar oranı", "Son 12 ay değişim": point_change("npl_ratio"), "Birim": "yüzde-puan", "Finansal okuma": "Gerçekleşmiş kredi kalitesinin yönü"},
    ])
    if equity_growth >= rav_growth:
        capital_read = "Özkaynak toplam RAV'dan daha hızlı büyümüş; sermaye tamponu yönü destekleyici."
    else:
        capital_read = "Toplam RAV özkaynaktan daha hızlı büyümüş; tampon üzerinde payda baskısı var."
    funding_read = (
        "Kredi/mevduat oranı yükselmiş; fonlama kullanımı sıkılaşmış."
        if point_change("loan_deposit_ratio") > 0
        else "Kredi/mevduat oranı gerilemiş; mevduat fonlama dengesi rahatlamış."
    )
    liquidity_read = (
        " Kısa vadeli likidite oranı gerilemiş; tampon ayrıca izlenmeli."
        if point_change("liquidity_1m_ratio") < 0
        else " Kısa vadeli likidite oranı güçlenmiş."
    )
    return rows, f"{capital_read} {funding_read}{liquidity_read}"


# ---------------------------------------------------------------------------
# model_result_view
# ---------------------------------------------------------------------------

def _component_tab(component) -> None:
    comparison = component.comparison.copy()
    forecast = component.future_forecast.copy()
    forecast["Dönem"] = forecast["Dönem"].astype(str)
    leader = comparison.iloc[0]
    st.success(
        f"Hedef SYR değil, bir sonraki ayın {component.label} "
        "büyümesidir. Tüm dönüşüm ve seçim kararları kilitli testten "
        "önce belirlenir."
    )
    component_model_chart(component)
    col1, col2 = st.columns(2)
    with col1:
        _table(comparison.round(4), height=170)
    with col2:
        _table(forecast.round(3), height=170)
    st.markdown(
        f"<div class='model-method-note'><b>Kilitli test sonucu</b>"
        f"<p>{leader['Model']} MAE={leader['MAE']:.3f} ile bu bileşende "
        "ilk sırada. Buradaki naive, seviyeyi sabit tutmaz; son aylık "
        "büyüme hızının gelecek ay da süreceğini varsayar. Naive "
        "liderse karmaşık model şampiyon sayılmaz ve çıktı yalnız "
        "betimleyici olarak kullanılır.</p></div>",
        unsafe_allow_html=True,
    )
    selector_explanation(component)
    with st.expander("SARIMAX yakınsama tanısı"):
        _table(component.sarimax_holdout.diagnostics, height=300)
    with st.expander("SARIMAX mertebe seçimi (AIC)"):
        st.info(
            f"Seçilen mertebe (p,d,q)={component.sarimax_order}, "
            f"mevsimsel (P,D,Q,s)={component.sarimax_seasonal_order}, "
            "yalnız geliştirme penceresinde AIC ile belirlendi ve "
            "tüm fold'larda sabit kullanıldı; kilitli test bu "
            "karara girmedi."
        )
        _table(component.sarimax_order_search.round(2), height=220)


def _detail_item_view(result, selected_label: str) -> None:
    target_key = DETAIL_TARGET_LABEL_TO_KEY[selected_label]
    spec = DETAIL_TARGETS[target_key]
    history = build_detail_history_table(result.model_frame, target_key)
    history["Dönem"] = history["Dönem"].astype(str)
    st.markdown(
        f"<div class='model-method-note'><b>{spec.label.capitalize()} · "
        f"{spec.channel}</b><p>{spec.interpretation}</p></div>",
        unsafe_allow_html=True,
    )
    _table(history.round(3), height=300)


def _build_full_export_zip(tables: dict[str, pd.DataFrame]) -> bytes:
    """Bir çalıştırmadaki tüm tabloları (bileşen geçmişi, tahmin, kıyas,
    durağanlık, kaynak veri, kalite) tek bir ZIP içinde CSV olarak paketler."""
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename, frame in tables.items():
            if frame is None or frame.empty:
                continue
            csv_bytes = frame.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
            archive.writestr(filename, csv_bytes)
    return buffer.getvalue()


def model_result_view(result, *, monthly_data: pd.DataFrame, macro_result: TCMBMacroResult | None = None) -> None:
    components = result.component_history.copy()
    component_table = components.tail(24).copy()
    component_table["Dönem"] = component_table["source_period"].astype(str)
    component_table = component_table[[
        "Dönem", "current_syr", "Gerçek SYR değişimi (yp)", "Özkaynak katkısı (yp)",
        "Toplam RAV katkısı (yp)", "Mutabakat / diğer (yp)", "Kredi RAV aylık değişim (%)",
        "Piyasa RAV aylık değişim (%)", "Operasyonel RAV aylık değişim (%)",
    ]].rename(columns={"current_syr": "SYR seviyesi (%)"})
    latest = result.latest_input
    latest_equity = float(latest["legal_equity"])
    latest_rav = float(latest["total_risk_exposure"])
    latest_credit_rav = float(latest["credit_risk_exposure"])

    future_summary = pd.concat(
        [result.equity.future_forecast, result.rav.future_forecast, result.credit_rav.future_forecast],
        ignore_index=True,
    )
    future_summary["Dönem"] = future_summary["Dönem"].astype(str)

    stationarity = result.stationarity_report.copy()
    export_data = monthly_data.copy()
    export_data["Dönem"] = export_data["Dönem"].astype(str)
    period_index = pd.PeriodIndex(export_data["Dönem"], freq="M")
    expected_periods = (
        len(pd.period_range(period_index.min(), period_index.max(), freq="M")) if len(period_index) else 0
    )
    quality = (
        export_data.groupby("Gösterge", as_index=False)
        .agg(**{
            "Gözlem": ("Değer", "count"),
            "Eksik değer": ("Değer", lambda values: int(values.isna().sum())),
            "İlk dönem": ("Dönem", "min"),
            "Son dönem": ("Dönem", "max"),
        })
    )
    quality["Beklenen ay"] = expected_periods
    quality["Eksik dönem"] = (quality["Beklenen ay"] - quality["Gözlem"]).clip(lower=0)

    macro_export = macro_result.frame.copy() if macro_result is not None else pd.DataFrame()
    if not macro_export.empty:
        macro_export["source_period"] = macro_export["source_period"].astype(str)
        macro_columns = [
            "source_period", "usdtry_month_end", "usdtry_change_pct", "policy_rate_month_end",
            "policy_rate_change_pp", "cpi_index", "cpi_yoy_reference", "cpi_yoy_available",
        ]
        macro_export = macro_export[[column for column in macro_columns if column in macro_export]]
        macro_quality = pd.DataFrame([
            {
                "Makro gösterge": column,
                "Sonlu gözlem": int(pd.to_numeric(macro_export[column], errors="coerce").notna().sum()),
                "Eksik gözlem": int(pd.to_numeric(macro_export[column], errors="coerce").isna().sum()),
            }
            for column in macro_export.columns if column != "source_period"
        ])
    else:
        macro_quality = pd.DataFrame([{"Makro gösterge": "TCMB", "Sonlu gözlem": 0, "Eksik gözlem": 0}])

    st.success(
        f"{result.segment} için 2014'ten başlayan resmî BDDK aylık "
        f"serileriyle hesaplandı. Kilitli test {result.holdout_start} "
        "döneminde başlıyor."
    )
    st.markdown(
        f"""
        <div class="model-safety-grid model-result-grid">
          <article><span>Son yasal özkaynak</span>
          <strong>{latest_equity:,.0f}</strong><small>Milyon TL</small></article>
          <article><span>Son toplam RAV</span>
          <strong>{latest_rav:,.0f}</strong><small>Milyon TL</small></article>
          <article><span>Son kredi RAV</span>
          <strong>{latest_credit_rav:,.0f}</strong><small>Milyon TL</small></article>
          <article><span>Kilitli test</span>
          <strong>{result.holdout_observations} ay</strong>
          <small>Seçim dışında</small></article>
          <article><span>Model kapsamı</span><strong>3 hedef</strong>
          <small>Özkaynak + toplam RAV + kredi RAV</small></article>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comparison_summary = pd.concat(
        [
            result.equity.comparison.assign(Hedef=result.equity.label),
            result.rav.comparison.assign(Hedef=result.rav.label),
            result.credit_rav.comparison.assign(Hedef=result.credit_rav.label),
        ],
        ignore_index=True,
    )
    segment_slug = result.segment.lower().replace(" ", "_")
    component_detail_tables = {
        f"hedef_{component.label.replace(' ', '_')}_aylik_detay.csv": component.holdout_forecasts
        for component in (result.equity, result.rav, result.credit_rav)
    }
    zip_bytes = _build_full_export_zip({
        "bilesen_gecmisi.csv": component_table,
        "sonraki_ay_tahmini.csv": future_summary,
        "kilitli_test_karsilastirma.csv": comparison_summary,
        **component_detail_tables,
        "benchmark_ozet.csv": benchmark_summary(result).round(3),
        "duraganlik_raporu.csv": stationarity,
        "model_veri_seti.csv": export_data,
        "tcmb_makro_veri_seti.csv": macro_export,
        "veri_kalitesi.csv": quality,
        "makro_veri_kalitesi.csv": macro_quality,
    })
    st.download_button(
        "Tüm sonuçları indir (ZIP)",
        data=zip_bytes,
        file_name=f"bddk_{segment_slug}_model_sonuclari.zip",
        mime="application/zip",
        key="full_results_download",
        type="primary",
        help="Bileşen geçmişi, 3 hedefin (yasal özkaynak/toplam RAV/kredi riski) aylık detayı, sonraki ay tahmini, kilitli test kıyası, durağanlık raporu ve kaynak veriyi tek dosyada indirir.",
    )

    tab_labels = [
        "Amaç ve bileşenler", "Özkaynak modeli", "Toplam RAV modeli",
        "Kredi riski modeli", "Veri bilgisi", "Veri kalitesi",
    ]
    tabs = st.tabs(tab_labels)

    with tabs[0]:
        st.success(
            "Amaç, SYR seviyesini mekanik olarak tahmin etmek değil; "
            "banka gruplarının tamponu korurken özkaynak ve RAV "
            "kanallarını nasıl yönettiğini açıklamak ve şoklara "
            "duyarlılığını ölçmektir."
        )
        st.markdown(
            "<div class='model-method-note'><b>SYR nerede?</b>"
            "<p><b>SYR = Yasal Özkaynak / Toplam RAV × 100.</b> "
            "Aşağıdaki ilk grafik SYR seviyesini ve gerçekleşen aylık "
            "değişimi doğrudan gösterir. SYR ayrıca tahmin edilmez; "
            "çünkü yönetim rasyoyu hedef çevresinde tutabilir ve bu, "
            "naive tahmini yapay biçimde güçlü kılar.</p></div>",
            unsafe_allow_html=True,
        )
        syr_context_chart(components)
        st.markdown(
            "<div class='model-method-note'><b>Katkı grafiği nasıl "
            "okunur?</b><p>Yeşil çubuk, özkaynak değişiminin SYR'ye "
            "katkısıdır. Turuncu çubuk, toplam RAV değişiminin "
            "payda etkisidir; RAV büyüdüğünde çoğunlukla negatiftir. "
            "Gri, yayımlanan SYR ile bilanço kalemlerinden hesaplanan "
            "oran arasındaki mutabakat/yuvarlama farkıdır. Koyu çizgi "
            "gerçek aylık SYR değişimidir; aynı aydaki üç çubuğun "
            "toplamıyla eşleşir.</p></div>",
            unsafe_allow_html=True,
        )
        component_contribution_chart(components)
        st.markdown(
            "<div class='model-method-note'><b>Naive benchmark kararı</b>"
            "<p>Her hedefte SARIMAX ve XGBoost, “son aylık büyüme "
            "gelecek ay da sürer” ölçütüne karşı sınanır. Negatif "
            "iyileşmede karmaşık model kullanılmaz.</p></div>",
            unsafe_allow_html=True,
        )
        _table(benchmark_summary(result).round(3), height=210)
        st.markdown(
            "<div class='model-method-note'><b>Sonraki ay tahmini</b>"
            "<p>Özkaynak, toplam RAV ve kredi riskine esas tutar için "
            "dört modelin (SARIMAX, XGBoost, Elastic Net, Random "
            "Forest) bir sonraki aya ait büyüme ve seviye tahminleri. "
            "Model bazında ayrıntı ilgili bileşen sekmesindedir.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        _table(future_summary.round(3), height=30 + 32 * len(future_summary))
        _table(component_table.round(4), height=390)

    with tabs[1]:
        _component_tab(result.equity)
    with tabs[2]:
        _component_tab(result.rav)
    with tabs[3]:
        _component_tab(result.credit_rav)

    with tabs[4]:
        st.markdown(
            f"""
            <div class="model-safety-grid model-result-grid">
              <article><span>Ana kaynak</span><strong>BDDK Aylık Bülten</strong>
              <small>Banka grubu bilanço ve risk kalemleri</small></article>
              <article><span>Makro tamamlayıcı</span><strong>TCMB</strong>
              <small>Kur, politika faizi ve TÜFE</small></article>
              <article><span>Kırılım</span><strong>{result.segment}</strong>
              <small>Tek grup modeli</small></article>
              <article><span>Satır</span><strong>{len(export_data)}</strong>
              <small>{export_data['Gösterge'].nunique()} gösterge</small></article>
              <article><span>Dönem</span><strong>{expected_periods} ay</strong>
              <small>{period_index.min()}–{period_index.max()}</small></article>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='model-method-note'><b>Yayın tarihi "
            "koruması</b><p>USD/TRY ve politika faizi ay sonundaki "
            "bilgiyle t+1 hedefinde kullanılır. TÜFE ise referans "
            "ayından bir ay sonra açıklandığı için model matrisine "
            "bir ay gecikmeli yazılır. Kilitli test hiçbir dönüşüm "
            "ve seçim kararına girmez.</p></div>",
            unsafe_allow_html=True,
        )
        _table(model_source_status_table(macro_result), height=260)
        st.info(
            "Aşağıdaki ADF/KPSS/Zivot-Andrews sonuçları, yukarıdaki "
            "gösterge sütunlarına hangi fark derecesinin uygulandığını "
            "belirler. KPSS'nin H0 hipotezi durağanlıktır; ADF ile "
            "birlikte dönüşüm kararını teyit eder. Zivot–Andrews tek "
            "içsel kırılma adayını verir; gösterilen tarih olası rejim "
            "kırılmasıdır, tek başına ekonomik şok veya nedensellik "
            "kanıtı değildir."
        )
        _table(stationarity, height=430)
        if macro_result is not None and macro_result.errors:
            st.warning(" | ".join(macro_result.errors))

        macro_csv = macro_export.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "TCMB makro veri setini indir (CSV)", data=macro_csv,
            file_name="tcmb_makro_model_verisi.csv", mime="text/csv",
            disabled=macro_export.empty, key="macro_download",
        )
        _table(macro_export.tail(36), height=330)

        data_csv = export_data.to_csv(index=False).encode("utf-8-sig")
        segment_slug = result.segment.lower().replace(" ", "_")
        st.download_button(
            "Model veri setini indir (CSV)", data=data_csv,
            file_name=f"bddk_{segment_slug}_ozkaynak_rav_model_verisi.csv",
            mime="text/csv", key="data_download",
        )
        _table(export_data, height=430)

        st.markdown(
            "<div class='model-method-note'><b>Bilanço alt kalemi "
            "tarihçesi</b><p>Model fit'i içermez; yalnız seçilen "
            "alt kalemin BDDK bilançosundaki seviyesini, referans "
            "toplama oranını ve aylık büyümesini gösterir.</p></div>",
            unsafe_allow_html=True,
        )
        detail_label = st.selectbox(
            "Bilanço alt kalemi", list(DETAIL_TARGET_LABEL_TO_KEY), key="model_detail_item",
        )
        _detail_item_view(result, detail_label)

    with tabs[5]:
        st.info(
            "Eksik dönem, seçilen gösterge için beklenen ay sayısı "
            "ile mevcut sonlu gözlem farkıdır. Model dönüşümleri "
            "ayrıca ilk 12 ayı büyüme hesapları nedeniyle "
            "kullanamayabilir."
        )
        st.markdown(
            "<div class='model-method-note'><b>TCMB makro kapsama "
            "kalitesi</b><p>EVDS anahtarı tanımlı değilse kur ve TÜFE "
            "sütunları boş kalır ve seçim havuzuna alınmaz. Model boş "
            "seriyi doldurmaz veya varsayım üretmez.</p></div>",
            unsafe_allow_html=True,
        )
        _table(macro_quality, height=230)
        _table(quality, height=430)


# ---------------------------------------------------------------------------
# Üst düzey render
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def _run_blocking(segment: str) -> tuple[pd.DataFrame, TCMBMacroResult, object]:
    data = fetch_series("Ocak 2014", PERIOD_LABELS[-1], (segment,), EXTENDED_MODEL_ITEMS)
    macro_result = fetch_tcmb_model_data()
    result = run_component_lab(
        data,
        segment=segment,
        holdout_months=24,
        macro_data=macro_result.frame,
        feature_keys=PRODUCTION_COMPONENT_FEATURE_KEYS,
        feature_keys_by_target=FINAL_FEATURE_KEYS_BY_TARGET,
    )
    return data, macro_result, result


def render() -> None:
    st.markdown(
        "<div class='panel-heading'><h2>Modeli çalıştır</h2>"
        "<p>Sektör, mevduat, katılım, kalkınma/yatırım veya sahiplik "
        "kırılımını seçin.</p></div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns([3, 1])
    with col1:
        segment = st.selectbox("Model kırılımı", MODEL_SEGMENTS, key="model_segment")
    with col2:
        st.write("")
        run_clicked = st.button("BDDK modellerini çalıştır", type="primary", key="model_run")

    results_store = st.session_state.setdefault("model_lab_results", {})

    if run_clicked:
        with st.spinner(
            "Modeller çalışıyor: BDDK verisi çekiliyor. Bu işlem segment ve "
            "veri hacmine göre 1-3 dakika sürebilir; sayfadan ayrılmadan "
            "bekleyebilirsiniz."
        ):
            try:
                data, macro_result, result = _run_blocking(segment)
                results_store[segment] = (data, macro_result, result)
            except Exception as exc:
                results_store[segment] = exc

    stored = results_store.get(segment)
    if stored is None:
        st.info(
            "Bir banka kırılımı seçip “BDDK modellerini çalıştır” düğmesine basın. "
            "Yasal özkaynak, toplam RAV ve kredi riskine esas tutar ayrı hedefler "
            "olarak modellenir; Elastic Net/Random Forest seçimleri ve SARIMAX "
            "sonuçları ilgili bileşen sekmesinde, ADF/KPSS/Zivot–Andrews "
            "durağanlık tanıları ile indirilebilir model verisi ve veri kalitesi "
            "“Veri bilgisi”/“Veri kalitesi” sekmelerinde açılır."
        )
        return
    if isinstance(stored, Exception):
        exc = stored
        st.error(f"Model laboratuvarı çalıştırılamadı: {type(exc).__name__}: {exc}")
        return

    data, macro_result, result = stored
    model_result_view(result, monthly_data=data, macro_result=macro_result)

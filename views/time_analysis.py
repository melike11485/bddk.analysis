""""Zaman analizi" çalışma alanı -- kaynaktaki `time_page`/`time_subview`
bölgesinin Streamlit karşılığı (panel_server/app.py satır ~356-486,
~1219-1237, ~1240-1417, ~1630-1706).

Not: Kaynakta `detail_table`/`detail_search`/`download`/`status` (satır
~1383-1460) TANIMLI ama `dashboard` ağacına hiç bağlanmamış (ölü kod --
Panel'in `pn.Card` sarmalayıcıları `trend_panel`/`composition_panel`/
`summary_panel`/`detail_panel` da aynı şekilde tanımlı ama kullanılmıyor,
ve zaten `snapshot_subview`'daki "Veri tablosu" görünümü aynı BDDK Tablo
12 detayını gösteriyor). Kaynağın canlı davranışına sadık kalmak için
`_detail_download_section` burada tanımlı bırakıldı ama `render()`
tarafından çağrılmıyor.
"""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st
from streamlit_echarts import st_echarts

from data_access import (
    ANALYSIS_MODULES,
    COLORS,
    LABEL_TO_PERIOD,
    PERIOD_INDEX,
    PERIOD_LABELS,
    SEGMENT_IDS,
    build_quality_table,
    fetch_detail,
    fetch_series,
    format_value,
    ordered_periods,
    require_selection,
    selected_series,
)
from views.snapshot import capital_composition, fx_position_panel, liquidity_maturity_panel

TIME_VIEWS = ["Dönem seyri", "Başlangıç–bitiş", "Çeyreklik", "Yıllık", "Veri tablosu", "Veri kalitesi"]


def _table(data: pd.DataFrame, *, height: int = 300) -> None:
    st.dataframe(data, width="stretch", height=height, hide_index=True)


# ---------------------------------------------------------------------------
# Durum / senkronizasyon
# ---------------------------------------------------------------------------

def _init_state(module_type: str) -> None:
    config = ANALYSIS_MODULES[module_type]
    st.session_state.setdefault("time_start_period", "Ocak 2014")
    st.session_state.setdefault("time_end_period", "Mayıs 2026")
    st.session_state.setdefault("periods", PERIOD_LABELS.copy())
    st.session_state.setdefault("segments", ["Kamu", "Yerli Özel"])
    st.session_state.setdefault("indicators", list(config["defaults"]))
    st.session_state.setdefault("view_range", "Seçili dönem")
    st.session_state.setdefault("time_view", "Dönem seyri")


def _sync_time_periods() -> None:
    start, end = ordered_periods(
        st.session_state["time_start_period"], st.session_state["time_end_period"]
    )
    st.session_state["periods"] = [
        label for label, period in zip(PERIOD_LABELS, PERIOD_INDEX) if start <= period <= end
    ]


def _filter_panel(module_type: str) -> None:
    st.markdown(
        "<div class='filter-heading'><h2>Analiz filtreleri</h2>"
        "<p>Görmek istediğiniz seçenekleri kutulardan işaretleyin.</p></div>",
        unsafe_allow_html=True,
    )
    config = ANALYSIS_MODULES[module_type]
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox("Başlangıç dönemi", PERIOD_LABELS, key="time_start_period", on_change=_sync_time_periods)
    with col2:
        st.selectbox("Bitiş dönemi", PERIOD_LABELS, key="time_end_period", on_change=_sync_time_periods)

    col3, col4, col5 = st.columns([1.3, 1, 1])
    with col3:
        st.multiselect("Dönemler", PERIOD_LABELS, key="periods")
    with col4:
        st.multiselect("Kırılımlar", list(SEGMENT_IDS), key="segments")
    with col5:
        st.multiselect("Göstergeler", list(config["items"]), key="indicators")

    if st.button("BDDK verisini yenile", key="time_refresh", type="primary"):
        fetch_series.clear()
        fetch_detail.clear()
        st.toast("Veri önbelleği yenilendi")

    selected_periods, selected_segments_v, selected_items_v = (
        st.session_state["periods"], st.session_state["segments"], st.session_state["indicators"],
    )
    if not selected_periods or not selected_segments_v or not selected_items_v:
        st.warning("Grafikler için dönem, kırılım ve gösterge seçin.")
    else:
        ordered = sorted(selected_periods, key=LABEL_TO_PERIOD.get)
        st.success(
            f"Resmî BDDK aylık verisi · {module_type} · "
            f"{ordered[0]}–{ordered[-1]} · {len(selected_segments_v) * len(selected_items_v)} seri"
        )


# ---------------------------------------------------------------------------
# Kart / grafik / tablo yardımcıları (kaynaktaki serbest fonksiyonlar)
# ---------------------------------------------------------------------------

def _metric_card_html(group: str, item: str, value: float, delta: float, unit: str) -> str:
    arrow = "↗" if delta >= 0 else "↘"
    tone = "positive" if delta >= 0 else "negative"
    return (
        f"""
        <article class="metric-card">
          <div class="metric-label"><span>{group}</span><i>{unit}</i></div>
          <small>{item}</small>
          <strong>{format_value(value, unit)}</strong>
          <p class="{tone}">{arrow} {delta:+,.2f} {unit} <span>seçili dönemde</span></p>
        </article>
        """.replace("+0.00", "0,00").replace(".", ",")
    )


def headline_metrics(selected_periods: list[str], selected_segments: list[str], selected_items: list[str]) -> None:
    try:
        data = selected_series(selected_periods, selected_segments, selected_items)
        cards = []
        for (group, item), group_data in data.groupby(["Kırılım", "Gösterge"], sort=False):
            ordered = group_data.sort_values("Dönem")
            cards.append(_metric_card_html(
                group, item,
                float(ordered.iloc[-1]["Değer"]),
                float(ordered.iloc[-1]["Değer"] - ordered.iloc[0]["Değer"]),
                ordered.iloc[-1]["Birim"],
            ))
            if len(cards) == 4:
                break
        ncols = min(4, max(1, len(cards)))
        columns = st.columns(ncols)
        for index, card_html in enumerate(cards):
            with columns[index % ncols]:
                st.markdown(card_html, unsafe_allow_html=True)
    except Exception as exc:
        st.warning(str(exc))


def trend_chart(
    selected_periods: list[str], selected_segments: list[str], selected_items: list[str], selected_range: str,
) -> None:
    try:
        data = selected_series(selected_periods, selected_segments, selected_items)
        if selected_range == "1Y":
            cutoff = data["Dönem"].max() - 12
            data = data[data["Dönem"] >= cutoff]
        elif selected_range == "5Y":
            cutoff = data["Dönem"].max() - 60
            data = data[data["Dönem"] >= cutoff]
        chart_series = []
        for index, ((group, item), subset) in enumerate(data.groupby(["Kırılım", "Gösterge"], sort=False)):
            unit = subset.iloc[0]["Birim"]
            chart_series.append({
                "name": f"{group} · {item}",
                "type": "line",
                "yAxisIndex": 0 if unit == "%" else 1,
                "showSymbol": False,
                "smooth": 0.18,
                "lineStyle": {"width": 2.4, "color": COLORS[index % len(COLORS)]},
                "itemStyle": {"color": COLORS[index % len(COLORS)]},
                "data": [[row.Etiket, round(float(row.Değer), 3)] for row in subset.itertuples()],
            })
        option = {
            "animationDuration": 350,
            "color": COLORS,
            "legend": {"type": "scroll", "top": 0, "textStyle": {"fontSize": 10}},
            "grid": {"left": 65, "right": 72, "top": 62, "bottom": 55},
            "tooltip": {"trigger": "axis", "confine": True},
            "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8}],
            "xAxis": {"type": "category", "axisLabel": {"fontSize": 9, "hideOverlap": True}},
            "yAxis": [
                {"type": "value", "name": "%", "scale": True, "splitLine": {"lineStyle": {"color": "#edf0f2"}}},
                {"type": "value", "name": "Milyon TL", "scale": True, "splitLine": {"show": False}},
            ],
            "series": chart_series,
        }
        st_echarts(options=option, height="430px", key="trend_chart")
    except Exception as exc:
        st.error(f"Grafik oluşturulamadı: {exc}")


def period_summary(selected_periods: list[str], selected_segments: list[str], selected_items: list[str]) -> None:
    try:
        data = selected_series(selected_periods, selected_segments, selected_items)
        rows = []
        for (group, item), subset in data.groupby(["Kırılım", "Gösterge"], sort=False):
            ordered = subset.sort_values("Dönem")
            first, last = float(ordered.iloc[0]["Değer"]), float(ordered.iloc[-1]["Değer"])
            rows.append({
                "Kırılım": group, "Gösterge": item, "Birim": ordered.iloc[-1]["Birim"],
                "Başlangıç": round(first, 2), "Bitiş": round(last, 2),
                "Değişim": round(last - first, 2),
                "Değişim (%)": round(((last / first) - 1) * 100, 2) if first else None,
                "En düşük": round(float(ordered["Değer"].min()), 2),
                "En yüksek": round(float(ordered["Değer"].max()), 2),
            })
        _table(pd.DataFrame(rows), height=min(340, 74 + 34 * len(rows)))
    except Exception as exc:
        st.error(f"Dönem özeti oluşturulamadı: {exc}")


def time_frequency_chart(data: pd.DataFrame, mode: str) -> None:
    prepared = data.sort_values("Dönem").copy()
    if mode == "Çeyreklik":
        prepared = prepared[prepared["Dönem"].map(lambda value: value.month in (3, 6, 9, 12))]
    elif mode == "Yıllık":
        prepared["Yıl"] = prepared["Dönem"].map(lambda value: value.year)
        prepared = prepared.groupby(["Kırılım", "Gösterge", "Yıl"], sort=False).tail(1)
        prepared["Etiket"] = prepared["Dönem"].map(lambda value: str(value.year))
    chart_series = []
    for index, ((group, item), subset) in enumerate(prepared.groupby(["Kırılım", "Gösterge"], sort=False)):
        unit = subset.iloc[0]["Birim"]
        chart_series.append({
            "name": f"{group} · {item}",
            "type": "line",
            "yAxisIndex": 0 if unit == "%" else 1,
            "showSymbol": mode != "Dönem seyri",
            "smooth": 0.16,
            "lineStyle": {"width": 2.2, "color": COLORS[index % len(COLORS)]},
            "itemStyle": {"color": COLORS[index % len(COLORS)]},
            "data": [[row.Etiket, round(float(row.Değer), 3)] for row in subset.itertuples()],
        })
    option = {
        "animationDuration": 350,
        "legend": {"type": "scroll", "top": 0, "textStyle": {"fontSize": 9}},
        "tooltip": {"trigger": "axis", "confine": True},
        "grid": {"left": 60, "right": 70, "top": 55, "bottom": 48},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 16, "bottom": 5}],
        "xAxis": {"type": "category", "axisLabel": {"fontSize": 9, "hideOverlap": True}},
        "yAxis": [
            {"type": "value", "name": "%", "scale": True, "splitLine": {"lineStyle": {"color": "#edf0f4"}}},
            {"type": "value", "name": "Milyon TL", "scale": True, "splitLine": {"show": False}},
        ],
        "series": chart_series,
    }
    st_echarts(options=option, height="480px", key=f"time_frequency_{mode}")


def start_end_chart(data: pd.DataFrame) -> None:
    chart_series = []
    start_label = data.sort_values("Dönem").iloc[0]["Etiket"]
    end_label = data.sort_values("Dönem").iloc[-1]["Etiket"]
    for index, ((group, item), subset) in enumerate(data.groupby(["Kırılım", "Gösterge"], sort=False)):
        ordered = subset.sort_values("Dönem")
        unit = ordered.iloc[0]["Birim"]
        chart_series.append({
            "name": f"{group} · {item}",
            "type": "bar",
            "yAxisIndex": 0 if unit == "%" else 1,
            "data": [round(float(ordered.iloc[0]["Değer"]), 3), round(float(ordered.iloc[-1]["Değer"]), 3)],
            "itemStyle": {"color": COLORS[index % len(COLORS)], "borderRadius": [4, 4, 0, 0]},
        })
    option = {
        "animationDuration": 350,
        "legend": {"type": "scroll", "top": 0, "textStyle": {"fontSize": 9}},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 58, "right": 72, "top": 60, "bottom": 35},
        "xAxis": {"type": "category", "data": [start_label, end_label]},
        "yAxis": [
            {"type": "value", "name": "%", "scale": True},
            {"type": "value", "name": "Milyon TL", "scale": True, "splitLine": {"show": False}},
        ],
        "series": chart_series,
    }
    st_echarts(options=option, height="460px", key="start_end_chart")


def series_table(data: pd.DataFrame) -> None:
    table_data = data.copy()
    table_data["Dönem"] = table_data["Etiket"]
    table_data["Değer"] = table_data["Değer"].round(3)
    table_data = table_data[["Dönem", "Kırılım", "Gösterge", "Birim", "Değer"]]
    _table(table_data, height=560)


def quality_panel(data: pd.DataFrame, expected_period_count: int) -> None:
    summary, quality = build_quality_table(data, expected_period_count)
    st.markdown(
        f"<div class='quality-summary'><article><span>Veri tamlığı</span><strong>%{summary['completeness']:.1f}</strong></article>"
        f"<article><span>Beklenen gözlem</span><strong>{summary['total_expected']:,}</strong></article>"
        f"<article><span>Mevcut gözlem</span><strong>{summary['total_observed']:,}</strong></article>"
        f"<article><span>Eksik gözlem</span><strong>{summary['total_missing']:,}</strong></article></div>",
        unsafe_allow_html=True,
    )
    _table(quality, height=min(470, 92 + 34 * max(1, len(quality))))


# ---------------------------------------------------------------------------
# Görünüm dispatcher (kaynaktaki `time_subview`)
# ---------------------------------------------------------------------------

def _time_subview(
    module_type: str,
    selected_view: str,
    selected_periods: list[str],
    selected_segments: list[str],
    selected_items: list[str],
    selected_range: str,
) -> None:
    try:
        data = selected_series(selected_periods, selected_segments, selected_items)
    except Exception as exc:
        st.warning(f"Zaman görünümü oluşturulamadı: {exc}")
        return
    try:
        if selected_view == "Dönem seyri":
            latest_period = max(selected_periods, key=LABEL_TO_PERIOD.get)
            headline_metrics(selected_periods, selected_segments, selected_items)
            trend_chart(selected_periods, selected_segments, selected_items, selected_range)
            if module_type == "Kur ve yabancı para pozisyonu":
                fx_position_panel(latest_period, selected_segments)
            elif module_type == "Sermaye Yeterliliği":
                capital_composition(selected_periods, selected_segments)
            else:
                liquidity_maturity_panel(latest_period, selected_segments)
            return
        if selected_view == "Başlangıç–bitiş":
            start_end_chart(data)
            period_summary(selected_periods, selected_segments, selected_items)
            return
        if selected_view in ("Çeyreklik", "Yıllık"):
            time_frequency_chart(data, selected_view)
            return
        if selected_view == "Veri tablosu":
            series_table(data)
            return
        quality_panel(data, len(set(data["Dönem"])))
    except Exception as exc:
        st.warning(f"Zaman görünümü oluşturulamadı: {exc}")


# ---------------------------------------------------------------------------
# Ayrıntı tablosu + CSV indirme (kaynakta tanımlı ama bağlanmamış
# `detail_table`/`detail_search`/`download`/`status` bloğunun etkinleştirilmiş hali)
# ---------------------------------------------------------------------------

def _detail_download_section(selected_periods: list[str], selected_segments: list[str]) -> None:
    with st.expander("Sermaye Yeterliliği ayrıntı tablosu (BDDK Tablo 12)", expanded=False):
        search_col, download_col = st.columns([3, 1])
        with search_col:
            query = st.text_input(
                "Kalem ara", placeholder="Örn. risk ağırlığı, özkaynak…", key="detail_search",
            )
        try:
            if not selected_periods or not selected_segments:
                st.warning("Ayrıntı tablosu için en az bir dönem ve kırılım seçin")
                return
            latest_period = max(selected_periods, key=LABEL_TO_PERIOD.get)
            detail = fetch_detail(latest_period, tuple(selected_segments))
            stripped_query = query.strip().casefold()
            if stripped_query:
                detail = detail[
                    detail["Sermaye Yeterliliği Kalemi"].str.casefold().str.contains(stripped_query, regex=False)
                ]
            st.success(f"Resmî BDDK aylık verisi · {latest_period} · {len(detail)} satır")
            with download_col:
                csv_bytes = detail.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
                st.download_button(
                    "Ayrıntı tablosunu indir",
                    data=csv_bytes,
                    file_name="bddk-sermaye-yeterliligi-ayrinti.csv",
                    mime="text/csv",
                    key="detail_download",
                )
            column_config = {
                "Kırılım": st.column_config.Column(width="small"),
                "Sıra": st.column_config.Column(width="small"),
                "Sermaye Yeterliliği Kalemi": st.column_config.Column(width="large"),
                "Birim": st.column_config.Column(width="small"),
            }
            st.dataframe(
                detail, width="stretch", height=510, hide_index=True,
                column_config=column_config,
            )
            st.caption(
                "Kaynak: BDDK Aylık Bankacılık Sektörü Verileri · Canlı resmî veri · "
                "Tablo 12 · Birim: milyon TL / yüzde"
            )
        except Exception as exc:
            st.error(f"BDDK verisi alınamadı: {exc}")


def render(module_type: str) -> None:
    _init_state(module_type)
    config = ANALYSIS_MODULES[module_type]
    st.markdown(
        f"<section class='analysis-page-heading'><span>{config['eyebrow']} · ZAMAN SERİSİ</span>"
        f"<h2>Zaman analizi</h2><p>{config['description']}</p></section>",
        unsafe_allow_html=True,
    )
    _filter_panel(module_type)

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_view = st.selectbox("Zaman görünümü", TIME_VIEWS, key="time_view")
    with col2:
        selected_range = st.selectbox("Grafik görünümü", ["1Y", "5Y", "Seçili dönem"], key="view_range")

    _time_subview(
        module_type, selected_view,
        st.session_state["periods"], st.session_state["segments"], st.session_state["indicators"],
        selected_range,
    )

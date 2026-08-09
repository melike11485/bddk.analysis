""""Dönemsel analiz" çalışma alanı -- kaynaktaki `snapshot_page` bölgesinin
Streamlit karşılığı (panel_server/app.py satır ~409-1217, ~1573-1695).

Not: Kaynaktaki `ANALYSIS_MODULES["Sermaye Yeterliliği"]["views"]` yalnız
6 görünüm içeriyor (Kırılım karşılaştırması, Sermaye bileşimi, Risk
bileşimi, Rasyo formülü, Veri tablosu, Veri kalitesi). FX pozisyonu /
likidite vade yapısı / fonlama bileşimi / likidite şok senaryosu / faiz
duyarlılığı panelleri kaynakta TANIMLI ama `snapshot_view` seçicisinden
hiçbir zaman ULAŞILAMIYOR (kaynağın kendi ölü kodu). Kaynağın canlı
davranışına sadık kalmak için görünür seçenekler burada da
`config["views"]`'a sınırlı tutuluyor; bu 5 panel fonksiyonu tanımlı
kalıyor (kaynakla birebir), sadece dispatcher'dan çağrılmıyor.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_echarts import st_echarts

from data_access import (
    ANALYSIS_MODULES,
    COLORS,
    PERIOD_LABELS,
    RISK_WEIGHT_ITEMS,
    SEGMENT_IDS,
    build_quality_table,
    fetch_detail,
    fetch_series,
    format_value,
    snapshot_series,
)

_RATE_GAP_TENORS = ("7 Gün", "1 Ay", "3 Ay", "12 Ay")
_RATE_GAP_TENOR_MONTHS = {"7 Gün": 0.25, "1 Ay": 1.0, "3 Ay": 3.0, "12 Ay": 12.0}



def _table(data: pd.DataFrame, *, height: int = 300) -> None:
    st.dataframe(data, width="stretch", height=height, hide_index=True)


# ---------------------------------------------------------------------------
# Filtre paneli
# ---------------------------------------------------------------------------

def _init_state(module_type: str) -> None:
    config = ANALYSIS_MODULES[module_type]
    st.session_state.setdefault("snapshot_period", "Mayıs 2026")
    st.session_state.setdefault("snapshot_segments", ["Kamu", "Yerli Özel"])
    st.session_state.setdefault("snapshot_indicators", list(config["defaults"]))
    st.session_state.setdefault("snapshot_chart_type", "Sütun")
    st.session_state.setdefault("snapshot_view", config["views"][0])


def _filter_panel(module_type: str) -> tuple[str, list[str], list[str]]:
    st.markdown(
        "<div class='filter-heading'><h2>Analiz filtreleri</h2>"
        "<p>Tek dönem, banka grubu ve göstergeleri seçin.</p></div>",
        unsafe_allow_html=True,
    )
    config = ANALYSIS_MODULES[module_type]
    col1, col2, col3, col4 = st.columns([1, 1, 1, 0.6])
    with col1:
        period_label = st.selectbox("Analiz dönemi", PERIOD_LABELS, key="snapshot_period")
    with col2:
        segments = st.multiselect("Kırılımlar", list(SEGMENT_IDS), key="snapshot_segments")
    with col3:
        items = st.multiselect("Göstergeler", list(config["items"]), key="snapshot_indicators")
    with col4:
        st.write("")
        if st.button("BDDK verisini yenile", key="snapshot_refresh", type="primary"):
            fetch_series.clear()
            fetch_detail.clear()
            st.toast("Veri önbelleği yenilendi")

    row_count = len(items) * len(segments)
    message = f"Resmî BDDK aylık verisi · {module_type} · {period_label} · {row_count} seri kesiti"
    if segments and items:
        st.success(message)
    else:
        st.warning(message)
    return period_label, segments, items


# ---------------------------------------------------------------------------
# Paneller (kaynaktaki serbest fonksiyonların birebir karşılığı)
# ---------------------------------------------------------------------------

def capital_composition(period_labels: list[str], selected_segments: list[str]) -> None:
    try:
        if not period_labels:
            raise ValueError("Sermaye bileşimi için en az bir dönem seçin")
        if not selected_segments:
            raise ValueError("Sermaye bileşimi için en az bir kırılım seçin")
        selected_set = set(period_labels)
        ordered_labels = [label for label in PERIOD_LABELS if label in selected_set]
        latest_period = ordered_labels[-1]
        data = fetch_detail(latest_period, tuple(selected_segments))
        groups = list(data.groupby("Kırılım", sort=False))
        ncols = min(3, max(1, len(groups)))
        columns = st.columns(ncols)
        for index, (group, subset) in enumerate(groups):
            values = {int(row.Sıra): max(0, float(row.Değer)) for row in subset.itertuples()}
            option = {
                "animationDuration": 350,
                "title": {
                    "text": group,
                    "subtext": latest_period,
                    "left": "center",
                    "top": 8,
                    "textStyle": {"fontSize": 13, "fontWeight": 700, "color": "#172f47"},
                    "subtextStyle": {"fontSize": 9, "color": "#7c8893"},
                },
                "tooltip": {"trigger": "item"},
                "legend": {"bottom": 2, "left": "center", "textStyle": {"fontSize": 9}},
                "color": ["#1d4166", "#6792bd"],
                "series": [{
                    "type": "pie",
                    "radius": ["43%", "67%"],
                    "center": ["50%", "50%"],
                    "avoidLabelOverlap": True,
                    "itemStyle": {"borderColor": "#ffffff", "borderWidth": 3, "borderRadius": 5},
                    "label": {"show": True, "formatter": "{d}%", "fontSize": 10, "fontWeight": 700},
                    "data": [
                        {"name": "Ana Sermaye", "value": round(values.get(1, 0), 2)},
                        {"name": "Katkı Sermaye", "value": round(values.get(2, 0), 2)},
                    ],
                }],
            }
            with columns[index % ncols]:
                st_echarts(options=option, height="270px", key=f"capital_composition_{index}_{group}")
    except Exception as exc:
        st.warning(f"Sermaye bileşimi oluşturulamadı: {exc}")


def risk_composition(period_label: str, selected_segments: list[str]) -> None:
    if not selected_segments:
        st.warning("Risk bileşimi için en az bir kırılım seçin")
        return
    st.markdown(
        "<div class='composition-note'><b>Nasıl okunur?</b> Soldaki daire toplam risk ağırlıklı kalemlerin "
        "Kredi / Piyasa / Operasyonel dağılımıdır. Sağdaki çubuklar kredi kalemlerinin hangi risk ağırlığı "
        "sınıfında bulunduğunu gösterir; her sınıfa farklı yüzde uygulandığı için çubuklar doğrudan toplanmaz.</div>",
        unsafe_allow_html=True,
    )
    data = fetch_detail(period_label, tuple(selected_segments))
    for group, subset in data.groupby("Kırılım", sort=False):
        values = {int(row.Sıra): max(0, float(row.Değer)) for row in subset.itertuples()}
        total = values.get(7, 0)
        credit = values.get(10, 0)
        market = values.get(30, 0)
        operational = values.get(31, 0)
        total_for_share = total or credit + market + operational
        credit_share = credit / total_for_share * 100 if total_for_share else 0
        market_share = market / total_for_share * 100 if total_for_share else 0
        operational_share = operational / total_for_share * 100 if total_for_share else 0
        weight_rows = []
        for order, item in zip(range(14, 29), RISK_WEIGHT_ITEMS):
            value = values.get(order, 0)
            if value > 0:
                label = item.replace("Risk Ağırlığı ", "").replace(" Olan Kalemler", "")
                weight_rows.append((label, value))
        weight_labels = [label for label, _ in weight_rows][::-1]
        weight_values = [round(value, 2) for _, value in weight_rows][::-1]
        total_text = f"{total_for_share / 1000:,.0f}".replace(",", ".")
        option = {
            "animationDuration": 450,
            "title": {
                "text": group,
                "subtext": f"{period_label} · Milyon TL",
                "left": 18,
                "top": 10,
                "textStyle": {"fontSize": 14, "fontWeight": 700, "color": "#172b40"},
                "subtextStyle": {"fontSize": 9, "color": "#737f8b"},
            },
            "tooltip": {"trigger": "item"},
            "grid": {"left": "50%", "right": 28, "top": 67, "bottom": 34, "containLabel": True},
            "xAxis": {"type": "value", "name": "Milyon TL", "axisLabel": {"fontSize": 8}, "splitLine": {"lineStyle": {"color": "#edf0f4"}}},
            "yAxis": {"type": "category", "data": weight_labels, "axisLabel": {"fontSize": 9}},
            "series": [
                {
                    "name": "Toplam risk dağılımı",
                    "type": "pie",
                    "radius": ["22%", "36%"],
                    "center": ["23%", "54%"],
                    "color": ["#20466d", "#5f98d1", "#4d6f91"],
                    "itemStyle": {"borderColor": "#ffffff", "borderWidth": 3, "borderRadius": 6},
                    "label": {"show": True, "formatter": "{b}\n{d}%", "fontSize": 9, "fontWeight": 700},
                    "labelLine": {"length": 9, "length2": 6},
                    "data": [
                        {"name": "Kredi", "value": round(credit, 2)},
                        {"name": "Piyasa", "value": round(market, 2)},
                        {"name": "Operasyonel", "value": round(operational, 2)},
                    ],
                },
                {
                    "name": "Risk ağırlığı sınıfları",
                    "type": "bar",
                    "data": weight_values,
                    "barMaxWidth": 17,
                    "itemStyle": {"color": "#6990b8", "borderRadius": [0, 4, 4, 0]},
                },
            ],
            "graphic": [{
                "type": "text",
                "left": "18%",
                "top": "48%",
                "style": {"text": f"{total_text}\nMr TL", "textAlign": "center", "fill": "#172b40", "fontSize": 12, "fontWeight": 700},
            }],
        }
        st.markdown(
            f"""
            <div class="risk-summary">
              <article><span>Toplam risk ağırlıklı kalem</span><strong>{format_value(total_for_share, 'Milyon TL')}</strong></article>
              <article><span>Kredi riski payı</span><strong>%{credit_share:.1f}</strong></article>
              <article><span>Piyasa + operasyonel</span><strong>%{market_share + operational_share:.1f}</strong></article>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st_echarts(
            options=option,
            height=f"{max(455, 155 + 23 * len(weight_rows))}px",
            key=f"risk_composition_{group}",
        )


def ratio_formula_panel(period_label: str, selected_segments: list[str]) -> None:
    if not selected_segments:
        st.warning("Rasyo formülü için en az bir kırılım seçin")
        return
    formula_items = (
        "Yasal Özkaynak",
        "Çekirdek Sermaye",
        "Risk Ağırlıklı Kalemler Toplamı",
        "Sermaye Yeterliliği Standart Rasyosu (%)",
        "Çekirdek Sermaye Yeterliliği Rasyosu (%)",
    )
    data = fetch_series(period_label, period_label, tuple(selected_segments), formula_items)
    groups = list(data.groupby("Kırılım", sort=False))
    ncols = min(2, max(1, len(groups)))
    columns = st.columns(ncols)
    for index, (group, subset) in enumerate(groups):
        values = {row.Gösterge: float(row.Değer) for row in subset.itertuples()}
        legal = values.get("Yasal Özkaynak", 0)
        core = values.get("Çekirdek Sermaye", 0)
        risk = values.get("Risk Ağırlıklı Kalemler Toplamı", 0)
        standard_official = values.get("Sermaye Yeterliliği Standart Rasyosu (%)", 0)
        core_official = values.get("Çekirdek Sermaye Yeterliliği Rasyosu (%)", 0)
        standard_calc = legal / risk * 100 if risk else 0
        core_calc = core / risk * 100 if risk else 0
        with columns[index % ncols]:
            st.markdown(
                f"""
                <article class="formula-card">
                  <header><span>{group}</span><small>{period_label}</small></header>
                  <section>
                    <h3>Sermaye Yeterliliği Standart Rasyosu</h3>
                    <div class="formula"><b>{legal:,.0f}</b><i>Yasal özkaynak</i><em>÷</em><b>{risk:,.0f}</b><i>Risk ağırlıklı kalemler</i><em>× 100</em></div>
                    <p><strong>%{standard_calc:.2f}</strong><span>BDDK değeri %{standard_official:.2f}</span></p>
                  </section>
                  <section>
                    <h3>Çekirdek Sermaye Yeterliliği Rasyosu</h3>
                    <div class="formula"><b>{core:,.0f}</b><i>Çekirdek sermaye</i><em>÷</em><b>{risk:,.0f}</b><i>Risk ağırlıklı kalemler</i><em>× 100</em></div>
                    <p><strong>%{core_calc:.2f}</strong><span>BDDK değeri %{core_official:.2f}</span></p>
                  </section>
                </article>
                """,
                unsafe_allow_html=True,
            )


def fx_position_panel(period_label: str, selected_segments: list[str]) -> None:
    if not selected_segments:
        st.warning("Yabancı para pozisyonu için en az bir kırılım seçin")
        return
    st.markdown(
        "<div class='composition-note'><b>Nasıl okunur?</b> Bilanço içi açık pozisyon, türev ve diğer "
        "bilanço dışı işlemlerle dengelenebilir. Bu nedenle varlık–yükümlülük farklarının yanında resmî "
        "net genel pozisyon ve özkaynağa oranı birlikte değerlendirilir.</div>",
        unsafe_allow_html=True,
    )
    required_items = (
        "Bilanço İçi YP Varlıklar",
        "Bilanço İçi YP Yükümlülükler",
        "Bilanço Dışı YP Varlıklar",
        "Bilanço Dışı YP Yükümlülükler",
        "Yabancı Para Net Genel Pozisyonu",
        "YP Net Genel Pozisyon / Yasal Özkaynak (%)",
    )
    data = fetch_series(period_label, period_label, tuple(selected_segments), required_items)
    for group, subset in data.groupby("Kırılım", sort=False):
        values = {row.Gösterge: float(row.Değer) for row in subset.itertuples()}
        inside_assets = values.get("Bilanço İçi YP Varlıklar", 0)
        inside_liabilities = values.get("Bilanço İçi YP Yükümlülükler", 0)
        outside_assets = values.get("Bilanço Dışı YP Varlıklar", 0)
        outside_liabilities = values.get("Bilanço Dışı YP Yükümlülükler", 0)
        inside_net = inside_assets - inside_liabilities
        outside_net = outside_assets - outside_liabilities
        official_net = values.get("Yabancı Para Net Genel Pozisyonu", inside_net + outside_net)
        capital_ratio = values.get("YP Net Genel Pozisyon / Yasal Özkaynak (%)", 0)
        option = {
            "animationDuration": 350,
            "title": {
                "text": group,
                "subtext": f"{period_label} · Milyon TL",
                "left": 12,
                "top": 7,
                "textStyle": {"fontSize": 13, "fontWeight": 700, "color": "#172b40"},
                "subtextStyle": {"fontSize": 9, "color": "#788490"},
            },
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 10, "right": 12, "textStyle": {"fontSize": 9}},
            "grid": {"left": 62, "right": 24, "top": 64, "bottom": 62},
            "xAxis": {
                "type": "category",
                "data": ["Bilanço içi", "Bilanço dışı", "Net genel"],
                "axisLabel": {"fontSize": 9},
            },
            "yAxis": {"type": "value", "name": "Milyon TL", "splitLine": {"lineStyle": {"color": "#edf0f4"}}},
            "series": [
                {
                    "name": "Varlık",
                    "type": "bar",
                    "data": [round(inside_assets, 2), round(outside_assets, 2), "-"],
                    "itemStyle": {"color": "#5685b4", "borderRadius": [5, 5, 0, 0]},
                },
                {
                    "name": "Yükümlülük",
                    "type": "bar",
                    "data": [round(inside_liabilities, 2), round(outside_liabilities, 2), "-"],
                    "itemStyle": {"color": "#699dd2", "borderRadius": [5, 5, 0, 0]},
                },
                {
                    "name": "Net",
                    "type": "bar",
                    "data": [round(inside_net, 2), round(outside_net, 2), round(official_net, 2)],
                    "itemStyle": {"color": "#1e4368", "borderRadius": [5, 5, 0, 0]},
                    "label": {"show": True, "position": "top", "fontSize": 8},
                },
            ],
        }
        st.markdown(
            f"""
            <div class="risk-summary">
              <article><span>Bilanço içi net</span><strong>{format_value(inside_net, 'Milyon TL')}</strong></article>
              <article><span>Bilanço dışı net</span><strong>{format_value(outside_net, 'Milyon TL')}</strong></article>
              <article><span>Net genel pozisyon</span><strong>{format_value(official_net, 'Milyon TL')}</strong></article>
              <article><span>Net pozisyon / özkaynak</span><strong>%{capital_ratio:.2f}</strong></article>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st_echarts(options=option, height="390px", key=f"fx_position_{group}")


def liquidity_maturity_panel(period_label: str, selected_segments: list[str]) -> None:
    if not selected_segments:
        st.warning("Likidite görünümü için en az bir kırılım seçin")
        return
    st.markdown(
        "<div class='composition-note'><b>Nasıl okunur?</b> Pozitif net değer likidite fazlasını, "
        "negatif değer açığı gösterir. Oran ile tutarı birlikte izlemek, bilanço büyüklüğünden kaynaklanan "
        "yanlış karşılaştırmaları azaltır.</div>",
        unsafe_allow_html=True,
    )
    tenors = ["7 Gün", "1 Ay", "3 Ay", "12 Ay"]
    ratio_items = tuple(f"Likidite Yeterlilik Oranı · {tenor}" for tenor in tenors)
    gap_items = tuple(f"Net Likidite Açığı / Fazlası · {tenor}" for tenor in tenors)
    data = fetch_series(period_label, period_label, tuple(selected_segments), ratio_items + gap_items)
    groups = list(data.groupby("Kırılım", sort=False))
    ncols = min(2, max(1, len(groups)))
    columns = st.columns(ncols)
    for index, (group, subset) in enumerate(groups):
        values = {row.Gösterge: float(row.Değer) for row in subset.itertuples()}
        ratios = [round(values.get(item, 0), 2) for item in ratio_items]
        gaps = [round(values.get(item, 0), 2) for item in gap_items]
        option = {
            "animationDuration": 350,
            "title": {
                "text": group,
                "subtext": period_label,
                "left": 12,
                "top": 7,
                "textStyle": {"fontSize": 13, "fontWeight": 700, "color": "#172b40"},
                "subtextStyle": {"fontSize": 9, "color": "#788490"},
            },
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 10, "right": 12, "textStyle": {"fontSize": 9}},
            "grid": {"left": 64, "right": 72, "top": 65, "bottom": 48},
            "xAxis": {"type": "category", "data": tenors},
            "yAxis": [
                {"type": "value", "name": "%", "scale": True, "splitLine": {"lineStyle": {"color": "#edf0f4"}}},
                {"type": "value", "name": "Milyon TL", "scale": True, "splitLine": {"show": False}},
            ],
            "series": [
                {
                    "name": "Likidite yeterlilik oranı",
                    "type": "line",
                    "data": ratios,
                    "smooth": 0.18,
                    "symbolSize": 8,
                    "lineStyle": {"width": 3, "color": "#20466d"},
                    "itemStyle": {"color": "#20466d"},
                },
                {
                    "name": "Net açık / fazla",
                    "type": "bar",
                    "yAxisIndex": 1,
                    "data": gaps,
                    "barMaxWidth": 42,
                    "itemStyle": {"color": "#779bbf", "borderRadius": [5, 5, 0, 0]},
                },
            ],
        }
        with columns[index % ncols]:
            st_echarts(options=option, height="390px", key=f"liquidity_maturity_{index}_{group}")


def funding_composition_panel(period_label: str, selected_segments: list[str]) -> None:
    if not selected_segments:
        st.warning("Fonlama bileşimi için en az bir kırılım seçin")
        return
    st.markdown(
        "<div class='composition-note'><b>Kapsam:</b> Daireler mevduat, bankalara borçlar, repo ve "
        "ihraç edilen menkul kıymetleri karşılaştırır. Bunlar toplam yabancı kaynağın tamamı değildir; "
        "seçilmiş temel fonlama kanallarıdır.</div>",
        unsafe_allow_html=True,
    )
    funding_items = (
        "Mevduat (Katılım Fonu)",
        "Bankalara Borçlar",
        "Repo İşlemlerinden Sağlanan Fonlar",
        "İhraç Edilen Menkul Kıymetler",
    )
    data = fetch_series(period_label, period_label, tuple(selected_segments), funding_items)
    groups = list(data.groupby("Kırılım", sort=False))
    ncols = min(3, max(1, len(groups)))
    columns = st.columns(ncols)
    for index, (group, subset) in enumerate(groups):
        values = {row.Gösterge: max(0, float(row.Değer)) for row in subset.itertuples()}
        total = sum(values.values())
        deposit_share = values.get("Mevduat (Katılım Fonu)", 0) / total * 100 if total else 0
        option = {
            "animationDuration": 350,
            "title": {
                "text": group,
                "subtext": f"{period_label} · seçili fonlama kalemleri",
                "left": "center",
                "top": 6,
                "textStyle": {"fontSize": 13, "fontWeight": 700, "color": "#172b40"},
                "subtextStyle": {"fontSize": 9, "color": "#788490"},
            },
            "tooltip": {"trigger": "item"},
            "legend": {"type": "scroll", "bottom": 2, "left": "center", "textStyle": {"fontSize": 8}},
            "color": ["#20466d", "#5881aa", "#70a2d5", "#4d6f91"],
            "series": [{
                "type": "pie",
                "radius": ["43%", "68%"],
                "center": ["50%", "52%"],
                "itemStyle": {"borderColor": "#ffffff", "borderWidth": 3, "borderRadius": 5},
                "label": {"show": True, "formatter": "{d}%", "fontSize": 9},
                "data": [{"name": item, "value": round(values.get(item, 0), 2)} for item in funding_items],
            }],
            "graphic": [{
                "type": "text",
                "left": "center",
                "top": "47%",
                "style": {
                    "text": f"%{deposit_share:.1f}\\nmevduat",
                    "textAlign": "center",
                    "fill": "#172b40",
                    "fontSize": 12,
                    "fontWeight": 700,
                },
            }],
        }
        with columns[index % ncols]:
            st_echarts(options=option, height="330px", key=f"funding_composition_{index}_{group}")


def liquidity_stress_panel(period_label: str, selected_segments: list[str]) -> None:
    if not selected_segments:
        st.warning("Şok senaryosu için en az bir kırılım seçin")
        return
    st.markdown(
        "<div class='model-method-note'><b>Likidite ve fonlama şok senaryosu</b>"
        "<p>Mevduat çıkışı, toptan fonlamanın yenilenmeme payı ve maliyet "
        "şokunun 1 aylık likidite açığına, kredi/mevduat oranına ve "
        "fonlama maliyetine etkisini gösterir. LCR bileşenleri (HQLA/net "
        "çıkış) BDDK bülteninde ayrı yayınlanmadığı için likidite "
        "yeterlilik oranının kendisi yeniden hesaplanmaz.</p></div>",
        unsafe_allow_html=True,
    )
    stress_items = (
        "Mevduat (Katılım Fonu)",
        "Bankalara Borçlar",
        "Repo İşlemlerinden Sağlanan Fonlar",
        "İhraç Edilen Menkul Kıymetler",
        "Toplam Krediler",
        "Net Likidite Açığı / Fazlası · 1 Ay",
        "Kredi / Mevduat Oranı (%)",
    )
    data = fetch_series(period_label, period_label, tuple(selected_segments), stress_items)

    col1, col2, col3 = st.columns(3)
    with col1:
        outflow_pct = st.slider("Mevduat çıkışı (%)", 0, 20, 5, 1, key="stress_outflow")
    with col2:
        haircut_pct = st.slider("Toptan fonlamada yenilenmeyen pay (%)", 0, 50, 10, 5, key="stress_haircut")
    with col3:
        cost_bp = st.slider("Toptan fonlama maliyet şoku (bp)", 0, 1000, 500, 50, key="stress_cost")

    st.warning(
        "Şeffaf top-down duyarlılık: mevduat çıkışı 1 aylık likidite "
        "açığından ve mevduat tabanından doğrudan düşülür; toptan "
        "fonlamanın yenilenmeyen payı da açığa eklenir. Ek fonlama "
        "maliyeti, toptan fonlama stoğuna uygulanan basit puan × bp "
        "hesabıdır, gelir tablosuyla eşleştirilmez."
    )

    rows = []
    for group, subset in data.groupby("Kırılım", sort=False):
        values = {row.Gösterge: float(row.Değer) for row in subset.itertuples()}
        deposits = values.get("Mevduat (Katılım Fonu)", 0.0)
        banks_debt = values.get("Bankalara Borçlar", 0.0)
        repo = values.get("Repo İşlemlerinden Sağlanan Fonlar", 0.0)
        issued = values.get("İhraç Edilen Menkul Kıymetler", 0.0)
        loans = values.get("Toplam Krediler", 0.0)
        net_gap_1m = values.get("Net Likidite Açığı / Fazlası · 1 Ay", 0.0)
        loan_deposit = values.get("Kredi / Mevduat Oranı (%)", 0.0)
        wholesale = banks_debt + repo + issued
        deposit_loss = deposits * outflow_pct / 100
        wholesale_loss = wholesale * haircut_pct / 100
        stressed_gap = net_gap_1m - deposit_loss - wholesale_loss
        stressed_deposits = max(deposits - deposit_loss, 1e-9)
        stressed_loan_deposit = loans / stressed_deposits * 100
        extra_cost = wholesale * cost_bp / 10000
        rows.append({
            "Kırılım": group,
            "Mevduat (Mn TL)": round(deposits, 0),
            "Toptan fonlama (Mn TL)": round(wholesale, 0),
            "Baz net likidite açığı · 1 Ay (Mn TL)": round(net_gap_1m, 0),
            "Şoklu net likidite açığı · 1 Ay (Mn TL)": round(stressed_gap, 0),
            "Baz Kredi/Mevduat (%)": round(loan_deposit, 1),
            "Şoklu Kredi/Mevduat (%)": round(stressed_loan_deposit, 1),
            "Ek yıllık fonlama maliyeti (Mn TL)": round(extra_cost, 0),
        })
    _table(pd.DataFrame(rows), height=260)


def interest_rate_gap_panel(period_label: str, selected_segments: list[str]) -> None:
    if not selected_segments:
        st.warning("Faiz duyarlılığı için en az bir kırılım seçin")
        return
    st.warning(
        "Yaklaşık hesap: BDDK bülteni faiz yeniden fiyatlama vadesini "
        "yayınlamaz. Burada likidite nakit akışı açığı (7 gün/1 ay/3 ay/"
        "12 ay) yeniden fiyatlama gap'i için vekil olarak kullanılır; "
        "her dilimin ortasında yeniden fiyatlandığı ve kalan sürede yeni "
        "faizle çalıştığı varsayılır. Gerçek IRRBB/NFG hesabının yerine "
        "geçmez, yalnız yön ve büyüklük mertebesi göstergesidir."
    )
    gap_items = tuple(f"Net Likidite Açığı / Fazlası · {tenor}" for tenor in _RATE_GAP_TENORS)
    data = fetch_series(period_label, period_label, tuple(selected_segments), gap_items)
    shock_bp = st.slider("Faiz şoku (bp, paralel kaydırma)", -500, 500, 100, 25, key="rate_shock")

    rows = []
    for group, subset in data.groupby("Kırılım", sort=False):
        values = {row.Gösterge: float(row.Değer) for row in subset.itertuples()}
        total_impact = 0.0
        tenor_rows = []
        for tenor in _RATE_GAP_TENORS:
            gap = values.get(f"Net Likidite Açığı / Fazlası · {tenor}", 0.0)
            months = _RATE_GAP_TENOR_MONTHS[tenor]
            time_weight = (12 - months) / 12
            impact = gap * (shock_bp / 10_000) * time_weight
            total_impact += impact
            tenor_rows.append({
                "Kırılım": group,
                "Vade dilimi": tenor,
                "Likidite açığı (Mn TL)": round(gap, 0),
                "Yıl içi kalan süre ağırlığı": round(time_weight, 2),
                "Tahmini NFG etkisi (Mn TL)": round(impact, 0),
            })
        rows.append((group, total_impact, tenor_rows))
    detail_frame = pd.DataFrame([row for _, _, tenor_rows in rows for row in tenor_rows])
    summary_frame = pd.DataFrame([
        {"Kırılım": group, "Toplam tahmini NFG etkisi (Mn TL, 1 yıl ufku)": round(total, 0)}
        for group, total, _ in rows
    ])
    _table(summary_frame, height=140)
    _table(detail_frame, height=280)


def comparison_charts(data: pd.DataFrame, period_label: str) -> None:
    groups = list(data.groupby("Gösterge", sort=False))
    ncols = min(2, max(1, len(groups)))
    columns = st.columns(ncols)
    for index, (item, subset) in enumerate(groups):
        unit = subset.iloc[0]["Birim"]
        option = {
            "animationDuration": 350,
            "title": {
                "text": item,
                "subtext": f"{period_label} · {unit}",
                "left": 12,
                "top": 7,
                "textStyle": {"fontSize": 12, "fontWeight": 700, "color": "#172f47"},
                "subtextStyle": {"fontSize": 9, "color": "#7c8893"},
            },
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 120, "right": 25, "top": 58, "bottom": 22},
            "xAxis": {"type": "value", "name": unit, "splitLine": {"lineStyle": {"color": "#edf0f4"}}},
            "yAxis": {"type": "category", "data": list(subset["Kırılım"]), "axisLabel": {"fontSize": 9}},
            "series": [{
                "type": "bar",
                "data": [round(float(value), 3) for value in subset["Değer"]],
                "barMaxWidth": 28,
                "itemStyle": {"color": COLORS[index % len(COLORS)], "borderRadius": [0, 5, 5, 0]},
                "label": {"show": True, "position": "right", "fontSize": 9},
            }],
        }
        with columns[index % ncols]:
            st_echarts(
                options=option,
                height=f"{max(250, 100 + 34 * len(subset))}px",
                key=f"comparison_{index}_{item}",
            )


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
# Görünüm dispatcher (kaynaktaki `snapshot_subview`)
# ---------------------------------------------------------------------------

def _snapshot_subview(
    module_type: str,
    selected_view: str,
    period_label: str,
    selected_segments: list[str],
    selected_items: list[str],
) -> None:
    try:
        if selected_view == "Kırılım karşılaştırması":
            chart_type = st.selectbox(
                "Grafik türü", ["Sütun", "Daire"], key="snapshot_chart_type",
            )
            if chart_type == "Daire":
                capital_composition([period_label], selected_segments)
            else:
                data = snapshot_series(period_label, selected_segments, selected_items)
                comparison_charts(data, period_label)
            return
        if selected_view == "Sermaye bileşimi":
            capital_composition([period_label], selected_segments)
            return
        if selected_view == "Risk bileşimi":
            risk_composition(period_label, selected_segments)
            return
        if selected_view == "Rasyo formülü":
            ratio_formula_panel(period_label, selected_segments)
            return
        if selected_view == "Pozisyon yapısı":
            fx_position_panel(period_label, selected_segments)
            return
        if selected_view == "Likidite vade yapısı":
            liquidity_maturity_panel(period_label, selected_segments)
            return
        if selected_view == "Fonlama bileşimi":
            funding_composition_panel(period_label, selected_segments)
            return
        if selected_view == "Şok senaryosu":
            liquidity_stress_panel(period_label, selected_segments)
            return
        if selected_view == "Faiz duyarlılığı (yaklaşık)":
            interest_rate_gap_panel(period_label, selected_segments)
            return
        if selected_view == "Veri tablosu":
            if module_type == "Sermaye Yeterliliği":
                detail = fetch_detail(period_label, tuple(selected_segments))
            else:
                detail = snapshot_series(period_label, selected_segments, selected_items)
                detail["Dönem"] = detail["Etiket"]
                detail = detail[["Dönem", "Kırılım", "Gösterge", "Birim", "Değer"]]
            _table(detail, height=570)
            return
        data = snapshot_series(period_label, selected_segments, selected_items)
        quality_panel(data, 1)
    except Exception as exc:
        st.warning(f"Dönemsel görünüm oluşturulamadı: {exc}")


def render(module_type: str) -> None:
    _init_state(module_type)
    config = ANALYSIS_MODULES[module_type]
    st.markdown(
        f"<section class='analysis-page-heading'><span>{config['eyebrow']}</span>"
        f"<h2>Dönemsel analiz</h2><p>{config['description']}</p></section>",
        unsafe_allow_html=True,
    )
    period_label, selected_segments, selected_items = _filter_panel(module_type)
    st.markdown("<div class='view-label'>Dönemsel görünüm</div>", unsafe_allow_html=True)
    selected_view = st.selectbox(
        "Dönemsel görünüm", config["views"], key="snapshot_view", label_visibility="collapsed",
    )
    _snapshot_subview(module_type, selected_view, period_label, selected_segments, selected_items)

"""Streamlit giriş noktası -- kaynaktaki panel_server/app.py'nin
`dashboard`/`template` bölgesinin (satır ~356-434, ~2865-3001) karşılığı.

Sayfa yapılandırması, üst filtre (Risk alanı / Çalışma alanı) seçicileri
ve `views/` altındaki üç çalışma alanına yönlendiren basit dispatcher
burada toplanır. Ortak filtre state'i (`periods`/`segments`/`indicators`/
`snapshot_*`/...) `st.session_state` üzerinden ilgili view modülünde
yönetiliyor (bkz. views/snapshot.py, views/time_analysis.py).
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

load_dotenv(".env.local")
load_dotenv()

from data_access import ANALYSIS_MODULES
from styles import RAW_CSS
from views import model_lab_view, snapshot, time_analysis

st.set_page_config(
    page_title="Aylık Analiz · BDDK Veri Platformu",
    page_icon="favicon.svg",
    layout="wide",
)
st.markdown(f"<style>{RAW_CSS}</style>", unsafe_allow_html=True)

st.markdown(
    "<div class='page-heading'><span>BDDK VERİ PLATFORMU</span>"
    "<h1>Aylık Analiz</h1>"
    "<p>Resmî BDDK aylık bülteni ve TCMB makro serileriyle banka grubu risk analizi.</p></div>",
    unsafe_allow_html=True,
)

# --- Risk alanı (module_type) --------------------------------------------
module_options = list(ANALYSIS_MODULES)
st.session_state.setdefault("module_type", module_options[0])
st.session_state.setdefault("prev_module_type", st.session_state["module_type"])

module_type = st.radio(
    "Risk alanı", module_options, key="module_type", horizontal=True,
)

if module_type != st.session_state["prev_module_type"]:
    # Kaynaktaki `sync_analysis_module` karşılığı: modül değiştiğinde bağımlı
    # widget'ların varsayılanlarını modül konfigürasyonuna göre sıfırla.
    # (Şu an ANALYSIS_MODULES yalnız "Sermaye Yeterliliği"yi tanımladığı için
    # bu dal bugün hiç tetiklenmez; ileride ikinci modül eklenirse aktifleşir.)
    config = ANALYSIS_MODULES[module_type]
    st.session_state["indicators"] = list(config["defaults"])
    st.session_state["snapshot_indicators"] = list(config["defaults"])
    st.session_state["snapshot_view"] = config["views"][0]
    st.session_state["snapshot_chart_type"] = "Sütun"
    if module_type != "Sermaye Yeterliliği" and st.session_state.get("analysis_type") == "Analiz modeli":
        st.session_state["analysis_type"] = "Dönemsel analiz"
    st.session_state["prev_module_type"] = module_type
    st.rerun()

# --- Çalışma alanı (analysis_type) ----------------------------------------
# Tahmin modeli yalnız "Sermaye Yeterliliği" için kurulu.
analysis_options = (
    ["Dönemsel analiz", "Zaman analizi", "Analiz modeli"]
    if module_type == "Sermaye Yeterliliği"
    else ["Dönemsel analiz", "Zaman analizi"]
)
if st.session_state.get("analysis_type") not in analysis_options:
    st.session_state["analysis_type"] = analysis_options[0]

label_col, select_col = st.columns([1, 4])
with label_col:
    st.markdown(
        "<div class='analysis-selector-label' style='padding-top:10px;'>Çalışma alanı</div>",
        unsafe_allow_html=True,
    )
with select_col:
    analysis_type = st.selectbox(
        "Analiz türü", analysis_options, key="analysis_type", label_visibility="collapsed",
    )

st.divider()

# --- Dispatcher -------------------------------------------------------------
if analysis_type == "Dönemsel analiz":
    snapshot.render(module_type)
elif analysis_type == "Zaman analizi":
    time_analysis.render(module_type)
else:
    model_lab_view.render()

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

# Şu an tek modül kurulu (Sermaye Yeterliliği) -- kaynaktaki "Risk alanı"
# seçicisi tek seçenekle anlamsız olduğu için gösterilmiyor, değer sabit.
module_type = list(ANALYSIS_MODULES)[0]
st.session_state.setdefault("module_type", module_type)

analysis_options = ["Dönemsel analiz", "Zaman analizi", "Analiz modeli"]
if st.session_state.get("analysis_type") not in analysis_options:
    st.session_state["analysis_type"] = analysis_options[0]

title_col, nav_col = st.columns([2, 3])
with title_col:
    st.markdown(
        "<h1 class='compact-title'>Sermaye Yeterliliği Analizi</h1>",
        unsafe_allow_html=True,
    )
with nav_col:
    analysis_type = st.radio(
        "Çalışma alanı", analysis_options, key="analysis_type",
        horizontal=True, label_visibility="collapsed",
    )

st.divider()

# --- Dispatcher -------------------------------------------------------------
if analysis_type == "Dönemsel analiz":
    snapshot.render(module_type)
elif analysis_type == "Zaman analizi":
    time_analysis.render(module_type)
else:
    model_lab_view.render()

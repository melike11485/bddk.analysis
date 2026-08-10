"""Ortak, framework-seviyesi küçük Streamlit UI yardımcıları."""

from __future__ import annotations

import streamlit as st


def popover_multiselect(
    label: str,
    options: list[str],
    key: str,
    *,
    help: str | None = None,
) -> list[str]:
    """Çok sayıda seçenek arasından çoklu seçimi, kapalı bir buton
    arkasında (seçili sayıyı gösteren) açılır bir panelde sunar --
    doğrudan sayfada uzayan bir çip listesi yerine."""
    current = st.session_state.get(key, [])
    count_label = f"{label} · {len(current)} seçili" if current else f"{label} · seçilmedi"
    with st.popover(count_label, use_container_width=True, help=help):
        st.multiselect(label, options, key=key, label_visibility="collapsed")
    return st.session_state.get(key, [])


def popover_select(
    label: str,
    options: list[str],
    key: str,
    *,
    help: str | None = None,
    on_change=None,
) -> str:
    """Tek seçimlik bir seçeneği, kapalı bir buton arkasında (seçili değeri
    gösteren) açılır bir panelde sunar -- sayfada yer kaplayan tam genişlikte
    bir selectbox yerine."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    current = st.session_state[key]
    with st.popover(f"{label} · {current}", use_container_width=True, help=help):
        st.selectbox(label, options, key=key, label_visibility="collapsed", on_change=on_change)
    return st.session_state[key]

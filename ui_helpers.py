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

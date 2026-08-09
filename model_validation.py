"""Tahmin ufku nedeniyle oluşabilecek zaman sızıntısını önleyen veri bölmeleri."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class TemporalHoldout:
    development: pd.DataFrame
    holdout: pd.DataFrame
    purged: pd.DataFrame
    holdout_start: pd.Period
    development_last_period: pd.Period


def split_temporal_holdout(
    data: pd.DataFrame,
    *,
    holdout_months: int = 24,
    target_horizon_months: int = 1,
    period_column: str = "Dönem",
) -> TemporalHoldout:
    """Son ayları kilitler ve hedefi test dönemine taşan eğitim satırlarını siler."""

    if period_column not in data:
        raise ValueError(f"Eksik dönem sütunu: {period_column}")
    if holdout_months < 6:
        raise ValueError("Bağımsız test dönemi en az 6 ay olmalıdır")
    if target_horizon_months <= 0:
        raise ValueError("Tahmin ufku pozitif olmalıdır")

    prepared = data.copy()
    prepared[period_column] = prepared[period_column].map(pd.Period)
    latest = prepared[period_column].max()
    earliest = prepared[period_column].min()
    holdout_start = latest - holdout_months + 1
    if holdout_start <= earliest:
        raise ValueError("Geliştirme ve test için yeterli dönem yok")

    holdout_mask = prepared[period_column].ge(holdout_start)
    pre_holdout = prepared.loc[~holdout_mask].copy()
    target_period = pre_holdout[period_column] + target_horizon_months
    purge_mask = target_period.ge(holdout_start)

    development = pre_holdout.loc[~purge_mask].copy()
    purged = pre_holdout.loc[purge_mask].copy()
    holdout = prepared.loc[holdout_mask].copy()
    if development.empty:
        raise ValueError("Purge sonrasında geliştirme gözlemi kalmadı")

    development_last = development[period_column].max()
    if development_last + target_horizon_months >= holdout_start:
        raise AssertionError("Geliştirme hedefi bağımsız test dönemine taşıyor")

    return TemporalHoldout(
        development=development,
        holdout=holdout,
        purged=purged,
        holdout_start=holdout_start,
        development_last_period=development_last,
    )

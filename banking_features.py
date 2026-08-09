"""BDDK aylık verilerinden denetlenebilir bankacılık risk özellikleri üretir."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from bddk_catalog import BDDK_LABEL_TO_KEY


def pivot_bddk_long(
    data: pd.DataFrame,
    *,
    label_to_key: Mapping[str, str] = BDDK_LABEL_TO_KEY,
    period_column: str = "Dönem",
    group_column: str = "Kırılım",
    label_column: str = "Gösterge",
    value_column: str = "Değer",
    strict: bool = False,
) -> pd.DataFrame:
    """Panel/BDDK uzun formatını standart model martı geniş formatına çevirir."""

    required = {period_column, group_column, label_column, value_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")

    prepared = data.copy()
    prepared[period_column] = prepared[period_column].map(pd.Period)
    prepared["_key"] = prepared[label_column].map(label_to_key)
    unknown = sorted(prepared.loc[prepared["_key"].isna(), label_column].unique())
    if strict and unknown:
        raise KeyError("Eşlenmeyen BDDK kalemleri: " + ", ".join(unknown))
    prepared = prepared.loc[prepared["_key"].notna()].copy()
    if prepared.duplicated([period_column, group_column, "_key"]).any():
        raise ValueError("Aynı dönem, kırılım ve kalem için birden fazla değer var")
    if prepared.empty:
        return pd.DataFrame(columns=[period_column, group_column])

    wide = (
        prepared.pivot(
            index=[period_column, group_column],
            columns="_key",
            values=value_column,
        )
        .rename_axis(columns=None)
        .reset_index()
        .sort_values([group_column, period_column])
        .reset_index(drop=True)
    )
    return wide


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    *,
    scale: float = 100.0,
) -> pd.Series:
    valid = denominator.notna() & denominator.gt(0) & numerator.notna()
    result = pd.Series(np.nan, index=numerator.index, dtype=float)
    result.loc[valid] = (
        scale * numerator.loc[valid].astype(float) / denominator.loc[valid].astype(float)
    )
    return result


def _exact_calendar_lag(
    data: pd.DataFrame,
    *,
    value_column: str,
    months: int,
    period_column: str,
    group_column: str,
) -> pd.Series:
    lookup = data[[group_column, period_column, value_column]].rename(
        columns={
            period_column: "_lookup_period",
            value_column: "_lagged_value",
        }
    )
    keys = data[[group_column, period_column]].copy()
    keys["_row_id"] = np.arange(len(keys))
    keys["_lookup_period"] = keys[period_column] - months
    matched = keys.merge(
        lookup,
        how="left",
        on=[group_column, "_lookup_period"],
        validate="many_to_one",
    ).sort_values("_row_id")
    return matched["_lagged_value"].set_axis(data.index)


def _add_growth(
    data: pd.DataFrame,
    *,
    value_column: str,
    output_column: str,
    months: int,
    period_column: str,
    group_column: str,
) -> None:
    if value_column not in data:
        return
    lagged = _exact_calendar_lag(
        data,
        value_column=value_column,
        months=months,
        period_column=period_column,
        group_column=group_column,
    )
    data[output_column] = _safe_ratio(
        data[value_column] - lagged,
        lagged,
        scale=100.0,
    )


def build_banking_features(
    data: pd.DataFrame,
    *,
    period_column: str = "Dönem",
    group_column: str = "Kırılım",
) -> pd.DataFrame:
    """Mevcut standart sütunlardan üretilebilen oran ve büyümeleri hesaplar.

    Fonksiyon yalnız bulunan girdilerden özellik üretir. BDDK'nın yayımladığı
    resmi oranlar korunur; yeniden hesaplanan değerler ``*_calculated`` veya
    ``*_proxy`` ekiyle açıkça ayrılır.
    """

    required = {period_column, group_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")

    result = data.copy()
    result[period_column] = result[period_column].map(pd.Period)
    if result.duplicated([group_column, period_column]).any():
        raise ValueError("Her kırılım ve dönem için yalnız bir satır olmalıdır")
    result = result.sort_values([group_column, period_column]).reset_index(drop=True)

    def add_ratio(
        output: str,
        numerator: str,
        denominator: str,
    ) -> None:
        if numerator in result and denominator in result:
            result[output] = _safe_ratio(result[numerator], result[denominator])

    add_ratio("syr_calculated_pct", "legal_equity", "total_rwa")
    if {"syr", "syr_calculated_pct"}.issubset(result.columns):
        result["syr_reconciliation_gap_pp"] = (
            result["syr"] - result["syr_calculated_pct"]
        )

    add_ratio("credit_rwa_share_pct", "credit_rwa", "total_rwa")
    add_ratio("market_rwa_share_pct", "market_rwa", "total_rwa")
    add_ratio("operational_rwa_share_pct", "operational_rwa", "total_rwa")

    # Bu yalnız bilanço kredilerine göre bir vekildir; resmi TGA oranının yerini almaz.
    add_ratio("npl_to_loans_proxy_pct", "npl", "loans_total")
    if {"npl_ratio", "npl_to_loans_proxy_pct"}.issubset(result.columns):
        result["npl_proxy_gap_pp"] = (
            result["npl_ratio"] - result["npl_to_loans_proxy_pct"]
        )

    allowance_columns = [
        column
        for column in ("stage1_allowance", "stage2_allowance", "stage3_allowance")
        if column in result
    ]
    if allowance_columns:
        result["allowances_observed_total"] = result[allowance_columns].sum(
            axis=1, min_count=1
        )
        add_ratio(
            "allowances_to_loans_intensity_pct",
            "allowances_observed_total",
            "loans_total",
        )
    for stage in (1, 2, 3):
        add_ratio(
            f"stage{stage}_allowance_to_loans_intensity_pct",
            f"stage{stage}_allowance",
            "loans_total",
        )

    add_ratio(
        "fx_net_position_to_equity_calculated_pct",
        "fx_net_position",
        "legal_equity",
    )
    if {
        "fx_net_position_equity",
        "fx_net_position_to_equity_calculated_pct",
    }.issubset(result.columns):
        result["fx_position_ratio_gap_pp"] = (
            result["fx_net_position_equity"]
            - result["fx_net_position_to_equity_calculated_pct"]
        )
    add_ratio("fx_loan_share_pct", "loans_fx", "loans_total")
    add_ratio("deposit_dollarization_pct", "deposits_fx", "deposits_total")

    add_ratio(
        "loan_to_deposit_calculated_pct",
        "loans_total",
        "deposits_total",
    )
    if {
        "loan_to_deposit_ratio",
        "loan_to_deposit_calculated_pct",
    }.issubset(result.columns):
        result["loan_to_deposit_gap_pp"] = (
            result["loan_to_deposit_ratio"]
            - result["loan_to_deposit_calculated_pct"]
        )

    nondeposit_columns = [
        column
        for column in ("banks_debt", "repo_funding", "issued_securities")
        if column in result
    ]
    if nondeposit_columns:
        result["observable_nondeposit_funding"] = result[nondeposit_columns].sum(
            axis=1, min_count=1
        )
        if "deposits_total" in result:
            result["observable_funding_total"] = (
                result["deposits_total"] + result["observable_nondeposit_funding"]
            )
            add_ratio(
                "observable_nondeposit_funding_share_pct",
                "observable_nondeposit_funding",
                "observable_funding_total",
            )

    for column in (
        "loans_total",
        "loans_tl",
        "loans_fx",
        "npl",
        "legal_equity",
        "total_rwa",
        "deposits_total",
        "deposits_fx",
    ):
        _add_growth(
            result,
            value_column=column,
            output_column=f"{column}_mom_pct",
            months=1,
            period_column=period_column,
            group_column=group_column,
        )
        _add_growth(
            result,
            value_column=column,
            output_column=f"{column}_yoy_pct",
            months=12,
            period_column=period_column,
            group_column=group_column,
        )

    if {"loans_tl_yoy_pct", "cpi_yoy"}.issubset(result.columns):
        result["real_tl_loan_growth_yoy_approx_pp"] = (
            result["loans_tl_yoy_pct"] - result["cpi_yoy"]
        )

    if {"loans_fx", "usdtry"}.issubset(result.columns):
        valid_fx = result["usdtry"].gt(0)
        result["fx_loans_usd_amount_proxy"] = np.nan
        result.loc[valid_fx, "fx_loans_usd_amount_proxy"] = (
            result.loc[valid_fx, "loans_fx"] / result.loc[valid_fx, "usdtry"]
        )
        _add_growth(
            result,
            value_column="fx_loans_usd_amount_proxy",
            output_column="fx_loans_usd_amount_yoy_pct",
            months=12,
            period_column=period_column,
            group_column=group_column,
        )

    if {"monthly_net_profit", "legal_equity"}.issubset(result.columns):
        opening_equity = _exact_calendar_lag(
            result,
            value_column="legal_equity",
            months=1,
            period_column=period_column,
            group_column=group_column,
        )
        result["monthly_profit_to_opening_equity_pct"] = _safe_ratio(
            result["monthly_net_profit"],
            opening_equity,
        )

    return result


def available_engineered_features(
    data: pd.DataFrame,
    *,
    suffixes: Sequence[str] = ("_pct", "_pp"),
) -> list[str]:
    """Model taramasına girebilecek üretilmiş sayısal sütunları listeler."""

    return [
        column
        for column in data.select_dtypes(include="number").columns
        if any(column.endswith(suffix) for suffix in suffixes)
    ]

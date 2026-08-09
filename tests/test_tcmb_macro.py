import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tcmb_macro import (  # noqa: E402
    _parse_evds_items,
    build_monthly_macro_features,
    parse_policy_rate_html,
)


def test_parse_policy_rate_html_uses_repo_rate_column():
    html = """
    <table id="midTable">
      <tr><th>Tarih</th><th>Borç Alma</th><th>Borç Verme</th></tr>
      <tr><td>23.01.2026</td><td>-</td><td>37,00</td></tr>
      <tr><td>12.12.2025</td><td>-</td><td>38.00</td></tr>
    </table>
    """
    result = parse_policy_rate_html(html)
    assert result["policy_rate"].tolist() == [38.0, 37.0]
    assert result["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-12-12",
        "2026-01-23",
    ]


def test_evds_parser_accepts_normalized_series_key():
    result = _parse_evds_items(
        {
            "items": [
                {"Tarih": "31-01-2024", "TP_DK_USD_S_YTL": "30.25"},
                {"Tarih": "29-02-2024", "TP_DK_USD_S_YTL": "31.10"},
            ]
        },
        series_code="TP.DK.USD.S.YTL",
        value_name="usdtry",
    )
    assert result["usdtry"].tolist() == [30.25, 31.10]


def test_monthly_features_delay_cpi_but_not_month_end_fx():
    periods = pd.period_range("2023-01", "2024-03", freq="M")
    dates = periods.to_timestamp("M")
    usdtry = pd.DataFrame(
        {"date": dates, "usdtry": np.linspace(18.0, 32.0, len(dates))}
    )
    cpi = pd.DataFrame(
        {"date": dates, "cpi_index": np.linspace(100.0, 140.0, len(dates))}
    )
    policy = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-20", "2023-06-23"]),
            "policy_rate": [9.0, 15.0],
        }
    )

    result = build_monthly_macro_features(
        start="2023-01-01",
        end="2024-03-31",
        usdtry=usdtry,
        cpi=cpi,
        policy_events=policy,
    ).set_index("source_period")

    assert pd.notna(result.loc[pd.Period("2023-02"), "usdtry_change_pct"])
    assert pd.isna(result.loc[pd.Period("2024-01"), "cpi_yoy_available"])
    assert (
        result.loc[pd.Period("2024-02"), "cpi_yoy_available"]
        == result.loc[pd.Period("2024-01"), "cpi_yoy_reference"]
    )
    assert result.loc[pd.Period("2023-05"), "policy_rate_month_end"] == 9.0
    assert result.loc[pd.Period("2023-06"), "policy_rate_month_end"] == 15.0

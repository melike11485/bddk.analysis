from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rating_features import (  # noqa: E402
    build_monthly_rating_features,
    normalize_rating_events,
    parse_tradingeconomics_rating_html,
)


def test_tradingeconomics_table_is_parsed() -> None:
    html = """
    <table>
      <tr><th>Agency</th><th>Rating</th><th>Outlook</th><th>Date</th></tr>
      <tr><td>Moody's</td><td>Ba3</td><td>Stable</td><td>Jul 25 2025</td></tr>
      <tr><td>S&amp;P</td><td>BB-</td><td>Stable</td><td>Nov 01 2024</td></tr>
    </table>
    """
    parsed = parse_tradingeconomics_rating_html(html)
    assert parsed["agency"].tolist() == ["S&P", "Moody's"]
    assert parsed["rating"].tolist() == ["BB-", "Ba3"]


def test_dbrs_high_low_notation_is_normalized() -> None:
    normalized = normalize_rating_events(pd.DataFrame({
        "agency": ["DBRS", "DBRS"],
        "rating": ["BB (low)", "BB (high)"],
        "outlook": ["Stable", "Stable"],
        "event_date": ["2025-01-01", "2025-02-01"],
    }))
    assert normalized["rating_notch"].tolist() == [9.0, 11.0]


def test_monthly_rating_features_use_only_known_events() -> None:
    events = pd.DataFrame({
        "agency": ["S&P", "S&P", "Moody's", "Moody's"],
        "rating": ["B+", "BB-", "B1", "Ba3"],
        "outlook": ["Positive", "Stable", "Positive", "Stable"],
        "event_date": ["2024-05-03", "2024-11-01", "2024-07-19", "2025-07-25"],
    })
    monthly = build_monthly_rating_features(
        events,
        periods=["2024-06", "2024-12", "2025-08"],
    )
    assert monthly.loc[0, "sovereign_rating_agency_count"] == 1
    assert monthly.loc[1, "sovereign_rating_median_notch"] == 8.5
    assert monthly.loc[2, "sovereign_rating_median_notch"] == 9.0
    assert monthly.loc[2, "sovereign_upgrade_events"] == 0

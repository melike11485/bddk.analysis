"""Trading Economics ülke notu olaylarını aylık model özelliklerine dönüştürür."""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Iterable

import numpy as np
import pandas as pd
import requests


TRADING_ECONOMICS_TURKEY_RATING_URL = (
    "https://tr.tradingeconomics.com/turkey/rating"
)


RATING_NOTCH = {
    # S&P / Fitch ölçeği
    "AAA": 21, "AA+": 20, "AA": 19, "AA-": 18,
    "A+": 17, "A": 16, "A-": 15,
    "BBB+": 14, "BBB": 13, "BBB-": 12,
    "BB+": 11, "BB": 10, "BB-": 9,
    "B+": 8, "B": 7, "B-": 6,
    "CCC+": 5, "CCC": 4, "CCC-": 3,
    "CC": 2, "C": 1, "D": 0,
    # Moody's ölçeği
    "AAA_MOODYS": 21,
    "AA1": 20, "AA2": 19, "AA3": 18,
    "A1": 17, "A2": 16, "A3": 15,
    "BAA1": 14, "BAA2": 13, "BAA3": 12,
    "BA1": 11, "BA2": 10, "BA3": 9,
    "B1": 8, "B2": 7, "B3": 6,
    "CAA1": 5, "CAA2": 4, "CAA3": 3,
    "CA": 2,
}

OUTLOOK_SCORE = {
    "POSITIVE": 1.0,
    "POSITIVE WATCH": 1.0,
    "STABLE": 0.0,
    "UNDER REVIEW": 0.0,
    "NEGATIVE": -1.0,
    "NEGATIVE WATCH": -1.0,
}


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_cell = False
        self.current_cell: list[str] = []
        self.current_row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"td", "th"}:
            self.in_cell = True
            self.current_cell = []
        elif tag == "tr":
            self.current_row = []

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self.in_cell:
            value = " ".join(" ".join(self.current_cell).split())
            self.current_row.append(value)
            self.in_cell = False
        elif tag == "tr" and self.current_row:
            self.rows.append(self.current_row)


def parse_tradingeconomics_rating_html(html: str) -> pd.DataFrame:
    """Sayfadaki kurum, not, görünüm ve tarih tablosunu ayrıştırır."""

    parser = _TableParser()
    parser.feed(html)
    rows = [row for row in parser.rows if len(row) >= 4]
    header_index = next(
        (
            index
            for index, row in enumerate(rows)
            if [cell.lower() for cell in row[:4]]
            == ["agency", "rating", "outlook", "date"]
        ),
        None,
    )
    if header_index is None:
        raise ValueError("Trading Economics not tablosunun şeması bulunamadı")
    records = rows[header_index + 1:]
    frame = pd.DataFrame(
        [row[:4] for row in records],
        columns=["agency", "rating", "outlook", "event_date"],
    )
    frame["event_date"] = pd.to_datetime(frame["event_date"], errors="coerce")
    frame = frame.loc[frame["event_date"].notna()].copy()
    if frame.empty:
        raise ValueError("Trading Economics not tablosunda geçerli olay bulunamadı")
    frame["source_url"] = TRADING_ECONOMICS_TURKEY_RATING_URL
    return frame.sort_values("event_date").reset_index(drop=True)


def fetch_tradingeconomics_rating_events(
    *,
    timeout: int = 30,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Halka açık sayfayı indirir; şema değişirse sessizce yanlış veri üretmez."""

    client = session or requests.Session()
    response = client.get(
        TRADING_ECONOMICS_TURKEY_RATING_URL,
        timeout=timeout,
        headers={"User-Agent": "aylik-analiz/1.0 research"},
    )
    response.raise_for_status()
    return parse_tradingeconomics_rating_html(response.text)


def _rating_to_notch(agency: str, rating: str) -> float:
    normalized = " ".join(str(rating).upper().replace("(HIGH)", "+").replace(
        "(LOW)", "-"
    ).split()).replace(" ", "")
    if agency.upper().startswith("MOODY"):
        if normalized == "AAA":
            normalized = "AAA_MOODYS"
    return float(RATING_NOTCH.get(normalized, np.nan))


def normalize_rating_events(events: pd.DataFrame) -> pd.DataFrame:
    """Farklı kuruluşların harf notlarını ortak sıralı kademeye çevirir."""

    required = {"agency", "rating", "outlook", "event_date"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"Eksik sütunlar: {', '.join(sorted(missing))}")
    result = events.copy()
    result["event_date"] = pd.to_datetime(result["event_date"]).dt.normalize()
    result["rating_notch"] = [
        _rating_to_notch(agency, rating)
        for agency, rating in zip(result["agency"], result["rating"])
    ]
    result["outlook_score"] = (
        result["outlook"].astype(str).str.upper().map(OUTLOOK_SCORE)
    )
    result = result.sort_values(["agency", "event_date"]).reset_index(drop=True)
    result["rating_change"] = result.groupby("agency")["rating_notch"].diff()
    result["downgrade_event"] = result["rating_change"].lt(0).astype(int)
    result["upgrade_event"] = result["rating_change"].gt(0).astype(int)
    return result


def build_monthly_rating_features(
    events: pd.DataFrame,
    *,
    periods: Iterable[pd.Period | str],
) -> pd.DataFrame:
    """Her ay sonu itibarıyla kuruluşların son bilinen notlarını birleştirir."""

    normalized = normalize_rating_events(events)
    rows: list[dict[str, object]] = []
    for raw_period in periods:
        period = pd.Period(raw_period, freq="M")
        month_end = pd.Timestamp(period.end_time).normalize()
        known = normalized.loc[normalized["event_date"].le(month_end)]
        latest = (
            known.sort_values("event_date")
            .groupby("agency", as_index=False)
            .tail(1)
        )
        month_events = normalized.loc[
            normalized["event_date"].dt.to_period("M").eq(period)
        ]
        rows.append({
            "Dönem": period,
            "sovereign_rating_median_notch": latest["rating_notch"].median(),
            "sovereign_rating_min_notch": latest["rating_notch"].min(),
            "sovereign_outlook_mean": latest["outlook_score"].mean(),
            "sovereign_downgrade_events": int(month_events["downgrade_event"].sum()),
            "sovereign_upgrade_events": int(month_events["upgrade_event"].sum()),
            "sovereign_rating_agency_count": int(latest["rating_notch"].notna().sum()),
        })
    return pd.DataFrame(rows)

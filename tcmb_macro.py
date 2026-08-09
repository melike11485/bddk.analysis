"""TCMB'den sızıntısız aylık makro model girdileri üretir."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
import os
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests

from rating_features import (
    build_monthly_rating_features,
    fetch_tradingeconomics_rating_events,
    normalize_rating_events,
)


# TCMB, EVDS'yi 2026'da eski "service/evds" REST uç noktasından yeni bir
# web uygulamasına (v3) taşıdı. Yeni servis standart "?param=value" sorgu
# dizesini kabul etmiyor; "series=...&startDate=..." literal olarak yolun
# bir parçası olmalı (bkz. showDocument?docId=8'deki resmî API kılavuzu).
# Kimlik doğrulama (key header) değişmedi.
EVDS_URL = "https://evds3.tcmb.gov.tr/igmevdsms-dis"
POLICY_RATE_URL = (
    "https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB%20TR/Main%20Menu/"
    "Temel%20Faaliyetler/Para%20Politikasi/"
    "Merkez%20Bankasi%20Faiz%20Oranlari/1%20Hafta%20Repo"
)
# EVDS anahtarı olmadan da çalışan, herkese açık günlük kur XML'i. Geçmiş
# tarihler için /kurlar/YYYYMM/DDMMYYYY.xml, bugün için /kurlar/today.xml.
KURLAR_BASE_URL = "https://www.tcmb.gov.tr/kurlar"
USDTRY_SERIES = "TP.DK.USD.S.YTL"
CPI_SERIES = "TP.FG.J0"


class TCMBDataError(RuntimeError):
    """TCMB kaynağı okunamadığında yükseltilir."""


@dataclass
class TCMBMacroResult:
    frame: pd.DataFrame
    source_status: pd.DataFrame
    errors: list[str] = field(default_factory=list)


class _PolicyTableParser(HTMLParser):
    """Yalnız TCMB'nin ``midTable`` tablosundaki hücreleri toplar."""

    def __init__(self) -> None:
        super().__init__()
        self.in_target_table = False
        self.in_cell = False
        self.current_cell: list[str] = []
        self.current_row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attributes = dict(attrs)
        if tag == "table" and attributes.get("id") == "midTable":
            self.in_target_table = True
        elif self.in_target_table and tag == "tr":
            self.current_row = []
        elif self.in_target_table and tag in {"td", "th"}:
            self.in_cell = True
            self.current_cell = []

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.in_target_table and tag in {"td", "th"} and self.in_cell:
            value = " ".join("".join(self.current_cell).split())
            self.current_row.append(value)
            self.in_cell = False
        elif self.in_target_table and tag == "tr":
            if self.current_row:
                self.rows.append(self.current_row)
            self.current_row = []
        elif self.in_target_table and tag == "table":
            self.in_target_table = False


def _parse_numeric(value: object) -> float:
    text = str(value).strip().replace(" ", "")
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    return float(pd.to_numeric(text, errors="raise"))


def parse_policy_rate_html(html: str) -> pd.DataFrame:
    """TCMB 1 hafta repo tablosunu tarih ve politika faizi serisine çevirir."""

    parser = _PolicyTableParser()
    parser.feed(html)
    records: list[dict[str, object]] = []
    for row in parser.rows:
        if len(row) < 2 or row[0].casefold() == "tarih":
            continue
        date = pd.to_datetime(row[0], dayfirst=True, errors="coerce")
        try:
            rate = _parse_numeric(row[-1])
        except (TypeError, ValueError):
            rate = np.nan
        if pd.notna(date) and pd.notna(rate):
            records.append(
                {"date": pd.Timestamp(date), "policy_rate": float(rate)}
            )
    if not records:
        raise TCMBDataError("TCMB 1 hafta repo tablosunda veri bulunamadı")
    return (
        pd.DataFrame(records)
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )


def _parse_evds_items(
    payload: dict[str, Any],
    *,
    series_code: str,
    value_name: str,
) -> pd.DataFrame:
    items = payload.get("items")
    if not isinstance(items, list):
        raise TCMBDataError("EVDS yanıtında 'items' listesi bulunamadı")
    normalized = series_code.replace(".", "_")
    records: list[dict[str, object]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        date = pd.to_datetime(
            item.get("Tarih") or item.get("DATE"),
            dayfirst=True,
            errors="coerce",
        )
        raw_value = item.get(series_code)
        if raw_value is None:
            raw_value = item.get(normalized)
        if raw_value is None:
            matching_key = next(
                (
                    key
                    for key in item
                    if str(key).replace(".", "_").upper()
                    == normalized.upper()
                ),
                None,
            )
            raw_value = item.get(matching_key) if matching_key else None
        try:
            value = _parse_numeric(raw_value)
        except (TypeError, ValueError):
            value = np.nan
        if pd.notna(date) and pd.notna(value):
            records.append(
                {"date": pd.Timestamp(date), value_name: float(value)}
            )
    if not records:
        raise TCMBDataError(f"EVDS {series_code} serisinde sonlu veri bulunamadı")
    return (
        pd.DataFrame(records)
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )


def fetch_evds_series(
    series_code: str,
    *,
    value_name: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    api_key: str,
    session: requests.Session | None = None,
    frequency: int = 5,
) -> pd.DataFrame:
    """Tek EVDS serisini resmî web servisinden çeker.

    `frequency` EVDS'in kendi frekans kodudur (1 günlük, 3 haftalık,
    5 aylık, ...); varsayılan 5 (aylık) mevcut çağıranların davranışını
    değiştirmez.
    """

    if not api_key.strip():
        raise TCMBDataError("TCMB EVDS API anahtarı tanımlı değil")
    client = session or requests.Session()
    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end)
    # Yeni EVDS v3 servisi query string'i değil, "series=...&param=..."
    # dizesini doğrudan yolun parçası olarak bekliyor; requests'in params=
    # ile ürettiği "?..." biçimini kabul etmiyor (400 Bad Request).
    query = (
        f"series={series_code}"
        f"&startDate={start_date:%d-%m-%Y}"
        f"&endDate={end_date:%d-%m-%Y}"
        "&type=json"
        f"&frequency={frequency}"
        "&aggregationTypes=last"
    )
    response = client.get(
        f"{EVDS_URL}/{query}",
        headers={"key": api_key.strip()},
        timeout=45,
    )
    response.raise_for_status()
    return _parse_evds_items(
        response.json(),
        series_code=series_code,
        value_name=value_name,
    )


def fetch_policy_rate_events(
    *, session: requests.Session | None = None
) -> pd.DataFrame:
    client = session or requests.Session()
    response = client.get(POLICY_RATE_URL, timeout=45)
    response.raise_for_status()
    return parse_policy_rate_html(response.text)


def _fetch_usd_selling_rate(
    date: pd.Timestamp, *, session: requests.Session
) -> float | None:
    """Tek bir günün USD satış kurunu herkese açık kur XML'inden okur.

    Hafta sonu/resmi tatil gibi bülten yayımlanmayan günlerde TCMB 404
    döner; bu durumda None dönülür, çağıran taraf geriye doğru dener.
    """

    url = f"{KURLAR_BASE_URL}/{date:%Y%m}/{date:%d%m%Y}.xml"
    try:
        response = session.get(url, timeout=15)
        if response.status_code != 200:
            return None
        root = ElementTree.fromstring(response.content)
        currency = root.find(".//Currency[@Kod='USD']")
        if currency is None:
            return None
        selling = currency.findtext("ForexSelling")
        if not selling:
            return None
        value = float(selling)
        return value if np.isfinite(value) and value > 0 else None
    except (requests.RequestException, ElementTree.ParseError, ValueError):
        return None


def fetch_usdtry_month_end_public(
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    session: requests.Session | None = None,
    max_workers: int = 8,
    max_lookback_days: int = 7,
) -> pd.DataFrame:
    """EVDS anahtarı gerektirmeyen, herkese açık kur XML'inden ay sonu USD/TRY.

    Her ay için ay sonundan geriye doğru en fazla `max_lookback_days` gün
    denenir (hafta sonu/resmi tatil boşlukları için); ilk bulunan iş günü
    o ayın değeri sayılır.
    """

    client = session or requests.Session()
    months = pd.period_range(
        pd.Timestamp(start).to_period("M"),
        pd.Timestamp(end).to_period("M"),
        freq="M",
    )

    def _resolve_month(period: pd.Period) -> tuple[pd.Period, float | None]:
        for offset in range(max_lookback_days + 1):
            candidate = period.end_time.normalize() - pd.Timedelta(days=offset)
            rate = _fetch_usd_selling_rate(candidate, session=client)
            if rate is not None:
                return period, rate
        return period, None

    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for period, rate in executor.map(_resolve_month, months):
            if rate is not None:
                records.append(
                    {"date": period.end_time.normalize(), "usdtry": rate}
                )
    if not records:
        raise TCMBDataError(
            "Herkese açık kur XML akışından hiçbir ay için veri alınamadı"
        )
    return (
        pd.DataFrame(records)
        .sort_values("date")
        .reset_index(drop=True)
    )


def build_monthly_macro_features(
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    usdtry: pd.DataFrame | None = None,
    cpi: pd.DataFrame | None = None,
    policy_events: pd.DataFrame | None = None,
    rating_events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Makro serileri ay sonuna taşır ve yayın gecikmesini açıkça uygular."""

    monthly_index = pd.period_range(
        pd.Timestamp(start).to_period("M"),
        pd.Timestamp(end).to_period("M"),
        freq="M",
    )
    frame = pd.DataFrame({"source_period": monthly_index})

    if usdtry is not None and not usdtry.empty:
        monthly_usd = (
            usdtry.assign(
                source_period=pd.to_datetime(usdtry["date"]).dt.to_period("M")
            )
            .groupby("source_period")["usdtry"]
            .last()
            .reindex(monthly_index)
        )
        frame["usdtry_month_end"] = monthly_usd.to_numpy()
        frame["usdtry_change_pct"] = (
            100 * np.log(monthly_usd).diff()
        ).to_numpy()
    else:
        frame["usdtry_month_end"] = np.nan
        frame["usdtry_change_pct"] = np.nan

    if cpi is not None and not cpi.empty:
        monthly_cpi = (
            cpi.assign(
                source_period=pd.to_datetime(cpi["date"]).dt.to_period("M")
            )
            .groupby("source_period")["cpi_index"]
            .last()
            .reindex(monthly_index)
        )
        cpi_yoy = 100 * (monthly_cpi / monthly_cpi.shift(12) - 1)
        frame["cpi_index"] = monthly_cpi.to_numpy()
        frame["cpi_yoy_reference"] = cpi_yoy.to_numpy()
        # t ayına ilişkin TÜFE bir sonraki ay yayımlanır. t+1 hedefini
        # tahmin ederken yalnız t ayında zaten yayımlanmış t-1 TÜFE'si kullanılır.
        frame["cpi_yoy_available"] = cpi_yoy.shift(1).to_numpy()
    else:
        frame["cpi_index"] = np.nan
        frame["cpi_yoy_reference"] = np.nan
        frame["cpi_yoy_available"] = np.nan

    if policy_events is not None and not policy_events.empty:
        events = policy_events.copy()
        events["date"] = pd.to_datetime(events["date"])
        events = events.sort_values("date").set_index("date")
        daily_index = pd.date_range(
            monthly_index[0].start_time,
            monthly_index[-1].end_time.normalize(),
            freq="D",
        )
        daily_rate = (
            events["policy_rate"]
            .reindex(events.index.union(daily_index))
            .sort_index()
            .ffill()
            .reindex(daily_index)
        )
        monthly_policy = daily_rate.groupby(
            daily_rate.index.to_period("M")
        ).last().reindex(monthly_index)
        frame["policy_rate_month_end"] = monthly_policy.to_numpy()
        frame["policy_rate_change_pp"] = monthly_policy.diff().to_numpy()
    else:
        frame["policy_rate_month_end"] = np.nan
        frame["policy_rate_change_pp"] = np.nan

    if rating_events is not None and not rating_events.empty:
        normalized = normalize_rating_events(rating_events)
        monthly_rating = build_monthly_rating_features(
            normalized, periods=monthly_index
        ).set_index("Dönem").reindex(monthly_index)
        frame["sovereign_rating_median_notch"] = monthly_rating[
            "sovereign_rating_median_notch"
        ].to_numpy()
        frame["sovereign_outlook_mean"] = monthly_rating[
            "sovereign_outlook_mean"
        ].to_numpy()
        frame["sovereign_downgrade_events"] = monthly_rating[
            "sovereign_downgrade_events"
        ].to_numpy()
        frame["sovereign_upgrade_events"] = monthly_rating[
            "sovereign_upgrade_events"
        ].to_numpy()
    else:
        frame["sovereign_rating_median_notch"] = np.nan
        frame["sovereign_outlook_mean"] = np.nan
        frame["sovereign_downgrade_events"] = np.nan
        frame["sovereign_upgrade_events"] = np.nan

    return frame


def fetch_tcmb_monthly_macro(
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    api_key: str | None = None,
    session: requests.Session | None = None,
) -> TCMBMacroResult:
    """Politika faizi ve USD/TRY'yi anahtarsız; TÜFE'yi anahtar varsa indirir."""

    client = session or requests.Session()
    errors: list[str] = []
    status: list[dict[str, str]] = []

    policy: pd.DataFrame | None = None
    try:
        policy = fetch_policy_rate_events(session=client)
        status.append(
            {
                "Kaynak": "TCMB 1 Hafta Repo",
                "Gösterge": "Politika faizi",
                "Durum": "Canlı bağlı",
            }
        )
    except Exception as exc:
        errors.append(f"Politika faizi: {type(exc).__name__}: {exc}")
        status.append(
            {
                "Kaynak": "TCMB 1 Hafta Repo",
                "Gösterge": "Politika faizi",
                "Durum": "Bağlantı hatası",
            }
        )

    usdtry: pd.DataFrame | None = None
    try:
        usdtry = fetch_usdtry_month_end_public(
            start=start, end=end, session=client
        )
        status.append(
            {
                "Kaynak": "TCMB kur XML (anahtarsız)",
                "Gösterge": "USD/TRY döviz satış kuru",
                "Durum": "Canlı bağlı",
            }
        )
    except Exception as exc:
        errors.append(f"USD/TRY döviz satış kuru: {type(exc).__name__}: {exc}")
        status.append(
            {
                "Kaynak": "TCMB kur XML (anahtarsız)",
                "Gösterge": "USD/TRY döviz satış kuru",
                "Durum": "Bağlantı hatası",
            }
        )

    key = api_key if api_key is not None else os.getenv("TCMB_EVDS_API_KEY", "")
    cpi: pd.DataFrame | None = None
    if key.strip():
        try:
            cpi = fetch_evds_series(
                CPI_SERIES,
                value_name="cpi_index",
                start=start,
                end=end,
                api_key=key,
                session=client,
            )
            status.append(
                {
                    "Kaynak": f"TCMB EVDS · {CPI_SERIES}",
                    "Gösterge": "TÜFE endeksi",
                    "Durum": "Canlı bağlı",
                }
            )
        except Exception as exc:
            errors.append(f"TÜFE endeksi: {type(exc).__name__}: {exc}")
            status.append(
                {
                    "Kaynak": f"TCMB EVDS · {CPI_SERIES}",
                    "Gösterge": "TÜFE endeksi",
                    "Durum": "Bağlantı hatası",
                }
            )
    else:
        status.append(
            {
                "Kaynak": f"TCMB EVDS · {CPI_SERIES}",
                "Gösterge": "TÜFE endeksi",
                "Durum": "TCMB_EVDS_API_KEY bekleniyor",
            }
        )

    rating: pd.DataFrame | None = None
    try:
        rating = fetch_tradingeconomics_rating_events(session=client)
        status.append(
            {
                "Kaynak": "Trading Economics ülke kredi notu",
                "Gösterge": "Aylık ülke-notu rejimi / not değişimi göstergesi",
                "Durum": "Canlı bağlı",
            }
        )
    except Exception as exc:
        errors.append(f"Ülke kredi notu: {type(exc).__name__}: {exc}")
        status.append(
            {
                "Kaynak": "Trading Economics ülke kredi notu",
                "Gösterge": "Aylık ülke-notu rejimi / not değişimi göstergesi",
                "Durum": "Bağlantı hatası",
            }
        )

    frame = build_monthly_macro_features(
        start=start,
        end=end,
        usdtry=usdtry,
        cpi=cpi,
        policy_events=policy,
        rating_events=rating,
    )
    return TCMBMacroResult(
        frame=frame,
        source_status=pd.DataFrame(status),
        errors=errors,
    )

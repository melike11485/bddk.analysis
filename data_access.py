"""BDDK/TCMB veri erişim katmanı.

Panel sürümündeki `panel_server/app.py` içindeki `@lru_cache` ile
işaretlenmiş, framework'ten bağımsız veri çekme mantığının birebir
taşınmış hali -- yalnız önbellekleme `st.cache_data`'ya çevrildi.
Tüm sabitler (segment/kalem tanımları, dönem etiketleri, renkler) de
burada toplanır; hem `views/` hem `app.py` bunları import eder.
"""

from __future__ import annotations

from itertools import product

import pandas as pd
import requests
import streamlit as st
import urllib3

from tcmb_macro import TCMBMacroResult, fetch_tcmb_monthly_macro

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BDDK_BASIC_URL = "https://www.bddk.org.tr/BultenAylik/tr/Home/BasitRaporGetir"
BDDK_ADVANCED_URL = "https://www.bddk.org.tr/BultenAylik/tr/Home/GelismisRaporGetir"

MONTH_NAMES = {
    1: "Ocak", 2: "Şubat", 3: "Mart", 4: "Nisan", 5: "Mayıs", 6: "Haziran",
    7: "Temmuz", 8: "Ağustos", 9: "Eylül", 10: "Ekim", 11: "Kasım", 12: "Aralık",
}
PERIOD_INDEX = pd.period_range("2014-01", "2026-06", freq="M")
PERIOD_LABELS = [f"{MONTH_NAMES[p.month]} {p.year}" for p in PERIOD_INDEX]
LABEL_TO_PERIOD = dict(zip(PERIOD_LABELS, PERIOD_INDEX))


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tcmb_model_data() -> TCMBMacroResult:
    """Model laboratuvarı için resmî TCMB makro serilerini bir kez indirir."""

    return fetch_tcmb_monthly_macro(
        start="2013-01-01",
        end=PERIOD_INDEX[-1].end_time,
    )


SEGMENT_IDS = {
    "Sektör": "10001",
    "Mevduat": "10002",
    "Mevduat-Yerli Özel": "10008",
    "Mevduat-Kamu": "10009",
    "Mevduat-Yabancı": "10010",
    "Katılım": "10003",
    "Kalkınma ve Yatırım": "10004",
    "Yerli Özel": "10005",
    "Kamu": "10006",
    "Yabancı": "10007",
}

# BDDK Gelişmiş Gösterim'deki güncel Sermaye Yeterliliği kalem ve sütun kimlikleri.
CAPITAL_ITEMS = {
    "Ana Sermaye Toplamı": ("1610,1582,1397,807,828,844,860,877,894,911,926,940", "Milyon TL"),
    "Katkı Sermaye Toplamı": ("1611,1583,1398,808,829,845,861,878,895,912,927,941", "Milyon TL"),
    "Orana Esas Sermaye Toplamı": ("1612,1584,1399,809,830,846,862,880,897,914,929,943", "Milyon TL"),
    "Sermayeden İndirilen Değerler Toplamı": ("1613,1585,1400,810,831,847,863,881,898,915,930,944", "Milyon TL"),
    "Yasal Özkaynak": ("1614,1586,1401,811,832,848,864,882,899,916,931,945", "Milyon TL"),
    "Çekirdek Sermaye": ("1615,1587,1420", "Milyon TL"),
    "Risk Ağırlıklı Kalemler Toplamı": ("1940,1935,1934,1933,1616,1588,1402,1396,812,833,849,865,883,900,917,932,946", "Milyon TL"),
    "Çekirdek Sermaye Yeterliliği Rasyosu (%)": ("1617,1589,1421", "%"),
    "Sermaye Yeterliliği Standart Rasyosu (%)": ("1618,1590,1403,813,834,850,866,884,901,918,933,947", "%"),
    "Kredi Riskine Esas Tutar": ("1941,1905,1932,1837,1619,1591,1404,814", "Milyon TL"),
    "Menkul Kıymetleştirme Pozisyonlarından Kredi Riskine Esas Tutar": ("1620,1592,1405,815", "Milyon TL"),
    "Takas ve Ödemesiz Teslim Riski İçin Kredi Riskine Esas Tutar": ("1637,1609", "Milyon TL"),
    "Karşı Taraf Kredi Riski Dahil Kredi Riskine Esas Tutar": ("1621,1593,1406,816", "Milyon TL"),
    "Risk Ağırlığı %0 Olan Kalemler": ("1622,1594,1407,817,835,851,867,885,902,919,934,948", "Milyon TL"),
    "Risk Ağırlığı %2 Olan Kalemler": ("1820", "Milyon TL"),
    "Risk Ağırlığı %4 Olan Kalemler": ("1821", "Milyon TL"),
    "Risk Ağırlığı %10 Olan Kalemler": ("1623,1822,1595,1408,818,836,852,868,886,903,920", "Milyon TL"),
    "Risk Ağırlığı %20 Olan Kalemler": ("1824,1624,1596,1409,819,837,853,869,887,904,921,935,949", "Milyon TL"),
    "Risk Ağırlığı %25 Olan Kalemler": ("1840", "Milyon TL"),
    "Risk Ağırlığı %35 Olan Kalemler (Gayrimenkul İpoteği)": ("1841,1625,1825,1597", "Milyon TL"),
    "Risk Ağırlığı %50 Olan Kalemler": ("1842,1626,1826,1598,1411,821,838,854,870,888,905,922,936,950", "Milyon TL"),
    "Risk Ağırlığı %75 Olan Kalemler": ("1843,1627,1827,1599,1412,822", "Milyon TL"),
    "Risk Ağırlığı %100 Olan Kalemler": ("1844,1628,1828,1600,1413,823,839,855,871,889,906,923,937,951", "Milyon TL"),
    "Risk Ağırlığı %150 Olan Kalemler": ("1845,1629,1829,1601,1414,824,840,856,872,890,907", "Milyon TL"),
    "Risk Ağırlığı %200 Olan Kalemler": ("1846,1630,1830,1602,1415,825,841,857,873,891,908", "Milyon TL"),
    "Risk Ağırlığı %250 Olan Kalemler": ("1847,1631,1831,1603,1416,1393", "Milyon TL"),
    "Risk Ağırlığı %500 Olan Kalemler": ("1936", "Milyon TL"),
    "Risk Ağırlığı %1250 Olan Kalemler": ("1848,1632,1832,1604,1419", "Milyon TL"),
    "KDA Riskine Esas Tutar": ("1937,1849", "Milyon TL"),
    "Piyasa Riskine Esas Tutar": ("1938,1850,1633,1838,1835,1605,1417,1394,826,842,858,874,892,909,924,938,952", "Milyon TL"),
    "Operasyonel Riske Esas Tutar": ("1939,1851,1839,1634,1836,1606,1418,1395,827,843,859,875,893,910,925,939", "Milyon TL"),
}

# Sermaye tablosuna ek olarak BDDK gelişmiş gösterimde yer alan kredi kalitesi,
# yabancı para pozisyonu, likidite ve fonlama kalemleri. Üçüncü alan gelişmiş
# rapordaki sütun adıdır; likidite tablosunda vade dilimleri ayrı sütunlardır.
CREDIT_ITEMS = {
    "Takipteki Alacaklar / Toplam Nakdi Krediler (%)": ("544", "%", "Rasyo"),
    "Takipteki Alacaklar Karşılığı / Brüt Takipteki Alacaklar (%)": ("545", "%", "Rasyo"),
    "Toplam Krediler": ("1160,10", "Milyon TL", "Toplam"),
    "Takipteki Alacaklar": ("1676,1162,12", "Milyon TL", "Toplam"),
    "Beklenen Zarar Karşılıkları": ("1677", "Milyon TL", "Toplam"),
    "Tüketici Kredileri": ("1898,1814,209", "Milyon TL", "Toplam"),
    "Kredi Kartları": ("1897,1813,210", "Milyon TL", "Toplam"),
}

FX_ITEMS = {
    "Döviz Varlıkları Toplamı": ("1920,1124,1133", "Milyon TL", "Toplam"),
    "Bilanço İçi YP Varlıklar": ("1918,1743", "Milyon TL", "Toplam"),
    "Dövize Endeksli Varlıklar": ("1922,1125,1134", "Milyon TL", "Toplam"),
    "Bilanço Dışı YP Varlıklar": ("1916,1126", "Milyon TL", "Toplam"),
    "Döviz Yükümlülükleri Toplamı": ("1921,1127,1136", "Milyon TL", "Toplam"),
    "Bilanço İçi YP Yükümlülükler": ("1919,1742", "Milyon TL", "Toplam"),
    "Dövize Endeksli Yükümlülükler": ("1923,1128,1137", "Milyon TL", "Toplam"),
    "Bilanço Dışı YP Yükümlülükler": ("1917,1129", "Milyon TL", "Toplam"),
    "Yabancı Para Net Genel Pozisyonu": ("1925,1130,1139", "Milyon TL", "Toplam"),
    "YP Net Genel Pozisyon / Yasal Özkaynak (%)": ("1924,1132,1141", "%", "Toplam"),
}

LIQUIDITY_ITEMS = {
    "Likidite Yeterlilik Oranı · 7 Gün": ("996,1220,1039,1082,1123", "%", "YediGun"),
    "Likidite Yeterlilik Oranı · 1 Ay": ("996,1220,1039,1082,1123", "%", "BirAy"),
    "Likidite Yeterlilik Oranı · 3 Ay": ("996,1220,1039,1082,1123", "%", "UcAy"),
    "Likidite Yeterlilik Oranı · 12 Ay": ("996,1220,1039,1082,1123", "%", "OnikiAy"),
    "Net Likidite Açığı / Fazlası · 7 Gün": ("995,1176,1219,1083,1122", "Milyon TL", "YediGun"),
    "Net Likidite Açığı / Fazlası · 1 Ay": ("995,1176,1219,1083,1122", "Milyon TL", "BirAy"),
    "Net Likidite Açığı / Fazlası · 3 Ay": ("995,1176,1219,1083,1122", "Milyon TL", "UcAy"),
    "Net Likidite Açığı / Fazlası · 12 Ay": ("995,1176,1219,1083,1122", "Milyon TL", "OnikiAy"),
    "Kredi / Mevduat Oranı (%)": ("1749", "%", "Rasyo"),
    "Mevduat (Katılım Fonu)": ("1689,63,27", "Milyon TL", "Toplam"),
    "YP Mevduat / Katılım Fonu · Yurt İçi": ("1336,498", "Milyon TL", "Toplam"),
    "Bankalara Borçlar": ("1695,69,31", "Milyon TL", "Toplam"),
    "Repo İşlemlerinden Sağlanan Fonlar": ("1696,70,32", "Milyon TL", "Toplam"),
    "İhraç Edilen Menkul Kıymetler": ("1698,72,34", "Milyon TL", "Toplam"),
}

# BDDK Kar Zarar tablosu yıl içinde kümülatiftir (Ocak'ta sıfırlanır, Aralık'a
# kadar birikir); aylık akışa çevirmek için build_model_frame'de ayrıca
# fark alınır (bkz. _decumulate_ytd).
PROFITABILITY_ITEMS = {
    "Dönem Net Karı (Zararı)": ("194,148", "Milyon TL", "Toplam"),
    "Net Faiz (Kar Payı) Geliri (Gideri)": ("167,121", "Milyon TL", "Toplam"),
}

ITEM_SPECS = {
    **{name: (ids, unit, "Toplam") for name, (ids, unit) in CAPITAL_ITEMS.items()},
    **CREDIT_ITEMS,
    **FX_ITEMS,
    **LIQUIDITY_ITEMS,
    **PROFITABILITY_ITEMS,
}

# "Analiz modeli"nin genişletilmiş aday gösterge havuzu için ek kalemler.
# Mevcut ITEM_SPECS/CAPITAL_ITEMS/CREDIT_ITEMS/... hiçbiri değiştirilmez;
# yalnızca daha önce hiç kullanılmayan Bilanço Dışı İşlemler, Menkul
# Kıymetler, KOBİ Kredileri, Krediler ve Sektörel Kredi Dağılımı
# tablolarından yeni adaylar eklenir. Kalem kimlikleri BDDK Gelişmiş
# Gösterim arayüzündeki (bddk.org.tr/BultenAylik/tr/Home/Gelismis) "Kalem
# Arama" listesinden alınmıştır.
EXTENDED_ITEMS = {
    "Toplam Bilanço Dışı İşlemler": ("650,701", "Milyon TL", "Toplam"),
    "Gayrinakdi Kredi ve Yükümlülükler": ("599,651", "Milyon TL", "Toplam"),
    "Toplam Menkul Değerler": (
        "1954,1906,1574,446,424,408,403,397,376", "Milyon TL", "Toplam",
    ),
    "İşletme Kredileri": ("1900,206", "Milyon TL", "Toplam"),
    # NOT: "Toplam KOBİ Kredileri" (334,342) ve "İnşaat Kredileri (Sektörel)"
    # (1452,764,1250) BDDK Gelişmiş Gösterim arayüzünde seçilebilir olsa da
    # canlı API'de "Gelişmiş Rapor üretilirken hata oluştu!" ile 500
    # döndürüyor (id 334/1452/764 tek başına da hata veriyor; yalnız 342/1250
    # boş seri dönüyor) -- bilinen, atlanan bir BDDK API kısıtı, kasıtlı
    # olarak eklenmedi.
    # Kar Zarar tablosundan özkaynak modeli için ek gelir/gider kalemleri.
    # Mevcut PROFITABILITY_ITEMS (Dönem Net Karı, Net Faiz Geliri) yalnız 2
    # kalemdi; özkaynak büyümesini besleyen brüt faiz marjı, ücret/komisyon
    # geliri, faaliyet gideri ve vergi yükü ayrı ayrı görünmüyordu.
    "Toplam Faiz Gelirleri": ("158,112", "Milyon TL", "Toplam"),
    "Toplam Faiz Giderleri": ("166,120", "Milyon TL", "Toplam"),
    "Toplam Faiz Dışı Gelirler": ("175,128", "Milyon TL", "Toplam"),
    "Toplam Faiz Dışı Giderler": ("186,140", "Milyon TL", "Toplam"),
    "Personel Giderleri": ("176,129", "Milyon TL", "Toplam"),
    "Vergi Provizyonu": ("193,147", "Milyon TL", "Toplam"),
    "Kredilerden Alınan Ücret ve Komisyonlar": ("170,124", "Milyon TL", "Toplam"),
    # IFRS 9 üç aşama karşılıkları (Bilanço) -- kredi riski için ileriye
    # dönük bozulma sinyali; kredi bakiyesi değil karşılık tutarıdır.
    "12 Ay Beklenen Zarar Karşılığı (1. Aşama)": (
        "1878,1789,1760,1725", "Milyon TL", "Toplam",
    ),
    "Kredi Riskinde Önemli Artış (2. Aşama)": (
        "1879,1790,1761,1726", "Milyon TL", "Toplam",
    ),
    "Temerrüt - Özel Karşılık (3. Aşama)": ("1736", "Milyon TL", "Toplam"),
    # Muhasebe bazlı toplam özkaynak (Bilanço) -- yasal özkaynaktan farklı
    # (AT1/katkı sermaye benzeri düzenleyici enstrümanları içermez); ikisi
    # arasındaki fark ayrı bir bilgi kanalıdır.
    "Toplam Özkaynaklar": ("1717,94,50", "Milyon TL", "Toplam"),
    # Kaldıraç ve özkaynak kompozisyonu için ek Bilanço kalemleri.
    "Toplam Aktifler": ("1688,62,26", "Milyon TL", "Toplam"),
    "Ödenmiş Sermaye": ("1710,85,44", "Milyon TL", "Toplam"),
    "Yedek Akçeler": ("1711,86,45", "Milyon TL", "Toplam"),
    "Çekirdek Sermaye": ("1615,1587,1420", "Milyon TL", "Toplam"),
    # Kredi riski maliyeti (Kar Zarar, yıl içi kümülatif akım).
    "Takipteki Alacaklar Özel Provizyonu": ("168,122", "Milyon TL", "Toplam"),
    # NOT: "Taksitli Ticari Krediler" (1899,1817) denendi ama model_lab.py'de
    # kaldırıldı -- geliştirme penceresinde yalnız ~60/124 ay dolu (seri geç
    # başlıyor), tüm aday sütunların aynı anda dolu olduğu satırları
    # isteyen _run_component_model'i 72 ay eşiğinin altına düşürdü.
}
EXTENDED_ITEM_SPECS = {**ITEM_SPECS, **EXTENDED_ITEMS}

ANALYSIS_MODULES = {
    "Sermaye Yeterliliği": {
        "items": [*CAPITAL_ITEMS, *CREDIT_ITEMS],
        "defaults": [
            "Sermaye Yeterliliği Standart Rasyosu (%)",
            "Çekirdek Sermaye Yeterliliği Rasyosu (%)",
            "Takipteki Alacaklar / Toplam Nakdi Krediler (%)",
        ],
        "eyebrow": "SERMAYE TAMPONU VE KREDİ KALİTESİ",
        "description": "Sermaye tamponunu, risk ağırlıklı varlıkları ve kredi kalitesini birlikte izleyin.",
        "views": [
            "Kırılım karşılaştırması", "Sermaye bileşimi", "Risk bileşimi",
            "Rasyo formülü", "Veri tablosu", "Veri kalitesi",
        ],
    },
}

DETAIL_LABELS = list(ANALYSIS_MODULES["Sermaye Yeterliliği"]["items"])
RISK_WEIGHT_ITEMS = [
    "Risk Ağırlığı %0 Olan Kalemler",
    "Risk Ağırlığı %2 Olan Kalemler",
    "Risk Ağırlığı %4 Olan Kalemler",
    "Risk Ağırlığı %10 Olan Kalemler",
    "Risk Ağırlığı %20 Olan Kalemler",
    "Risk Ağırlığı %25 Olan Kalemler",
    "Risk Ağırlığı %35 Olan Kalemler (Gayrimenkul İpoteği)",
    "Risk Ağırlığı %50 Olan Kalemler",
    "Risk Ağırlığı %75 Olan Kalemler",
    "Risk Ağırlığı %100 Olan Kalemler",
    "Risk Ağırlığı %150 Olan Kalemler",
    "Risk Ağırlığı %200 Olan Kalemler",
    "Risk Ağırlığı %250 Olan Kalemler",
    "Risk Ağırlığı %500 Olan Kalemler",
    "Risk Ağırlığı %1250 Olan Kalemler",
]
RISK_COMPOSITION_ITEMS = (
    "Risk Ağırlıklı Kalemler Toplamı",
    "Kredi Riskine Esas Tutar",
    "Menkul Kıymetleştirme Pozisyonlarından Kredi Riskine Esas Tutar",
    "Takas ve Ödemesiz Teslim Riski İçin Kredi Riskine Esas Tutar",
    "Karşı Taraf Kredi Riski Dahil Kredi Riskine Esas Tutar",
    "KDA Riskine Esas Tutar",
    "Piyasa Riskine Esas Tutar",
    "Operasyonel Riske Esas Tutar",
    *RISK_WEIGHT_ITEMS,
)
COLORS = [
    "#20466d", "#1f4469", "#528bc4", "#5e7d9c", "#3b6da0", "#3f6d9b",
    "#58728d", "#4f7fb0", "#2d639a", "#263c53", "#6299d1", "#669cd2",
    "#45719d", "#44678a", "#4e7399", "#44709c",
]


def ordered_periods(start_label: str, end_label: str) -> tuple[pd.Period, pd.Period]:
    start, end = LABEL_TO_PERIOD[start_label], LABEL_TO_PERIOD[end_label]
    return (start, end) if start <= end else (end, start)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_series(
    start_label: str,
    end_label: str,
    segments: tuple[str, ...],
    items: tuple[str, ...],
) -> pd.DataFrame:
    # BDDK gelişmiş gösterim arayüzü tek istekte en fazla beş kalem seçtiriyor.
    # Daha geniş seçimleri güvenli biçimde beşerli resmî istekler halinde birleştir.
    if len(items) > 5:
        batches = [
            fetch_series(start_label, end_label, segments, items[index:index + 5])
            for index in range(0, len(items), 5)
        ]
        return pd.concat(batches, ignore_index=True)
    start, end = ordered_periods(start_label, end_label)
    payload: list[tuple[str, str | int]] = [
        ("baslangicYil", start.year), ("baslangicAy", start.month),
        ("bitisYil", end.year), ("bitisAy", end.month),
        ("periyot", 1), ("paraBirimi", "TL"), ("gosterimTuru", "Grid"),
    ]
    payload.extend(("taraf", SEGMENT_IDS[name]) for name in segments)
    payload.extend(
        ("kalemSutun", f"{EXTENDED_ITEM_SPECS[name][0]}?{EXTENDED_ITEM_SPECS[name][2]}")
        for name in items
    )
    response = requests.post(BDDK_ADVANCED_URL, data=payload, timeout=60, verify=False)
    response.raise_for_status()
    result = response.json()
    if not result.get("success"):
        raise RuntimeError(result.get("error") or "BDDK raporu oluşturulamadı")
    raw_series = result["Json"]["Series"]
    expected = list(product(segments, items))
    if len(raw_series) != len(expected):
        raise RuntimeError("BDDK seri sayısı seçilen kırılım ve kalemlerle eşleşmedi")
    frames: list[pd.DataFrame] = []
    for (segment_name, item_name), raw in zip(expected, raw_series):
        points = pd.DataFrame(raw["data"], columns=["Zaman", "Değer"])
        timestamps = pd.to_datetime(points["Zaman"], unit="ms", utc=True).dt.tz_convert("Europe/Istanbul")
        # BDDK ay sonunu, İstanbul saatinde izleyen ayın 00:00'ı olarak gönderiyor.
        # Bir gün geri almak Nisan verisinin yanlışlıkla Mayıs diye etiketlenmesini önler.
        points["Dönem"] = (
            (timestamps - pd.Timedelta(days=1))
            .dt.tz_localize(None)
            .dt.to_period("M")
        )
        points["Etiket"] = points["Dönem"].map(lambda p: f"{MONTH_NAMES[p.month]} {p.year}")
        points["Kırılım"] = segment_name
        points["Gösterge"] = item_name
        points["Birim"] = EXTENDED_ITEM_SPECS[item_name][1]
        points["Kaynak"] = "BDDK"
        frames.append(points[["Dönem", "Etiket", "Kırılım", "Gösterge", "Birim", "Değer"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_detail(end_label: str, segments: tuple[str, ...]) -> pd.DataFrame:
    end = LABEL_TO_PERIOD[end_label]
    payload: list[tuple[str, str | int]] = [
        ("tabloNo", 12), ("yil", end.year), ("ay", end.month), ("paraBirimi", "TL")
    ]
    payload.extend(("taraf", SEGMENT_IDS[name]) for name in segments)
    response = requests.post(BDDK_BASIC_URL, data=payload, timeout=45, verify=False)
    response.raise_for_status()
    result = response.json()
    if not result.get("success"):
        raise RuntimeError(result.get("error") or "BDDK ayrıntı tablosu alınamadı")
    rows = []
    for item in result["Json"]["data"]["rows"]:
        group, order, label, _, value = item["cell"]
        rows.append({
            "Kırılım": group,
            "Sıra": int(order),
            "Sermaye Yeterliliği Kalemi": label,
            "Birim": "%" if int(order) in (8, 9) else "Milyon TL",
            "Değer": value,
        })
    return pd.DataFrame(rows)


def require_selection(
    selected_periods: list[str],
    selected_segments: list[str],
    selected_items: list[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if not selected_periods:
        raise ValueError("En az bir dönem seçin")
    if not selected_segments:
        raise ValueError("En az bir kırılım seçin")
    if not selected_items:
        raise ValueError("En az bir gösterge seçin")
    selected_set = set(selected_periods)
    period_tuple = tuple(label for label in PERIOD_LABELS if label in selected_set)
    return period_tuple, tuple(selected_segments), tuple(selected_items)


def selected_series(
    selected_periods: list[str],
    selected_segments: list[str],
    selected_items: list[str],
) -> pd.DataFrame:
    period_tuple, segment_tuple, item_tuple = require_selection(
        selected_periods, selected_segments, selected_items
    )
    data = fetch_series(period_tuple[0], period_tuple[-1], segment_tuple, item_tuple)
    return data[data["Etiket"].isin(period_tuple)].copy()


def snapshot_series(
    period_label: str,
    selected_segments: list[str],
    selected_items: list[str],
) -> pd.DataFrame:
    _, segment_tuple, item_tuple = require_selection(
        [period_label], selected_segments, selected_items
    )
    return fetch_series(period_label, period_label, segment_tuple, item_tuple).copy()


def format_value(value: float, unit: str) -> str:
    if unit == "%":
        return f"%{value:.2f}".replace(".", ",")
    return f"{value:,.0f} Mn TL".replace(",", ".")


def build_quality_table(data: pd.DataFrame, expected_period_count: int) -> tuple[dict, pd.DataFrame]:
    """`quality_panel`in hesaplama kısmı -- sunum (HTML/tablo) view'larda yapılır.

    Kullanılan yer: hem "Zaman analizi" (Veri kalitesi görünümü, çoklu dönem)
    hem "Dönemsel analiz" (tek dönem, `expected_period_count=1`) aynı mantığı
    paylaşır, bu yüzden burada tek yerde tutulur.
    """
    rows = []
    for (group, item), subset in data.groupby(["Kırılım", "Gösterge"], sort=False):
        observed = int(subset["Değer"].notna().sum())
        rows.append({
            "Kırılım": group,
            "Gösterge": item,
            "Beklenen gözlem": expected_period_count,
            "Mevcut gözlem": observed,
            "Eksik": max(0, expected_period_count - observed),
            "Tamlık (%)": round(100 * observed / expected_period_count, 1) if expected_period_count else 0,
            "İlk dönem": subset.sort_values("Dönem").iloc[0]["Etiket"] if len(subset) else "—",
            "Son dönem": subset.sort_values("Dönem").iloc[-1]["Etiket"] if len(subset) else "—",
        })
    quality = pd.DataFrame(rows)
    total_expected = max(1, expected_period_count * max(1, len(rows)))
    total_observed = int(quality["Mevcut gözlem"].sum()) if len(quality) else 0
    completeness = round(100 * total_observed / total_expected, 1) if total_expected else 0
    summary = {
        "completeness": completeness,
        "total_expected": total_expected,
        "total_observed": total_observed,
        "total_missing": max(0, total_expected - total_observed),
    }
    return summary, quality

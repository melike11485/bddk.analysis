"""BDDK aylık bültenindeki SYR sürücülerinin doğrulanmış veri kataloğu."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeriesSpec:
    key: str
    label: str
    table: str
    item_ids: str
    column: str = "Toplam"
    unit: str = "Milyon TL"
    stock_flow: str = "stock"
    role: str = "driver"
    note: str = ""

    @property
    def request_value(self) -> str:
        return f"{self.item_ids}?{self.column}"


SYR_DRIVER_CATALOG: tuple[SeriesSpec, ...] = (
    SeriesSpec(
        "syr", "Sermaye Yeterliliği Standart Rasyosu", "Sermaye Yeterliliği",
        "1618,1590,1403,813,834,850,866,884,901,918,933,947", unit="%",
        role="target",
    ),
    SeriesSpec(
        "legal_equity", "Yasal Özkaynak", "Sermaye Yeterliliği",
        "1614,1586,1401,811,832,848,864,882,899,916,931,945",
        role="numerator",
    ),
    SeriesSpec(
        "total_rwa", "Risk Ağırlıklı Kalemler Toplamı", "Sermaye Yeterliliği",
        "1940,1935,1934,1933,1616,1588,1402,1396,812,833,849,865,883,900,917,932,946",
        role="denominator",
    ),
    SeriesSpec(
        "credit_rwa", "Kredi Riskine Esas Tutar", "Sermaye Yeterliliği",
        "1941,1905,1932,1837,1619,1591,1404,814",
    ),
    SeriesSpec(
        "market_rwa", "Piyasa Riskine Esas Tutar", "Sermaye Yeterliliği",
        "1938,1850,1633,1838,1835,1605,1417,1394,826,842,858,874,892,909,924,938,952",
    ),
    SeriesSpec(
        "operational_rwa", "Operasyonel Riske Esas Tutar", "Sermaye Yeterliliği",
        "1939,1851,1839,1634,1836,1606,1418,1395,827,843,859,875,893,910,925,939",
    ),
    SeriesSpec(
        "loans_total", "Krediler", "Bilanço", "1160,10",
        note="TP ve YP sütunları ayrıca çekilerek kur/hacim ayrımı yapılabilir.",
    ),
    SeriesSpec(
        "loans_tl", "Krediler (TP)", "Bilanço", "1160,10", column="TP",
        note="Kur etkisinden arındırılmış kredi büyümesinin başlangıç noktası.",
    ),
    SeriesSpec(
        "loans_fx", "Krediler (YP)", "Bilanço", "1160,10", column="YP",
        note="TL karşılığı kurdan etkilenir; mümkünse USD serisiyle miktar etkisi ayrıştırılır.",
    ),
    SeriesSpec(
        "npl", "Takipteki Alacaklar", "Bilanço", "1676,1162,12",
    ),
    SeriesSpec(
        "npl_ratio", "Takipteki Alacaklar / Toplam Nakdi Krediler", "Rasyolar",
        "544", column="Rasyo", unit="%",
    ),
    SeriesSpec(
        "npl_coverage", "Takipteki Alacaklar Karşılığı / Brüt Takipteki Alacaklar", "Rasyolar",
        "545", column="Rasyo", unit="%",
    ),
    SeriesSpec(
        "stage1_allowance", "12 Ay Beklenen Zarar Karşılığı (Birinci Aşama)", "Bilanço",
        "1878,1789,1760,1725",
        note="Birinci aşama kredi bakiyesi değil, karşılık tutarıdır.",
    ),
    SeriesSpec(
        "stage2_allowance", "Kredi Riskinde Önemli Artış (İkinci Aşama)", "Bilanço",
        "1879,1790,1761,1726",
        note="İkinci aşama kredi bakiyesi değil, karşılık tutarıdır; Stage 2 kredi payı diye etiketlenmez.",
    ),
    SeriesSpec(
        "stage3_allowance", "Temerrüt - Özel Karşılık (Üçüncü Aşama)", "Bilanço",
        "1736",
        note="Üçüncü aşama kredi bakiyesi değil, karşılık tutarıdır.",
    ),
    SeriesSpec(
        "net_profit_ytd", "Dönem Net Kârı (Zararı)", "Kar Zarar", "194,148",
        stock_flow="ytd_flow",
        note="Aylık kâr için yıl içindeki ardışık fark alınır; ocak değeri doğrudan kullanılır.",
    ),
    SeriesSpec(
        "npl_provision_expense_ytd", "Takipteki Alacaklar Özel Provizyonu", "Kar Zarar",
        "168,122", stock_flow="ytd_flow",
    ),
    SeriesSpec(
        "securities_valuation", "Menkul Değerler Değerleme Farkları", "Bilanço",
        "1714,90,47",
        note="Faiz/değerleme kanalının özkaynak üzerindeki gözlenebilir vekilidir.",
    ),
    SeriesSpec(
        "fx_net_position", "Yabancı Para Net Genel Pozisyonu", "Yabancı Para Pozisyonu",
        "1925,1130,1139",
    ),
    SeriesSpec(
        "fx_net_position_equity", "YP Net Genel Pozisyon / Yasal Özkaynak", "Yabancı Para Pozisyonu",
        "1924,1132,1141", unit="%",
    ),
    SeriesSpec(
        "deposits_total", "Mevduat (Katılım Fonu)", "Bilanço",
        "1689,63,27",
    ),
    SeriesSpec(
        "deposits_tl", "Mevduat (Katılım Fonu) - TP", "Bilanço",
        "1689,63,27", column="TP",
    ),
    SeriesSpec(
        "deposits_fx", "Mevduat (Katılım Fonu) - YP", "Bilanço",
        "1689,63,27", column="YP",
        note="TL karşılığıdır; dolarizasyon payı toplam mevduata oranlanabilir.",
    ),
    SeriesSpec(
        "loan_to_deposit_ratio", "Kredi / Mevduat Oranı", "Rasyolar",
        "1749", column="Rasyo", unit="%",
    ),
    SeriesSpec(
        "banks_debt", "Bankalara Borçlar", "Bilanço",
        "1695,69,31",
    ),
    SeriesSpec(
        "repo_funding", "Repo İşlemlerinden Sağlanan Fonlar", "Bilanço",
        "1696,70,32",
    ),
    SeriesSpec(
        "issued_securities", "İhraç Edilen Menkul Kıymetler", "Bilanço",
        "1698,72,34",
    ),
    SeriesSpec(
        "liquidity_adequacy_1m", "Likidite Yeterlilik Oranı - 1 Ay",
        "Likidite Durumu", "996,1220,1039,1082,1123",
        column="BirAy", unit="%",
        note="BDDK aylık bültendeki vade bazlı orandır; Basel LCR ile aynı adla raporlanmaz.",
    ),
    SeriesSpec(
        "net_liquidity_gap_1m", "Net Likidite Açığı / Fazlası - 1 Ay",
        "Likidite Durumu", "995,1176,1219,1083,1122",
        column="BirAy",
    ),
)


CATALOG_BY_KEY = {spec.key: spec for spec in SYR_DRIVER_CATALOG}


BDDK_SEGMENT_TAXONOMY = {
    "deposit_bank_ownership": {
        "label": "Mevduat bankalarında sahiplik karşılaştırması",
        "parent": "Mevduat",
        "segments": (
            "Mevduat-Kamu",
            "Mevduat-Yerli Özel",
            "Mevduat-Yabancı",
        ),
        "recommended": True,
        "note": "Aynı banka türü içinde kamu, yerli özel ve yabancı sahipliği karşılaştırır.",
    },
    "banking_model": {
        "label": "Banka türü karşılaştırması",
        "parent": "Sektör",
        "segments": (
            "Mevduat",
            "Katılım",
            "Kalkınma ve Yatırım",
        ),
        "recommended": False,
        "note": "Sahiplik değil bankacılık modeli farkını ölçer.",
    },
    "broad_ownership": {
        "label": "Geniş sahiplik karşılaştırması",
        "parent": "Sektör",
        "segments": (
            "Kamu",
            "Yerli Özel",
            "Yabancı",
        ),
        "recommended": False,
        "note": "Mevduat bankası alt kırılımıyla aynı grafikte toplamsal seri gibi kullanılmaz.",
    },
}


BDDK_LABEL_TO_KEY = {
    **{spec.label: spec.key for spec in SYR_DRIVER_CATALOG},
    "Toplam Krediler": "loans_total",
    "Krediler": "loans_total",
    "Takipteki Alacaklar / Toplam Nakdi Krediler (%)": "npl_ratio",
    "Takipteki Alacaklar Karşılığı / Brüt Takipteki Alacaklar (%)": "npl_coverage",
    "Sermaye Yeterliliği Standart Rasyosu (%)": "syr",
    "YP Net Genel Pozisyon / Yasal Özkaynak (%)": "fx_net_position_equity",
    "Kredi / Mevduat Oranı (%)": "loan_to_deposit_ratio",
    "Likidite Yeterlilik Oranı · 1 Ay": "liquidity_adequacy_1m",
    "Net Likidite Açığı / Fazlası · 1 Ay": "net_liquidity_gap_1m",
}


MANUAL_OR_EXTERNAL_SERIES = {
    "dividends": {
        "source": "TBB/KAP banka finansalları veya manuel olay tablosu",
        "frequency": "çeyreklik/olay",
        "note": "BDDK aylık grup bülteninde doğrudan ve temiz bir temettü serisi değildir.",
    },
    "regulatory_forbearance": {
        "source": "BDDK Kurul kararları",
        "frequency": "olay",
        "note": "Karar başlangıç/bitiş tarihleri ve kapsamı manuel, kaynaklı olay tablosunda tutulmalıdır.",
    },
    "policy_rate": {
        "source": "TCMB EVDS",
        "frequency": "günlükten aylığa",
        "note": "Ay sonu seviye ve aylık ortalama ayrı değişkenler olarak saklanabilir.",
    },
    "cpi": {
        "source": "TÜİK/TCMB EVDS",
        "frequency": "aylık",
        "note": "Aylık ve yıllık enflasyon birbirinden ayrılmalıdır.",
    },
    "usdtry": {
        "source": "TCMB EVDS",
        "frequency": "günlükten aylığa",
        "note": "Ay sonu kur, aylık ortalama ve aylık yüzde değişim ayrı tutulmalıdır.",
    },
}

# BDDK Analiz · Streamlit

BDDK Aylık Bankacılık Sektörü verilerini inceleyen analiz panelinin Streamlit
sürümü. Aynı analiz mantığı ve veri katmanını, Render'ın free tier'ında
yaşanan yavaşlığı azaltmak amacıyla Panel/Bokeh yerine Streamlit üzerinde
sunar.

Sermaye Yeterliliği modülü için üç çalışma alanı içerir: **Dönemsel analiz**,
**Zaman analizi** ve **Analiz modeli** (SARIMAX/XGBoost/Elastic Net/Random
Forest tabanlı model laboratuvarı).

## Kurulum

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env.local   # TCMB_EVDS_API_KEY'inizi girin
```

## Çalıştırma

```bash
.venv/bin/streamlit run app.py
```

## Test

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest tests/ -q
```

## Yapı

- `app.py` — giriş noktası: sayfa yapılandırması, filtre paneli, üç
  çalışma alanına yönlendirme.
- `data_access.py` — BDDK/TCMB veri çekme fonksiyonları (`st.cache_data`
  ile önbelleklenir), kalem/kırılım katalogları.
- `views/` — `snapshot.py` (Dönemsel analiz), `time_analysis.py` (Zaman
  analizi), `model_lab_view.py` (Analiz modeli).
- `styles.py` — özel CSS.
- geri kalan `.py` dosyaları — framework'ten bağımsız analiz/model
  motorları (SYR ayrıştırma, SARIMAX, XGBoost, Elastic Net, durağanlık
  testleri vb.), `tests/` içindeki testlerle doğrulanır.

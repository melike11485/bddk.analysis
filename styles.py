"""Panel sürümündeki `RAW_CSS` sabitinin Streamlit'e uyarlanmış hali.

Kart/grid/tipografi kuralları jenerik olduğu için olduğu gibi taşındı.
Yalnızca Bokeh'e özgü ~6 selector (`.bk-tab`, `.bk-btn-primary`,
`.bk-active`, `.bk-alert`, `.bk-input`, `.bk-Row`) Streamlit'in gerçek
DOM'undaki (`data-testid` tabanlı) karşılıklarına en iyi çaba ile
uyarlandı; bu tamamen kozmetik bir katman, piksel-birebir hedeflenmedi.
"""

RAW_CSS = """
:root { --ink:#172f47; --muted:#6b7886; --line:#cbd4de; --paper:#f3f5f8; --green:#20466d; --teal-soft:#e7eef4; }
body,.stApp { background:var(--paper)!important; color:var(--ink); font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif!important; }
.dashboard-content { max-width:1420px; margin:0 auto; padding:24px 14px 50px; }
.analysis-page-heading span { color:#20466d; font-size:9px; font-weight:850; letter-spacing:1.55px; }
.module-panel { margin:0 0 10px!important; padding:14px!important; border:1px solid #b8c9db!important; border-radius:13px!important; background:linear-gradient(120deg,#e1ebf4,#f5f8fb)!important; }
.analysis-selector { align-items:center!important; gap:12px!important; margin:0 0 8px!important; padding:10px 12px!important; border:1px solid #c7d4e1!important; border-radius:11px!important; background:#edf2f8!important; }
.analysis-selector-label { color:#546373; font-size:10px; font-weight:850; letter-spacing:.65px; text-transform:uppercase; white-space:nowrap; }
.analysis-page { padding:18px 3px 8px; }
.analysis-page-heading { margin:0 0 15px; padding:0 3px; }
.analysis-page-heading h2 { margin:5px 0 4px; font-size:24px; line-height:1.15; letter-spacing:-.45px; color:#172b40; }
.analysis-page-heading p { margin:0; color:#717c87; font-size:11px; }
.view-label { margin:4px 0 7px; color:#506070; font-size:10px; font-weight:800; letter-spacing:.7px; text-transform:uppercase; }
.page-heading { margin:0 0 18px; }
.page-heading span { color:var(--green); font-size:10px; font-weight:800; letter-spacing:1.6px; }
.page-heading h1 { margin:7px 0 6px; font:750 31px/1.16 Inter,ui-sans-serif,system-ui,sans-serif; letter-spacing:-.65px; color:var(--ink); }
.page-heading p { margin:0; color:var(--muted); font-size:12px; }
.top-filter-panel { background:#fff!important; border:1px solid #bfcad4!important; border-radius:13px!important; box-shadow:0 5px 18px #293d520a!important; padding:21px 22px 13px!important; margin-bottom:18px!important; }
.filter-heading h2 { margin:0 0 4px; font:750 19px/1.2 Inter,ui-sans-serif,system-ui,sans-serif; letter-spacing:-.25px; color:var(--ink); }
.filter-heading p { margin:0 0 15px; color:#7c8893; font-size:10px; }
.filter-toolbar { display:grid!important; grid-template-columns:repeat(3,minmax(0,1fr))!important; gap:14px!important; align-items:start!important; }
.filter-toolbar>div { width:100%!important; min-width:0!important; }
.direct-filter,.period-range-filter { padding:9px 11px!important; border:1px solid #b7c8d9!important; border-radius:10px!important; background:var(--teal-soft)!important; }
.direct-filter-title { margin:0 0 5px; color:#556473; font-size:9px; font-weight:800; letter-spacing:.55px; text-transform:uppercase; }
.metrics-grid { gap:12px!important; margin:15px 0 12px; }
.donut-grid { display:grid!important; grid-template-columns:repeat(3,minmax(0,1fr))!important; gap:12px!important; }
.donut-grid>div { min-width:0!important; border:1px solid #e1e6ec!important; border-radius:9px!important; background:#fbfcfd!important; }
.risk-grid,.formula-grid { display:grid!important; grid-template-columns:repeat(2,minmax(0,1fr))!important; gap:13px!important; }
.risk-grid>div { min-width:0!important; border:1px solid #cfdae5!important; border-radius:12px!important; background:#fbfcfe!important; }
.risk-section { margin:0 0 14px!important; padding:15px!important; border:1px solid #cfdae5!important; border-radius:12px!important; background:#fbfcfe!important; box-shadow:0 4px 14px #1c3d5f08!important; }
.risk-summary { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin-bottom:7px; }
.risk-summary article { min-height:75px; padding:12px; border-radius:9px; background:#e8eff6; border:1px solid #d0dce8; }
.risk-summary span { display:block; color:#6e7a85; font-size:8px; text-transform:uppercase; letter-spacing:.55px; }
.risk-summary strong { display:block; margin-top:6px; color:#1c3e60; font-size:16px; line-height:1.15; }.risk-summary small { display:block; margin-top:4px; color:#788490; font-size:8px; }
.bridge-section { margin:0 0 14px!important; padding:14px!important; border:1px solid #cfdae5!important; border-radius:12px!important; background:#fbfcfe!important; }
.bridge-title { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; padding:0 3px; }.bridge-title b { color:#1c3e60; font-size:14px; }.bridge-title span { color:#788490; font-size:9px; }
.bridge-grid { display:grid!important; grid-template-columns:repeat(2,minmax(0,1fr))!important; gap:12px!important; }
.bridge-grid>div { min-width:0!important; border:1px solid #dfe6ed!important; border-radius:9px!important; background:#fff!important; }
.composition-note { margin:4px 0 12px; padding:11px 13px; border-radius:9px; background:#e4ecf4; border:1px solid #c4d3e2; color:#45576a; font-size:10px; }
.composition-note b { color:#1c3e60; }
.formula-card { height:100%; padding:17px; border:1px solid #cfdae5; border-radius:12px; background:linear-gradient(145deg,#ffffff,#eef3f9); box-shadow:0 4px 14px #1c3d5f0a; }
.formula-card header { display:flex; justify-content:space-between; align-items:center; padding-bottom:11px; border-bottom:1px solid #dbe3ec; }
.formula-card header span { color:#1c3e60; font-size:13px; font-weight:800; }.formula-card header small { color:#7b8691; font-size:9px; }
.formula-card section { padding:12px 0 5px; }.formula-card section+section { border-top:1px dashed #d5dee8; }
.formula-card h3 { margin:0 0 9px; color:#283b4e; font-size:10px; }
.formula { display:grid; grid-template-columns:auto 1fr auto auto 1fr auto; gap:5px 8px; align-items:center; }
.formula b { color:#172b40; font-size:16px; }.formula i { color:#7b8691; font-size:8px; font-style:normal; }.formula em { color:#20466d; font-size:11px; font-style:normal; font-weight:800; }
.formula-card p { display:flex; align-items:baseline; gap:10px; margin:10px 0 0; }.formula-card p strong { color:#20466d; font-size:22px; }.formula-card p span { color:#7b8691; font-size:9px; }
.subchart-grid { display:grid!important; grid-template-columns:repeat(2,minmax(0,1fr))!important; gap:12px!important; margin-top:10px!important; }
.subchart-grid>div { min-width:0!important; border:1px solid #dce3eb!important; border-radius:10px!important; background:#fff!important; }
.quality-summary { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:10px 0 14px; }
.quality-summary article { padding:16px; border-radius:11px; background:linear-gradient(145deg,#e5edf5,#f8fafc); border:1px solid #c6d4e2; }
.quality-summary span { display:block; color:#6a7681; font-size:9px; text-transform:uppercase; letter-spacing:.65px; }
.quality-summary strong { display:block; margin-top:7px; color:#1b3c5d; font-size:22px; letter-spacing:-.45px; }
.model-safety-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:2px 0 16px; }
.model-safety-grid article { padding:16px; border-radius:11px; background:linear-gradient(145deg,#dee8f3,#f8fafc); border:1px solid #bfd0e0; }
.model-safety-grid span { display:block; color:#6a7681; font-size:9px; text-transform:uppercase; letter-spacing:.65px; }
.model-safety-grid strong { display:block; margin:7px 0 4px; color:#1b3c5d; font-size:20px; letter-spacing:-.4px; }
.model-safety-grid small { color:#737e89; font-size:9px; }
.model-method-note { margin:5px 0 12px; padding:17px 18px; border:1px solid #becedf; border-radius:11px; background:#e6eef5; }
.model-method-note b { color:#1c3e60; font-size:12px; }.model-method-note p { margin:7px 0 0; color:#505e6d; font-size:10px; line-height:1.55; }.model-method-note code { color:#19324b; background:#d1deeb; padding:2px 5px; border-radius:4px; }
.model-run-toolbar { gap:13px!important; align-items:end!important; }.model-run-toolbar>div { flex:1 1 0!important; }
.model-result-grid { margin-top:4px; }.selected-feature-note { margin:0 0 14px; padding:12px 14px; border:1px solid #c8d5e3; border-radius:9px; background:#eef3f8; color:#556473; font-size:10px; line-height:1.5; }.selected-feature-note b { color:#1c3e60; }
.metric-card { background:#fff; border:1px solid var(--line); border-radius:8px; padding:16px; min-height:151px; box-shadow:0 2px 8px #293d5208; }
.metric-label { display:flex; justify-content:space-between; color:#20466d; font-size:11px; font-weight:700; }.metric-label i { font-style:normal; color:#8b9aaa; }
.metric-card>small { display:block; color:#6f7b88; font-size:9px; line-height:1.3; min-height:25px; margin-top:7px; }
.metric-card>strong { display:block; margin:11px 0 10px; font:750 23px Inter,ui-sans-serif,system-ui,sans-serif; letter-spacing:-.35px; color:var(--ink); }
.metric-card p { margin:0; font-size:10px; }.metric-card p.positive { color:#123a5e; font-weight:700; }.metric-card p.negative { color:#7f95a8; }.metric-card p span { color:#8b949e; }
.analysis-card { background:#fff!important; border:1px solid var(--line)!important; border-radius:8px!important; box-shadow:0 2px 8px #293d5208!important; margin:0 0 12px!important; padding:16px!important; }
.panel-heading h2 { margin:0 0 4px; font:750 17px Inter,ui-sans-serif,system-ui,sans-serif; letter-spacing:-.2px; color:var(--ink); }.panel-heading p { margin:0; color:#848e98; font-size:10px; }
.table-card { margin-top:0!important; }.source { display:flex; justify-content:space-between; color:#8d969f; font-size:9px; border-top:1px solid #edf0f2; padding-top:10px; }

/* Bokeh-özgü ('.bk-*') selector'ların Streamlit DOM karşılıkları -- kozmetik, en iyi çaba. */
.stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"] { background:var(--green)!important; border-color:var(--green)!important; color:#fff!important; font-weight:700!important; }
.stButton>button, .stDownloadButton>button { border-radius:9px!important; border-width:1.5px!important; font-weight:700!important; }
.stButton>button[kind="secondary"], .stDownloadButton>button[kind="secondary"] { border-color:#20466d!important; color:#20466d!important; background:#fff!important; }
.stButton>button[kind="secondary"]:hover, .stDownloadButton>button[kind="secondary"]:hover { border-color:#20466d!important; color:#fff!important; background:var(--green)!important; }
[data-testid="stRadio"] label { font-weight:650!important; }
[data-testid="stRadio"] label[data-checked="true"] p { color:#20466d!important; font-weight:800!important; }
[data-baseweb="select"]>div, [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
  border-color:#b7c8d9!important; border-radius:9px!important;
}
[data-baseweb="select"]>div:focus-within { border-color:#20466d!important; box-shadow:0 0 0 1px #20466d!important; }
[data-testid="stMultiSelect"] span[data-baseweb="tag"] { background:var(--green)!important; }
[data-testid="stSlider"] [role="slider"] { background:var(--green)!important; border-color:var(--green)!important; }
[data-testid="stAlert"] { border-radius:9px!important; }
[data-testid="stTabs"] button[role="tab"] { font-size:12px!important; font-weight:750!important; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#20466d!important; border-color:#20466d!important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color:#20466d!important; }
[data-testid="stHorizontalBlock"] { gap:14px!important; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:8px; padding:12px 14px; }

.compact-title { margin:6px 0 0; font:750 26px/1.2 Inter,ui-sans-serif,system-ui,sans-serif; letter-spacing:-.5px; color:var(--ink); }
div[data-testid="stRadio"] > div[role="radiogroup"] { gap:6px!important; }
div[data-testid="stRadio"] label {
  border:1.5px solid #b7c8d9!important; border-radius:24px!important; padding:6px 16px!important;
  background:#fff!important; margin:0!important; transition:background .12s,color .12s;
}
div[data-testid="stRadio"] label:has(input:checked) {
  background:var(--green)!important; border-color:var(--green)!important;
}
div[data-testid="stRadio"] label:has(input:checked) p { color:#fff!important; }
div[data-testid="stRadio"] label div:first-child { display:none!important; }

@media(max-width:1000px) { .metrics-grid { grid-template-columns:repeat(2,minmax(0,1fr))!important; }.filter-toolbar { grid-template-columns:repeat(3,minmax(0,1fr))!important; }.donut-grid,.subchart-grid,.risk-grid,.formula-grid { grid-template-columns:repeat(2,minmax(0,1fr))!important; }.quality-summary,.risk-summary,.model-safety-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media(max-width:650px) {
  .dashboard-content { padding:12px 8px 34px; }
  .metrics-grid,.donut-grid,.subchart-grid,.risk-grid,.formula-grid,.bridge-grid { grid-template-columns:1fr!important; }
  .page-heading h1 { font-size:27px; }
  .source { flex-direction:column; gap:5px; }.filter-toolbar { grid-template-columns:1fr!important; }
  .top-filter-panel { padding:17px 14px 10px!important; }.quality-summary,.risk-summary,.model-safety-grid { grid-template-columns:1fr; }
  .formula { grid-template-columns:auto 1fr auto; }
  .analysis-selector { align-items:stretch!important; flex-direction:column!important; gap:5px!important; }
  .model-run-toolbar { flex-direction:column!important; align-items:stretch!important; }
}
"""

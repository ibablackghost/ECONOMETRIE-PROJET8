"""
App Streamlit — Projet 8 BRVM Composite
UI calquée sur econometrie-front (tokens + layout Dashboard React).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from api import _build_analyse
from brvm import (
    DATA_DIR,
    DEFAULT_NAME,
    get_active_data_path,
    get_bundle,
    list_data_files,
    predire,
    recharger_modele,
    set_active_data_path,
)
from sika_refresh import refresh_from_sika

st.set_page_config(
    page_title="Projet 8 · BRVM Composite",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

SPLITS = ("apprentissage", "validation", "test")
SPLIT_LABEL = {
    "apprentissage": "Apprentissage",
    "validation": "Validation",
    "test": "Test",
}


def inject_css() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,650;12..96,700&family=JetBrains+Mono:wght@400;500&family=Public+Sans:wght@400;500;600;700&display=swap');

:root {
  --ink: #101816;
  --ink-2: #3d4f48;
  --ink-3: #6b7c74;
  --line: rgba(16, 24, 22, 0.1);
  --line-strong: rgba(16, 24, 22, 0.16);
  --bg: #eef2ef;
  --bg-rail: #0d1f1a;
  --bg-rail-2: #143029;
  --surface: #fbfcfb;
  --surface-2: #f3f6f4;
  --accent: #0f7a5f;
  --accent-soft: rgba(15, 122, 95, 0.12);
  --accent-ink: #08634c;
  --warn: #c2410c;
  --warn-soft: rgba(194, 65, 12, 0.12);
  --ok: #15803d;
  --ok-soft: rgba(21, 128, 61, 0.12);
  --series-1: #0f7a5f;
  --series-2: #2563eb;
  --series-3: #c2410c;
  --shadow: 0 1px 0 rgba(16, 24, 22, 0.04), 0 18px 40px rgba(13, 31, 26, 0.08);
  --radius: 16px;
  --radius-sm: 10px;
  --font: 'Public Sans', system-ui, sans-serif;
  --display: 'Bricolage Grotesque', var(--font);
  --mono: 'JetBrains Mono', ui-monospace, monospace;
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

html, body, [class*="css"] {
  font-family: var(--font) !important;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(900px 420px at 100% -10%, rgba(15, 122, 95, 0.08), transparent 50%),
    radial-gradient(700px 360px at 0% 100%, rgba(37, 99, 235, 0.05), transparent 45%),
    var(--bg);
}

[data-testid="stHeader"] { background: transparent; }
/* On garde le bouton d’ouverture de la sidebar visible */
[data-testid="stToolbar"] {
  visibility: visible !important;
  height: auto !important;
}
[data-testid="stToolbar"] [data-testid="stToolbarActions"],
#MainMenu, footer, [data-testid="stStatusWidget"] {
  visibility: hidden;
}
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
button[kind="header"] {
  visibility: visible !important;
  display: flex !important;
  opacity: 1 !important;
  z-index: 999 !important;
  background: #0f7a5f !important;
  color: #fff !important;
  border: 1px solid rgba(15,122,95,0.35) !important;
  border-radius: 10px !important;
  box-shadow: var(--shadow) !important;
}

section[data-testid="stSidebar"] > div {
  background:
    radial-gradient(800px 400px at 0% 0%, rgba(62, 180, 140, 0.18), transparent 55%),
    linear-gradient(180deg, var(--bg-rail-2), var(--bg-rail)) !important;
}
section[data-testid="stSidebar"] { border-right: 0 !important; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown {
  color: #e7f2ed !important;
}
section[data-testid="stSidebar"] .stCaption { color: rgba(231,242,237,0.62) !important; }
/* Nav type React : sans pastilles radio */
section[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child {
  display: none !important;
}
section[data-testid="stSidebar"] .stRadio label {
  border-radius: 12px;
  padding: 0.8rem 0.9rem !important;
  margin-bottom: 0.35rem;
  background: transparent;
  color: #e7f2ed !important;
}
section[data-testid="stSidebar"] .stRadio label:hover {
  background: rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] .stRadio [aria-checked="true"] {
  background: rgba(255,255,255,0.1) !important;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] code {
  background: rgba(0,0,0,0.22) !important;
  color: #7dd3b8 !important;
}
/* Boutons sidebar : contraste OK (plus de texte clair sur fond blanc) */
section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] .stButton > button[kind="secondary"],
section[data-testid="stSidebar"] .stButton > button[kind="tertiary"],
section[data-testid="stSidebar"] .stButton > button:not([kind]),
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: #0f7a5f !important;
  border: 1px solid rgba(255,255,255,0.18) !important;
  color: #ffffff !important;
  font-weight: 650 !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: #0c6a52 !important;
  color: #ffffff !important;
}
section[data-testid="stSidebar"] .stButton > button p,
section[data-testid="stSidebar"] .stButton > button span,
section[data-testid="stSidebar"] .stButton > button div {
  color: #ffffff !important;
}

.rail-brand {
  display: flex;
  gap: 0.75rem;
  align-items: center;
  padding: 0.35rem 0.2rem 1rem;
}
.rail-brand .mark {
  width: 40px; height: 40px;
  border-radius: 12px;
  display: grid; place-items: center;
  background: rgba(255,255,255,0.08);
  color: #7dd3b8;
  border: 1px solid rgba(255,255,255,0.1);
  flex-shrink: 0;
}
.rail-brand strong {
  display: block;
  font-family: var(--display);
  font-size: 1.05rem;
  letter-spacing: -0.02em;
}
.rail-brand span {
  display: block;
  font-size: 0.78rem;
  color: rgba(231, 242, 237, 0.62) !important;
}
.rail-foot {
  margin-top: 1rem;
  padding: 0.85rem;
  border-radius: 12px;
  background: rgba(0, 0, 0, 0.22);
  border: 1px solid rgba(255, 255, 255, 0.06);
  font-size: 0.78rem;
}
.rail-foot .on { color: #34d399 !important; font-weight: 600; }

.view-header {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  align-items: flex-start;
  margin-bottom: 1.25rem;
}
.view-header h1 {
  margin: 0;
  font-family: var(--display);
  font-size: clamp(1.55rem, 2.6vw, 2.15rem);
  letter-spacing: -0.035em;
  line-height: 1.15;
  max-width: 18em;
  color: var(--ink);
}
.view-header p {
  margin: 0.55rem 0 0;
  color: var(--ink-2);
  max-width: 62ch;
  font-size: 0.95rem;
}
.source-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.45rem 0.75rem;
  border-radius: 999px;
  background: var(--surface);
  border: 1px solid var(--line);
  font-size: 0.78rem;
  color: var(--ink-2);
  white-space: nowrap;
  height: fit-content;
}
.source-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--accent);
}

.kpi-row {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 1rem;
}
@media (max-width: 900px) {
  .kpi-row { grid-template-columns: repeat(2, 1fr); }
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 1rem 1.05rem;
  box-shadow: var(--shadow);
  display: grid;
  gap: 0.25rem;
}
.kpi-label {
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--ink-3);
  letter-spacing: 0.02em;
  text-transform: uppercase;
}
.kpi-value {
  font-size: 1.7rem;
  letter-spacing: -0.03em;
  color: var(--ink);
  line-height: 1.1;
  font-family: var(--mono);
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}
.kpi-sub { font-size: 0.8rem; color: var(--ink-2); }

.surface {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 1.15rem 1.2rem 1.25rem;
  margin-bottom: 1rem;
}
.section-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.75rem;
  margin-bottom: 0.95rem;
}
.section-head h2 {
  margin: 0;
  font-size: 1rem;
  font-weight: 650;
  letter-spacing: -0.02em;
  font-family: var(--display);
  color: var(--ink);
}
.section-head p {
  margin: 0;
  color: var(--ink-3);
  font-size: 0.82rem;
  font-family: var(--mono);
}

.split-rail {
  display: flex;
  height: 8px;
  border-radius: 999px;
  overflow: hidden;
  margin-bottom: 1rem;
  background: var(--surface-2);
}
.split-rail i { display: block; height: 100%; }
.split-rail i.app { background: var(--series-1); }
.split-rail i.val { background: var(--series-2); }
.split-rail i.test { background: var(--series-3); }

.split-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.85rem;
}
@media (max-width: 900px) {
  .split-grid { grid-template-columns: 1fr; }
}
.split-item {
  padding: 0.85rem 0.9rem;
  border-radius: 12px;
  background: var(--surface-2);
}
.split-item h3 {
  margin: 0 0 0.65rem;
  font-size: 0.92rem;
  color: var(--ink);
}
.split-item .row {
  display: flex;
  justify-content: space-between;
  gap: 0.75rem;
  font-size: 0.84rem;
  padding: 0.22rem 0;
}
.split-item .row span { color: var(--ink-3); }
.split-item .row strong {
  font-family: var(--mono);
  font-weight: 500;
  font-variant-numeric: tabular-nums;
  color: var(--ink);
  text-align: right;
}

.two-col {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1rem;
  margin-bottom: 1rem;
}
@media (max-width: 900px) {
  .two-col { grid-template-columns: 1fr; }
}

.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
}
.data-table th, .data-table td {
  text-align: left;
  padding: 0.55rem 0.45rem;
  border-bottom: 1px solid var(--line);
}
.data-table th {
  color: var(--ink-3);
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.data-table .tabular {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  font-weight: 500;
}
.data-table code, .view-header code, .surface code {
  font-family: var(--mono);
  font-size: 0.88em;
  background: var(--surface-2);
  padding: 0.12em 0.38em;
  border-radius: 6px;
  color: var(--ink);
}

.status-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.28rem 0.65rem;
  border-radius: 999px;
  font-size: 0.82rem;
  font-weight: 700;
}
.status-badge.danger { background: var(--warn-soft); color: var(--warn); }
.status-badge.safe { background: var(--ok-soft); color: var(--ok); }

.sim-layout {
  display: grid;
  grid-template-columns: 1.05fr 0.95fr;
  gap: 1rem;
}
@media (max-width: 900px) {
  .sim-layout { grid-template-columns: 1fr; }
}
.sim-result-body { text-align: center; padding: 0.5rem 0; }
.sim-result-body .pct {
  font-family: var(--mono);
  font-size: 3rem;
  font-weight: 500;
  letter-spacing: -0.04em;
  line-height: 1;
}
.sim-result.alert { box-shadow: inset 0 0 0 1px rgba(194,65,12,0.25), var(--shadow); }
.sim-result.ok { box-shadow: inset 0 0 0 1px rgba(21,128,61,0.25), var(--shadow); }

.stButton > button {
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-family: var(--font) !important;
  min-height: 2.6rem !important;
  border: 1px solid transparent !important;
}
.stButton > button[kind="primary"] {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
  color: #fff !important;
}
.stButton > button[kind="secondary"],
.stButton > button[kind="tertiary"],
.stButton > button:not([kind]) {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
}

/* Slider / inputs style React */
div[data-testid="stSlider"] > label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stFileUploader"] label {
  font-size: 0.75rem !important;
  font-weight: 600 !important;
  color: var(--ink-3) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.02em !important;
}
div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
  background: var(--accent) !important;
}
.stTextInput input, .stNumberInput input,
div[data-baseweb="select"] > div {
  border-radius: 10px !important;
  border-color: var(--line) !important;
  background: var(--surface) !important;
  font-family: var(--font) !important;
}

/* File uploader → dropzone look */
div[data-testid="stFileUploader"] section {
  background: var(--surface-2) !important;
  border: 1.5px dashed var(--line-strong) !important;
  border-radius: 14px !important;
  padding: 1.4rem !important;
}
div[data-testid="stFileUploader"] section:hover {
  border-color: var(--accent) !important;
  background: var(--accent-soft) !important;
}

[data-testid="stDataFrame"] { display: none !important; }
div[data-testid="stMetric"] {
  background: transparent; border: 0; box-shadow: none; padding: 0;
}

.active-file-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  margin-bottom: 1rem;
  padding-bottom: 0.85rem;
  border-bottom: 1px solid var(--line);
}
.active-file-row strong {
  display: block;
  font-family: var(--display);
  font-size: 1.05rem;
  margin-top: 0.15rem;
}
.chip {
  display: inline-flex;
  align-items: center;
  padding: 0.22rem 0.55rem;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent-ink);
  font-size: 0.75rem;
  font-weight: 600;
  font-family: var(--mono);
}
.file-list { display: grid; gap: 0.55rem; margin: 0.5rem 0 1rem; }
.file-row {
  display: grid;
  grid-template-columns: 1fr auto auto;
  gap: 0.75rem;
  align-items: center;
  padding: 0.75rem 0.9rem;
  border-radius: 12px;
  background: var(--surface-2);
  border: 1px solid transparent;
}
.file-row.active {
  border-color: rgba(15,122,95,0.35);
  background: var(--accent-soft);
}
.file-row .name {
  font-weight: 600;
  font-size: 0.92rem;
}
.file-row .meta {
  color: var(--ink-3);
  font-size: 0.78rem;
  font-family: var(--mono);
}
.lookback-chips {
  display: flex;
  gap: 0.45rem;
  flex-wrap: wrap;
  margin: 0.35rem 0 0.85rem;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def _invalidate() -> None:
    get_bundle.cache_clear()
    load_payload.clear()
    load_analyse.clear()
    st.cache_data.clear()


@st.cache_data(show_spinner="Chargement du modèle…")
def load_payload() -> dict[str, Any]:
    return get_bundle()["payload"]


@st.cache_data(show_spinner="Chargement de l’analyse…")
def load_analyse() -> dict[str, Any]:
    """Bloc pédagogique ch.3–7 (identique à l’API / front React)."""
    return _build_analyse(get_bundle())


def num(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "—"
    ax = abs(float(x))
    if ax >= 1e4 or (ax > 0 and ax < 1e-3):
        return f"{float(x):.2e}"
    return f"{float(x):.{digits}f}"


def pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "—"
    return f"{100 * x:.{digits}f} %"


def fmt_date(s: str | None) -> str:
    if not s:
        return "—"
    try:
        return pd.Timestamp(s).strftime("%d %b %Y")
    except Exception:
        return str(s)


inject_css()

NAV = {
    "Vue d’ensemble": "Métriques & graphiques",
    "Analyse": "Pipeline logit ch.3–7",
    "Simulateur": "Estimer une proba",
    "Données": "Upload / Sika",
}

NAV_KEYS = list(NAV.keys())
if "page" not in st.session_state or st.session_state.page not in NAV:
    st.session_state.page = NAV_KEYS[0]


def _go(page_name: str) -> None:
    """Change de page sans boucle de rerun entre deux widgets."""
    if st.session_state.page != page_name:
        st.session_state.page = page_name


with st.sidebar:
    st.markdown(
        """
<div class="rail-brand">
  <div class="mark">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
      <path d="M4 17l5-7 4 4 7-9" stroke="currentColor" stroke-width="2.2"
        stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>
  <div>
    <strong>Projet 8</strong>
    <span>BRVM Composite</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )
    for name in NAV_KEYS:
        active = st.session_state.page == name
        if st.button(
            name,
            key=f"side_{name}",
            use_container_width=True,
            type="primary" if active else "secondary",
        ):
            _go(name)
            st.rerun()
    st.caption(NAV[st.session_state.page])
    st.markdown(
        f"""
<div class="rail-foot">
  <div class="on">● Modèle prêt</div>
  <div style="opacity:.7;margin-top:.35rem">{get_active_data_path().name}</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Rafraîchir", type="primary", use_container_width=True, key="side_refresh"):
        _invalidate()
        st.rerun()

# Menu haut : source unique (key="page" = session_state.page)
page = st.radio(
    "Menu",
    NAV_KEYS,
    horizontal=True,
    key="page",
    label_visibility="collapsed",
)


def page_overview(payload: dict[str, Any]) -> None:
    """Vue courte : signal + KPIs + split + courbe. Le détail va dans Analyse."""
    meta = payload["meta"]
    modele = payload["modele"]
    val = payload["validation"]
    echantillons = payload["echantillons"]
    prev = payload["prevision"]
    test_disc = val["discrimination"]["test"]
    test_conf = val["confusion"]["test"]
    den = test_conf["tn"] + test_conf["fp"] + test_conf["fn"] + test_conf["tp"] or 1
    test_acc = (test_conf["tn"] + test_conf["tp"]) / den

    badge = "danger" if prev["alerte"] else "safe"
    badge_txt = "ALERTE" if prev["alerte"] else "OK"

    st.markdown(
        f"""
<div class="view-header">
  <div>
    <h1>BRVM Composite</h1>
    <p><code>{meta['formule']}</code> · {fmt_date(meta['periode']['debut'])} →
    {fmt_date(meta['periode']['fin'])} · semaine cible
    <strong>{fmt_date(prev['semaine_cible'])}</strong>
    · <span class="status-badge {badge}">{badge_txt}</span>
    &nbsp;{pct(prev['proba'], 1)}</p>
  </div>
  <div class="source-pill"><span class="source-dot"></span>{meta['source']}</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
<div class="kpi-row">
  <article class="kpi">
    <span class="kpi-label">P(forte baisse)</span>
    <strong class="kpi-value">{pct(prev['proba'], 2)}</strong>
    <span class="kpi-sub">vol_4 = {num(prev['inputs']['vol_4'], 4)}</span>
  </article>
  <article class="kpi">
    <span class="kpi-label">AUC test</span>
    <strong class="kpi-value">{num(test_disc['auc'])}</strong>
    <span class="kpi-sub">Gini {num(test_disc['gini'])}</span>
  </article>
  <article class="kpi">
    <span class="kpi-label">Seuil</span>
    <strong class="kpi-value">{num(val['seuil_decision'], 4)}</strong>
    <span class="kpi-sub">McFadden {num(modele['mcfadden'])}</span>
  </article>
  <article class="kpi">
    <span class="kpi-label">Accuracy test</span>
    <strong class="kpi-value">{pct(test_acc)}</strong>
    <span class="kpi-sub">{test_conf['tp'] + test_conf['tn']}/{den}</span>
  </article>
</div>
        """,
        unsafe_allow_html=True,
    )

    n_app = echantillons["apprentissage"]["n"]
    n_val = echantillons["validation"]["n"]
    n_test = echantillons["test"]["n"]
    items = []
    for key in SPLITS:
        e = echantillons[key]
        items.append(
            f"""
<article class="split-item">
  <h3>{SPLIT_LABEL[key]}</h3>
  <div class="row"><span>n</span><strong>{e['n']}</strong></div>
  <div class="row"><span>Période</span><strong>{fmt_date(e['debut'])} → {fmt_date(e['fin'])}</strong></div>
  <div class="row"><span>Taux y=1</span><strong>{pct(e['taux_y1'])}</strong></div>
  <div class="row"><span>Événements</span><strong>{e['evenements']}</strong></div>
</article>
            """
        )
    sp = meta["split"]
    st.markdown(
        f"""
<div class="surface">
  <div class="section-head">
    <h2>Split chronologique</h2>
    <p>{sp['apprentissage']*100:.0f}/{sp['validation']*100:.0f}/{sp['test']*100:.0f}</p>
  </div>
  <div class="split-rail">
    <i class="app" style="flex:{n_app}"></i>
    <i class="val" style="flex:{n_val}"></i>
    <i class="test" style="flex:{n_test}"></i>
  </div>
  <div class="split-grid">{''.join(items)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="surface"><div class="section-head"><h2>Série — clôture</h2>'
        '<p>détail modèle → Analyse</p></div>',
        unsafe_allow_html=True,
    )
    serie = pd.DataFrame(payload["serie"])
    if not serie.empty and "cloture" in serie.columns:
        serie["date"] = pd.to_datetime(serie["date"])
        st.line_chart(
            serie.set_index("date")[["cloture"]].rename(columns={"cloture": "Clôture"}),
            height=300,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def page_analyse(payload: dict[str, Any]) -> None:
    """Affiche tout le pipeline pédagogique (ch.3 → ch.7), aligné sur le code."""
    meta = payload["meta"]
    modele = payload["modele"]
    val = payload["validation"]
    analyse = load_analyse()
    pre = analyse["preliminaire"]
    est = analyse["estimation"]
    prev = analyse["prevision"]

    st.markdown(
        f"""
<div class="view-header">
  <div>
    <h1>Analyse approfondie</h1>
    <p>Chapitres 3–7 · <code>{est['formule_finale']}</code> · initiale
    <code>{est['formule_initiale']}</code> · seuil y = {num(meta['seuil_y'], 4)}
    (quantile {meta['quantile_seuil']:.0%})</p>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # —— Ch.3 Préliminaire ——
    epv_ok = "OK" if pre.get("epv_ok") else "faible"
    st.markdown(
        f"""
<div class="surface">
  <div class="section-head"><h2>Chapitre 3 — Préliminaire</h2>
  <p>EPV {epv_ok}</p></div>
  <div class="kpi-row" style="margin-bottom:.75rem">
    <article class="kpi"><span class="kpi-label">Taux y=1 (app.)</span>
      <strong class="kpi-value">{pct(pre['taux_evenement'])}</strong>
      <span class="kpi-sub">{pre['evenements']} événements</span></article>
    <article class="kpi"><span class="kpi-label">EPV</span>
      <strong class="kpi-value">{num(pre['epv'], 1)}</strong>
      <span class="kpi-sub">{pre['n_params']} paramètre(s) · seuil ≥ 10</span></article>
    <article class="kpi"><span class="kpi-label">Seuil y</span>
      <strong class="kpi-value">{num(meta['seuil_y'], 4)}</strong>
      <span class="kpi-sub">10e centile apprentissage</span></article>
    <article class="kpi"><span class="kpi-label">Semaines</span>
      <strong class="kpi-value">{meta['nb_semaines_hebdo']}</strong>
      <span class="kpi-sub">{meta['source']}</span></article>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    biv_rows = []
    for row in pre.get("bivariees") or []:
        pw = row.get("p_welch")
        pm = row.get("p_mw")
        pw_s = "—" if pw is None or (isinstance(pw, float) and pw != pw) else num(pw, 4)
        pm_s = "—" if pm is None or (isinstance(pm, float) and pm != pm) else num(pm, 4)
        biv_rows.append(
            f"<tr><td><code>{row['variable']}</code></td>"
            f"<td class='tabular'>{num(row['mean_y1'], 4)}</td>"
            f"<td class='tabular'>{num(row['mean_y0'], 4)}</td>"
            f"<td class='tabular'>{pw_s}</td>"
            f"<td class='tabular'>{pm_s}</td></tr>"
        )
    st.markdown(
        f"""
<div class="surface">
  <div class="section-head"><h2>Analyses bivariées (apprentissage)</h2>
  <p>Welch + Mann–Whitney</p></div>
  <table class="data-table">
    <thead><tr><th>Variable</th><th>Moy. y=1</th><th>Moy. y=0</th><th>p Welch</th><th>p MW</th></tr></thead>
    <tbody>{''.join(biv_rows)}</tbody>
  </table>
</div>
        """,
        unsafe_allow_html=True,
    )

    # —— Ch.4 Estimation ——
    coef_rows = "".join(
        f"<tr><td><code>{c['variable']}</code></td>"
        f"<td class='tabular'>{num(c['coef'], 4)}</td>"
        f"<td class='tabular'>{num(c['std_err'], 4)}</td>"
        f"<td class='tabular'>{num(c['z'], 3)}</td>"
        f"<td class='tabular'>{c['pvalue']:.2e}</td></tr>"
        for c in est.get("coefficients_final") or []
    )
    vif_rows = "".join(
        f"<tr><td><code>{k}</code></td><td class='tabular'>{num(v, 2)}</td></tr>"
        for k, v in (est.get("vif") or {}).items()
    )
    lr_cmp = est.get("lr_final_vs_initial") or {}
    st.markdown(
        f"""
<div class="kpi-row">
  <article class="kpi"><span class="kpi-label">McFadden R²</span>
    <strong class="kpi-value">{num(est['mcfadden'], 4)}</strong></article>
  <article class="kpi"><span class="kpi-label">AIC</span>
    <strong class="kpi-value">{num(est['aic'], 1)}</strong></article>
  <article class="kpi"><span class="kpi-label">LR χ²</span>
    <strong class="kpi-value">{num(est['llr'], 2)}</strong>
    <span class="kpi-sub">p = {est['llr_pvalue']:.2e}</span></article>
  <article class="kpi"><span class="kpi-label">Box–Tidwell vol_4</span>
    <strong class="kpi-value">{num(est.get('box_tidwell_vol4_pvalue'), 4)}</strong>
    <span class="kpi-sub">p-value</span></article>
</div>
<div class="two-col">
  <section class="surface" style="margin:0">
    <div class="section-head"><h2>Chapitre 4 — Coefficients</h2></div>
    <table class="data-table">
      <thead><tr><th>Variable</th><th>Coef</th><th>Err. std.</th><th>z</th><th>p-value</th></tr></thead>
      <tbody>{coef_rows}</tbody>
    </table>
    <p style="margin:.75rem 0 0;color:var(--ink-2);font-size:.85rem">
      LR final vs initial : {num(lr_cmp.get('lr'), 3)} (ddl {lr_cmp.get('ddl', '—')},
      p = {num(lr_cmp.get('pvalue'), 4)}) — simplification acceptable si p élevé.
    </p>
  </section>
  <section class="surface" style="margin:0">
    <div class="section-head"><h2>VIF (spécif. large)</h2></div>
    <table class="data-table">
      <thead><tr><th>Variable</th><th>VIF</th></tr></thead>
      <tbody>{vif_rows if vif_rows else '<tr><td colspan=2>—</td></tr>'}</tbody>
    </table>
  </section>
</div>
        """,
        unsafe_allow_html=True,
    )

    # —— Ch.5 Validation ——
    choix = val.get("choix_seuil") or {}
    st.markdown(
        f"""
<div class="surface">
  <div class="section-head"><h2>Chapitre 5 — Validation</h2>
  <p>seuil métier {num(val['seuil_decision'], 4)}</p></div>
  <p style="color:var(--ink-2);font-size:.9rem;margin:0 0 .85rem">
    Méthode : {choix.get('methode', '—')} · coût FP = {choix.get('cout_fp', '—')} ·
    score métier = {num(choix.get('score_metier'), 2)} ·
    Youden = {num(val.get('youden'), 3)} ·
    seuil Youden = {num(val.get('seuil_youden'), 4)}
  </p>
</div>
        """,
        unsafe_allow_html=True,
    )

    disc_rows = "".join(
        f"<tr><td>{SPLIT_LABEL[key]}</td>"
        f"<td class='tabular'>{num(d['auc'])}</td>"
        f"<td class='tabular'>{num(d['gini'])}</td>"
        f"<td class='tabular'>{num(d['ks'])}</td></tr>"
        for key, d in ((k, val["discrimination"][k]) for k in SPLITS)
    )
    odds_rows = []
    for name, or_ in (modele.get("odds_ratios") or {}).items():
        if not isinstance(or_, dict):
            continue
        odds_rows.append(
            f"<tr><td><code>{name}</code></td>"
            f"<td class='tabular'>{num(or_['or'])}</td>"
            f"<td class='tabular' style='color:var(--ink-2);font-size:.82rem'>"
            f"{num(or_['ic_inf'])} – {num(or_['ic_sup'])}</td>"
            f"<td class='tabular'>{num(or_['coef'])}</td></tr>"
        )
    st.markdown(
        f"""
<div class="two-col">
  <section class="surface" style="margin:0">
    <div class="section-head"><h2>Discrimination</h2></div>
    <table class="data-table">
      <thead><tr><th>Split</th><th>AUC</th><th>Gini</th><th>KS</th></tr></thead>
      <tbody>{disc_rows}</tbody>
    </table>
  </section>
  <section class="surface" style="margin:0">
    <div class="section-head"><h2>Odds ratios</h2></div>
    <table class="data-table">
      <thead><tr><th>Variable</th><th>OR</th><th>IC 95 %</th><th>Coef</th></tr></thead>
      <tbody>{''.join(odds_rows)}</tbody>
    </table>
  </section>
</div>
        """,
        unsafe_allow_html=True,
    )

    conf_blocks = []
    for key in ("validation", "test"):
        cm = val["confusion"][key]
        conf_blocks.append(
            f"""
<section class="surface" style="margin:0">
  <div class="section-head"><h2>Matrice — {key}</h2></div>
  <table class="data-table">
    <thead><tr><th></th><th>pred 0</th><th>pred 1</th></tr></thead>
    <tbody>
      <tr><td>y=0</td><td class="tabular">{cm['tn']}</td><td class="tabular">{cm['fp']}</td></tr>
      <tr><td>y=1</td><td class="tabular">{cm['fn']}</td><td class="tabular">{cm['tp']}</td></tr>
    </tbody>
  </table>
</section>
            """
        )
    st.markdown(f'<div class="two-col">{"".join(conf_blocks)}</div>', unsafe_allow_html=True)

    hl_rows = "".join(
        f"<tr><td>{SPLIT_LABEL.get(k, k)}</td>"
        f"<td class='tabular'>{num(info['hl'], 3)}</td>"
        f"<td class='tabular'>{num(info['pvalue'], 4)}</td></tr>"
        for k, info in val["hosmer_lemeshow"].items()
    )
    st.markdown(
        f"""
<div class="surface">
  <div class="section-head"><h2>Hosmer–Lemeshow</h2></div>
  <table class="data-table">
    <thead><tr><th>Échantillon</th><th>HL</th><th>p-value</th></tr></thead>
    <tbody>{hl_rows}</tbody>
  </table>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-head"><h2>Courbes ROC</h2></div>',
        unsafe_allow_html=True,
    )
    roc_cols = st.columns(3)
    for col, key in zip(roc_cols, SPLITS):
        with col:
            st.caption(SPLIT_LABEL[key])
            roc = (val.get("roc") or {}).get(key) or {}
            if roc.get("fpr") and roc.get("tpr"):
                st.line_chart(
                    pd.DataFrame({"FPR": roc["fpr"], "TPR": roc["tpr"]}).set_index("FPR"),
                    height=220,
                )
            else:
                st.info("ROC indisponible")

    # —— Ch.6–7 Interprétation / prévision ——
    badge = "danger" if prev.get("alerte") else "safe"
    badge_txt = "ALERTE" if prev.get("alerte") else "Pas d’alerte"
    inputs_rows = "".join(
        f"<tr><td><code>{k}</code></td><td class='tabular'>{num(v, 4)}</td></tr>"
        for k, v in (prev.get("inputs") or {}).items()
    )
    st.markdown(
        f"""
<div class="surface">
  <div class="section-head">
    <h2>Chapitres 6–7 — Interprétation & prévision</h2>
    <p>{prev.get('derniere_semaine_observee')} → {prev.get('semaine_cible')}</p>
  </div>
  <div class="kpi-row">
    <article class="kpi"><span class="kpi-label">P(forte baisse)</span>
      <strong class="kpi-value">{pct(prev.get('proba'), 2)}</strong>
      <span class="kpi-sub">seuil {num(prev.get('seuil_decision'), 4)}</span></article>
    <article class="kpi"><span class="kpi-label">Décision</span>
      <strong class="kpi-value"><span class="status-badge {badge}">{badge_txt}</span></strong>
      <span class="kpi-sub">langage décideur : vigilance, pas certitude</span></article>
  </div>
  <table class="data-table">
    <thead><tr><th>Input</th><th>Valeur</th></tr></thead>
    <tbody>{inputs_rows}</tbody>
  </table>
</div>
        """,
        unsafe_allow_html=True,
    )


def page_simulateur(payload: dict[str, Any]) -> None:
    st.markdown(
        """
<div class="view-header">
  <div>
    <h1>Simulateur de risque</h1>
    <p>Modèle final simplifié (<code>y ~ vol_4</code>) : estimez la proba de forte baisse
    selon la volatilité récente.</p>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )
    default_vol = float(payload["prevision"]["inputs"]["vol_4"])
    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="surface" style="margin:0"><div class="section-head"><h2>Prédicteur</h2></div>',
            unsafe_allow_html=True,
        )
        vol = st.slider(
            "vol_4",
            0.0,
            0.2,
            min(max(default_vol, 0.0), 0.2),
            0.001,
            format="%.3f",
            help="Volatilité 4 semaines (≥ 0)",
        )
        vol_num = st.number_input("Valeur", 0.0, 0.2, float(vol), 0.001, format="%.4f")
        go = st.button("Estimer", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        if go:
            st.session_state["last_sim"] = predire(float(vol_num))
        res = st.session_state.get("last_sim")
        if res:
            cls = "alert" if res["alerte"] else "ok"
            badge = "danger" if res["alerte"] else "safe"
            txt = "ALERTE" if res["alerte"] else "Pas d’alerte"
            st.markdown(
                f"""
<div class="surface sim-result {cls}" style="margin:0">
  <div class="sim-result-body">
    <div style="color:var(--ink-3);font-size:.8rem;margin-bottom:.4rem">P(forte baisse)</div>
    <div class="pct">{pct(res['proba'], 2)}</div>
    <p style="margin:1rem 0 .5rem;color:var(--ink-2)">
      Seuil de décision <strong>{num(res['seuil_decision'], 4)}</strong>
    </p>
    <p class="status-badge {badge}">{txt}</p>
    <p style="margin-top:.85rem;font-size:.82rem;color:var(--ink-3)">
      Au-delà du seuil → alerte.
    </p>
  </div>
</div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
<div class="surface" style="margin:0">
  <p style="color:var(--ink-2);margin:1.5rem 0;text-align:center">
    Lancez une estimation pour afficher la probabilité et l’état d’alerte.
  </p>
</div>
                """,
                unsafe_allow_html=True,
            )


def page_donnees() -> None:
    files = list_data_files()
    active = next((f for f in files if f.get("actif")), files[0] if files else None)

    st.markdown(
        """
<div class="view-header">
  <div>
    <h1>Données</h1>
    <p>Remplacez le jeu actif (CSV) puis le dashboard se recalcule automatiquement.</p>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # Bloc principal type React DataUpload
    active_name = active["name"] if active else "—"
    active_ko = active.get("size_ko", "—") if active else "—"
    st.markdown(
        f"""
<div class="surface">
  <div class="active-file-row">
    <div>
      <span class="kpi-label">Fichier actif</span>
      <strong>{active_name}</strong>
    </div>
    <span class="chip">{active_ko} ko</span>
  </div>
  <div class="section-head" style="margin-top:.25rem">
    <h2>Upload CSV</h2>
    <p>accept=.csv</p>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Déposez un CSV ici",
        type=["csv"],
        label_visibility="collapsed",
    )
    if uploaded is not None:
        dest = DATA_DIR / Path(uploaded.name).name
        if dest.name == "brvm_composite_synthetique.csv":
            st.error("Nom réservé au fichier synthétique.")
        else:
            dest.write_bytes(uploaded.getvalue())
            try:
                set_active_data_path(dest)
                recharger_modele()
                _invalidate()
                st.success(f"Upload réussi : {dest.name}")
                st.rerun()
            except Exception as exc:
                st.error(f"CSV invalide : {exc}")

    # Liste fichiers (HTML, pas st.dataframe)
    rows = []
    for f in files:
        cls = "active" if f.get("actif") else ""
        tag = "actif" if f.get("actif") else ("synthétique" if f.get("synthetique") else "")
        rows.append(
            f'<div class="file-row {cls}">'
            f'<div><div class="name">{f["name"]}</div>'
            f'<div class="meta">{f.get("size_ko", "—")} ko'
            f'{" · " + tag if tag else ""}</div></div>'
            f'</div>'
        )
    st.markdown(
        f"""
<div class="surface">
  <div class="section-head"><h2>Fichiers disponibles</h2></div>
  <div class="file-list">{''.join(rows)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    names = [f["name"] for f in files]
    if names:
        c1, c2 = st.columns([2, 1])
        with c1:
            choix = st.selectbox(
                "Activer un CSV",
                options=names,
                index=next((i for i, f in enumerate(files) if f.get("actif")), 0),
            )
        with c2:
            st.write("")
            st.write("")
            if st.button("Activer", use_container_width=True):
                try:
                    set_active_data_path(DATA_DIR / choix)
                    recharger_modele()
                    _invalidate()
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    # Sika — bloc séparé, lookback en chips
    st.markdown(
        """
<div class="surface">
  <div class="section-head">
    <h2>Refresh Sikafinance</h2>
    <p>BRVMC · merge CSV</p>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )
    if "sika_days" not in st.session_state:
        st.session_state.sika_days = 90
    chip_cols = st.columns(4)
    for i, d in enumerate((30, 60, 90, 120)):
        with chip_cols[i]:
            if st.button(
                f"{d} j",
                key=f"chip_{d}",
                use_container_width=True,
                type="primary" if st.session_state.sika_days == d else "secondary",
            ):
                st.session_state.sika_days = d
                st.rerun()
    if st.session_state.get("sika_msg"):
        st.success(st.session_state.pop("sika_msg"))
    if st.session_state.get("sika_err"):
        st.error(st.session_state.pop("sika_err"))

    if st.button(
        "Récupérer cotation Sika + réentraîner",
        type="primary",
        use_container_width=True,
        key="btn_sika_refresh",
    ):
        with st.spinner("Appel Sikafinance…"):
            try:
                info = refresh_from_sika(
                    target=DATA_DIR / DEFAULT_NAME,
                    lookback_days=int(st.session_state.sika_days),
                    retrain=True,
                )
                _invalidate()
                merge = info["merge"]
                st.session_state["sika_msg"] = (
                    f"Sika OK · +{merge['ajoutees']} jour(s) · "
                    f"dernière {merge['derniere_date']} · {merge['total']} lignes · "
                    f"lookback {st.session_state.sika_days} j"
                )
                st.rerun()
            except Exception as exc:
                st.session_state["sika_err"] = f"Échec refresh Sika : {exc}"
                st.rerun()


if page == "Données":
    page_donnees()
else:
    try:
        payload = load_payload()
    except Exception as exc:
        st.error(f"Impossible de charger le modèle : {exc}")
        st.stop()

    if page == "Vue d’ensemble":
        page_overview(payload)
    elif page == "Analyse":
        page_analyse(payload)
    else:
        page_simulateur(payload)

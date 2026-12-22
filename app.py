"""LossRadar Streamlit Risk Board — AT&C Loss & Irregularity-Risk Intelligence."""

from datetime import datetime
import html
import json
import os
from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.feedback import APPROVALS_PATH, FEEDBACK_LOG_PATH, load_approvals, load_feedback_log
from src.features import load_feeder_section_map

st.set_page_config(
    page_title="LossRadar · AT&C Loss & Irregularity-Risk",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-safe styling (uses translucent RGBA surfaces so both Dark & Light modes stay crisp)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.1rem;
        padding-bottom: 2.2rem;
        max-width: 1480px;
    }
    .lr-hero {
        background: linear-gradient(125deg, #0f172a 0%, #1e3a8a 52%, #0d9488 100%);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 16px;
        padding: 1.25rem 1.55rem 1.15rem 1.55rem;
        margin-bottom: 1.0rem;
        color: #f8fafc;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.22);
    }
    .lr-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #5eead4;
        margin-bottom: 0.3rem;
    }
    .lr-title {
        font-size: 1.95rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0;
        color: #ffffff;
    }
    .lr-subtitle {
        font-size: 0.9rem;
        color: #e2e8f0;
        margin: 0.35rem 0 0.75rem 0;
    }
    .lr-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .lr-chip {
        display: inline-block;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #f8fafc;
    }
    .lr-chip-warn {
        background: rgba(245, 158, 11, 0.24);
        border-color: rgba(251, 191, 36, 0.45);
        color: #fef3c7;
    }
    .lr-feeder-card {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid #0d9488;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .lr-feeder-card-anom {
        border-left-color: #ef4444;
    }
    .lr-feeder-head {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.45rem;
    }
    .lr-feeder-title {
        font-size: 1.02rem;
        font-weight: 700;
    }
    .lr-badge {
        display: inline-block;
        padding: 0.16rem 0.52rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-left: 0.25rem;
        border: 1px solid transparent;
    }
    .lr-badge-ok { background: rgba(16, 185, 129, 0.16); color: #10b981; border-color: rgba(16, 185, 129, 0.35); }
    .lr-badge-warn { background: rgba(245, 158, 11, 0.16); color: #f59e0b; border-color: rgba(245, 158, 11, 0.35); }
    .lr-badge-bad { background: rgba(239, 68, 68, 0.16); color: #ef4444; border-color: rgba(239, 68, 68, 0.35); }
    .lr-badge-info { background: rgba(59, 130, 246, 0.16); color: #60a5fa; border-color: rgba(59, 130, 246, 0.35); }
    .lr-step-bar {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .lr-step-pill {
        background: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 10px;
        padding: 0.55rem 0.9rem;
        font-size: 0.84rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.09);
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-top: 3px solid #2563eb;
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em;
        opacity: 0.85;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 800 !important;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-size: 0.85rem;
        font-weight: 600;
        padding: 0.45rem 0.72rem;
        border-radius: 8px 8px 0 0;
    }
    div[data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.2);
    }
    .lr-reason-list {
        font-size: 0.83rem;
        margin: 0.35rem 0 0 0;
        opacity: 0.92;
    }
    /* SevaSense-inspired Bento cards, section dividers, gauges & button polish (theme-safe RGBA) */
    .lr-section-header {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-weight: 700;
        opacity: 0.72;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        padding-bottom: 0.42rem;
        margin: 1.15rem 0 0.85rem 0;
    }
    .lr-form-title {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #38bdf8;
        font-weight: 700;
        margin: 0.25rem 0 0.55rem 0;
    }
    .lr-bento {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 12px;
        padding: 1.0rem 1.15rem;
        min-height: 225px;
        box-sizing: border-box;
        margin-bottom: 0.75rem;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
    }
    .lr-bento-tall { min-height: 270px; }
    .lr-bento-anom { border-top: 3px solid #ef4444; }
    .lr-bento-ok { border-top: 3px solid #14b8a6; }
    .lr-bento-title {
        font-size: 0.86rem;
        font-weight: 700;
        margin-bottom: 0.65rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.4rem;
    }
    .lr-bar-row { margin-bottom: 0.62rem; }
    .lr-bar-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        margin-bottom: 0.22rem;
    }
    .lr-bar-track {
        width: 100%;
        height: 8px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.22);
        overflow: hidden;
    }
    .lr-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .lr-gauge-num {
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.05;
        margin: 0.15rem 0 0.45rem 0;
    }
    .lr-gauge-track {
        position: relative;
        width: 100%;
        height: 12px;
        border-radius: 999px;
        background: linear-gradient(90deg, #10b981 0%, #f59e0b 45%, #ef4444 100%);
        margin: 0.35rem 0 0.28rem 0;
    }
    .lr-gauge-pin {
        position: absolute;
        top: -4px;
        width: 4px;
        height: 20px;
        border-radius: 2px;
        background: #ffffff;
        box-shadow: 0 0 0 2px rgba(15, 23, 42, 0.72);
        transform: translateX(-50%);
    }
    .lr-gauge-scale {
        display: flex;
        justify-content: space-between;
        font-size: 0.7rem;
        opacity: 0.68;
        margin-bottom: 0.55rem;
    }
    .lr-kv {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        padding: 0.26rem 0;
        border-bottom: 1px dashed rgba(148, 163, 184, 0.22);
    }
    .lr-kv:last-child { border-bottom: none; }
    .lr-meta-strip {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 0.65rem 1rem;
        font-size: 0.8rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.7rem 1.4rem;
        margin-top: 0.35rem;
    }
    .lr-bullet {
        font-size: 0.8rem;
        line-height: 1.42;
        padding: 0.28rem 0.45rem;
        border-radius: 7px;
        background: rgba(148, 163, 184, 0.09);
        margin-bottom: 0.38rem;
    }
    button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #0d9488 100%) !important;
        border: none !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border-radius: 9px !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.26) !important;
        transition: transform 0.12s ease, box-shadow 0.15s ease !important;
    }
    button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 14px rgba(13, 148, 136, 0.32) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _conf_bars_html(items: list[tuple[str, float]], color: str = "#2563eb") -> str:
    """Render clean inline probability / efficiency bars (HTML-escaped, theme-safe)."""
    parts = []
    for label, pct in items:
        clamped = max(0.0, min(100.0, float(pct)))
        parts.append(
            f'<div class="lr-bar-row">'
            f'<div class="lr-bar-meta"><span>{html.escape(str(label))}</span><b>{clamped:.1f}%</b></div>'
            f'<div class="lr-bar-track"><div class="lr-bar-fill" style="width:{clamped:.1f}%;background:{color};"></div></div>'
            f'</div>'
        )
    return "".join(parts)


def _risk_gauge_html(loss_pct: float) -> str:
    """Render horizontal gradient AT&C loss risk gauge with marker pin."""
    clamped = max(0.0, min(100.0, float(loss_pct)))
    if clamped >= 50.0:
        band, bcls = "HIGH RISK", "lr-badge-bad"
    elif clamped >= 25.0:
        band, bcls = "MODERATE", "lr-badge-warn"
    else:
        band, bcls = "LOW RISK", "lr-badge-ok"
    return (
        f'<div style="display:flex;align-items:baseline;justify-content:space-between;">'
        f'<div class="lr-gauge-num">{clamped:.1f}%</div>'
        f'<span class="lr-badge {bcls}">{band}</span></div>'
        f'<div class="lr-gauge-track"><div class="lr-gauge-pin" style="left:{clamped:.1f}%;"></div></div>'
        f'<div class="lr-gauge-scale"><span>0% Low</span><span>50%</span><span>100% Severe</span></div>'
    )


def _reason_bullets_html(reasons: list[str] | str) -> str:
    """Render direction-honest plain-English driver bullets with subtle visual arrows."""
    items = [r.strip() for r in (reasons.split(";") if isinstance(reasons, str) else reasons) if r.strip()]
    if not items:
        return '<div class="lr-bullet">Historical feeder profile (baseline estimate)</div>'
    out = []
    for r in items:
        low = r.lower()
        if "reduces loss" in low:
            icon = '<span style="color:#10b981;font-weight:700;">▼</span>'
        elif "increases loss" in low or "anomaly" in low:
            icon = '<span style="color:#ef4444;font-weight:700;">▲</span>'
        elif "stale" in low or "months old" in low:
            icon = '<span style="color:#f59e0b;font-weight:700;">⏱</span>'
        else:
            icon = '<span style="color:#60a5fa;font-weight:700;">•</span>'
        out.append(f'<div class="lr-bullet">{icon} {html.escape(r)}</div>')
    return "".join(out)


def _style_fig(fig: go.Figure, height: int = 360, title: str | None = None, margin=None) -> go.Figure:
    """Apply clean, theme-safe transparent Plotly styling (works cleanly in Dark & Light modes)."""
    fig.update_layout(
        height=height,
        title=dict(text=title, font=dict(size=14)) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=margin or dict(l=16, r=16, t=44 if title else 24, b=42),
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", size=12),
        xaxis=dict(gridcolor="rgba(148,163,184,0.16)", zerolinecolor="rgba(148,163,184,0.22)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.16)", zerolinecolor="rgba(148,163,184,0.22)"),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="rgba(15,23,42,0.92)", font_color="#f8fafc", bordercolor="rgba(148,163,184,0.35)"),
    )
    return fig


@st.cache_data
def load_all_data():
    fc = pd.read_csv("outputs/next_month_forecast.csv")
    area_fc = pd.read_csv("outputs/area_month_forecast.csv")
    sec_fc = pd.read_csv("outputs/section_forecast.csv")
    rb_val = pd.read_csv("outputs/feeder_risk_board_val.csv")
    rb_test = pd.read_csv("outputs/feeder_risk_board_test.csv")
    tr_hist = pd.read_csv("outputs/feeder_history_train.csv") if os.path.exists("outputs/feeder_history_train.csv") else pd.DataFrame()
    enf_val = pd.read_csv("outputs/enforcement_priority_val.csv")
    enf_test = pd.read_csv("outputs/enforcement_priority_test.csv")
    with open("outputs/feeder_metrics.json") as f:
        fm = json.load(f)
    with open("outputs/enforcement_metrics.json") as f:
        em = json.load(f)
    return fc, area_fc, sec_fc, rb_val, rb_test, tr_hist, enf_val, enf_test, fm, em


fc_df, area_fc_df, sec_fc_df, rb_val, rb_test, tr_hist, enf_val, enf_test, f_metrics, e_metrics = load_all_data()
feeder_section_map = load_feeder_section_map()

# MOD-27: Read dynamic forecast months from generated data (never hardcoded)
feeder_fc_month = str(fc_df["forecast_month"].iloc[0])
section_fc_month = str(sec_fc_df["forecast_month"].iloc[0])
n_feeders_total = int(fc_df["feeder_mask_id"].nunique())
n_stale_total = int(fc_df["is_stale"].astype(bool).sum()) if "is_stale" in fc_df.columns else 0
n_anom_total = int((fc_df["anomaly_flag"] == 1).sum())

# Branded Hero Header
st.markdown(
    f"""
    <div class="lr-hero">
      <div class="lr-eyebrow">Odisha Energy Innovation Hackathon 2027 · Problem Statement 03 (TPCODL) · Team Powerranger</div>
      <h1 class="lr-title">⚡ LossRadar</h1>
      <p class="lr-subtitle">Strictly causal 11 kV feeder AT&amp;C loss forecasting, peer-drop anomaly detection, and section-level irregularity-risk targeting.</p>
      <div class="lr-chip-row">
        <span class="lr-chip">📅 Feeder Forecast: {html.escape(feeder_fc_month)}</span>
        <span class="lr-chip">🎯 Section Forecast: {html.escape(section_fc_month)}</span>
        <span class="lr-chip">🔌 {n_feeders_total:,} Feeders · {len(sec_fc_df):,} Sections</span>
        <span class="lr-chip lr-chip-warn">⚠ {n_anom_total:,} Peer-Drop Anomalies · {n_stale_total:,} Stale (3+ mo)</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar controls (labels preserved for compatibility)
st.sidebar.markdown("### ⚡ LossRadar Controls")
st.sidebar.caption("Filter the active board, search by masked ID or feeder name, or switch to historical validation/test views.")
view_mode = st.sidebar.selectbox(
    "View / Dataset",
    [f"Forecast: {feeder_fc_month} (All {n_feeders_total:,} Feeders)", "Historical Validation (val)", "Historical Test (test)"],
    index=0,
)

# UI-10: Full history across train + val + test so ALL 1,300 feeders have drilldown charts
all_hist_frames = [rb_val, rb_test]
if len(tr_hist) > 0:
    all_hist_frames.insert(0, tr_hist)
full_hist_ref = pd.concat(all_hist_frames, ignore_index=True)

if view_mode.startswith("Forecast"):
    active_df = fc_df.copy()
    active_df["month"] = active_df["forecast_month"]
    is_forecast_view = True
    hist_ref = full_hist_ref
    selected_month = feeder_fc_month
elif "val" in view_mode:
    active_df = rb_val.copy()
    is_forecast_view = False
    hist_ref = rb_val.copy()
    months_avail = sorted(active_df["month"].astype(str).unique().tolist())[::-1] + ["All"]
    selected_month = st.sidebar.selectbox("Historical Month", months_avail, index=0)
else:
    active_df = rb_test.copy()
    is_forecast_view = False
    hist_ref = rb_test.copy()
    months_avail = sorted(active_df["month"].astype(str).unique().tolist())[::-1] + ["All"]
    selected_month = st.sidebar.selectbox("Historical Month", months_avail, index=0)

st.sidebar.divider()
min_atc = st.sidebar.slider("Min Predicted AT&C Loss (%)", 0, 80, 0, step=5)
top_n = st.sidebar.slider("Rows in Ranked Table", 10, 200, 25, step=5)
only_anomalies = st.sidebar.checkbox("Peer-Drop Anomalies Only", value=False)
hide_stale = st.sidebar.checkbox("Hide Stale Readings (3+ mo old)", value=False) if is_forecast_view else False
search_query = st.sidebar.text_input("Search Feeder ID / Name", placeholder="e.g. **133201 or INDUSTRIAL")

st.sidebar.divider()
st.sidebar.caption(
    f"**Data cutoffs**\n"
    f"- Feeders: `{f_metrics.get('data_max_month', '—')[:7]}` → `{feeder_fc_month[:7]}`\n"
    f"- Inspections: `{e_metrics.get('data_max_month', '—')[:7]}` → `{section_fc_month[:7]}`\n"
    f"- Masked IDs · Officer approves visits"
)

# Apply filters
filtered_feeder = active_df.copy()
searching_all_months = False
if search_query.strip():
    q = search_query.strip().upper()
    if not is_forecast_view:
        searching_all_months = True
    mask = (
        filtered_feeder["feeder_mask_id"].astype(str).str.upper().str.contains(q, na=False, regex=False)
        | filtered_feeder["feeder_name"].astype(str).str.upper().str.contains(q, na=False, regex=False)
    )
    filtered_feeder = filtered_feeder[mask].copy()
elif not is_forecast_view and selected_month != "All":
    filtered_feeder = filtered_feeder[filtered_feeder["month"].astype(str) == selected_month]

if min_atc > 0:
    filtered_feeder = filtered_feeder[filtered_feeder["pred_atc_loss_pct"] >= min_atc]
if only_anomalies:
    filtered_feeder = filtered_feeder[filtered_feeder["anomaly_flag"] == 1]
if hide_stale and "is_stale" in filtered_feeder.columns:
    filtered_feeder = filtered_feeder[~filtered_feeder["is_stale"].astype(bool)]

filtered_feeder = filtered_feeder.sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)
filtered_feeder["visit_rank"] = range(1, len(filtered_feeder) + 1)

# Top KPI row (4 crisp tiles with contextual help tooltips)
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Feeders in View",
    f"{len(filtered_feeder):,}",
    help="Number of feeder-month rows matching your active filters and search query.",
)
k2.metric(
    "Median AT&C Loss",
    f"{filtered_feeder['pred_atc_loss_pct'].median():.1f}%" if len(filtered_feeder) else "—",
    help="Median predicted Aggregate Technical & Commercial (AT&C) loss across visible rows.",
)
k3.metric(
    "Revenue at Risk",
    f"₹{filtered_feeder['revenue_at_risk_inr'].sum() / 1e7:.2f} Cr",
    help="Estimated unbilled + uncollected energy value across feeders in view.",
)
k4.metric(
    "Est. Recovery (0.2% Input)",
    f"₹{filtered_feeder['estimated_pilot_recovery_inr'].sum() / 1e5:.1f} L",
    help="Conservative recovery estimate assuming 0.2% of input energy is brought to billing.",
)

if searching_all_months:
    st.caption(f"Searching `{search_query.strip()}` across all months (Visit Month filter bypassed).")
elif is_forecast_view and "is_stale" in filtered_feeder.columns:
    n_stale = int(filtered_feeder["is_stale"].astype(bool).sum())
    n_anom_view = int((filtered_feeder["anomaly_flag"] == 1).sum())
    if n_stale > 0:
        st.caption(
            f"Showing **{len(filtered_feeder):,}** feeders · **{n_anom_view:,}** flagged anomalies · "
            f"⚠ **{n_stale:,}** rely on readings 3+ months old (marked in **Age**; toggle *Hide Stale Readings* in the sidebar)."
        )
    else:
        st.caption(f"Showing **{len(filtered_feeder):,}** recent feeders · **{n_anom_view:,}** flagged peer-drop anomalies.")
elif not is_forecast_view and selected_month != "All":
    total_f = active_df["feeder_mask_id"].nunique()
    present_f = active_df.loc[active_df["month"].astype(str) == selected_month, "feeder_mask_id"].nunique()
    missing_f = total_f - present_f
    if missing_f > 0:
        st.info(
            f"Note: **{missing_f} of {total_f}** feeders have no reading in `{selected_month}` and are absent from this "
            f"historical slice. Switch to **Forecast: {feeder_fc_month}** to see all {n_feeders_total:,} feeders."
        )

# Role-based Quick Start strip (helps TPCODL officers, managers & squads know where to start)
with st.expander("New here? Quick Guide by Role — Officers, Managers & Field Squads", expanded=False):
    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        st.markdown(
            '<div class="lr-bento lr-bento-ok" style="min-height:135px;">'
            '<div class="lr-bento-title"><span>1 · Inspection Squad</span></div>'
            '<div style="font-size:0.82rem;line-height:1.45;">Open <b>Visit List</b>, click <b>🔥 Top 10 Urgent</b> (fresh meters only), download the printable <b>Dispatch Sheet</b>, inspect, then log findings in <b>Squad Logger</b>.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            '<div class="lr-bento lr-bento-ok" style="min-height:135px;">'
            '<div class="lr-bento-title"><span>2 · Section / Circle Officer (SDO)</span></div>'
            '<div style="font-size:0.82rem;line-height:1.45;">Pick a feeder in <b>Visit List</b> and click <b>Quick-Approve</b> (generates a copy-ready field brief), or filter <b>Section Risk</b> by your Circle to plan raids.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            '<div class="lr-bento lr-bento-ok" style="min-height:135px;">'
            '<div class="lr-bento-title"><span>3 · Circle Manager</span></div>'
            '<div style="font-size:0.82rem;line-height:1.45;">Check <b>Area Risk Map</b> for chronic loss zones, test custom readings in <b>Live Predictor</b>, and track recovered ₹ in <b>Squad Logger</b>.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

tab_list, tab_map, tab_enf, tab_live, tab_log, tab_metrics = st.tabs([
    "Visit List",
    "Area Risk Map",
    "Section Risk",
    "Live Predictor",
    "Squad Logger",
    "Model Metrics",
])

# ---------------------------------------------------------------------------
# Tab 1: Monthly Visit List & Drilldown
# ---------------------------------------------------------------------------
with tab_list:
    # One-click presets for busy officers (layered cleanly over sidebar filters)
    preset = st.session_state.get("quick_preset", "all")
    p_b1, p_b2, p_b3, p_b4 = st.columns(4, gap="small")
    if p_b1.button("🔥 Top 10 Urgent (Fresh)", width="stretch", type="primary" if preset == "urgent10" else "secondary"):
        st.session_state["quick_preset"] = "urgent10"
        preset = "urgent10"
    if p_b2.button("⚠ Anomalies Only", width="stretch", type="primary" if preset == "anom" else "secondary"):
        st.session_state["quick_preset"] = "anom"
        preset = "anom"
    if p_b3.button("🆕 Unseen Feeders", width="stretch", type="primary" if preset == "unseen" else "secondary"):
        st.session_state["quick_preset"] = "unseen"
        preset = "unseen"
    if p_b4.button("↺ Show All Feeders", width="stretch", type="secondary"):
        st.session_state["quick_preset"] = "all"
        preset = "all"

    list_df = filtered_feeder.copy()
    if preset == "urgent10":
        if "is_stale" in list_df.columns:
            list_df = list_df[~list_df["is_stale"].astype(bool)]
        list_df = list_df.head(10).reset_index(drop=True)
        list_df["visit_rank"] = range(1, len(list_df) + 1)
    elif preset == "anom":
        list_df = list_df[list_df["anomaly_flag"] == 1].reset_index(drop=True)
        list_df["visit_rank"] = range(1, len(list_df) + 1)
    elif preset == "unseen" and "prediction_source" in list_df.columns:
        list_df = list_df[list_df["prediction_source"] == "unseen_feeder_estimate"].reset_index(drop=True)
        list_df["visit_rank"] = range(1, len(list_df) + 1)

    # Printable officer-ready dispatch sheet (blank columns for field squad sign-off)
    dispatch_df = pd.DataFrame({
        "Visit Order": list_df["visit_rank"].head(top_n),
        "Feeder ID": list_df["feeder_mask_id"].head(top_n),
        "Feeder Name": list_df["feeder_name"].head(top_n),
        "Reading Freshness": list_df["reading_status"].head(top_n) if "reading_status" in list_df.columns else list_df["month"].head(top_n),
        "Predicted Loss %": list_df["pred_atc_loss_pct"].head(top_n),
        "Money at Risk (INR)": list_df["revenue_at_risk_inr"].head(top_n),
        "Why Visit (Plain English)": list_df["top_shap_reasons"].head(top_n),
        "Officer Approval (Name/Date)": "",
        "Field Finding (DT/DAE/UUE/FSMTR/NOIRR)": "",
        "Assessed Amount (INR)": "",
        "Amount Recovered (INR)": "",
        "Squad Notes": "",
    }) if len(list_df) > 0 else pd.DataFrame()

    col_head, col_disp, col_dl = st.columns([3.0, 1.35, 1.05])
    with col_head:
        label = f"Coming-Month Visit List ({selected_month})" if is_forecast_view else f"Historical Feeder List ({selected_month})"
        st.subheader(label)
        st.caption("Pick who to visit first — sorted by money lost per month (₹), with plain-English reasons.")
    with col_disp:
        st.write("")
        st.download_button(
            "📋 Field Dispatch Sheet",
            data=dispatch_df.to_csv(index=False).encode("utf-8") if len(dispatch_df) else b"",
            file_name=f"lossradar_dispatch_sheet_{selected_month}.csv",
            mime="text/csv",
            width="stretch",
            disabled=(len(dispatch_df) == 0),
            help="Printable Excel/CSV checklist with blank sign-off & field finding columns for inspection squads.",
        )
    with col_dl:
        st.write("")
        st.download_button(
            "Download CSV",
            data=filtered_feeder.to_csv(index=False).encode("utf-8"),
            file_name=f"lossradar_{selected_month}.csv",
            mime="text/csv",
            width="stretch",
            disabled=(len(filtered_feeder) == 0),
        )

    if len(list_df) == 0:
        st.info("No feeders match your active preset, search, or filters. Click **Show All Feeders** or clear the search box.")
    else:
        table_df = list_df.copy()
        if "prediction_source" in table_df.columns:
            table_df["source_label"] = table_df["prediction_source"].map({
                "next_month_forecast": "Forecast",
                "unseen_feeder_estimate": "Unseen",
            }).fillna(table_df["prediction_source"])
        table_df["anomaly_label"] = table_df["anomaly_flag"].apply(lambda v: "⚠ Flagged" if v == 1 else "Normal")
        if "reading_status" in table_df.columns:
            table_df["reading_status"] = (
                table_df["reading_status"]
                .astype(str)
                .str.replace("Recent (1 mo)", "1 mo", regex=False)
                .str.replace(r"Stale \((\d+) mo old\)", r"Stale \1m", regex=True)
            )

        rename_map = {
            "visit_rank": "Rank",
            "month": "Month",
            "feeder_mask_id": "Feeder ID",
            "feeder_name": "Feeder Name",
            "source_label": "Est. Type",
            "reading_status": "Age",
            "last_observed_month": "Last Reading",
            "input_energy_kwh": "Input (kWh)",
            "last_actual_loss_pct": "Last %",
            "pred_atc_loss_pct": "Predicted Loss %",
            "actual_atc_loss_pct": "Actual %",
            "revenue_at_risk_inr": "Risk (₹)",
            "anomaly_label": "Anomaly",
            "anomaly_flag": "Anomaly",
            "top_shap_reasons": "Why Flagged",
        }
        show_cols = ["visit_rank", "feeder_mask_id", "feeder_name"]
        if is_forecast_view:
            show_cols += ["reading_status", "source_label", "last_actual_loss_pct"]
        else:
            show_cols += ["month"]
        show_cols += ["pred_atc_loss_pct"]
        if "actual_atc_loss_pct" in table_df.columns:
            show_cols.append("actual_atc_loss_pct")
        show_cols += ["revenue_at_risk_inr", "anomaly_label", "top_shap_reasons"]

        display_df = table_df[show_cols].head(top_n).rename(columns=rename_map)
        col_cfg = {
            "Rank": st.column_config.NumberColumn("Rank", format="#%d", width="small"),
            "Feeder ID": st.column_config.TextColumn("Feeder ID", width="small"),
            "Age": st.column_config.TextColumn("Age", width="small"),
            "Est. Type": st.column_config.TextColumn("Est. Type", width="small"),
            "Predicted Loss %": st.column_config.ProgressColumn(
                "Pred. Loss %", format="%.1f%%", min_value=0, max_value=100,
            ),
            "Last %": st.column_config.NumberColumn("Last %", format="%.1f%%", width="small"),
            "Actual %": st.column_config.NumberColumn("Actual %", format="%.1f%%", width="small"),
            "Risk (₹)": st.column_config.NumberColumn("Risk (₹)", format="₹%,.0f", width="small"),
            "Anomaly": st.column_config.TextColumn("Anomaly", width="small"),
            "Why Flagged": st.column_config.TextColumn("Why Flagged", width="large"),
        }
        st.dataframe(display_df, width="stretch", hide_index=True, column_config=col_cfg)

        st.divider()
        st.subheader("Feeder Trajectory & Plain-English Drivers")
        feeder_opts = (
            list_df[["feeder_mask_id", "feeder_name"]]
            .drop_duplicates()
            .head(100)
            .apply(lambda r: f"{r['feeder_mask_id']} · {r['feeder_name']}", axis=1)
            .tolist()
        )
        chosen = st.selectbox("Select Feeder for Drilldown", feeder_opts)
        chosen_id = chosen.split(" · ")[0]
        sel_row = list_df[list_df["feeder_mask_id"] == chosen_id].iloc[0]
        f_hist = hist_ref[hist_ref["feeder_mask_id"] == chosen_id].sort_values("month")

        # 3-column equal-height Bento breakdown (SevaSense-inspired, theme-safe RGBA)
        is_anom = int(sel_row["anomaly_flag"]) == 1
        is_stale_row = bool(sel_row["is_stale"]) if "is_stale" in sel_row and pd.notna(sel_row["is_stale"]) else False
        b_list = []
        if is_anom:
            b_list.append('<span class="lr-badge lr-badge-bad">⚠ Anomaly</span>')
        else:
            b_list.append('<span class="lr-badge lr-badge-ok">✓ Normal</span>')
        if is_stale_row:
            b_list.append(f'<span class="lr-badge lr-badge-warn">{html.escape(str(sel_row.get("reading_status", "Stale")))}</span>')
        elif "reading_status" in sel_row and pd.notna(sel_row["reading_status"]):
            b_list.append(f'<span class="lr-badge lr-badge-info">{html.escape(str(sel_row["reading_status"]))}</span>')

        be_val = float(sel_row["pred_billing_efficiency_pct"]) if "pred_billing_efficiency_pct" in sel_row and pd.notna(sel_row["pred_billing_efficiency_pct"]) else max(0.0, 100.0 - float(sel_row["pred_atc_loss_pct"]))
        ce_val = float(sel_row["pred_collection_efficiency_pct"]) if "pred_collection_efficiency_pct" in sel_row and pd.notna(sel_row["pred_collection_efficiency_pct"]) else 94.0
        pilot_val = float(sel_row["estimated_pilot_recovery_inr"]) if "estimated_pilot_recovery_inr" in sel_row and pd.notna(sel_row["estimated_pilot_recovery_inr"]) else 0.0
        last_loss_txt = f"{float(sel_row['last_actual_loss_pct']):.1f}%" if "last_actual_loss_pct" in sel_row and pd.notna(sel_row["last_actual_loss_pct"]) else "N/A (unseen)"
        src_txt = "Past-loss forecast" if sel_row.get("prediction_source") == "next_month_forecast" else "Unseen estimate"

        st.markdown('<div class="lr-section-header">Selected Feeder Breakdown</div>', unsafe_allow_html=True)
        bc1, bc2, bc3 = st.columns(3, gap="medium")
        with bc1:
            st.markdown(
                f'<div class="lr-bento {"lr-bento-anom" if is_anom else "lr-bento-ok"}">'
                f'<div class="lr-bento-title"><span>#{int(sel_row["visit_rank"])} · {html.escape(str(sel_row["feeder_mask_id"]))}</span><span>{"".join(b_list)}</span></div>'
                f'{_risk_gauge_html(float(sel_row["pred_atc_loss_pct"]))}'
                f'<div class="lr-kv"><span>Feeder</span><b>{html.escape(str(sel_row["feeder_name"])[:24])}</b></div>'
                f'<div class="lr-kv"><span>Estimate Type</span><b>{src_txt}</b></div>'
                f'<div class="lr-kv"><span>Prior Actual Loss</span><b>{last_loss_txt}</b></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with bc2:
            st.markdown(
                f'<div class="lr-bento lr-bento-ok">'
                f'<div class="lr-bento-title"><span>Efficiency &amp; Revenue Impact</span><span class="lr-badge lr-badge-info">{len(f_hist)} mo hist</span></div>'
                f'{_conf_bars_html([("Billing Efficiency", be_val), ("Collection Efficiency", ce_val)], "#14b8a6")}'
                f'<div class="lr-kv"><span>Revenue at Risk</span><b>₹{float(sel_row["revenue_at_risk_inr"]):,.0f}</b></div>'
                f'<div class="lr-kv"><span>Est. Recovery (0.2%)</span><b>₹{pilot_val:,.0f}</b></div>'
                f'<div class="lr-kv"><span>Input Energy</span><b>{float(sel_row["input_energy_kwh"]):,.0f} kWh</b></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with bc3:
            st.markdown(
                f'<div class="lr-bento {"lr-bento-anom" if is_anom else "lr-bento-ok"}">'
                f'<div class="lr-bento-title"><span>Plain-English Drivers</span></div>'
                f'{_reason_bullets_html(str(sel_row["top_shap_reasons"]))}'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Quick-Approve shortcut directly in Visit List (saves officers switching tabs & searching!)
        with st.container(border=True):
            qa1, qa2 = st.columns([2.2, 1])
            with qa1:
                qa_officer = st.text_input(
                    "Quick-Approve this Feeder for Field Visit (Approving Officer Name)",
                    placeholder="e.g. S. Mohanty (SDO) — adds directly to Squad Logger Step 2",
                    key="qa_officer_name",
                )
            with qa2:
                st.write("")
                qa_click = st.button("✓ Approve for Field Visit", type="primary", width="stretch", key="btn_qa_approve")
            if qa_click:
                if not qa_officer.strip():
                    st.error("Please enter the approving officer's name first.")
                else:
                    ex_qa = load_approvals()
                    q_fid = str(sel_row["feeder_mask_id"])
                    q_fname = str(sel_row["feeder_name"])
                    q_month = str(sel_row["month"])
                    dup_qa = ex_qa[(ex_qa["feeder_mask_id"].astype(str) == q_fid) & (ex_qa["target_month"].astype(str) == q_month)]
                    if len(dup_qa) > 0:
                        app_id_show = str(dup_qa.iloc[0]["approval_id"])
                        st.warning(f"`{q_fid}` ({q_month}) is already approved (`{app_id_show}`).")
                    else:
                        app_id_show = f"APP-{datetime.now().strftime('%Y%m%d%H%M%S')}"
                        pd.DataFrame([{
                            "approval_id": app_id_show,
                            "approved_at": datetime.now().isoformat(timespec="seconds"),
                            "officer_name": qa_officer.strip(),
                            "feeder_mask_id": q_fid,
                            "feeder_name": q_fname,
                            "target_month": q_month,
                            "status": "APPROVED",
                        }]).to_csv(APPROVALS_PATH, mode="a", header=not os.path.exists(APPROVALS_PATH), index=False)
                        st.success(f"Approved `{app_id_show}`! Ready in **Squad Logger → Step 2**.")
                    brief = (
                        f"LossRadar Field Brief [{app_id_show}]\n"
                        f"Feeder: {q_fid} — {q_fname} ({q_month})\n"
                        f"Predicted Loss: {float(sel_row['pred_atc_loss_pct']):.1f}% | Money at Risk: ₹{float(sel_row['revenue_at_risk_inr']):,.0f}\n"
                        f"Why Visit: {sel_row['top_shap_reasons']}\n"
                        f"Approved By: {qa_officer.strip()}"
                    )
                    st.caption("Copy-ready WhatsApp / SMS brief for the field squad:")
                    st.code(brief, language=None)

        d1, d2 = st.columns(2)
        with d1:
            fig_kwh = go.Figure()
            fig_kwh.add_trace(go.Scatter(
                x=f_hist["month"], y=f_hist["input_energy_kwh"],
                mode="lines+markers", name="Input Energy (kWh)",
                line=dict(color="#3B82F6", width=2.8), marker=dict(size=7),
                hovertemplate="%{y:,.0f} kWh<extra>Input</extra>",
            ))
            fig_kwh.add_trace(go.Scatter(
                x=f_hist["month"], y=f_hist["pred_billed_energy_kwh"],
                mode="lines+markers", name="Billed / Predicted Billed (kWh)",
                line=dict(color="#14B8A6", width=2.8), marker=dict(size=7),
                fill="tonexty", fillcolor="rgba(59,130,246,0.10)",
                hovertemplate="%{y:,.0f} kWh<extra>Billed</extra>",
            ))
            _style_fig(fig_kwh, height=340, title=f"Energy Input vs. Billed — {chosen_id}", margin=dict(l=20, r=20, t=42, b=58))
            fig_kwh.update_layout(hovermode="x unified")
            st.plotly_chart(fig_kwh, width="stretch")

        with d2:
            fig_atc = go.Figure()
            fig_atc.add_trace(go.Bar(
                x=f_hist["month"], y=f_hist["pred_atc_loss_pct"],
                name="AT&C Loss %", marker_color="rgba(239,68,68,0.82)",
                hovertemplate="%{y:.1f}%<extra>AT&C Loss</extra>",
            ))
            if "actual_atc_loss_pct" in f_hist.columns and f_hist["actual_atc_loss_pct"].notna().any():
                fig_atc.add_trace(go.Scatter(
                    x=f_hist["month"], y=f_hist["actual_atc_loss_pct"],
                    mode="lines+markers", name="Actual AT&C Loss %",
                    line=dict(color="#F59E0B", width=2.6), marker=dict(size=7),
                    hovertemplate="%{y:.1f}%<extra>Actual</extra>",
                ))
            _style_fig(fig_atc, height=340, title=f"Monthly AT&C Loss (%) — {chosen_id}", margin=dict(l=20, r=20, t=42, b=58))
            fig_atc.update_layout(hovermode="x unified", yaxis_ticksuffix="%")
            st.plotly_chart(fig_atc, width="stretch")

        with st.expander(f"View Monthly History Table ({len(f_hist)} rows)"):
            st.dataframe(
                f_hist[["month", "pred_atc_loss_pct", "revenue_at_risk_inr", "anomaly_flag", "top_shap_reasons"]]
                .rename(columns=rename_map),
                width="stretch",
                hide_index=True,
                column_config={
                    "Predicted Loss %": st.column_config.NumberColumn("Predicted Loss %", format="%.1f%%"),
                    "Risk (₹)": st.column_config.NumberColumn("Risk (₹)", format="₹%,.0f"),
                },
            )

# ---------------------------------------------------------------------------
# Tab 2: Area × Month Forecast Risk Map
# ---------------------------------------------------------------------------
with tab_map:
    st.subheader(f"Area × Month AT&C Loss Map (Including {feeder_fc_month} Forecast)")
    if feeder_section_map is None:
        st.caption(
            "Area groups reflect masked feeder ID prefixes because Statement 3 does not include a "
            "feeder-to-section master table (a mapping table from DISCOM is needed to display place names)."
        )

    fc_area_slice = area_fc_df[area_fc_df["month"] == feeder_fc_month]
    if len(fc_area_slice) > 0:
        peak_row = fc_area_slice.sort_values("atc_pct", ascending=False).iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Masked Area Groups", f"{area_fc_df['area_group'].nunique()}")
        m2.metric("Highest-Loss Group (Forecast)", f"{peak_row['area_group']}", f"{peak_row['atc_pct']:.1f}% mean", delta_color="off")
        m3.metric("Mean Forecast Across Groups", f"{fc_area_slice['atc_pct'].mean():.1f}%")

    top_areas = area_fc_df.groupby("area_group")["atc_pct"].mean().nlargest(20).index
    area_pivot = (
        area_fc_df[area_fc_df["area_group"].isin(top_areas)]
        .pivot_table(index="area_group", columns="month", values="atc_pct", aggfunc="mean")
        .round(1)
    )
    if len(area_pivot) > 0:
        # Format month columns as categorical labels so Plotly never mis-parses vline indices as epoch 1970!
        fc_label = f"{feeder_fc_month[:7]}*"
        col_labels = [fc_label if str(m) == feeder_fc_month else str(m)[:7] for m in area_pivot.columns]
        area_pivot.columns = col_labels
        fig_area = px.imshow(
            area_pivot,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            labels=dict(x=f"Month ({fc_label} = Forecast)", y="Masked Area Group", color="AT&C %"),
        )
        fig_area.update_xaxes(type="category")
        fig_area.update_yaxes(type="category")
        if fc_label in area_pivot.columns and len(area_pivot.columns) > 1:
            fc_idx = list(area_pivot.columns).index(fc_label)
            fig_area.add_vline(x=fc_idx - 0.5, line_width=2.5, line_dash="dash", line_color="#38BDF8")
        _style_fig(fig_area, height=500, title=f"Top-20 Area Groups × Month ({fc_label} = Forecast)")
        fig_area.update_layout(margin=dict(l=20, r=20, t=44, b=48), xaxis=dict(type="category"), yaxis=dict(type="category"))
        st.plotly_chart(fig_area, width="stretch")

    st.subheader(f"Top-20 High-Risk Feeders: Forecasted AT&C Loss ({feeder_fc_month})")
    top20_fc = fc_df.head(20).copy()
    top20_fc["bar_label"] = top20_fc["feeder_mask_id"] + " · " + top20_fc["feeder_name"].str.replace("11 KV 11kV ", "11 kV ", regex=False).str.slice(0, 28)
    top20_fc["reading_group"] = top20_fc["is_stale"].apply(lambda v: "Stale (3+ mo old)" if bool(v) else "Recent (1–2 mo)") if "is_stale" in top20_fc.columns else "Recent"
    fig_top20 = px.bar(
        top20_fc,
        y="bar_label",
        x="pred_atc_loss_pct",
        color="reading_group",
        orientation="h",
        text="pred_atc_loss_pct",
        color_discrete_map={"Recent (1–2 mo)": "#DC2626", "Stale (3+ mo old)": "#F59E0B", "Recent": "#DC2626"},
        labels=dict(pred_atc_loss_pct="Predicted AT&C Loss (%)", bar_label="", reading_group="Reading Age"),
    )
    fig_top20.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    _style_fig(fig_top20, height=560, title=f"Top-20 Revenue-at-Risk Feeders ({feeder_fc_month}) Colored by Reading Age", margin=dict(l=20, r=55, t=44, b=56))
    fig_top20.update_layout(yaxis=dict(autorange="reversed"), xaxis_range=[0, min(108, float(top20_fc["pred_atc_loss_pct"].max()) + 15)])
    st.plotly_chart(fig_top20, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: Next-Month Section Risk (UI-26, MOD-27, DAT-07)
# ---------------------------------------------------------------------------
with tab_enf:
    st.subheader(f"Section Risk Forecast ({section_fc_month})")
    st.caption(
        f"Note: Feeder data ends `{f_metrics.get('data_max_month', '2026-07-01')}` → feeder forecast `{feeder_fc_month}`. "
        f"Inspection data ends `{e_metrics.get('data_max_month', '2026-10-01')}` → section forecast `{section_fc_month}`."
    )
    st.info(
        "Honesty note: Only 3 of 10,309 validation inspections found no irregularity (`NOIRR`), so this model "
        "predicts **likely irregularity type and expected assessment value by section** — not individual theft vs. non-theft. "
        "Clean non-theft inspection records from the organisers are needed to distinguish theft from no theft."
    )
    with st.expander("What do DT, DAE, UUE, FSMTR & NOIRR mean? (Plain-English Cheat Sheet)"):
        st.markdown(
            "- **DT (Direct Theft / Hooking):** Bypassing the meter or tapping overhead lines directly.\n"
            "- **DAE (Dishonest Abstraction of Energy):** Meter tampering, broken seal, or magnet/shunt interference.\n"
            "- **UUE (Unauthorized Use of Electricity):** Using power outside sanctioned tariff/load (e.g., commercial load on a domestic meter).\n"
            "- **FSMTR (Faulty / Stopped Meter):** Defective or burnt meter causing under-billing.\n"
            "- **NOIRR (No Irregularity Found):** Clean check — connection and meter are fine."
        )

    enf_view = st.radio(
        "Enforcement Data Source",
        [f"Next-Month Forecast ({section_fc_month})", "Historical Validation (val)", "Historical Test (test)"],
        horizontal=True,
    )

    if enf_view.startswith("Next-Month"):
        ef_df = sec_fc_df.copy()
        ec1, ec2 = st.columns(2)
        circles = ["All"] + sorted(ef_df["circle_name"].dropna().astype(str).unique().tolist())
        sel_circle = ec1.selectbox("Circle", circles, key="sec_fc_circle")
        irregs = ["All"] + sorted(ef_df["likely_irregularity"].dropna().astype(str).unique().tolist())
        sel_irreg = ec2.selectbox("Likely Irregularity Type", irregs, key="sec_fc_irreg")

        if sel_circle != "All":
            ef_df = ef_df[ef_df["circle_name"].astype(str) == sel_circle]
        if sel_irreg != "All":
            ef_df = ef_df[ef_df["likely_irregularity"].astype(str) == sel_irreg]

        s1, s2, s3 = st.columns(3)
        s1.metric("Sections Shown", f"{len(ef_df):,}")
        s2.metric("Expected Bill (Sum)", f"₹{ef_df['expected_assessment_inr'].sum() / 1e5:.1f} L")
        top_type = ef_df["likely_irregularity"].mode().iloc[0] if len(ef_df) else "—"
        s3.metric("Most Common Likely Type", str(top_type))

        # UI-26: Put Section, Likely Type, and Expected Bill FIRST with plain headings so they fit at 1440 px!
        sec_cols = [
            "section_rank", "section", "likely_irregularity", "expected_assessment_inr",
            "confidence", "division", "circle_name", "forecast_month",
        ]
        sec_rename = {
            "section_rank": "Rank",
            "section": "Section",
            "likely_irregularity": "Likely Type",
            "expected_assessment_inr": "Expected Bill (₹)",
            "confidence": "Confidence",
            "division": "Division",
            "circle_name": "Circle",
            "forecast_month": "Forecast Month",
        }
        # Full-width table so ALL 8 columns fit cleanly with zero overlap (UI-26)
        st.dataframe(
            ef_df[sec_cols].rename(columns=sec_rename).head(100),
            width="stretch",
            hide_index=True,
            column_config={
                "Rank": st.column_config.NumberColumn("Rank", format="#%d", width="small"),
                "Expected Bill (₹)": st.column_config.NumberColumn("Expected Bill (₹)", format="₹%,.0f"),
                "Confidence": st.column_config.ProgressColumn("Confidence", format="%.2f", min_value=0.0, max_value=1.0),
            },
        )
        if len(ef_df) > 0:
            short_circle = {
                "TPCODL-ELEC. CIRCLE I,BBSR": "Circle I, BBSR",
                "TPCODL-ELEC. CIRCLE II, BBSR": "Circle II, BBSR",
                "TPCODL-ELEC. CIRCLE, CUTTACK": "Cuttack",
                "TPCODL-ELEC. CIRCLE, DHENKANAL": "Dhenkanal",
                "TPCODL-ELEC. CIRCLE, PARADEEP": "Paradeep",
            }
            irreg_counts = (
                ef_df.assign(circle_short=ef_df["circle_name"].map(lambda x: short_circle.get(str(x).strip(), str(x).replace("TPCODL-ELEC. ", ""))))
                .groupby(["circle_short", "likely_irregularity"])["section"]
                .count()
                .reset_index(name="sections")
            )
            fig_irreg = px.bar(
                irreg_counts, x="circle_short", y="sections", color="likely_irregularity",
                barmode="stack", text="sections",
                color_discrete_map={"DT": "#2563EB", "DAE": "#F59E0B", "UUE": "#14B8A6", "FSMTR": "#94A3B8", "NOIRR": "#10B981"},
                labels=dict(circle_short="", sections="Sections", likely_irregularity="Type"),
            )
            _style_fig(fig_irreg, height=360, title="Forecasted Irregularity Mix by Circle", margin=dict(l=20, r=20, t=46, b=66))
            max_sec = int(irreg_counts.groupby("circle_short")["sections"].sum().max()) if len(irreg_counts) else 10
            fig_irreg.update_layout(
                xaxis_tickangle=0,
                yaxis_range=[0, max_sec * 1.16],
                legend=dict(title_text="", orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_irreg, width="stretch")
    else:
        eh_df = enf_val.copy() if "val" in enf_view else enf_test.copy()
        circles = ["All"] + sorted(eh_df["circle_name"].dropna().astype(str).unique().tolist())
        sel_circle = st.selectbox("Circle", circles, key="hist_enf_circle")
        if sel_circle != "All":
            eh_df = eh_df[eh_df["circle_name"].astype(str) == sel_circle]
        st.dataframe(eh_df.head(100), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4 (New): Live Predictor — Intake → Bento Results (SevaSense-inspired)
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Interactive Live Predictor")
    st.caption("Score any custom 11 kV feeder or TPCODL section on demand using the exact same model pipeline as the FastAPI backend.")

    live_mode = st.radio(
        "Prediction Mode",
        ["Feeder AT&C Loss (Live)", "Section Enforcement Risk (Live)"],
        horizontal=True,
        key="live_mode_radio",
    )

    models_ready = os.path.exists("models/feeder_models.joblib") and os.path.exists("models/enforcement_models.joblib")
    if not models_ready:
        st.info(
            "Local model artifacts (`models/*.joblib`) are not present in this environment (they are git-ignored due to size). "
            "Run `python -m src.train_feeder && python -m src.train_enforcement` locally to enable live on-demand inference."
        )
    elif live_mode.startswith("Feeder"):
        with st.container(border=True):
            st.markdown('<div class="lr-form-title">Feeder Intake Parameters</div>', unsafe_allow_html=True)
            sample_opts = ["(Custom / new feeder)"] + (
                fc_df.head(50).apply(lambda r: f"{r['feeder_mask_id']} · {r['feeder_name']}", axis=1).tolist()
            )
            quick_pick = st.selectbox("Quick-fill from Top-50 Forecast Feeders", sample_opts, key="live_f_pick")
            if quick_pick != "(Custom / new feeder)":
                qp_id = quick_pick.split(" · ")[0]
                qp_row = fc_df[fc_df["feeder_mask_id"] == qp_id].iloc[0]
                def_id, def_name, def_kwh = str(qp_row["feeder_mask_id"]), str(qp_row["feeder_name"]), float(qp_row["input_energy_kwh"])
            else:
                def_id, def_name, def_kwh = "**133201", "11 KV INDUSTRIAL FEEDER", 2550560.0

            lf1, lf2, lf3 = st.columns(3, gap="medium")
            in_fid = lf1.text_input("Feeder Mask ID", value=def_id, key=f"live_fid_{quick_pick}")
            in_fname = lf2.text_input("Feeder Name", value=def_name, key=f"live_fn_{quick_pick}")
            in_month = lf3.text_input("Target Month (YYYY-MM-DD)", value=feeder_fc_month, key="live_fmonth")

            lf4, lf5, lf6, lf7 = st.columns(4, gap="medium")
            in_kwh = lf4.number_input("Input Energy (kWh)", min_value=1.0, max_value=50_000_000.0, value=def_kwh, step=50000.0, key=f"live_kwh_{quick_pick}")
            in_billed = lf5.number_input("Billed Energy (kWh, 0 = omit)", min_value=0.0, max_value=50_000_000.0, value=0.0, step=50000.0, key="live_bkwh")
            in_last_loss = lf6.number_input("Last Month Loss % (-1 = auto)", min_value=-1.0, max_value=100.0, value=-1.0, step=1.0, key="live_lloss")
            in_mode = lf7.selectbox("Model Mode", ["auto", "forecast", "unseen_estimator"], index=0, key="live_fmode")

            run_feeder = st.button("⚡ Run Feeder Prediction", type="primary", width="stretch", key="btn_live_feeder")

        if run_feeder:
            try:
                from src.predict import predict_feeder_single
                res_f = predict_feeder_single(
                    month=in_month.strip(),
                    feeder_mask_id=in_fid.strip(),
                    feeder_name=in_fname.strip(),
                    input_energy_kwh=float(in_kwh),
                    billed_energy_kwh=None if in_billed <= 0 else float(in_billed),
                    last_month_loss_pct=None if in_last_loss < 0 else float(in_last_loss),
                    model_mode=in_mode,
                )
                st.session_state["live_feeder_result"] = res_f
            except Exception as ex:
                st.error(f"Prediction failed: {ex}")

        if "live_feeder_result" in st.session_state:
            rf = st.session_state["live_feeder_result"]
            is_anom_l = bool(rf["anomaly_flag"])
            anom_badge = '<span class="lr-badge lr-badge-bad">⚠ Anomaly</span>' if is_anom_l else '<span class="lr-badge lr-badge-ok">✓ Normal</span>'
            src_badge = "Forecast" if rf["prediction_source"] == "next_month_forecast" else "Unseen Est."

            st.markdown('<div class="lr-section-header">Live Feeder Prediction &amp; Risk Analysis</div>', unsafe_allow_html=True)
            if rf.get("warning"):
                st.warning(rf["warning"])

            rb1, rb2, rb3 = st.columns(3, gap="medium")
            with rb1:
                st.markdown(
                    f'<div class="lr-bento lr-bento-tall {"lr-bento-anom" if is_anom_l else "lr-bento-ok"}">'
                    f'<div class="lr-bento-title"><span>AT&amp;C Risk Index</span><span>{anom_badge}</span></div>'
                    f'{_risk_gauge_html(float(rf["pred_atc_loss_pct"]))}'
                    f'<div class="lr-kv"><span>Prediction Source</span><b>{src_badge}</b></div>'
                    f'<div class="lr-kv"><span>Known Feeder</span><b>{"Yes" if rf["is_known_feeder"] else "No"}</b></div>'
                    f'<div class="lr-kv"><span>Anomaly Score</span><b>{rf["anomaly_score"]:.1f}</b></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with rb2:
                st.markdown(
                    f'<div class="lr-bento lr-bento-tall lr-bento-ok">'
                    f'<div class="lr-bento-title"><span>Efficiency Breakdown</span></div>'
                    f'{_conf_bars_html([("Billing Efficiency", rf["pred_billing_efficiency_pct"]), ("Collection Efficiency", rf["pred_collection_efficiency_pct"])], "#14b8a6")}'
                    f'<div class="lr-kv"><span>Billed Energy</span><b>{rf["pred_billed_energy_kwh"]:,.0f} kWh</b></div>'
                    f'<div class="lr-kv"><span>Unbilled Energy</span><b>{rf["pred_unbilled_kwh"]:,.0f} kWh</b></div>'
                    f'<div class="lr-kv"><span>Avg. Tariff</span><b>₹{rf["pred_avg_tariff_inr"]:.2f}/kWh</b></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with rb3:
                st.markdown(
                    f'<div class="lr-bento lr-bento-tall {"lr-bento-anom" if is_anom_l else "lr-bento-ok"}">'
                    f'<div class="lr-bento-title"><span>Impact &amp; Drivers</span></div>'
                    f'<div class="lr-kv"><span>Revenue at Risk</span><b>₹{rf["revenue_at_risk_inr"]:,.0f}</b></div>'
                    f'<div class="lr-kv" style="margin-bottom:0.45rem;"><span>Est. 0.2% Recovery</span><b>₹{rf["estimated_pilot_recovery_inr"]:,.0f}</b></div>'
                    f'{_reason_bullets_html(rf["top_shap_reasons"])}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                f'<div class="lr-meta-strip">'
                f'<span><b>Feeder:</b> {html.escape(str(rf["feeder_mask_id"]))} · {html.escape(str(rf["feeder_name"]))}</span>'
                f'<span><b>Month:</b> {html.escape(str(rf["month"]))}</span>'
                f'<span><b>Input:</b> {rf["input_energy_kwh"]:,.0f} kWh</span>'
                f'<span><b>Forecast Model P@10:</b> {f_metrics["forecast_precision_at_10pct"]*100:.1f}%</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        with st.container(border=True):
            st.markdown('<div class="lr-form-title">Cascading TPCODL Location Hierarchy</div>', unsafe_allow_html=True)
            c_opts = sorted(sec_fc_df["circle_name"].dropna().astype(str).unique().tolist())
            lc1, lc2, lc3, lc4 = st.columns(4, gap="medium")
            sel_c = lc1.selectbox("Circle", c_opts, key="live_sec_circle")
            d_opts = sorted(sec_fc_df.loc[sec_fc_df["circle_name"].astype(str) == sel_c, "division"].dropna().astype(str).unique().tolist())
            sel_d = lc2.selectbox("Division", d_opts, key="live_sec_div")
            sd_opts = sorted(sec_fc_df.loc[(sec_fc_df["circle_name"].astype(str) == sel_c) & (sec_fc_df["division"].astype(str) == sel_d), "sub_division"].dropna().astype(str).unique().tolist())
            sel_sd = lc3.selectbox("Sub-Division", sd_opts, key="live_sec_sdiv")
            s_opts = sorted(sec_fc_df.loc[(sec_fc_df["circle_name"].astype(str) == sel_c) & (sec_fc_df["division"].astype(str) == sel_d) & (sec_fc_df["sub_division"].astype(str) == sel_sd), "section"].dropna().astype(str).unique().tolist())
            sel_s = lc4.selectbox("Section", s_opts, key="live_sec_name")

            ld1, ld2 = st.columns(2, gap="medium")
            in_cid = ld1.text_input("Consumer ID (Masked / Demo)", value="CONS_DEMO_001", key="live_cid")
            in_idate = ld2.text_input("Inspection Date (YYYY-MM-DD)", value=section_fc_month, key="live_idate")

            run_enf = st.button("🎯 Run Section Prediction", type="primary", width="stretch", key="btn_live_enf")

        if run_enf:
            try:
                from src.predict import predict_enforcement_single
                res_e = predict_enforcement_single(
                    consumer_id=in_cid.strip(),
                    inspection_date=in_idate.strip(),
                    circle_name=sel_c,
                    division=sel_d,
                    sub_division=sel_sd,
                    section=sel_s,
                    strict_location=True,
                )
                st.session_state["live_enf_result"] = res_e
            except Exception as ex:
                st.error(f"Prediction failed: {ex}")

        if "live_enf_result" in st.session_state:
            re_out = st.session_state["live_enf_result"]
            top_pred = re_out["irregularity_predictions"][0]
            bar_items = [(p["label"], p["confidence"] * 100.0) for p in re_out["irregularity_predictions"]]

            st.markdown('<div class="lr-section-header">Live Section Risk &amp; Irregularity Analysis</div>', unsafe_allow_html=True)
            eb1, eb2, eb3 = st.columns(3, gap="medium")
            with eb1:
                st.markdown(
                    f'<div class="lr-bento lr-bento-tall lr-bento-ok">'
                    f'<div class="lr-bento-title"><span>Top-3 Irregularity Probabilities</span></div>'
                    f'{_conf_bars_html(bar_items, "#2563eb")}'
                    f'<div style="font-size:0.78rem;opacity:0.78;margin-top:auto;">Honesty note: predicts likely irregularity type, not theft vs. clean (only 3 NOIRR rows in val/).</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with eb2:
                st.markdown(
                    f'<div class="lr-bento lr-bento-tall lr-bento-ok">'
                    f'<div class="lr-bento-title"><span>Expected Assessment</span><span class="lr-badge lr-badge-info">{html.escape(top_pred["label"])}</span></div>'
                    f'<div class="lr-gauge-num">₹{re_out["expected_assessment_inr"]:,.0f}</div>'
                    f'<div class="lr-kv"><span>Top Predicted Type</span><b>{html.escape(top_pred["label"])} ({top_pred["confidence"]*100:.1f}%)</b></div>'
                    f'<div class="lr-kv"><span>Bill Model</span><b>30/70 Median+Mean</b></div>'
                    f'<div class="lr-kv"><span>Fwd Jun–Aug Bill MAE</span><b>₹{e_metrics["forward_jun_aug_mae_inr"]:,.0f}</b></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with eb3:
                st.markdown(
                    f'<div class="lr-bento lr-bento-tall lr-bento-ok">'
                    f'<div class="lr-bento-title"><span>Verified Model Context</span></div>'
                    f'<div class="lr-kv"><span>Val Type Accuracy (bal.)</span><b>{e_metrics["classifier_accuracy"]*100:.2f}%</b></div>'
                    f'<div class="lr-kv"><span>Fwd Unweighted Acc.</span><b>{e_metrics["forward_jun_aug_cls_unweighted_accuracy"]*100:.2f}%</b></div>'
                    f'<div class="lr-kv"><span>DAE / UUE Recall</span><b>{e_metrics["per_class_recall"]["DAE"]*100:.1f}% / {e_metrics["per_class_recall"]["UUE"]*100:.1f}%</b></div>'
                    f'<div class="lr-kv"><span>Data Cutoff</span><b>{html.escape(str(e_metrics.get("data_max_month", "—")))}</b></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                f'<div class="lr-meta-strip">'
                f'<span><b>Circle:</b> {html.escape(re_out["circle_name"])}</span>'
                f'<span><b>Division:</b> {html.escape(re_out["division"])}</span>'
                f'<span><b>Sub-Div:</b> {html.escape(re_out["sub_division"])}</span>'
                f'<span><b>Section:</b> {html.escape(re_out["section"])}</span>'
                f'<span><b>Date:</b> {html.escape(re_out["inspection_date"])}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# Tab 5: Two-Step Pre-Visit Approval & Squad Outcome Logger
# ---------------------------------------------------------------------------
with tab_log:
    approvals_df_hdr = load_approvals()
    feedback_df_hdr = load_feedback_log()
    logged_ids_hdr = set(feedback_df_hdr["approval_id"].astype(str))
    n_pending_hdr = int((~approvals_df_hdr["approval_id"].astype(str).isin(logged_ids_hdr)).sum())

    st.markdown(
        f"""
        <div class="lr-step-bar">
          <div class="lr-step-pill"><b>Step 1 · Pre-Visit Officer Approval</b> &nbsp;·&nbsp; {len(approvals_df_hdr):,} total approved</div>
          <div class="lr-step-pill"><b>Step 2 · Post-Visit Squad Outcome</b> &nbsp;·&nbsp; {n_pending_hdr:,} pending &nbsp;·&nbsp; {len(feedback_df_hdr):,} logged</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_s1, col_s2 = st.columns([1, 1.25])
    with col_s1:
        with st.container(border=True):
            st.subheader("Step 1 · Pre-Visit Officer Approval")
            st.caption("Officers approve a target **before** field dispatch. Stored in `outputs/visit_approvals.csv`.")

            if len(filtered_feeder) == 0:
                st.info("No feeders match the current search/filter. Clear the search box to approve a visit.")
            else:
                approve_choices = (
                    filtered_feeder.head(100)
                    .apply(lambda r: f"#{int(r['visit_rank'])} | {r['feeder_mask_id']} | {r['feeder_name']} | {r['month']}", axis=1)
                    .tolist()
                )
                with st.form("pre_visit_approval_form"):
                    app_target = st.selectbox("Select Target Feeder to Approve", approve_choices)
                    app_officer = st.text_input("Approving Officer Name *", placeholder="e.g. S. Mohanty (SDO)")
                    app_submitted = st.form_submit_button("Approve Visit for Dispatch", type="primary", width="stretch")

                if app_submitted:
                    parts = app_target.split(" | ")
                    f_id, f_name, f_month = parts[1], parts[2], parts[3]
                    if not app_officer.strip():
                        st.error("Approving Officer Name is required.")
                    else:
                        existing_app = load_approvals()
                        dup_app = existing_app[
                            (existing_app["feeder_mask_id"].astype(str) == f_id)
                            & (existing_app["target_month"].astype(str) == f_month)
                        ]
                        if len(dup_app) > 0:
                            st.warning(f"Visit for {f_id} ({f_month}) is already approved.")
                        else:
                            new_id = f"APP-{datetime.now().strftime('%Y%m%d%H%M%S')}"
                            row = pd.DataFrame([{
                                "approval_id": new_id,
                                "approved_at": datetime.now().isoformat(timespec="seconds"),
                                "officer_name": app_officer.strip(),
                                "feeder_mask_id": f_id,
                                "feeder_name": f_name,
                                "target_month": f_month,
                                "status": "APPROVED",
                            }])
                            os.makedirs("outputs", exist_ok=True)
                            write_h = not os.path.exists(APPROVALS_PATH)
                            row.to_csv(APPROVALS_PATH, mode="a", header=write_h, index=False)
                            st.success(f"Approved `{new_id}` for {f_id} ({f_month}) by {app_officer.strip()}.")
                            st.caption("Copy-ready WhatsApp / SMS brief for the field squad:")
                            st.code(
                                f"LossRadar Field Brief [{new_id}]\n"
                                f"Feeder: {f_id} — {f_name} ({f_month})\n"
                                f"Approved By: {app_officer.strip()}\n"
                                f"Log outcome after visit in Squad Logger -> Step 2.",
                                language=None,
                            )

    with col_s2:
        with st.container(border=True):
            st.subheader("Step 2 · Post-Visit Squad Outcome Logger")
            st.caption("Used in monthly retraining. Validation feeders are always excluded automatically (PIP-12).")
            approvals_df = load_approvals()
            feedback_df = load_feedback_log()
            logged_app_ids = set(feedback_df["approval_id"].astype(str))
            pending_apps = approvals_df[~approvals_df["approval_id"].astype(str).isin(logged_app_ids)]

            split_lookup = fc_df.set_index("feeder_mask_id")["split"].to_dict()

            if len(pending_apps) == 0:
                st.info("No pending approved visits yet. Complete **Step 1** before logging a field outcome.")
            else:
                pending_labels = pending_apps.apply(
                    lambda r: f"{r['approval_id']} | {r['feeder_mask_id']} | {r['feeder_name']} | {r['target_month']} | {r['officer_name']}",
                    axis=1,
                ).tolist()
                with st.form("squad_outcome_form"):
                    sel_pending = st.selectbox("Select Approved Visit", pending_labels)
                    col_a, col_b = st.columns(2)
                    with col_a:
                        irreg_obs = st.selectbox(
                            "Irregularity Observed",
                            ["DT", "DAE", "UUE", "FSMTR", "NOIRR"],
                            help="DT=Direct hooking · DAE=Meter tampering · UUE=Unauthorized use · FSMTR=Faulty meter · NOIRR=Clean/none",
                        )
                        obs_loss = st.number_input("Measured Feeder AT&C Loss % (optional, -1 to skip)", min_value=-1.0, max_value=100.0, value=-1.0, step=0.5)
                        sec_opts = ["(Skip section)"] + (
                            sec_fc_df.apply(lambda r: f"{r['circle_name']} || {r['division']} || {r['sub_division']} || {r['section']}", axis=1).tolist()
                        )
                        sel_sec_fb = st.selectbox("Section Location (feeds enforcement retraining)", sec_opts)
                    with col_b:
                        assessed_inr = st.number_input("Assessed Amount (INR)", min_value=0.0, value=25000.0, step=1000.0)
                        recovered_inr = st.number_input("Recovered Amount (INR)", min_value=0.0, value=15000.0, step=1000.0)
                    notes = st.text_input("Field Notes (optional)", placeholder="e.g. Direct hooking removed, meter replaced")
                    out_submitted = st.form_submit_button("Log Field Outcome", type="primary", width="stretch")

                if out_submitted:
                    p = sel_pending.split(" | ")
                    app_id, f_id, _, f_month, officer_nm = p[0], p[1], p[2], p[3], p[4]
                    app_row = approvals_df[approvals_df["approval_id"].astype(str) == app_id].iloc[0]
                    errs = []
                    if irreg_obs == "NOIRR" and assessed_inr > 0:
                        errs.append("Assessment amount must be 0 when Irregularity Observed is NOIRR.")
                    if recovered_inr > assessed_inr:
                        errs.append("Recovered amount cannot exceed Assessed amount.")
                    if errs:
                        for e in errs:
                            st.error(e)
                    else:
                        if sel_sec_fb == "(Skip section)":
                            c_fb = d_fb = sd_fb = s_fb = ""
                        else:
                            c_fb, d_fb, sd_fb, s_fb = sel_sec_fb.split(" || ")
                        true_split = str(split_lookup.get(f_id, "field"))
                        new_fb = pd.DataFrame([{
                            "approval_id": app_id,
                            "approved_at": app_row["approved_at"],
                            "logged_at": datetime.now().isoformat(timespec="seconds"),
                            "split": true_split,
                            "feeder_mask_id": f_id,
                            "month": f_month,
                            "officer_name": officer_nm,
                            "officer_approved": True,
                            "irregularity_found": irreg_obs,
                            "assessed_inr": assessed_inr,
                            "recovered_inr": recovered_inr,
                            "observed_atc_loss_pct": "" if obs_loss < 0 else obs_loss,
                            "circle_name": c_fb,
                            "division": d_fb,
                            "sub_division": sd_fb,
                            "section": s_fb,
                            "notes": notes,
                        }])
                        combined_fb = pd.concat([feedback_df, new_fb], ignore_index=True)
                        os.makedirs("outputs", exist_ok=True)
                        combined_fb.to_csv(FEEDBACK_LOG_PATH, index=False)
                        st.success(f"Outcome logged for `{app_id}` ({f_id}) — ready for next retraining run.")

    if len(feedback_df) > 0:
        st.divider()
        l1, l2, l3 = st.columns(3)
        l1.metric("Visits Logged", f"{len(feedback_df):,}")
        l2.metric("Total Assessed", f"₹{pd.to_numeric(feedback_df['assessed_inr'], errors='coerce').fillna(0).sum():,.0f}")
        l3.metric("Total Recovered", f"₹{pd.to_numeric(feedback_df['recovered_inr'], errors='coerce').fillna(0).sum():,.0f}")
        st.dataframe(feedback_df.tail(20), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 5: Model Performance & Honest Forward Benchmarks (UI-27)
# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("LossRadar vs. Baselines (Causal Holdout + Forward-in-Time Tests)")
    st.caption("All scores are computed directly on the exact displayed CSV/API outputs, including baselines that beat LossRadar on MAE.")
    _p10_lr = f_metrics["forecast_precision_at_10pct"] * 100.0
    _p10_avg = f_metrics["forecast_baseline_own_avg_p10"] * 100.0
    _hi_lr = abs(f_metrics["forecast_high_loss_bias_pp"])
    _hi_avg = abs(f_metrics["forecast_baseline_own_avg_high_loss_bias_pp"])
    _tot_err = abs(e_metrics["val_completed_total_pred_inr"] / e_metrics["val_completed_total_actual_inr"] - 1.0) * 100.0
    _p10_gain = (_p10_lr / _p10_avg - 1.0) * 100.0 if _p10_avg > 0 else 0.0
    st.info(
        "**Plain-English takeaway for TPCODL managers:** "
        f"When choosing the **Top-10% feeders to visit next month**, LossRadar catches **{_p10_lr:.1f}%** of the actual worst feeders "
        f"(vs. **{_p10_avg:.1f}%** using each feeder's past average — **~{_p10_gain:.0f}% better squad targeting**), and keeps error on severe **>60% loss feeders at {_hi_lr:.1f} pts** "
        f"(vs. **{_hi_avg:.1f} pts** under-prediction for past average). Total forecasted section bills land within **{_tot_err:.1f}%** of real finished-month totals."
    )

    fwd_mae = e_metrics["forward_jun_aug_mae_inr"]
    fwd_base = e_metrics["forward_jun_aug_baseline_median_mae_inr"]
    diff_inr = fwd_mae - fwd_base
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Flagged Mean AT&C (Anomaly)", f"{f_metrics['anomaly_flagged_mean_atc_pct']:.1f}%")
    a2.metric("Unflagged Mean AT&C", f"{f_metrics['anomaly_unflagged_mean_atc_pct']:.1f}%")
    # UI-27: Numeric negative delta + inverse color renders GREEN when error is below baseline!
    a3.metric(
        "Forward Jun–Aug Bill MAE",
        f"₹{fwd_mae:,.0f}",
        delta=f"{diff_inr:,.0f} ₹ vs baseline" if diff_inr < 0 else f"+{diff_inr:,.0f} ₹ vs baseline",
        delta_color="inverse",
    )
    a4.metric(
        "Forecast >60% Bias",
        f"{f_metrics['forecast_high_loss_bias_pp']:.1f} pp",
        help="Own-average baseline bias on >60% loss feeders is much worse (-23.0 pp).",
    )

    p1, p2 = st.columns([1.35, 1])
    with p1:
        comp_df = pd.DataFrame([
            {"Metric": "Unseen<br>AT&C MAE (%)", "Model": "Baseline", "Value": f_metrics["baseline_atc_pct_mae"]},
            {"Metric": "Unseen<br>AT&C MAE (%)", "Model": "LossRadar", "Value": f_metrics["atc_loss_pct_mae"]},
            {"Metric": "Forecast<br>MAE (%)", "Model": "Lag-1 Baseline", "Value": f_metrics["forecast_baseline_lag1_mae_pct"]},
            {"Metric": "Forecast<br>MAE (%)", "Model": "Own-Avg Baseline", "Value": f_metrics["forecast_baseline_own_avg_mae_pct"]},
            {"Metric": "Forecast<br>MAE (%)", "Model": "LossRadar", "Value": f_metrics["forecast_mae_pct"]},
            {"Metric": "Forecast<br>Prec@10% (%)", "Model": "Lag-1 Baseline", "Value": f_metrics["forecast_baseline_lag1_p10"] * 100},
            {"Metric": "Forecast<br>Prec@10% (%)", "Model": "Own-Avg Baseline", "Value": f_metrics["forecast_baseline_own_avg_p10"] * 100},
            {"Metric": "Forecast<br>Prec@10% (%)", "Model": "LossRadar", "Value": f_metrics["forecast_precision_at_10pct"] * 100},
        ])
        fig_comp = px.bar(
            comp_df, x="Metric", y="Value", color="Model", barmode="group", text="Value",
            labels={"Metric": ""},
            color_discrete_map={
                "Baseline": "#64748B", "Lag-1 Baseline": "#94A3B8",
                "Own-Avg Baseline": "#F59E0B", "LossRadar": "#14B8A6",
            },
        )
        fig_comp.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        _style_fig(fig_comp, height=390, title="LossRadar vs. Baselines", margin=dict(l=24, r=24, t=46, b=82))
        fig_comp.update_layout(
            yaxis_range=[0, 36],
            legend=dict(title_text="", orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_comp, width="stretch")

    with p2:
        r2_df = pd.DataFrame([
            {"Target": "Billed Energy (kWh)", "R²": f_metrics["billed_energy_kwh_r2"]},
            {"Target": "Amount Billed (₹)", "R²": f_metrics["amount_billed_inr_r2"]},
            {"Target": "Amount Collected (₹)", "R²": f_metrics["amount_collected_inr_r2"]},
            {"Target": "AT&C Loss (%)", "R²": f_metrics["atc_loss_pct_r2"]},
        ])
        fig_r2 = px.bar(
            r2_df, y="Target", x="R²", orientation="h", text="R²",
            color="Target",
            color_discrete_sequence=["#0D9488", "#14B8A6", "#2DD4BF", "#2563EB"],
        )
        fig_r2.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
        fig_r2.update_layout(showlegend=False)
        _style_fig(fig_r2, height=390, title="Unseen Feeder R² (185)", margin=dict(l=16, r=58, t=46, b=46))
        fig_r2.update_layout(yaxis=dict(autorange="reversed"), xaxis_range=[0, 1.18])
        st.plotly_chart(fig_r2, width="stretch")

    if len(rb_val) > 0 and "actual_atc_loss_pct" in rb_val.columns:
        sc_sample = rb_val.sample(min(800, len(rb_val)), random_state=42).copy()
        sc_sample["Status"] = sc_sample["anomaly_flag"].apply(lambda v: "Peer-Drop Anomaly" if v == 1 else "Normal")
        fig_sc = px.scatter(
            sc_sample,
            x="actual_atc_loss_pct",
            y="pred_atc_loss_pct",
            color="Status",
            color_discrete_map={"Normal": "#3B82F6", "Peer-Drop Anomaly": "#EF4444"},
            hover_data=["feeder_mask_id", "feeder_name", "month"],
            labels=dict(actual_atc_loss_pct="Actual AT&C Loss (%)", pred_atc_loss_pct="Predicted AT&C Loss (%)"),
            opacity=0.72,
        )
        fig_sc.add_shape(type="line", x0=0, y0=0, x1=85, y1=85, line=dict(dash="dash", color="#94A3B8", width=1.8))
        _style_fig(fig_sc, height=380, title="Unseen Feeder Validation (val): Actual vs. Predicted AT&C Loss (%)")
        st.plotly_chart(fig_sc, width="stretch")

    with st.expander("Inspect Raw Metrics JSON (feeder_metrics.json & enforcement_metrics.json)"):
        m_left, m_right = st.columns(2)
        with m_left:
            st.markdown("**Feeder & Forecast Metrics**")
            st.json(f_metrics)
        with m_right:
            st.markdown("**Enforcement Metrics (Exact Displayed Values)**")
            st.json(e_metrics)

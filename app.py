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
    </style>
    """,
    unsafe_allow_html=True,
)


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

tab_list, tab_map, tab_enf, tab_log, tab_metrics = st.tabs([
    "📋 Visit List",
    "🗺️ Area Risk Map",
    "🎯 Section Risk",
    "📝 Squad Logger",
    "📊 Model Metrics",
])

# ---------------------------------------------------------------------------
# Tab 1: Monthly Visit List & Drilldown
# ---------------------------------------------------------------------------
with tab_list:
    col_head, col_dl = st.columns([4, 1])
    with col_head:
        label = f"Coming-Month Visit List ({selected_month})" if is_forecast_view else f"Historical Feeder List ({selected_month})"
        st.subheader(label)
        st.caption("Ranked by recoverable revenue at risk (₹) with reading-age indicators and direction-honest explanations.")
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

    if len(filtered_feeder) == 0:
        st.info("No feeders match your search or filters. Clear the search box or adjust filters to view feeders.")
    else:
        table_df = filtered_feeder.copy()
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
            filtered_feeder[["feeder_mask_id", "feeder_name"]]
            .drop_duplicates()
            .head(100)
            .apply(lambda r: f"{r['feeder_mask_id']} · {r['feeder_name']}", axis=1)
            .tolist()
        )
        chosen = st.selectbox("Select Feeder for Drilldown", feeder_opts)
        chosen_id = chosen.split(" · ")[0]
        sel_row = filtered_feeder[filtered_feeder["feeder_mask_id"] == chosen_id].iloc[0]
        f_hist = hist_ref[hist_ref["feeder_mask_id"] == chosen_id].sort_values("month")

        # Selected Feeder Spotlight Card (HTML-escaped for safety)
        is_anom = int(sel_row["anomaly_flag"]) == 1
        is_stale_row = bool(sel_row["is_stale"]) if "is_stale" in sel_row and pd.notna(sel_row["is_stale"]) else False
        badges = []
        if is_anom:
            badges.append('<span class="lr-badge lr-badge-bad">⚠ Peer-Drop Anomaly</span>')
        else:
            badges.append('<span class="lr-badge lr-badge-ok">✓ Normal vs. Peers</span>')
        if is_stale_row:
            badges.append(f'<span class="lr-badge lr-badge-warn">⏱ {html.escape(str(sel_row.get("reading_status", "Stale")))}</span>')
        elif "reading_status" in sel_row and pd.notna(sel_row["reading_status"]):
            badges.append(f'<span class="lr-badge lr-badge-info">{html.escape(str(sel_row["reading_status"]))}</span>')
        if "prediction_source" in sel_row and pd.notna(sel_row["prediction_source"]):
            src_txt = "Past-loss forecast" if sel_row["prediction_source"] == "next_month_forecast" else "Unseen estimate"
            badges.append(f'<span class="lr-badge lr-badge-info">{src_txt}</span>')

        reason_html = " · ".join(html.escape(r.strip()) for r in str(sel_row["top_shap_reasons"]).split(";") if r.strip())
        st.markdown(
            f"""
            <div class="lr-feeder-card {'lr-feeder-card-anom' if is_anom else ''}">
              <div class="lr-feeder-head">
                <div class="lr-feeder-title">#{int(sel_row['visit_rank'])} · {html.escape(str(sel_row['feeder_mask_id']))} — {html.escape(str(sel_row['feeder_name']))}</div>
                <div>{''.join(badges)}</div>
              </div>
              <div style="font-size:0.86rem;">
                <b>Predicted Loss:</b> {sel_row['pred_atc_loss_pct']:.1f}% &nbsp;|&nbsp;
                <b>Revenue at Risk:</b> ₹{sel_row['revenue_at_risk_inr']:,.0f} &nbsp;|&nbsp;
                <b>History Points:</b> {len(f_hist)} month(s)
              </div>
              <div class="lr-reason-list"><b>Why flagged:</b> {reason_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
# Tab 4: Two-Step Pre-Visit Approval & Squad Outcome Logger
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
                        irreg_obs = st.selectbox("Irregularity Observed", ["DT", "DAE", "UUE", "FSMTR", "NOIRR"])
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

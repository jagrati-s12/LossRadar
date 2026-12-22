"""LossRadar Streamlit Risk Board — AT&C Loss & Irregularity-Risk Intelligence."""

from datetime import datetime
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
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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

st.title("⚡ LossRadar · AT&C Loss & Irregularity-Risk Intelligence")
st.caption("Odisha Energy Innovation Hackathon 2027 · Problem Statement 03 (TPCODL) · Team Powerranger")

# Sidebar controls
st.sidebar.header("Filters & Controls")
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

min_atc = st.sidebar.slider("Min Predicted AT&C Loss (%)", 0, 80, 0, step=5)
top_n = st.sidebar.slider("Rows in Ranked Table", 10, 200, 25, step=5)
only_anomalies = st.sidebar.checkbox("Peer-Drop Anomalies Only", value=False)
hide_stale = st.sidebar.checkbox("Hide Stale Readings (3+ mo old)", value=False) if is_forecast_view else False
search_query = st.sidebar.text_input("Search Feeder ID / Name", placeholder="e.g. **133201 or INDUSTRIAL")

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

# Top KPI row (4 clean tiles)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Feeders in View", f"{len(filtered_feeder):,}")
k2.metric(
    "Median AT&C Loss",
    f"{filtered_feeder['pred_atc_loss_pct'].median():.1f}%" if len(filtered_feeder) else "—",
)
k3.metric("Revenue at Risk", f"₹{filtered_feeder['revenue_at_risk_inr'].sum() / 1e7:.2f} Cr")
k4.metric("Est. Recovery (0.2% Input)", f"₹{filtered_feeder['estimated_pilot_recovery_inr'].sum() / 1e5:.1f} L")

if searching_all_months:
    st.caption(f"Searching `{search_query.strip()}` across all months (Visit Month filter bypassed).")
elif is_forecast_view and "is_stale" in filtered_feeder.columns:
    n_stale = int(filtered_feeder["is_stale"].astype(bool).sum())
    if n_stale > 0:
        st.caption(
            f"⚠ {n_stale:,} of {len(filtered_feeder):,} feeders rely on readings 3+ months old "
            "(marked in **Reading Age**; toggle *Hide Stale Readings* in the sidebar to focus on recent feeders)."
        )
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
    "📋 Monthly Visit List & Drilldown",
    "🗺️ Area × Month Forecast Map",
    "🎯 Next-Month Section Risk",
    "📝 Approvals & Squad Logger",
    "📊 Model Performance",
])

# ---------------------------------------------------------------------------
# Tab 1: Monthly Visit List & Drilldown
# ---------------------------------------------------------------------------
with tab_list:
    col_head, col_dl = st.columns([4, 1])
    with col_head:
        label = f"Coming-Month Visit List ({selected_month})" if is_forecast_view else f"Historical Feeder List ({selected_month})"
        st.subheader(f"{label} — Revenue at Risk & Plain-English Reasons")
    with col_dl:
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
                "next_month_forecast": "Past-loss forecast",
                "unseen_feeder_estimate": "Unseen feeder estimate",
            }).fillna(table_df["prediction_source"])

        rename_map = {
            "visit_rank": "Rank",
            "month": "Month",
            "feeder_mask_id": "Feeder ID",
            "feeder_name": "Feeder Name",
            "source_label": "Estimate Type",
            "reading_status": "Reading Age",
            "last_observed_month": "Last Reading",
            "input_energy_kwh": "Input (kWh)",
            "last_actual_loss_pct": "Last Loss %",
            "pred_atc_loss_pct": "Predicted Loss %",
            "actual_atc_loss_pct": "Actual Loss %",
            "revenue_at_risk_inr": "Revenue at Risk (₹)",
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
        show_cols += ["revenue_at_risk_inr", "anomaly_flag", "top_shap_reasons"]

        st.dataframe(
            table_df[show_cols].head(top_n).rename(columns=rename_map),
            width="stretch",
            hide_index=True,
        )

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
        f_hist = hist_ref[hist_ref["feeder_mask_id"] == chosen_id].sort_values("month")

        d1, d2 = st.columns(2)
        with d1:
            fig_kwh = go.Figure()
            fig_kwh.add_trace(go.Scatter(
                x=f_hist["month"], y=f_hist["input_energy_kwh"],
                mode="lines+markers", name="Input Energy (kWh)", line=dict(color="#3B82F6", width=2.5),
            ))
            fig_kwh.add_trace(go.Scatter(
                x=f_hist["month"], y=f_hist["pred_billed_energy_kwh"],
                mode="lines+markers", name="Billed / Predicted Billed (kWh)", line=dict(color="#14B8A6", width=2.5),
            ))
            fig_kwh.update_layout(
                title=f"Energy Input vs. Billed — {chosen_id}",
                height=350, margin=dict(l=20, r=20, t=40, b=55),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
            )
            st.plotly_chart(fig_kwh, width="stretch")

        with d2:
            fig_atc = go.Figure()
            fig_atc.add_trace(go.Bar(
                x=f_hist["month"], y=f_hist["pred_atc_loss_pct"],
                name="AT&C Loss %", marker_color="#EF4444",
            ))
            if "actual_atc_loss_pct" in f_hist.columns and f_hist["actual_atc_loss_pct"].notna().any():
                fig_atc.add_trace(go.Scatter(
                    x=f_hist["month"], y=f_hist["actual_atc_loss_pct"],
                    mode="lines+markers", name="Actual AT&C Loss %", line=dict(color="#F59E0B", width=2.5),
                ))
            fig_atc.update_layout(
                title=f"Monthly AT&C Loss (%) — {chosen_id}",
                height=350, margin=dict(l=20, r=20, t=40, b=55),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
            )
            st.plotly_chart(fig_atc, width="stretch")

        st.dataframe(
            f_hist[["month", "pred_atc_loss_pct", "revenue_at_risk_inr", "anomaly_flag", "top_shap_reasons"]]
            .rename(columns=rename_map),
            width="stretch",
            hide_index=True,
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

    top_areas = area_fc_df.groupby("area_group")["atc_pct"].mean().nlargest(20).index
    area_pivot = (
        area_fc_df[area_fc_df["area_group"].isin(top_areas)]
        .pivot_table(index="area_group", columns="month", values="atc_pct", aggfunc="mean")
        .round(1)
    )
    if len(area_pivot) > 0:
        fig_area = px.imshow(
            area_pivot,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            labels=dict(x=f"Month ({feeder_fc_month} = Forecast)", y="Masked Area Group", color="Mean AT&C Loss %"),
            title=f"Top-20 High-Loss Masked Area Groups × Month (Last Column = {feeder_fc_month} Forecast)",
        )
        fig_area.update_layout(height=500)
        st.plotly_chart(fig_area, width="stretch")

    st.subheader(f"Top-20 High-Risk Feeders: Forecasted AT&C Loss ({feeder_fc_month})")
    top20_fc = fc_df.head(20).copy()
    fig_top20 = go.Figure()
    fig_top20.add_trace(go.Bar(
        y=top20_fc["feeder_mask_id"] + " · " + top20_fc["feeder_name"].str.slice(0, 20),
        x=top20_fc["pred_atc_loss_pct"],
        orientation="h",
        name=f"Forecasted AT&C Loss % ({feeder_fc_month})",
        marker_color="#DC2626",
    ))
    fig_top20.update_layout(
        yaxis=dict(autorange="reversed"),
        height=520,
        margin=dict(l=20, r=20, t=40, b=40),
        xaxis_title="Predicted AT&C Loss (%)",
    )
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
        c_left, c_right = st.columns([3, 2])
        with c_left:
            st.dataframe(ef_df[sec_cols].rename(columns=sec_rename).head(100), width="stretch", hide_index=True)
        with c_right:
            if len(ef_df) > 0:
                irreg_counts = (
                    ef_df.groupby(["circle_name", "likely_irregularity"])["section"]
                    .count()
                    .reset_index(name="sections")
                )
                fig_irreg = px.bar(
                    irreg_counts, x="circle_name", y="sections", color="likely_irregularity",
                    title="Forecasted Irregularity Mix Across Sections", barmode="stack",
                )
                fig_irreg.update_layout(height=400, xaxis_tickangle=-20)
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
    st.subheader("Step 1 · Pre-Visit Officer Approval")
    st.caption("Officers approve a target **before** field dispatch. Approvals are stored in `outputs/visit_approvals.csv`.")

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
            app_submitted = st.form_submit_button("Approve Visit for Dispatch")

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

    st.divider()
    st.subheader("Step 2 · Post-Visit Squad Outcome Logger (Used in Monthly Retraining)")
    approvals_df = load_approvals()
    feedback_df = load_feedback_log()
    logged_app_ids = set(feedback_df["approval_id"].astype(str))
    pending_apps = approvals_df[~approvals_df["approval_id"].astype(str).isin(logged_app_ids)]

    split_lookup = fc_df.set_index("feeder_mask_id")["split"].to_dict()

    if len(pending_apps) == 0:
        st.info("No pending approved visits yet. Complete **Step 1** above before logging a field outcome.")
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
            out_submitted = st.form_submit_button("Log Field Outcome")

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
    comp_df = pd.DataFrame([
        {"Metric": "Unseen Feeder AT&C MAE (%)", "Model": "Baseline", "Value": f_metrics["baseline_atc_pct_mae"]},
        {"Metric": "Unseen Feeder AT&C MAE (%)", "Model": "LossRadar", "Value": f_metrics["atc_loss_pct_mae"]},
        {"Metric": "Forecast MAE (%)", "Model": "Lag-1 Baseline", "Value": f_metrics["forecast_baseline_lag1_mae_pct"]},
        {"Metric": "Forecast MAE (%)", "Model": "Own-Avg Baseline", "Value": f_metrics["forecast_baseline_own_avg_mae_pct"]},
        {"Metric": "Forecast MAE (%)", "Model": "LossRadar", "Value": f_metrics["forecast_mae_pct"]},
        {"Metric": "Forecast Prec@Top-10% (%)", "Model": "Lag-1 Baseline", "Value": f_metrics["forecast_baseline_lag1_p10"] * 100},
        {"Metric": "Forecast Prec@Top-10% (%)", "Model": "Own-Avg Baseline", "Value": f_metrics["forecast_baseline_own_avg_p10"] * 100},
        {"Metric": "Forecast Prec@Top-10% (%)", "Model": "LossRadar", "Value": f_metrics["forecast_precision_at_10pct"] * 100},
    ])
    fig_comp = px.bar(
        comp_df, x="Metric", y="Value", color="Model", barmode="group",
        title="Validation Benchmark: LossRadar vs. Baselines",
    )
    fig_comp.update_layout(height=360)
    st.plotly_chart(fig_comp, width="stretch")

    fwd_mae = e_metrics["forward_jun_aug_mae_inr"]
    fwd_base = e_metrics["forward_jun_aug_baseline_median_mae_inr"]
    diff_inr = fwd_mae - fwd_base
    a1, a2, a3 = st.columns(3)
    a1.metric("Flagged Mean AT&C (Anomaly)", f"{f_metrics['anomaly_flagged_mean_atc_pct']:.1f}%")
    a2.metric("Unflagged Mean AT&C", f"{f_metrics['anomaly_unflagged_mean_atc_pct']:.1f}%")
    # UI-27: Numeric negative delta + inverse color renders GREEN when error is below baseline!
    a3.metric(
        "Forward Jun–Aug Bill MAE",
        f"₹{fwd_mae:,.0f}",
        delta=f"{diff_inr:,.0f} ₹ vs baseline" if diff_inr < 0 else f"+{diff_inr:,.0f} ₹ vs baseline",
        delta_color="inverse",
    )

    if len(rb_val) > 0 and "actual_atc_loss_pct" in rb_val.columns:
        fig_sc = px.scatter(
            rb_val.sample(min(800, len(rb_val)), random_state=42),
            x="actual_atc_loss_pct",
            y="pred_atc_loss_pct",
            color="anomaly_flag",
            hover_data=["feeder_mask_id", "feeder_name", "month"],
            title="Unseen Feeder Validation (`val/`): Actual vs. Predicted AT&C Loss (%)",
        )
        fig_sc.add_shape(type="line", x0=0, y0=0, x1=80, y1=80, line=dict(dash="dash", color="#94A3B8"))
        st.plotly_chart(fig_sc, width="stretch")

    m_left, m_right = st.columns(2)
    with m_left:
        st.markdown("**Feeder & Forecast Metrics**")
        st.json(f_metrics)
    with m_right:
        st.markdown("**Enforcement Metrics (Exact Displayed Values)**")
        st.json(e_metrics)

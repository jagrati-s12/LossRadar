"""LossRadar Streamlit Risk Board — Feeder AT&C Loss & Irregularity-Risk Intelligence."""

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
    enf_val = pd.read_csv("outputs/enforcement_priority_val.csv")
    enf_test = pd.read_csv("outputs/enforcement_priority_test.csv")
    with open("outputs/feeder_metrics.json") as f:
        fm = json.load(f)
    with open("outputs/enforcement_metrics.json") as f:
        em = json.load(f)
    return fc, area_fc, sec_fc, rb_val, rb_test, enf_val, enf_test, fm, em


fc_df, area_fc_df, sec_fc_df, rb_val, rb_test, enf_val, enf_test, f_metrics, e_metrics = load_all_data()
feeder_section_map = load_feeder_section_map()

st.title("⚡ LossRadar · AT&C Loss & Irregularity-Risk Intelligence")
st.caption("Odisha Energy Innovation Hackathon 2027 · Problem Statement 03 (TPCODL) · Team Powerranger")

# Sidebar controls
st.sidebar.header("Filters & Controls")
view_mode = st.sidebar.selectbox(
    "View / Dataset",
    ["Forecast: 2026-08-01 (All 1,300 Feeders)", "Historical Validation (val)", "Historical Test (test)"],
    index=0,
)

if view_mode.startswith("Forecast"):
    active_df = fc_df.copy()
    active_df["month"] = active_df["forecast_month"]
    is_forecast_view = True
    hist_ref = pd.concat([rb_val, rb_test], ignore_index=True)
    selected_month = str(fc_df["forecast_month"].iloc[0])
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
search_query = st.sidebar.text_input("Search Feeder ID / Name", placeholder="e.g. **133201 or INDUSTRIAL")

# UI-03: Search across ALL months (forecast + historical) so feeders missing from one month still appear!
filtered_feeder = active_df.copy()
searching_all_months = False
if search_query.strip():
    q = search_query.strip().upper()
    if is_forecast_view:
        pool = active_df.copy()
    else:
        pool = active_df.copy()
        searching_all_months = True
    mask = (
        pool["feeder_mask_id"].astype(str).str.upper().str.contains(q, na=False, regex=False)
        | pool["feeder_name"].astype(str).str.upper().str.contains(q, na=False, regex=False)
    )
    filtered_feeder = pool[mask].copy()
else:
    if not is_forecast_view and selected_month != "All":
        filtered_feeder = filtered_feeder[filtered_feeder["month"].astype(str) == selected_month]

if min_atc > 0:
    filtered_feeder = filtered_feeder[filtered_feeder["pred_atc_loss_pct"] >= min_atc]
if only_anomalies:
    filtered_feeder = filtered_feeder[filtered_feeder["anomaly_flag"] == 1]

filtered_feeder = filtered_feeder.sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)
filtered_feeder["visit_rank"] = range(1, len(filtered_feeder) + 1)

# Top KPI row (4 clean tiles, UI-11, MOD-25)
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
elif not is_forecast_view and selected_month != "All":
    total_f = active_df["feeder_mask_id"].nunique()
    present_f = active_df.loc[active_df["month"].astype(str) == selected_month, "feeder_mask_id"].nunique()
    missing_f = total_f - present_f
    if missing_f > 0:
        st.info(
            f"Note: **{missing_f} of {total_f}** feeders have no reading in `{selected_month}` and are absent from this "
            "historical slice. Switch to **Forecast: 2026-08-01** to see all 1,300 feeders."
        )

tab_list, tab_map, tab_enf, tab_log, tab_metrics = st.tabs([
    "📋 Monthly Visit List & Drilldown",
    "🗺️ Area × Month Forecast Map",
    "🎯 Coming-Month Section Risk",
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
        rename_map = {
            "visit_rank": "Rank",
            "month": "Month",
            "feeder_mask_id": "Feeder ID",
            "feeder_name": "Feeder Name",
            "prediction_source": "Source",
            "last_observed_month": "Last Reading",
            "input_energy_kwh": "Input (kWh)",
            "last_actual_loss_pct": "Last Loss %",
            "pred_atc_loss_pct": "Predicted Loss %",
            "actual_atc_loss_pct": "Actual Loss %",
            "revenue_at_risk_inr": "Revenue at Risk (₹)",
            "estimated_pilot_recovery_inr": "Est. 0.2% Recovery (₹)",
            "anomaly_flag": "Anomaly",
            "top_shap_reasons": "Why Flagged",
        }
        show_cols = ["visit_rank", "month", "feeder_mask_id", "feeder_name"]
        if is_forecast_view:
            show_cols += ["prediction_source", "last_observed_month", "last_actual_loss_pct"]
        show_cols += ["input_energy_kwh", "pred_atc_loss_pct"]
        if "actual_atc_loss_pct" in filtered_feeder.columns:
            show_cols.append("actual_atc_loss_pct")
        show_cols += ["revenue_at_risk_inr", "anomaly_flag", "top_shap_reasons"]

        st.dataframe(
            filtered_feeder[show_cols].head(top_n).rename(columns=rename_map),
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
        if len(f_hist) == 0:
            st.caption(
                f"Historical monthly breakdown for `{chosen_id}` is stored in the `train/` split; "
                "showing its coming-month forecast summary below."
            )
            st.dataframe(
                fc_df[fc_df["feeder_mask_id"] == chosen_id][[
                    "forecast_month", "last_observed_month", "last_actual_loss_pct",
                    "pred_atc_loss_pct", "revenue_at_risk_inr", "anomaly_flag", "top_shap_reasons",
                ]],
                width="stretch",
                hide_index=True,
            )
        else:
            d1, d2 = st.columns(2)
            with d1:
                fig_kwh = go.Figure()
                fig_kwh.add_trace(go.Scatter(
                    x=f_hist["month"], y=f_hist["input_energy_kwh"],
                    mode="lines+markers", name="Input Energy (kWh)", line=dict(color="#3B82F6", width=2.5),
                ))
                fig_kwh.add_trace(go.Scatter(
                    x=f_hist["month"], y=f_hist["pred_billed_energy_kwh"],
                    mode="lines+markers", name="Predicted Billed (kWh)", line=dict(color="#14B8A6", width=2.5),
                ))
                fig_kwh.update_layout(
                    title=f"Energy Input vs. Predicted Billed — {chosen_id}",
                    height=350, margin=dict(l=20, r=20, t=40, b=55),
                    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
                )
                st.plotly_chart(fig_kwh, width="stretch")

            with d2:
                fig_atc = go.Figure()
                fig_atc.add_trace(go.Bar(
                    x=f_hist["month"], y=f_hist["pred_atc_loss_pct"],
                    name="Predicted AT&C Loss %", marker_color="#EF4444",
                ))
                if "actual_atc_loss_pct" in f_hist.columns:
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
# Tab 2: Area × Month Forecast Risk Map (UI-14, UI-23)
# ---------------------------------------------------------------------------
with tab_map:
    st.subheader("Area × Month AT&C Loss Map (Including 2026-08-01 Forecast)")
    if feeder_section_map is None:
        st.caption(
            "Area groups reflect masked feeder ID prefixes because Statement 3 does not include a "
            "feeder-to-section master table (requested from DISCOM)."
        )

    top_areas = (
        area_fc_df.groupby("area_group")["atc_pct"]
        .mean()
        .nlargest(20)
        .index
    )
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
            labels=dict(x="Month (2026-08-01 = Forecast)", y="Masked Area Group", color="Mean AT&C Loss %"),
            title="Top-20 High-Loss Masked Area Groups × Month (Last Column = Next-Month Forecast)",
        )
        fig_area.update_layout(height=500)
        st.plotly_chart(fig_area, width="stretch")

    st.subheader("Top-20 High-Risk Feeders: Last Actual vs. 2026-08-01 Forecast")
    top20_fc = fc_df.head(20).copy()
    fig_top20 = go.Figure()
    fig_top20.add_trace(go.Bar(
        y=top20_fc["feeder_mask_id"] + " · " + top20_fc["feeder_name"].str.slice(0, 20),
        x=top20_fc["pred_atc_loss_pct"],
        orientation="h",
        name="Forecasted AT&C Loss % (2026-08-01)",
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
# Tab 3: Coming-Month Section-Level Enforcement Risk (UI-15, DAT-07)
# ---------------------------------------------------------------------------
with tab_enf:
    st.subheader("Coming-Month Section Risk Forecast (2026-11-01)")
    st.info(
        "Honesty note: Only 3 of 10,309 validation inspections found no irregularity (`NOIRR`), so this model "
        "predicts **likely irregularity type and expected assessment value by section** — not individual theft vs. non-theft. "
        "Clean non-theft inspection records have been requested from the organisers."
    )

    enf_view = st.radio(
        "Enforcement Data Source",
        ["Coming-Month Forecast (2026-11-01)", "Historical Validation (val)", "Historical Test (test)"],
        horizontal=True,
    )

    if enf_view.startswith("Coming-Month"):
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

        c_left, c_right = st.columns([3, 2])
        with c_left:
            st.dataframe(ef_df.head(100), width="stretch", hide_index=True)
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
# Tab 4: Two-Step Pre-Visit Approval & Squad Outcome Logger (UI-05, UI-20, UI-24, PIP-09)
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
                new_fb = pd.DataFrame([{
                    "approval_id": app_id,
                    "approved_at": app_row["approved_at"],
                    "logged_at": datetime.now().isoformat(timespec="seconds"),
                    "split": "field",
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
                # UI-24: Rewrite cleanly with canonical schema so legacy CSVs never crash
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
# Tab 5: Model Performance & Honest Forward Benchmarks
# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("LossRadar vs. Baseline (Causal Holdout + Forward-in-Time Tests)")
    comp_df = pd.DataFrame([
        {"Metric": "Unseen Feeder AT&C MAE (%)", "Model": "Baseline", "Value": f_metrics["baseline_atc_pct_mae"]},
        {"Metric": "Unseen Feeder AT&C MAE (%)", "Model": "LossRadar", "Value": f_metrics["atc_loss_pct_mae"]},
        {"Metric": "Next-Month Forecast MAE (%)", "Model": "Baseline (Lag-1)", "Value": f_metrics["forecast_baseline_lag1_mae_pct"]},
        {"Metric": "Next-Month Forecast MAE (%)", "Model": "LossRadar", "Value": f_metrics["forecast_mae_pct"]},
        {"Metric": "Prec@Top-10% Revenue at Risk (%)", "Model": "Baseline", "Value": f_metrics["baseline_precision_at_10pct_rec_inr"] * 100},
        {"Metric": "Prec@Top-10% Revenue at Risk (%)", "Model": "LossRadar", "Value": f_metrics["precision_at_10pct_rec_inr"] * 100},
        {"Metric": "Enforcement Accuracy (%)", "Model": "Baseline", "Value": e_metrics["baseline_majority_accuracy"] * 100},
        {"Metric": "Enforcement Accuracy (%)", "Model": "LossRadar", "Value": e_metrics["classifier_accuracy"] * 100},
    ])
    fig_comp = px.bar(
        comp_df, x="Metric", y="Value", color="Model", barmode="group",
        title="Validation Benchmark: LossRadar vs. Baseline",
    )
    fig_comp.update_layout(height=360)
    st.plotly_chart(fig_comp, width="stretch")

    a1, a2, a3 = st.columns(3)
    a1.metric("Flagged Mean AT&C (Anomaly)", f"{f_metrics['anomaly_flagged_mean_atc_pct']:.1f}%")
    a2.metric("Unflagged Mean AT&C", f"{f_metrics['anomaly_unflagged_mean_atc_pct']:.1f}%")
    a3.metric(
        "Forward Jun–Aug Bill MAE",
        f"₹{e_metrics['forward_jun_aug_mae_inr']:,.0f}",
        delta=f"vs ₹{e_metrics['forward_jun_aug_baseline_median_mae_inr']:,.0f} baseline",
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

"""LossRadar Streamlit Risk Board — Feeder AT&C Loss & Enforcement Intelligence."""

from datetime import datetime
import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

FEEDBACK_LOG_PATH = "outputs/inspection_feedback_log.csv"

st.set_page_config(
    page_title="LossRadar · AT&C Risk Board",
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
def load_board_data(split_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    f_df = pd.read_csv(f"outputs/feeder_risk_board_{split_name}.csv")
    e_df = pd.read_csv(f"outputs/enforcement_priority_{split_name}.csv")
    return f_df, e_df


@st.cache_data
def load_metrics() -> tuple[dict, dict]:
    with open("outputs/feeder_metrics.json") as f:
        fm = json.load(f)
    with open("outputs/enforcement_metrics.json") as f:
        em = json.load(f)
    return fm, em


st.title("⚡ LossRadar · Feeder Loss & Theft-Risk Intelligence")
st.caption("Odisha Energy Innovation Hackathon 2027 · Problem Statement 03 (TPCODL) · Team Powerranger")

# Sidebar controls
st.sidebar.header("Filters & Controls")
split = st.sidebar.selectbox("Dataset Split", ["test", "val"], index=0)
feeder_df, enf_df = load_board_data(split)
f_metrics, e_metrics = load_metrics()

sorted_months = sorted(feeder_df["month"].astype(str).unique().tolist())
months_avail = sorted_months[::-1] + ["All"]
selected_month = st.sidebar.selectbox("Visit Month", months_avail, index=0)
min_atc = st.sidebar.slider("Min Predicted AT&C Loss (%)", 0, 80, 0, step=5)
top_n = st.sidebar.slider("Rows in Monthly Visit List", 10, 200, 25, step=5)
only_anomalies = st.sidebar.checkbox("Isolation Forest Anomalies Only", value=False)
search_query = st.sidebar.text_input("Search Feeder ID / Name", placeholder="e.g. **133201 or INDUSTRIAL")

filtered_feeder = feeder_df.copy()
if selected_month != "All":
    filtered_feeder = filtered_feeder[filtered_feeder["month"].astype(str) == selected_month]
if min_atc > 0:
    filtered_feeder = filtered_feeder[filtered_feeder["pred_atc_loss_pct"] >= min_atc]
if only_anomalies:
    filtered_feeder = filtered_feeder[filtered_feeder["anomaly_flag"] == 1]
if search_query.strip():
    q = search_query.strip().upper()
    mask = (
        filtered_feeder["feeder_mask_id"].astype(str).str.upper().str.contains(q, na=False, regex=False)
        | filtered_feeder["feeder_name"].astype(str).str.upper().str.contains(q, na=False, regex=False)
    )
    filtered_feeder = filtered_feeder[mask]

# Re-rank within the selected month view so each feeder appears cleanly
filtered_feeder = filtered_feeder.sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)
filtered_feeder["visit_rank"] = range(1, len(filtered_feeder) + 1)

# Top KPI row (4 clean tiles to avoid clipping at 1440px, UI-11)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Feeders in View", f"{len(filtered_feeder):,}")
k2.metric(
    "Median AT&C Loss",
    f"{filtered_feeder['pred_atc_loss_pct'].median():.1f}%" if len(filtered_feeder) else "—",
)
k3.metric("Revenue at Risk", f"₹{filtered_feeder['revenue_at_risk_inr'].sum() / 1e7:.2f} Cr")
k4.metric("Anomalies Flagged", f"{int(filtered_feeder['anomaly_flag'].sum()):,}")

tab_list, tab_map, tab_enf, tab_log, tab_metrics = st.tabs([
    "📋 Monthly Visit List & Drilldown",
    "🗺️ Area × Month Risk Map",
    "🎯 Section Enforcement Risk",
    "📝 Squad Outcome Logger",
    "📊 Model Performance",
])

# ---------------------------------------------------------------------------
# Tab 1: Monthly Visit List & Drilldown
# ---------------------------------------------------------------------------
with tab_list:
    col_head, col_dl = st.columns([4, 1])
    with col_head:
        st.subheader(f"Monthly Feeder Visit List ({selected_month}) — Revenue at Risk + Plain-English Reasons")
    with col_dl:
        st.download_button(
            "Download CSV",
            data=filtered_feeder.to_csv(index=False).encode("utf-8"),
            file_name=f"lossradar_visit_list_{split}_{selected_month}.csv",
            mime="text/csv",
            width="stretch",
        )

    rename_map = {
        "visit_rank": "Rank",
        "month": "Month",
        "feeder_mask_id": "Feeder ID",
        "feeder_name": "Feeder Name",
        "input_energy_kwh": "Input (kWh)",
        "pred_atc_loss_pct": "Predicted Loss %",
        "actual_atc_loss_pct": "Actual Loss %",
        "revenue_at_risk_inr": "Revenue at Risk (₹)",
        "anomaly_flag": "Anomaly",
        "top_shap_reasons": "Why Flagged",
    }
    show_cols = [
        "visit_rank", "month", "feeder_mask_id", "feeder_name",
        "input_energy_kwh", "pred_atc_loss_pct",
    ]
    if "actual_atc_loss_pct" in filtered_feeder.columns:
        show_cols.append("actual_atc_loss_pct")
    show_cols += ["revenue_at_risk_inr", "anomaly_flag", "top_shap_reasons"]

    st.dataframe(
        filtered_feeder[show_cols].head(top_n).rename(columns=rename_map),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("Feeder 12-Month Trajectory & Plain-English Drivers")
    if len(filtered_feeder) > 0:
        feeder_opts = (
            filtered_feeder[["feeder_mask_id", "feeder_name"]]
            .drop_duplicates()
            .head(100)
            .apply(lambda r: f"{r['feeder_mask_id']} · {r['feeder_name']}", axis=1)
            .tolist()
        )
        chosen = st.selectbox("Select Feeder for Drilldown", feeder_opts)
        chosen_id = chosen.split(" · ")[0]
        f_hist = feeder_df[feeder_df["feeder_mask_id"] == chosen_id].sort_values("month")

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
# Tab 2: Area × Month Risk Map (Feeder Loss by Area + Top-20 Feeders, UI-14)
# ---------------------------------------------------------------------------
with tab_map:
    st.subheader("Feeder Area × Month Risk Map (Mean Predicted AT&C Loss %)")
    f_area_df = feeder_df.copy()
    f_area_df["area_code"] = "Area " + f_area_df["feeder_mask_id"].astype(str).str.replace("*", "", regex=False).str[:2]
    top_areas = f_area_df.groupby("area_code")["revenue_at_risk_inr"].sum().nlargest(20).index
    area_pivot = (
        f_area_df[f_area_df["area_code"].isin(top_areas)]
        .pivot_table(index="area_code", columns="month", values="pred_atc_loss_pct", aggfunc="mean")
        .round(1)
    )

    fig_area = px.imshow(
        area_pivot,
        color_continuous_scale="YlOrRd",
        aspect="auto",
        labels=dict(x="Month", y="Feeder Area Code", color="Mean AT&C Loss %"),
        title="Top-20 Feeder Areas × Month Mean Predicted AT&C Loss (%)",
    )
    fig_area.update_layout(height=480)
    st.plotly_chart(fig_area, width="stretch")

    st.subheader("Top-20 High-Risk Feeders × Month AT&C Loss (%)")
    top_feeders = feeder_df.groupby("feeder_mask_id")["revenue_at_risk_inr"].sum().nlargest(20).index
    f_sub = feeder_df[feeder_df["feeder_mask_id"].isin(top_feeders)].copy()
    f_sub["label"] = f_sub["feeder_mask_id"] + " · " + f_sub["feeder_name"].str.slice(0, 22)
    f_pivot = f_sub.pivot_table(index="label", columns="month", values="pred_atc_loss_pct", aggfunc="mean").round(1)

    fig_fmap = px.imshow(
        f_pivot,
        color_continuous_scale="OrRd",
        aspect="auto",
        labels=dict(x="Month", y="Feeder", color="AT&C Loss %"),
        title="AT&C Loss (%) Across Months for Top-20 Revenue-at-Risk Feeders",
    )
    fig_fmap.update_layout(height=540)
    st.plotly_chart(fig_fmap, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: Section-Level Enforcement Risk (Honest framing, MOD-15, UI-15)
# ---------------------------------------------------------------------------
with tab_enf:
    st.subheader("Section-Level Irregularity & Assessment Risk")
    st.info(
        "Note: Because Statement 3 provides only location and date for unseen inspections (no consumer meter history), "
        "scores reflect **section-level irregularity type and expected assessment**, not individual consumer theft probability."
    )

    enf_filt = enf_df.copy()
    enf_filt["ym"] = pd.to_datetime(enf_filt["inspection_date"]).dt.to_period("M").astype(str)
    if selected_month != "All":
        sel_ym = selected_month[:7]
        if (enf_filt["ym"] == sel_ym).any():
            enf_filt = enf_filt[enf_filt["ym"] == sel_ym]

    ec1, ec2 = st.columns(2)
    circles = ["All"] + sorted(enf_filt["circle_name"].dropna().astype(str).unique().tolist())
    sel_circle = ec1.selectbox("Circle", circles)
    irregs = ["All"] + sorted(enf_filt["pred_irregularity"].dropna().astype(str).unique().tolist())
    sel_irreg = ec2.selectbox("Likely Irregularity Type", irregs)

    if sel_circle != "All":
        enf_filt = enf_filt[enf_filt["circle_name"].astype(str) == sel_circle]
    if sel_irreg != "All":
        enf_filt = enf_filt[enf_filt["pred_irregularity"].astype(str) == sel_irreg]

    sec_summary = (
        enf_filt.groupby(["circle_name", "division", "sub_division", "section", "pred_irregularity"])
        .agg(
            inspections=("consumer_id", "count"),
            mean_confidence=("pred_confidence", "mean"),
            mean_expected_inr=("pred_assessment_inr", "mean"),
        )
        .reset_index()
        .sort_values("mean_expected_inr", ascending=False)
    )
    sec_summary["mean_confidence"] = sec_summary["mean_confidence"].round(3)
    sec_summary["mean_expected_inr"] = sec_summary["mean_expected_inr"].round(0)

    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.dataframe(sec_summary.head(50), width="stretch", hide_index=True)
    with c_right:
        irreg_counts = (
            enf_filt.groupby(["circle_name", "pred_irregularity"])["consumer_id"]
            .count()
            .reset_index(name="count")
        )
        fig_irreg = px.bar(
            irreg_counts, x="circle_name", y="count", color="pred_irregularity",
            title="Likely Irregularity Mix by Circle", barmode="stack",
        )
        fig_irreg.update_layout(height=400, xaxis_tickangle=-20)
        st.plotly_chart(fig_irreg, width="stretch")

# ---------------------------------------------------------------------------
# Tab 4: Officer Approval & Squad Outcome Logger (UI-17 to UI-21)
# ---------------------------------------------------------------------------
with tab_log:
    st.subheader("Officer Approval & Squad Inspection Outcome Logger")
    st.caption("Officers approve visits with name & timestamp; squads log field outcomes to `outputs/inspection_feedback_log.csv`.")

    feeder_choices = (
        filtered_feeder.head(50)
        .apply(lambda r: f"#{int(r['visit_rank'])} | {r['feeder_mask_id']} | {r['feeder_name']} | {r['month']}", axis=1)
        .tolist()
    )
    if not feeder_choices:
        st.warning("No feeders match the current filter.")
    else:
        with st.form("squad_feedback_form"):
            selected_target = st.selectbox("Select Flagged Feeder Target", feeder_choices)
            col_a, col_b = st.columns(2)
            with col_a:
                officer_name = st.text_input("Approving Officer Name *", placeholder="e.g. S. Mohanty (SDO)")
                officer_approved = st.checkbox("Officer Approved Visit *", value=False)
                irregularity_found = st.selectbox("Irregularity Observed", ["DT", "DAE", "UUE", "FSMTR", "NOIRR"])
            with col_b:
                assessed_inr = st.number_input("Assessed Amount (INR)", min_value=0.0, value=25000.0, step=1000.0)
                recovered_inr = st.number_input("Recovered Amount (INR)", min_value=0.0, value=15000.0, step=1000.0)
            notes = st.text_input("Field Notes (optional)", placeholder="e.g. Direct hooking removed, meter replaced")
            submitted = st.form_submit_button("Log Inspection Outcome")

        if submitted:
            parts = selected_target.split(" | ")
            f_id, f_month = parts[1], parts[3]

            # Validations (UI-17, UI-18, UI-19, UI-20)
            errors = []
            if not officer_approved or not officer_name.strip():
                errors.append("Officer approval checkbox and Officer Name are required.")
            if irregularity_found == "NOIRR" and assessed_inr > 0:
                errors.append("Assessment amount must be 0 when Irregularity Observed is NOIRR.")
            if recovered_inr > assessed_inr:
                errors.append("Recovered amount cannot exceed Assessed amount.")
            if os.path.exists(FEEDBACK_LOG_PATH):
                existing = pd.read_csv(FEEDBACK_LOG_PATH)
                dup = existing[
                    (existing["feeder_mask_id"].astype(str) == f_id)
                    & (existing["month"].astype(str) == f_month)
                ]
                if len(dup) > 0:
                    errors.append(f"Visit for {f_id} ({f_month}) is already logged.")

            if errors:
                for err in errors:
                    st.error(err)
            else:
                row = pd.DataFrame([{
                    "logged_at": datetime.now().isoformat(timespec="seconds"),
                    "split": split,
                    "feeder_mask_id": f_id,
                    "month": f_month,
                    "officer_name": officer_name.strip(),
                    "officer_approved": True,
                    "irregularity_found": irregularity_found,
                    "assessed_inr": assessed_inr,
                    "recovered_inr": recovered_inr,
                    "notes": notes,
                }])
                os.makedirs("outputs", exist_ok=True)
                write_header = not os.path.exists(FEEDBACK_LOG_PATH)
                row.to_csv(FEEDBACK_LOG_PATH, mode="a", header=write_header, index=False)
                st.success(f"Logged outcome for {f_id} ({f_month}) approved by {officer_name.strip()}.")

    if os.path.exists(FEEDBACK_LOG_PATH):
        log_df = pd.read_csv(FEEDBACK_LOG_PATH)
        l1, l2, l3 = st.columns(3)
        l1.metric("Visits Logged", f"{len(log_df):,}")
        l2.metric("Total Assessed", f"₹{log_df['assessed_inr'].sum():,.0f}")
        l3.metric("Total Recovered", f"₹{log_df['recovered_inr'].sum():,.0f}")
        st.dataframe(log_df.tail(20), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 5: Model Performance & Validation
# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("LossRadar vs. Baseline (Validation Set + Next-Month Forecast)")
    comp_df = pd.DataFrame([
        {"Metric": "Unseen Feeder AT&C MAE (%)", "Model": "Baseline", "Value": f_metrics["baseline_atc_pct_mae"]},
        {"Metric": "Unseen Feeder AT&C MAE (%)", "Model": "LossRadar", "Value": f_metrics["atc_loss_pct_mae"]},
        {"Metric": "Next-Month Forecast MAE (%)", "Model": "Baseline (Lag-1)", "Value": f_metrics["forecast_baseline_lag1_mae_pct"]},
        {"Metric": "Next-Month Forecast MAE (%)", "Model": "LossRadar", "Value": f_metrics["forecast_mae_pct"]},
        {"Metric": "Precision@Top-10% Revenue at Risk (%)", "Model": "Baseline", "Value": f_metrics["baseline_precision_at_10pct_rec_inr"] * 100},
        {"Metric": "Precision@Top-10% Revenue at Risk (%)", "Model": "LossRadar", "Value": f_metrics["precision_at_10pct_rec_inr"] * 100},
        {"Metric": "Enforcement Accuracy (%)", "Model": "Baseline", "Value": e_metrics["baseline_majority_accuracy"] * 100},
        {"Metric": "Enforcement Accuracy (%)", "Model": "LossRadar", "Value": e_metrics["classifier_accuracy"] * 100},
    ])
    fig_comp = px.bar(
        comp_df, x="Metric", y="Value", color="Model", barmode="group",
        title="Validation Benchmark: LossRadar vs. Baseline",
    )
    fig_comp.update_layout(height=360)
    st.plotly_chart(fig_comp, width="stretch")

    if "actual_atc_loss_pct" in feeder_df.columns:
        fig_sc = px.scatter(
            feeder_df.sample(min(800, len(feeder_df)), random_state=42),
            x="actual_atc_loss_pct",
            y="pred_atc_loss_pct",
            color="anomaly_flag",
            hover_data=["feeder_mask_id", "feeder_name", "month"],
            title="Validation (`val/`): Actual vs. Predicted AT&C Loss (%)",
        )
        fig_sc.add_shape(type="line", x0=0, y0=0, x1=80, y1=80, line=dict(dash="dash", color="#94A3B8"))
        st.plotly_chart(fig_sc, width="stretch")

    m_left, m_right = st.columns(2)
    with m_left:
        st.markdown("**Feeder Validation Metrics**")
        st.json(f_metrics)
    with m_right:
        st.markdown("**Enforcement Validation Metrics**")
        st.json(e_metrics)

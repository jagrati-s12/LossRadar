"""LossRadar Streamlit Risk Board — Feeder AT&C Loss & Enforcement Intelligence."""

from datetime import datetime
import json
import os
import pandas as pd
import streamlit as st

FEEDBACK_LOG_PATH = "outputs/inspection_feedback_log.csv"

st.set_page_config(page_title="LossRadar · AT&C Risk Board", layout="wide")
st.title("LossRadar · Feeder Loss & Theft-Risk Intelligence")
st.caption("Odisha Energy Innovation Hackathon 2027 · Problem Statement 03 (TPCODL)")

split = st.sidebar.selectbox("Dataset Split", ["test", "val"], index=0)
top_n = st.sidebar.slider("Top Feeders to Display", 10, 100, 25)
only_anomalies = st.sidebar.checkbox("Show Isolation Forest Anomalies Only", value=False)

feeder_df = pd.read_csv(f"outputs/feeder_risk_board_{split}.csv")
enf_df = pd.read_csv(f"outputs/enforcement_priority_{split}.csv")

months_avail = ["All"] + sorted(feeder_df["month"].astype(str).unique().tolist())
selected_month = st.sidebar.selectbox("Filter Month", months_avail, index=0)

filtered_feeder = feeder_df.copy()
if selected_month != "All":
    filtered_feeder = filtered_feeder[filtered_feeder["month"].astype(str) == selected_month]
if only_anomalies:
    filtered_feeder = filtered_feeder[filtered_feeder["anomaly_flag"] == 1]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Feeder-Months Scored", f"{len(filtered_feeder):,}")
c2.metric("Median Predicted AT&C Loss", f"{filtered_feeder['pred_atc_loss_pct'].median():.1f}%")
c3.metric("Total Recoverable Revenue", f"₹{filtered_feeder['pred_recoverable_inr'].sum() / 1e7:.2f} Cr")
c4.metric("Anomalies Flagged", f"{int(filtered_feeder['anomaly_flag'].sum()):,}")

tab_list, tab_map, tab_log, tab_metrics = st.tabs([
    "Ranked Inspection List",
    "Area × Month Risk Map",
    "Squad Outcome Logger",
    "Validation Metrics",
])

with tab_list:
    st.subheader("Ranked Feeder Inspection List (₹-Weighted Priority + SHAP Reasons)")
    display_cols = [
        "priority_rank", "month", "feeder_mask_id", "feeder_name",
        "input_energy_kwh", "pred_atc_loss_pct", "pred_recoverable_inr",
        "anomaly_flag", "top_shap_reasons",
    ]
    if "actual_atc_loss_pct" in filtered_feeder.columns:
        display_cols.insert(6, "actual_atc_loss_pct")
    st.dataframe(filtered_feeder[display_cols].head(top_n), use_container_width=True)

with tab_map:
    st.subheader("Area × Month Risk Map (Division × Month Expected Assessment ₹)")
    enf_map_df = enf_df.copy()
    enf_map_df["ym"] = pd.to_datetime(enf_map_df["inspection_date"]).dt.to_period("M").astype(str)
    area_level = st.radio("Area Granularity", ["circle_name", "division"], horizontal=True)
    area_pivot = (
        enf_map_df.pivot_table(
            index=area_level,
            columns="ym",
            values="pred_assessment_inr",
            aggfunc="mean",
        )
        .round(0)
    )
    st.dataframe(
        area_pivot.style.background_gradient(cmap="YlOrRd", axis=None),
        use_container_width=True,
    )

    st.subheader("Top-20 High-Risk Feeders × Month AT&C Loss (%)")
    top_feeders = feeder_df.groupby("feeder_mask_id")["pred_recoverable_inr"].sum().nlargest(20).index
    f_pivot = (
        feeder_df[feeder_df["feeder_mask_id"].isin(top_feeders)]
        .pivot_table(
            index=["feeder_mask_id", "feeder_name"],
            columns="month",
            values="pred_atc_loss_pct",
            aggfunc="mean",
        )
        .round(1)
    )
    st.dataframe(
        f_pivot.style.background_gradient(cmap="OrRd", axis=None),
        use_container_width=True,
    )

with tab_log:
    st.subheader("Officer Approval & Squad Inspection Outcome Logger")
    st.caption("Squads log field outcomes here; saved to `outputs/inspection_feedback_log.csv` for monthly retraining.")

    feeder_choices = (
        feeder_df.head(50)
        .apply(lambda r: f"#{int(r['priority_rank'])} | {r['feeder_mask_id']} | {r['feeder_name']} ({r['month']})", axis=1)
        .tolist()
    )
    with st.form("squad_feedback_form"):
        selected_target = st.selectbox("Select Flagged Feeder Target", feeder_choices)
        col_a, col_b = st.columns(2)
        with col_a:
            officer_approved = st.checkbox("Officer Approved Visit", value=True)
            irregularity_found = st.selectbox("Irregularity Observed", ["DT", "DAE", "UUE", "FSMTR", "NOIRR"])
        with col_b:
            assessed_inr = st.number_input("Assessed Amount (INR)", min_value=0.0, value=25000.0, step=1000.0)
            recovered_inr = st.number_input("Recovered Amount (INR)", min_value=0.0, value=15000.0, step=1000.0)
        notes = st.text_input("Field Notes (optional)", placeholder="e.g. Direct hooking removed, meter replaced")
        submitted = st.form_submit_button("Log Inspection Outcome")

    if submitted:
        parts = selected_target.split(" | ")
        row = pd.DataFrame([{
            "logged_at": datetime.now().isoformat(timespec="seconds"),
            "split": split,
            "feeder_mask_id": parts[1],
            "target_summary": selected_target,
            "officer_approved": officer_approved,
            "irregularity_found": irregularity_found,
            "assessed_inr": assessed_inr,
            "recovered_inr": recovered_inr,
            "notes": notes,
        }])
        os.makedirs("outputs", exist_ok=True)
        write_header = not os.path.exists(FEEDBACK_LOG_PATH)
        row.to_csv(FEEDBACK_LOG_PATH, mode="a", header=write_header, index=False)
        st.success(f"Logged outcome for {parts[1]} to `{FEEDBACK_LOG_PATH}`.")

    if os.path.exists(FEEDBACK_LOG_PATH):
        st.markdown("**Recent Squad Logs**")
        st.dataframe(pd.read_csv(FEEDBACK_LOG_PATH).tail(20), use_container_width=True)

with tab_metrics:
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Feeder Model Validation Metrics")
        with open("outputs/feeder_metrics.json") as f:
            st.json(json.load(f))
    with col_right:
        st.subheader("Enforcement Model Validation Metrics")
        with open("outputs/enforcement_metrics.json") as f:
            st.json(json.load(f))

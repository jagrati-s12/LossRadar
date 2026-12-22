"""LossRadar Streamlit Risk Board — Feeder AT&C Loss & Enforcement Intelligence."""

import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LossRadar · AT&C Risk Board", layout="wide")
st.title("LossRadar · Feeder Loss & Theft-Risk Intelligence")
st.caption("Odisha Energy Innovation Hackathon 2027 · Problem Statement 03 (TPCODL)")

split = st.sidebar.selectbox("Dataset Split", ["test", "val"], index=0)
top_n = st.sidebar.slider("Top Feeders to Display", 10, 100, 25)
only_anomalies = st.sidebar.checkbox("Show Isolation Forest Anomalies Only", value=False)

feeder_df = pd.read_csv(f"outputs/feeder_risk_board_{split}.csv")
enf_df = pd.read_csv(f"outputs/enforcement_priority_{split}.csv")

if only_anomalies:
    feeder_df = feeder_df[feeder_df["anomaly_flag"] == 1]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Feeder-Months Scored", f"{len(feeder_df):,}")
c2.metric("Median Predicted AT&C Loss", f"{feeder_df['pred_atc_loss_pct'].median():.1f}%")
c3.metric("Total Recoverable Revenue", f"₹{feeder_df['pred_recoverable_inr'].sum() / 1e7:.2f} Cr")
c4.metric("Anomalies Flagged", f"{int(feeder_df['anomaly_flag'].sum()):,}")

st.subheader("Ranked Feeder Inspection List (₹-Weighted Priority + SHAP Reasons)")
display_cols = [
    "priority_rank", "month", "feeder_mask_id", "feeder_name",
    "input_energy_kwh", "pred_atc_loss_pct", "pred_recoverable_inr",
    "anomaly_flag", "top_shap_reasons",
]
if "actual_atc_loss_pct" in feeder_df.columns:
    display_cols.insert(6, "actual_atc_loss_pct")

st.dataframe(feeder_df[display_cols].head(top_n), use_container_width=True)

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Validation Metrics")
    with open("outputs/feeder_metrics.json") as f:
        f_metrics = json.load(f)
    st.json(f_metrics)

with col_right:
    st.subheader("Enforcement Priority Summary by Circle")
    circle_summary = (
        enf_df.groupby("circle_name")
        .agg(
            inspections=("consumer_id", "count"),
            median_expected_inr=("pred_assessment_inr", "median"),
            total_expected_inr=("pred_assessment_inr", "sum"),
        )
        .reset_index()
    )
    st.dataframe(circle_summary, use_container_width=True)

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
    initial_sidebar_state="expanded",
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

months_avail = ["All"] + sorted(feeder_df["month"].astype(str).unique().tolist())
selected_month = st.sidebar.selectbox("Billing Month", months_avail, index=0)
min_atc = st.sidebar.slider("Min Predicted AT&C Loss (%)", 0, 80, 0, step=5)
top_n = st.sidebar.slider("Rows in Ranked Table", 10, 200, 25, step=5)
only_anomalies = st.sidebar.checkbox("Isolation Forest Anomalies Only", value=False)
search_query = st.sidebar.text_input("Search Feeder ID / Name", placeholder="e.g. INDUSTRIAL or **133201")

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
        filtered_feeder["feeder_mask_id"].astype(str).str.upper().str.contains(q, na=False)
        | filtered_feeder["feeder_name"].astype(str).str.upper().str.contains(q, na=False)
    )
    filtered_feeder = filtered_feeder[mask]

# Top KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Feeder-Months", f"{len(filtered_feeder):,}")
k2.metric(
    "Median AT&C Loss",
    f"{filtered_feeder['pred_atc_loss_pct'].median():.1f}%" if len(filtered_feeder) else "—",
)
k3.metric("Recoverable Revenue", f"₹{filtered_feeder['pred_recoverable_inr'].sum() / 1e7:.2f} Cr")
k4.metric("High-Loss (>40% AT&C)", f"{int((filtered_feeder['pred_atc_loss_pct'] > 40).sum()):,}")
k5.metric("Anomalies Flagged", f"{int(filtered_feeder['anomaly_flag'].sum()):,}")

tab_list, tab_map, tab_enf, tab_log, tab_metrics = st.tabs([
    "📋 Ranked Feeder List & Drilldown",
    "🗺️ Area × Month Risk Map",
    "🎯 Enforcement Priority Queue",
    "📝 Squad Outcome Logger",
    "📊 Model Performance",
])

# ---------------------------------------------------------------------------
# Tab 1: Ranked Feeder List & Drilldown
# ---------------------------------------------------------------------------
with tab_list:
    col_head, col_dl = st.columns([4, 1])
    with col_head:
        st.subheader("Ranked Feeder Inspection List (₹-Weighted Priority + SHAP Reasons)")
    with col_dl:
        st.download_button(
            "Download CSV",
            data=filtered_feeder.to_csv(index=False).encode("utf-8"),
            file_name=f"lossradar_feeder_risk_{split}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    display_cols = [
        "priority_rank", "month", "feeder_mask_id", "feeder_name",
        "input_energy_kwh", "pred_atc_loss_pct", "pred_recoverable_inr",
        "anomaly_flag", "top_shap_reasons",
    ]
    if "actual_atc_loss_pct" in filtered_feeder.columns:
        display_cols.insert(6, "actual_atc_loss_pct")

    st.dataframe(
        filtered_feeder[display_cols].head(top_n),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Feeder 12-Month Trajectory & SHAP Explanation")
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
                mode="lines+markers", name="Input Energy (kWh)", line=dict(color="#1e3a8a", width=2.5),
            ))
            fig_kwh.add_trace(go.Scatter(
                x=f_hist["month"], y=f_hist["pred_billed_energy_kwh"],
                mode="lines+markers", name="Predicted Billed (kWh)", line=dict(color="#0d9488", width=2.5),
            ))
            fig_kwh.update_layout(
                title=f"Energy Input vs. Predicted Billed — {chosen_id}",
                height=340, margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_kwh, use_container_width=True)

        with d2:
            fig_atc = go.Figure()
            fig_atc.add_trace(go.Bar(
                x=f_hist["month"], y=f_hist["pred_atc_loss_pct"],
                name="Predicted AT&C Loss %", marker_color="#dc2626",
            ))
            if "actual_atc_loss_pct" in f_hist.columns:
                fig_atc.add_trace(go.Scatter(
                    x=f_hist["month"], y=f_hist["actual_atc_loss_pct"],
                    mode="lines+markers", name="Actual AT&C Loss %", line=dict(color="#111827", width=2),
                ))
            fig_atc.update_layout(
                title=f"Monthly AT&C Loss (%) — {chosen_id}",
                height=340, margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_atc, use_container_width=True)

        st.dataframe(
            f_hist[["month", "pred_atc_loss_pct", "pred_recoverable_inr", "anomaly_flag", "top_shap_reasons"]],
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# Tab 2: Area × Month Risk Map
# ---------------------------------------------------------------------------
with tab_map:
    st.subheader("Area × Month Risk Map (Expected Enforcement Assessment ₹)")
    enf_map_df = enf_df.copy()
    enf_map_df["ym"] = pd.to_datetime(enf_map_df["inspection_date"]).dt.to_period("M").astype(str)
    area_level = st.radio("Area Granularity", ["circle_name", "division"], horizontal=True)
    area_pivot = enf_map_df.pivot_table(
        index=area_level, columns="ym", values="pred_assessment_inr", aggfunc="mean"
    ).round(0)

    fig_area = px.imshow(
        area_pivot,
        color_continuous_scale="YlOrRd",
        aspect="auto",
        labels=dict(x="Month", y=area_level, color="Mean Expected ₹"),
        title=f"Mean Expected Assessment (₹) by {area_level} × Month",
    )
    fig_area.update_layout(height=420 if area_level == "circle_name" else 600)
    st.plotly_chart(fig_area, use_container_width=True)

    st.subheader("Top-20 High-Risk Feeders × Month AT&C Loss (%)")
    top_feeders = feeder_df.groupby("feeder_mask_id")["pred_recoverable_inr"].sum().nlargest(20).index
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
    fig_fmap.update_layout(height=550)
    st.plotly_chart(fig_fmap, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 3: Enforcement Priority Queue
# ---------------------------------------------------------------------------
with tab_enf:
    st.subheader("Consumer Enforcement Priority Queue")
    ec1, ec2, ec3 = st.columns(3)
    circles = ["All"] + sorted(enf_df["circle_name"].dropna().astype(str).unique().tolist())
    sel_circle = ec1.selectbox("Circle", circles)
    irregs = ["All"] + sorted(enf_df["pred_irregularity"].dropna().astype(str).unique().tolist())
    sel_irreg = ec2.selectbox("Predicted Irregularity", irregs)
    enf_limit = ec3.slider("Max Rows", 20, 300, 50, step=10)

    enf_filt = enf_df.copy()
    if sel_circle != "All":
        enf_filt = enf_filt[enf_filt["circle_name"] == sel_circle]
    if sel_irreg != "All":
        enf_filt = enf_filt[enf_filt["pred_irregularity"] == sel_irreg]

    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.dataframe(
            enf_filt[
                ["consumer_id", "inspection_date", "circle_name", "division", "section",
                 "pred_irregularity", "pred_confidence", "pred_assessment_inr"]
            ].head(enf_limit),
            use_container_width=True,
            hide_index=True,
        )
    with c_right:
        irreg_counts = (
            enf_df.groupby(["circle_name", "pred_irregularity"])["consumer_id"]
            .count()
            .reset_index(name="count")
        )
        fig_irreg = px.bar(
            irreg_counts,
            x="circle_name",
            y="count",
            color="pred_irregularity",
            title="Predicted Irregularity Mix by Circle",
            barmode="stack",
        )
        fig_irreg.update_layout(height=400, xaxis_tickangle=-20)
        st.plotly_chart(fig_irreg, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 4: Squad Inspection Outcome Logger
# ---------------------------------------------------------------------------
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
        log_df = pd.read_csv(FEEDBACK_LOG_PATH)
        l1, l2, l3 = st.columns(3)
        l1.metric("Visits Logged", f"{len(log_df):,}")
        l2.metric("Total Assessed", f"₹{log_df['assessed_inr'].sum():,.0f}")
        l3.metric("Total Recovered", f"₹{log_df['recovered_inr'].sum():,.0f}")
        st.dataframe(log_df.tail(20), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 5: Model Performance & Validation
# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("LossRadar vs. Baseline (Validation Set)")
    comp_df = pd.DataFrame([
        {"Metric": "AT&C Loss % MAE (lower is better)", "Model": "Baseline", "Value": f_metrics["baseline_atc_pct_mae"]},
        {"Metric": "AT&C Loss % MAE (lower is better)", "Model": "LossRadar", "Value": f_metrics["atc_loss_pct_mae"]},
        {"Metric": "Precision@Top-10% Recoverable ₹ (%)", "Model": "Baseline", "Value": f_metrics["baseline_precision_at_10pct_rec_inr"] * 100},
        {"Metric": "Precision@Top-10% Recoverable ₹ (%)", "Model": "LossRadar", "Value": f_metrics["precision_at_10pct_rec_inr"] * 100},
        {"Metric": "Enforcement Accuracy (%)", "Model": "Baseline", "Value": e_metrics["baseline_majority_accuracy"] * 100},
        {"Metric": "Enforcement Accuracy (%)", "Model": "LossRadar", "Value": e_metrics["classifier_accuracy"] * 100},
    ])
    fig_comp = px.bar(
        comp_df, x="Metric", y="Value", color="Model", barmode="group",
        color_discrete_map={"Baseline": "#94a3b8", "LossRadar": "#1d4ed8"},
        title="Validation Benchmark: LossRadar vs. Baseline",
    )
    fig_comp.update_layout(height=360)
    st.plotly_chart(fig_comp, use_container_width=True)

    if "actual_atc_loss_pct" in feeder_df.columns:
        fig_sc = px.scatter(
            feeder_df.sample(min(800, len(feeder_df)), random_state=42),
            x="actual_atc_loss_pct",
            y="pred_atc_loss_pct",
            color="anomaly_flag",
            hover_data=["feeder_mask_id", "feeder_name", "month"],
            title="Validation (`val/`): Actual vs. Predicted AT&C Loss (%)",
        )
        fig_sc.add_shape(type="line", x0=0, y0=0, x1=80, y1=80, line=dict(dash="dash", color="#475569"))
        st.plotly_chart(fig_sc, use_container_width=True)

    m_left, m_right = st.columns(2)
    with m_left:
        st.markdown("**Feeder Validation Metrics**")
        st.json(f_metrics)
    with m_right:
        st.markdown("**Enforcement Validation Metrics**")
        st.json(e_metrics)

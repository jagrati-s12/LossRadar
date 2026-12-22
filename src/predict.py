"""LossRadar inference, next-month forecasts, peer-based anomalies, and plain-English SHAP."""

from __future__ import annotations

from functools import lru_cache
import json
import os
import joblib
import numpy as np
import pandas as pd
import shap

from src.features import extract_feeder_features, extract_enforcement_features
from src.train_enforcement import predict_hier_bill
from src.train_feeder import lookup_peer_be

FORECAST_FEEDER_MONTH = "2026-08-01"
FORECAST_SECTION_MONTH = "2026-11-01"


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    feeder_bundle = joblib.load("models/feeder_models.joblib")
    enf_bundle = joblib.load("models/enforcement_models.joblib")
    with open("outputs/feeder_metrics.json") as f:
        feeder_metrics = json.load(f)
    with open("outputs/enforcement_metrics.json") as f:
        enf_metrics = json.load(f)
    return {
        "feeder": feeder_bundle,
        "enforcement": enf_bundle,
        "feeder_metrics": feeder_metrics,
        "enforcement_metrics": enf_metrics,
    }


def _explain_feature_plain_english(
    feat: str, val: float, direction: str, real_mom_pct: float | None = None
) -> str:
    """Translate internal feature name into a verified plain-English reason (MOD-16, MOD-21)."""
    if feat.startswith("te_mask_prefix"):
        return f"Substation/area historical loss pattern ({direction})"
    if feat.startswith("te_mask_suffix"):
        return f"Feeder index group historical pattern ({direction})"
    if feat.startswith("ridge_name_") or feat.startswith("name_svd_") or feat.startswith("kw_") or feat.startswith("name_"):
        return f"Feeder name & consumer-mix profile ({direction})"
    if feat == "input_mom_ratio" and real_mom_pct is not None and not np.isnan(real_mom_pct):
        if abs(real_mom_pct) < 1.0:
            return f"Supply unchanged from last month ({direction})"
        verb = f"rose {real_mom_pct:.0f}%" if real_mom_pct > 0 else f"fell {abs(real_mom_pct):.0f}%"
        return f"Supply {verb} from last month ({direction})"
    if feat == "input_lag2_ratio":
        pct = (val - 1.0) * 100.0
        verb = f"rose {pct:.0f}%" if pct >= 0 else f"fell {abs(pct):.0f}%"
        return f"Supply {verb} vs. 2 months ago ({direction})"
    if feat == "input_roll3_ratio":
        pct = (val - 1.0) * 100.0
        verb = f"rose {pct:.0f}%" if pct >= 0 else f"fell {abs(pct):.0f}%"
        return f"Supply {verb} vs. 3-month average ({direction})"
    if feat in {"input_ratio_causal_mean", "input_zscore_causal"}:
        return f"Monthly supply deviated from feeder baseline ({direction})"
    if feat in {"causal_cv_input", "causal_max_min_ratio", "causal_std_input"}:
        return f"High month-to-month supply volatility ({direction})"
    if feat in {"input_energy_kwh", "log_input_kwh", "causal_mean_input", "causal_median_input", "causal_log_mean_input", "causal_min_input", "causal_max_input"}:
        return f"Feeder load scale ({val:,.0f} kWh) ({direction})"
    if feat in {"month_num", "quarter", "sin_month", "cos_month", "is_summer", "is_monsoon", "is_winter"}:
        return f"Seasonal demand & billing cycle ({direction})"
    return f"Historical feeder profile ({direction})"


BASELINE_FEATS = {
    "input_ratio_causal_mean", "input_zscore_causal",
    "causal_cv_input", "causal_max_min_ratio", "causal_std_input",
    "causal_mean_input", "causal_median_input", "causal_log_mean_input",
    "causal_min_input", "causal_max_input",
}


def plain_english_shap_reasons(
    loss_shap_vals: np.ndarray,
    X: pd.DataFrame,
    meta_df: pd.DataFrame,
    feat_names: list[str],
    top_n: int = 3,
) -> list[str]:
    """Emit top-N unique plain-English reasons with loss-INCREASING reasons FIRST (MOD-17, MOD-21, MOD-24).

    `loss_shap_vals > 0` ALWAYS means the feature INCREASES AT&C loss.
    """
    reasons = []
    has_lag1 = meta_df["has_lag1"].values if "has_lag1" in meta_df.columns else np.ones(len(X))
    has_lag2 = meta_df["has_lag2"].values if "has_lag2" in meta_df.columns else np.ones(len(X))
    n_months = meta_df["causal_n_months"].values if "causal_n_months" in meta_df.columns else np.full(len(X), 2)
    real_mom = meta_df["real_mom_pct"].values if "real_mom_pct" in meta_df.columns else np.full(len(X), np.nan)

    for r_idx, row in enumerate(loss_shap_vals):
        candidates = []
        for i, val_s in enumerate(row):
            fname = feat_names[i]
            # MOD-17: Skip missing lags and skip baseline/volatility on first month!
            if fname in {"input_mom_ratio", "has_lag1"} and has_lag1[r_idx] == 0:
                continue
            if fname == "input_lag2_ratio" and has_lag2[r_idx] == 0:
                continue
            if fname == "input_roll3_ratio" and n_months[r_idx] <= 1:
                continue
            if fname in BASELINE_FEATS and n_months[r_idx] <= 1:
                continue
            candidates.append((i, float(val_s)))

        # MOD-24: Put loss-INCREASING drivers FIRST (descending loss_shap > 0), then largest reducing drivers
        inc = sorted([c for c in candidates if c[1] > 0], key=lambda x: x[1], reverse=True)
        dec = sorted([c for c in candidates if c[1] <= 0], key=lambda x: abs(x[1]), reverse=True)
        ordered = inc + dec

        picked: list[str] = []
        seen_bases: set[str] = set()
        for i, val_s in ordered:
            fname = feat_names[i]
            direction = "increases loss" if val_s > 0 else "reduces loss"
            rm = float(real_mom[r_idx]) if fname == "input_mom_ratio" else None
            msg = _explain_feature_plain_english(fname, float(X.iloc[r_idx, i]), direction, real_mom_pct=rm)
            base_msg = msg.rsplit(" (", 1)[0]
            if base_msg in seen_bases:
                continue
            seen_bases.add(base_msg)
            picked.append(msg)
            if len(picked) >= top_n:
                break
        if not picked:
            picked = ["Historical feeder profile (baseline estimate)"]
        reasons.append("; ".join(picked))
    return reasons


def predict_ensemble(ens: dict, X: pd.DataFrame) -> np.ndarray:
    p_l2 = np.mean([m.predict(X) for m in ens["lgb_l2"]], axis=0)
    p_l1 = np.mean([m.predict(X) for m in ens["lgb_l1"]], axis=0)
    p_hgb = np.mean([m.predict(X) for m in ens["hgb"]], axis=0)
    p_et = np.mean([m.predict(X.fillna(0)) for m in ens["et"]], axis=0)
    return 0.35 * p_l2 + 0.30 * p_l1 + 0.20 * p_hgb + 0.15 * p_et


def _build_feeder_X(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    te_df = pd.DataFrame(index=df.index)
    for feat_name, info in bundle["te_maps"].items():
        col = feat_name.split("_", 1)[1].rsplit("_", 1)[0]
        te_df[feat_name] = df[col].astype(str).map(info["mapping"]).fillna(info["global_mean"]).values

    X_txt = bundle["char_vec"].transform(df["clean_feeder_name"])
    ridge_df = pd.DataFrame(index=df.index)
    for t_name, r_model in bundle["ridge_models"].items():
        ridge_df[f"ridge_name_{t_name}"] = r_model.predict(X_txt)

    return pd.concat([df[bundle["base_feat_cols"]], te_df, ridge_df], axis=1)[bundle["feat_cols"]]


def _averaged_loss_shap(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """Average SHAP values across billing, collection, and direct AT&C models (+ = increases loss, MOD-18/24)."""
    s_be_0 = shap.TreeExplainer(bundle["be_ens"]["lgb_l2"][0]).shap_values(X)
    s_be_1 = shap.TreeExplainer(bundle["be_ens"]["lgb_l2"][1]).shap_values(X)
    s_ce_0 = shap.TreeExplainer(bundle["ce_ens"]["lgb_l2"][0]).shap_values(X)
    s_atc_0 = shap.TreeExplainer(bundle["atc_ens"]["lgb_l2"][0]).shap_values(X)
    return -0.35 * s_be_0 - 0.35 * s_be_1 - 0.15 * s_ce_0 + 0.15 * s_atc_0


def run_feeder_inference(split: str, bundle: dict) -> pd.DataFrame:
    raw = pd.read_parquet(f"data/statement_3/{split}/feeder_energy_monthly.parquet")
    df, _, _, _ = extract_feeder_features(raw, tfidf=bundle["tfidf"], svd=bundle["svd"], fit=False)
    X = _build_feeder_X(df, bundle)

    pred_be = np.clip(predict_ensemble(bundle["be_ens"], X), 0.0, 1.0)
    pred_tariff = np.clip(predict_ensemble(bundle["tariff_ens"], X), 1.0, 20.0)
    pred_ce = np.clip(predict_ensemble(bundle["ce_ens"], X), 0.05, 2.0)
    pred_atc_direct = np.clip(predict_ensemble(bundle["atc_ens"], X), 0.0, 1.0)

    pred_billed_kwh = pred_be * df["input_energy_kwh"].values
    pred_billed_inr = pred_billed_kwh * pred_tariff
    pred_collected_inr = pred_billed_inr * pred_ce
    pred_atc_pct = (0.60 * (1.0 - pred_be * pred_ce) + 0.40 * pred_atc_direct) * 100.0
    pred_unbilled_kwh = df["input_energy_kwh"].values - pred_billed_kwh
    revenue_at_risk_inr = (
        pred_unbilled_kwh * pred_tariff
        + np.maximum(0.0, pred_billed_inr - pred_collected_inr)
    )
    # MOD-25: Single Stage 1 pitch definition = 0.2% of energy supplied * tariff
    pilot_recovery_inr = df["input_energy_kwh"].values * 0.002 * pred_tariff

    # MOD-09: Peer-adjusted billed-unit efficiency drop anomaly flag
    peer_be = lookup_peer_be(bundle["peer_lookup"], df["mask_prefix2_str"], df["month_num"])
    if "billed_energy_kwh" in df.columns:
        true_be_pct = (df["billed_energy_kwh"] / df["input_energy_kwh"]).clip(0, 1).values * 100.0
        be_gap = true_be_pct - peer_be
        anom_flag = (be_gap < -15.0).astype(int)
        anom_score = np.round(-be_gap, 2)
    else:
        be_gap = (pred_be * 100.0) - peer_be
        anom_flag = (be_gap < -10.0).astype(int)
        anom_score = np.round(-be_gap, 2)

    loss_shap = _averaged_loss_shap(bundle, X)
    reasons = plain_english_shap_reasons(loss_shap, X, df, bundle["feat_cols"], top_n=3)

    out = pd.DataFrame({
        "month": df["month_dt"].dt.strftime("%Y-%m-%d"),
        "feeder_mask_id": df["feeder_mask_id"],
        "feeder_name": df["feeder_name"],
        "input_energy_kwh": df["input_energy_kwh"].round(1),
        "pred_billed_energy_kwh": np.round(pred_billed_kwh, 1),
        "pred_billing_efficiency_pct": np.round(pred_be * 100, 2),
        "pred_collection_efficiency_pct": np.round(pred_ce * 100, 2),
        "pred_atc_loss_pct": np.round(pred_atc_pct, 2),
        "pred_avg_tariff_inr": np.round(pred_tariff, 2),
        "pred_unbilled_kwh": np.round(pred_unbilled_kwh, 1),
        "revenue_at_risk_inr": np.round(revenue_at_risk_inr, 0),
        "estimated_pilot_recovery_inr": np.round(pilot_recovery_inr, 0),
        "anomaly_flag": anom_flag,
        "anomaly_score": anom_score,
        "top_shap_reasons": reasons,
    })

    if "billed_energy_kwh" in df.columns:
        true_be = df["billed_energy_kwh"] / df["input_energy_kwh"]
        true_ce = df["amount_collected_inr"] / df["amount_billed_inr"].replace(0, np.nan)
        out["actual_atc_loss_pct"] = np.round((1.0 - true_be * true_ce.fillna(1.0)) * 100, 2)

    out = out.sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)
    out.insert(0, "priority_rank", np.arange(1, len(out) + 1))
    return out


def generate_next_month_forecast(bundle: dict, test_board: pd.DataFrame) -> pd.DataFrame:
    """Generate coming-month (2026-08-01) forecast for ALL 1,300 feeders (MOD-06, MOD-08, UI-25)."""
    target_dt = pd.Timestamp(FORECAST_FEEDER_MONTH)
    sin_m = float(np.sin(2 * np.pi * target_dt.month / 12.0))
    cos_m = float(np.cos(2 * np.pi * target_dt.month / 12.0))

    act = bundle["known_actual_history"].copy()
    act["month_dt"] = pd.to_datetime(act["month"])
    act = act.sort_values(["feeder_mask_id", "month_dt"]).drop_duplicates(["feeder_mask_id", "month_dt"])
    act["p2"] = act["feeder_mask_id"].astype(str).str.replace("*", "", regex=False).str[:2]
    act["month_num"] = act["month_dt"].dt.month
    act["be_pct"] = (act["billed_energy_kwh"] / act["input_energy_kwh"]).clip(0, 1) * 100.0
    act["ce_pct"] = (act["amount_collected_inr"] / act["amount_billed_inr"].replace(0, np.nan)).fillna(1.0).clip(0.05, 2.0) * 100.0
    act["atc_pct"] = (1.0 - (act["be_pct"] / 100.0) * (act["ce_pct"] / 100.0)) * 100.0
    act["tariff"] = (act["amount_billed_inr"] / act["billed_energy_kwh"].replace(0, np.nan)).fillna(5.3).clip(1.0, 20.0)
    act["peer_be"] = lookup_peer_be(bundle["peer_lookup"], act["p2"], act["month_num"])
    act["be_vs_peer"] = act["be_pct"] - act["peer_be"]

    rows = []
    for fid, g in act.groupby("feeder_mask_id", sort=False):
        g = g.sort_values("month_dt")
        last = g.iloc[-1]
        prev = g.iloc[-2] if len(g) >= 2 and (last["month_dt"] - g.iloc[-2]["month_dt"]).days <= 35 else None
        lag1_atc = float(last["atc_pct"])
        lag2_atc = float(prev["atc_pct"]) if prev is not None else np.nan
        lag1_be = float(last["be_pct"])
        lag1_ce = float(last["ce_pct"])
        lag1_bep = float(last["be_vs_peer"])
        lag1_inp = float(last["input_energy_kwh"])
        roll3_atc = float(g["atc_pct"].tail(3).mean())
        exp_atc = float(g["atc_pct"].mean())
        tariff = float(g["tariff"].tail(3).median())
        months_stale = int((target_dt.year - last["month_dt"].year) * 12 + (target_dt.month - last["month_dt"].month))

        f_row = pd.DataFrame([{
            "lag1_atc": lag1_atc,
            "lag2_atc": lag2_atc,
            "lag1_be": lag1_be,
            "lag1_ce": lag1_ce,
            "lag1_be_vs_peer": lag1_bep,
            "roll3_atc": roll3_atc,
            "expanding_atc": exp_atc,
            "log_lag1_input": np.log1p(max(0.0, lag1_inp)),
            "sin_month": sin_m,
            "cos_month": cos_m,
        }])[bundle["forecast_cols"]]
        pred_atc = float(np.clip(exp_atc + bundle["forecast_model"].predict(f_row)[0], 0.0, 100.0))

        # Expected unbilled/uncollected value & Stage 1 0.2% energy pilot recovery
        rev_at_risk = lag1_inp * (pred_atc / 100.0) * tariff
        pilot_rec = lag1_inp * 0.002 * tariff
        anom_flag = int(lag1_bep < -15.0)
        anom_score = round(-lag1_bep, 2)

        reason_parts = []
        if lag1_atc >= 20.0:
            reason_parts.append(f"Last recorded AT&C loss was {lag1_atc:.0f}% (increases loss)")
        if lag1_bep < -5.0:
            reason_parts.append(f"Billed efficiency {abs(lag1_bep):.0f} pts below area peers (increases loss)")
        if prev is not None:
            mom = (lag1_inp / max(1.0, float(prev["input_energy_kwh"])) - 1.0) * 100.0
            if abs(mom) >= 1.0:
                verb = f"rose {mom:.0f}%" if mom > 0 else f"fell {abs(mom):.0f}%"
                reason_parts.append(f"Supply {verb} from prior month")
        if lag1_inp >= 1_000_000:
            reason_parts.append(f"High load volume ({lag1_inp / 1e6:.2f} MU) drives revenue at risk")
        if months_stale > 1:
            reason_parts.append(f"Latest reading is {months_stale} months old ({last['month_dt'].strftime('%Y-%m')})")
        if not reason_parts:
            reason_parts.append(f"Expected AT&C loss based on feeder history ({exp_atc:.0f}% avg)")

        rows.append({
            "forecast_month": FORECAST_FEEDER_MONTH,
            "feeder_mask_id": fid,
            "feeder_name": last["feeder_name"],
            "split": last["split"],
            "prediction_source": "next_month_forecast",
            "last_observed_month": last["month_dt"].strftime("%Y-%m-%d"),
            "data_age_months": months_stale,
            "input_energy_kwh": round(lag1_inp, 1),
            "last_actual_loss_pct": round(lag1_atc, 2),
            "pred_atc_loss_pct": round(pred_atc, 2),
            "pred_change_pp": round(pred_atc - lag1_atc, 2),
            "pred_avg_tariff_inr": round(tariff, 2),
            "revenue_at_risk_inr": round(rev_at_risk, 0),
            "estimated_pilot_recovery_inr": round(pilot_rec, 0),
            "anomaly_flag": anom_flag,
            "anomaly_score": anom_score,
            "top_shap_reasons": "; ".join(reason_parts[:3]),
        })

    # Add all 182 unseen test feeders anchored on their latest observed month (no billing labels in test/)
    t_latest = test_board.sort_values("month").groupby("feeder_mask_id", sort=False).last().reset_index()
    for _, tr in t_latest.iterrows():
        last_dt = pd.to_datetime(tr["month"])
        months_stale = int((target_dt.year - last_dt.year) * 12 + (target_dt.month - last_dt.month))
        rows.append({
            "forecast_month": FORECAST_FEEDER_MONTH,
            "feeder_mask_id": tr["feeder_mask_id"],
            "feeder_name": tr["feeder_name"],
            "split": "test",
            "prediction_source": "unseen_feeder_estimate",
            "last_observed_month": last_dt.strftime("%Y-%m-%d"),
            "data_age_months": months_stale,
            "input_energy_kwh": tr["input_energy_kwh"],
            "last_actual_loss_pct": np.nan,
            "pred_atc_loss_pct": tr["pred_atc_loss_pct"],
            "pred_change_pp": np.nan,
            "pred_avg_tariff_inr": tr["pred_avg_tariff_inr"],
            "revenue_at_risk_inr": tr["revenue_at_risk_inr"],
            "estimated_pilot_recovery_inr": tr["estimated_pilot_recovery_inr"],
            "anomaly_flag": int(tr["anomaly_flag"]),
            "anomaly_score": tr["anomaly_score"],
            "top_shap_reasons": tr["top_shap_reasons"],
        })

    out = pd.DataFrame(rows).sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)
    out.insert(0, "priority_rank", np.arange(1, len(out) + 1))
    return out


def generate_area_month_forecast(bundle: dict, forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Historical area loss % plus coming-month 2026-08-01 forecasted area loss % (UI-14)."""
    act = bundle["known_actual_history"].copy()
    act["month"] = pd.to_datetime(act["month"]).dt.strftime("%Y-%m-%d")
    act["area_group"] = "Masked Group " + act["feeder_mask_id"].astype(str).str.replace("*", "", regex=False).str[:2]
    be = (act["billed_energy_kwh"] / act["input_energy_kwh"]).clip(0, 1)
    ce = (act["amount_collected_inr"] / act["amount_billed_inr"].replace(0, np.nan)).fillna(1.0).clip(0.05, 2.0)
    act["atc_pct"] = (1.0 - be * ce) * 100.0
    hist_agg = act.groupby(["area_group", "month"])["atc_pct"].mean().reset_index()
    hist_agg["is_forecast"] = 0

    fc = forecast_df.copy()
    fc["area_group"] = "Masked Group " + fc["feeder_mask_id"].astype(str).str.replace("*", "", regex=False).str[:2]
    fc_agg = fc.groupby("area_group")["pred_atc_loss_pct"].mean().reset_index()
    fc_agg["month"] = FORECAST_FEEDER_MONTH
    fc_agg = fc_agg.rename(columns={"pred_atc_loss_pct": "atc_pct"})
    fc_agg["is_forecast"] = 1

    out = pd.concat([hist_agg, fc_agg], ignore_index=True)
    out["atc_pct"] = out["atc_pct"].round(1)
    return out.sort_values(["area_group", "month"]).reset_index(drop=True)


def run_enforcement_inference(split: str, bundle: dict) -> pd.DataFrame:
    raw = pd.read_parquet(f"data/statement_3/{split}/enforcement_inspections.parquet")
    df, _, _, _ = extract_enforcement_features(raw, freq_maps=bundle["freq_maps"], fit=False)

    te_cols_sorted = sorted(bundle.get("te_cols", bundle["cat_cols"]), key=len, reverse=True)
    te_df = pd.DataFrame(index=df.index)
    for feat_name, info in bundle["te_maps"].items():
        col = next(c for c in te_cols_sorted if feat_name.startswith(f"te_{c}_"))
        te_df[feat_name] = df[col].astype(str).map(info["mapping"]).fillna(info["global_mean"]).values

    X = pd.concat([df[bundle["base_feat_cols"]], te_df], axis=1)[bundle["feat_cols"]]
    X_num = X.drop(columns=bundle["cat_cols"])

    proba = 0.65 * bundle["clf_lgb"].predict_proba(X) + 0.35 * bundle["clf_hgb"].predict_proba(X_num)
    pred_idx = np.argmax(proba, axis=1)
    pred_class = bundle["le"].inverse_transform(pred_idx)
    pred_amt = predict_hier_bill(bundle["hier_bill_model"], df)

    out = pd.DataFrame({
        "consumer_id": df["consumer_id"],
        "inspection_date": df["inspection_date"],
        "circle_name": df["circle_name"].astype(str),
        "division": df["division"].astype(str),
        "sub_division": df["sub_division"].astype(str),
        "section": df["section"].astype(str),
        "pred_irregularity": pred_class,
        "pred_confidence": np.round(np.max(proba, axis=1), 4),
        "pred_assessment_inr": np.round(pred_amt, 0),
    })
    for i, cls_name in enumerate(bundle["le"].classes_):
        out[f"prob_{cls_name}"] = np.round(proba[:, i], 4)

    if "irregularity_found" in df.columns:
        out["actual_irregularity"] = df["irregularity_found"]
        out["actual_assessment_inr"] = df["final_net_bill_amoun"]

    out = out.sort_values("pred_assessment_inr", ascending=False).reset_index(drop=True)
    return out


def generate_section_forecast(bundle: dict) -> pd.DataFrame:
    """Score every valid TPCODL section for the coming month 2026-11-01 (UI-15, API-24)."""
    hier_df = bundle["valid_hierarchy"]["hierarchy_df"].copy()
    hier_df["consumer_id"] = "FORECAST_SECTION"
    hier_df["inspection_date"] = pd.Timestamp(FORECAST_SECTION_MONTH)

    df, _, _, _ = extract_enforcement_features(hier_df, freq_maps=bundle["freq_maps"], fit=False)
    te_cols_sorted = sorted(bundle.get("te_cols", bundle["cat_cols"]), key=len, reverse=True)
    te_df = pd.DataFrame(index=df.index)
    for feat_name, info in bundle["te_maps"].items():
        col = next(c for c in te_cols_sorted if feat_name.startswith(f"te_{c}_"))
        te_df[feat_name] = df[col].astype(str).map(info["mapping"]).fillna(info["global_mean"]).values

    X = pd.concat([df[bundle["base_feat_cols"]], te_df], axis=1)[bundle["feat_cols"]]
    X_num = X.drop(columns=bundle["cat_cols"])

    proba = 0.65 * bundle["clf_lgb"].predict_proba(X) + 0.35 * bundle["clf_hgb"].predict_proba(X_num)
    pred_idx = np.argmax(proba, axis=1)
    pred_class = bundle["le"].inverse_transform(pred_idx)
    pred_amt = predict_hier_bill(bundle["hier_bill_model"], df)

    out = pd.DataFrame({
        "forecast_month": FORECAST_SECTION_MONTH,
        "circle_name": df["circle_name"].astype(str),
        "division": df["division"].astype(str),
        "sub_division": df["sub_division"].astype(str),
        "section": df["section"].astype(str),
        "likely_irregularity": pred_class,
        "confidence": np.round(np.max(proba, axis=1), 4),
        "expected_assessment_inr": np.round(pred_amt, 0),
    })
    out = out.sort_values("expected_assessment_inr", ascending=False).reset_index(drop=True)
    out.insert(0, "section_rank", np.arange(1, len(out) + 1))
    return out


def predict_feeder_single(
    month: str,
    feeder_mask_id: str,
    feeder_name: str,
    input_energy_kwh: float,
    last_month_loss_pct: float | None = None,
) -> dict:
    """Score a feeder-month using stored history & past loss forecast when available (MOD-06/08, API-15/16)."""
    artifacts = load_artifacts()
    bundle = artifacts["feeder"]

    req_month = pd.to_datetime(month).replace(day=1)
    hist_all = bundle.get("known_feeder_history", pd.DataFrame())
    hist = hist_all[hist_all["feeder_mask_id"].astype(str) == str(feeder_mask_id)].copy() if len(hist_all) else pd.DataFrame()
    is_known_feeder = len(hist) > 0

    new_row = pd.DataFrame([{
        "month": req_month,
        "feeder_mask_id": feeder_mask_id,
        "feeder_name": feeder_name,
        "input_energy_kwh": float(input_energy_kwh),
    }])
    if is_known_feeder:
        hist["month"] = pd.to_datetime(hist["month"])
        hist = hist[hist["month"] != req_month]
        combined = pd.concat([hist, new_row], ignore_index=True)
    else:
        combined = new_row

    df, _, _, _ = extract_feeder_features(combined, tfidf=bundle["tfidf"], svd=bundle["svd"], fit=False)
    X_all = _build_feeder_X(df, bundle)

    target_idx = df.index[df["month_dt"] == req_month][-1]
    X = X_all.loc[[target_idx]]
    row_df = df.loc[[target_idx]]

    pred_be = float(np.clip(predict_ensemble(bundle["be_ens"], X)[0], 0.0, 1.0))
    pred_tariff = float(np.clip(predict_ensemble(bundle["tariff_ens"], X)[0], 1.0, 20.0))
    pred_ce = float(np.clip(predict_ensemble(bundle["ce_ens"], X)[0], 0.05, 2.0))
    pred_atc_direct = float(np.clip(predict_ensemble(bundle["atc_ens"], X)[0], 0.0, 1.0))
    pred_atc_pct = (0.60 * (1.0 - pred_be * pred_ce) + 0.40 * pred_atc_direct) * 100.0
    prediction_source = "unseen_feeder_estimate"

    # Use past-loss next-month forecaster if actual history exists or caller provides last_month_loss_pct
    act_all = bundle.get("known_actual_history", pd.DataFrame())
    act_hist = act_all[act_all["feeder_mask_id"].astype(str) == str(feeder_mask_id)].copy() if len(act_all) else pd.DataFrame()
    if last_month_loss_pct is not None or len(act_hist) > 0:
        if last_month_loss_pct is not None:
            lag1_atc = float(last_month_loss_pct)
            lag2_atc = np.nan
            lag1_be = max(0.0, 100.0 - lag1_atc)
            lag1_ce = 94.0
            exp_atc = lag1_atc
            roll3_atc = lag1_atc
        else:
            act_hist["month_dt"] = pd.to_datetime(act_hist["month"])
            act_hist = act_hist[act_hist["month_dt"] < req_month].sort_values("month_dt")
            if len(act_hist) > 0:
                be_s = (act_hist["billed_energy_kwh"] / act_hist["input_energy_kwh"]).clip(0, 1) * 100.0
                ce_s = (act_hist["amount_collected_inr"] / act_hist["amount_billed_inr"].replace(0, np.nan)).fillna(1.0).clip(0.05, 2.0) * 100.0
                atc_s = (1.0 - (be_s / 100.0) * (ce_s / 100.0)) * 100.0
                lag1_atc = float(atc_s.iloc[-1])
                lag2_atc = float(atc_s.iloc[-2]) if len(atc_s) >= 2 else np.nan
                lag1_be = float(be_s.iloc[-1])
                lag1_ce = float(ce_s.iloc[-1])
                exp_atc = float(atc_s.mean())
                roll3_atc = float(atc_s.tail(3).mean())
            else:
                lag1_atc = None
        if lag1_atc is not None:
            p2 = str(feeder_mask_id).replace("*", "")[:2]
            peer_be = float(lookup_peer_be(bundle["peer_lookup"], pd.Series([p2]), pd.Series([req_month.month]))[0])
            f_row = pd.DataFrame([{
                "lag1_atc": lag1_atc,
                "lag2_atc": lag2_atc,
                "lag1_be": lag1_be,
                "lag1_ce": lag1_ce,
                "lag1_be_vs_peer": lag1_be - peer_be,
                "roll3_atc": roll3_atc,
                "expanding_atc": exp_atc,
                "log_lag1_input": np.log1p(max(0.0, float(input_energy_kwh))),
                "sin_month": np.sin(2 * np.pi * req_month.month / 12.0),
                "cos_month": np.cos(2 * np.pi * req_month.month / 12.0),
            }])[bundle["forecast_cols"]]
            pred_atc_pct = float(np.clip(exp_atc + bundle["forecast_model"].predict(f_row)[0], 0.0, 100.0))
            pred_be = float(np.clip(1.0 - pred_atc_pct / 100.0, 0.0, 1.0))
            prediction_source = "next_month_forecast"

    pred_billed_kwh = pred_be * float(input_energy_kwh)
    pred_billed_inr = pred_billed_kwh * pred_tariff
    pred_collected_inr = pred_billed_inr * pred_ce
    pred_unbilled_kwh = float(input_energy_kwh) - pred_billed_kwh
    revenue_at_risk_inr = pred_unbilled_kwh * pred_tariff + max(0.0, pred_billed_inr - pred_collected_inr)
    pred_tariff_r = round(pred_tariff, 2)
    pilot_recovery_inr = float(input_energy_kwh) * 0.002 * pred_tariff_r

    p2 = str(feeder_mask_id).replace("*", "")[:2]
    peer_be = float(lookup_peer_be(bundle["peer_lookup"], pd.Series([p2]), pd.Series([req_month.month]))[0])
    be_gap = (pred_be * 100.0) - peer_be
    anom_flag = bool(be_gap < -10.0)
    anom_score = round(-be_gap, 2)

    loss_shap = _averaged_loss_shap(bundle, X)
    reasons = plain_english_shap_reasons(loss_shap, X, row_df, bundle["feat_cols"], top_n=3)[0].split("; ")

    warning = None if is_known_feeder else "Unknown feeder_mask_id: scored without historical load series."
    return {
        "month": str(req_month.date()),
        "feeder_mask_id": feeder_mask_id,
        "feeder_name": feeder_name,
        "is_known_feeder": is_known_feeder,
        "prediction_source": prediction_source,
        "warning": warning,
        "input_energy_kwh": round(float(input_energy_kwh), 1),
        "pred_billed_energy_kwh": round(pred_billed_kwh, 1),
        "pred_billing_efficiency_pct": round(pred_be * 100.0, 2),
        "pred_collection_efficiency_pct": round(pred_ce * 100.0, 2),
        "pred_atc_loss_pct": round(pred_atc_pct, 2),
        "pred_avg_tariff_inr": round(pred_tariff, 2),
        "pred_unbilled_kwh": round(pred_unbilled_kwh, 1),
        "revenue_at_risk_inr": round(revenue_at_risk_inr, 0),
        "estimated_pilot_recovery_inr": round(pilot_recovery_inr, 0),
        "anomaly_flag": anom_flag,
        "anomaly_score": anom_score,
        "top_shap_reasons": reasons,
        "model_metrics": artifacts["feeder_metrics"],
    }


def predict_enforcement_single(
    consumer_id: str,
    inspection_date: str,
    circle_name: str,
    division: str,
    sub_division: str,
    section: str,
    strict_location: bool = True,
) -> dict:
    artifacts = load_artifacts()
    bundle = artifacts["enforcement"]

    c_norm = circle_name.strip().upper()
    d_norm = division.strip().upper()
    sd_norm = sub_division.strip().upper()
    s_norm = section.strip().upper()

    if strict_location and "valid_hierarchy" in bundle:
        vh = bundle["valid_hierarchy"]
        if c_norm not in vh["circles"]:
            raise ValueError(f"Unknown circle_name '{circle_name}'. Use GET /options for valid circles.")
        if (c_norm, d_norm, sd_norm, s_norm) not in vh["tuples"]:
            raise ValueError(
                f"Location mismatch: ({circle_name}, {division}, {sub_division}, {section}) "
                "is not a valid TPCODL hierarchy combination."
            )

    raw = pd.DataFrame([{
        "consumer_id": consumer_id,
        "inspection_date": pd.to_datetime(inspection_date),
        "circle_name": c_norm,
        "division": d_norm,
        "sub_division": sd_norm,
        "section": s_norm,
    }])
    df, _, _, _ = extract_enforcement_features(raw, freq_maps=bundle["freq_maps"], fit=False)

    te_cols_sorted = sorted(bundle.get("te_cols", bundle["cat_cols"]), key=len, reverse=True)
    te_df = pd.DataFrame(index=df.index)
    for feat_name, info in bundle["te_maps"].items():
        col = next(c for c in te_cols_sorted if feat_name.startswith(f"te_{c}_"))
        te_df[feat_name] = df[col].astype(str).map(info["mapping"]).fillna(info["global_mean"]).values

    X = pd.concat([df[bundle["base_feat_cols"]], te_df], axis=1)[bundle["feat_cols"]]
    X_num = X.drop(columns=bundle["cat_cols"])

    proba = 0.65 * bundle["clf_lgb"].predict_proba(X)[0] + 0.35 * bundle["clf_hgb"].predict_proba(X_num)[0]
    order = np.argsort(proba)[::-1]
    predictions = [
        {"label": str(bundle["le"].classes_[i]), "confidence": round(float(proba[i]), 4)}
        for i in order[:3]
    ]
    pred_amt = float(predict_hier_bill(bundle["hier_bill_model"], df)[0])

    return {
        "consumer_id": consumer_id,
        "inspection_date": str(inspection_date),
        "circle_name": c_norm,
        "division": d_norm,
        "sub_division": sd_norm,
        "section": s_norm,
        "irregularity_predictions": predictions,
        "expected_assessment_inr": round(pred_amt, 0),
        "model_metrics": artifacts["enforcement_metrics"],
    }


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    feeder_bundle = joblib.load("models/feeder_models.joblib")
    enf_bundle = joblib.load("models/enforcement_models.joblib")

    test_f_out = None
    for split in ["val", "test"]:
        print(f"Generating LossRadar outputs for [{split}]...")
        f_out = run_feeder_inference(split, feeder_bundle)
        f_out.to_csv(f"outputs/feeder_risk_board_{split}.csv", index=False)
        if split == "test":
            test_f_out = f_out

        e_out = run_enforcement_inference(split, enf_bundle)
        e_out.to_csv(f"outputs/enforcement_priority_{split}.csv", index=False)
        print(f"  Saved feeder_risk_board_{split}.csv ({len(f_out)} rows) and enforcement_priority_{split}.csv ({len(e_out)} rows)")

    print("Generating coming-month forecasts...")
    fc_df = generate_next_month_forecast(feeder_bundle, test_f_out)
    fc_df.to_csv("outputs/next_month_forecast.csv", index=False)
    area_fc_df = generate_area_month_forecast(feeder_bundle, fc_df)
    area_fc_df.to_csv("outputs/area_month_forecast.csv", index=False)
    sec_fc_df = generate_section_forecast(enf_bundle)
    sec_fc_df.to_csv("outputs/section_forecast.csv", index=False)
    print(
        f"  Saved next_month_forecast.csv ({len(fc_df)} feeders for {FORECAST_FEEDER_MONTH}), "
        f"area_month_forecast.csv ({len(area_fc_df)} rows), "
        f"section_forecast.csv ({len(sec_fc_df)} sections for {FORECAST_SECTION_MONTH})"
    )


if __name__ == "__main__":
    main()

"""LossRadar inference, plain-English SHAP explanations, and risk board generation."""

from __future__ import annotations

from functools import lru_cache
import json
import os
import joblib
import numpy as np
import pandas as pd
import shap

from src.features import extract_feeder_features, extract_enforcement_features


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    """Load trained LossRadar models and validation metrics once into memory."""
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


def _explain_feature_plain_english(feat: str, val: float, direction: str) -> str:
    """Translate internal feature name into a plain-English reason an officer can verify (MOD-16)."""
    if feat.startswith("te_mask_prefix"):
        return f"Substation/area historical loss pattern ({direction})"
    if feat.startswith("te_mask_suffix"):
        return f"Feeder index group historical pattern ({direction})"
    if feat.startswith("ridge_name_") or feat.startswith("name_svd_") or feat.startswith("kw_") or feat.startswith("name_"):
        return f"Feeder name & consumer-mix profile ({direction})"
    if feat in {"input_mom_ratio", "input_lag2_ratio", "input_roll3_ratio"}:
        pct = (val - 1.0) * 100.0
        verb = f"rose {pct:+.0f}%" if pct >= 0 else f"fell {pct:.0f}%"
        return f"Supply {verb} vs. prior months ({direction})"
    if feat in {"input_ratio_causal_mean", "input_zscore_causal"}:
        return f"Monthly supply deviated from feeder baseline ({direction})"
    if feat in {"causal_cv_input", "causal_max_min_ratio", "causal_std_input"}:
        return f"High month-to-month supply volatility ({direction})"
    if feat in {"input_energy_kwh", "log_input_kwh", "causal_mean_input", "causal_median_input", "causal_log_mean_input", "causal_min_input", "causal_max_input"}:
        return f"Feeder load scale ({val:,.0f} kWh) ({direction})"
    if feat in {"month_num", "quarter", "sin_month", "cos_month", "is_summer", "is_monsoon", "is_winter"}:
        return f"Seasonal demand & billing cycle ({direction})"
    return f"Historical feeder profile ({direction})"


def plain_english_shap_reasons(
    shap_vals: np.ndarray,
    X: pd.DataFrame,
    feat_names: list[str],
    top_n: int = 3,
) -> list[str]:
    """Format top-N unique plain-English reasons, skipping missing lag features (MOD-17, MOD-18)."""
    reasons = []
    has_lag1 = X["has_lag1"].values if "has_lag1" in X.columns else np.ones(len(X))
    for r_idx, row in enumerate(shap_vals):
        order = np.argsort(np.abs(row))[::-1]
        picked: list[str] = []
        seen_msgs: set[str] = set()
        for i in order:
            fname = feat_names[i]
            # MOD-17: Never cite lag1/lag2 if prior month was missing
            if fname in {"input_mom_ratio", "input_lag2_ratio", "has_lag1"} and has_lag1[r_idx] == 0:
                continue
            direction = "increases loss" if row[i] < 0 else "reduces loss"
            msg = _explain_feature_plain_english(fname, float(X.iloc[r_idx, i]), direction)
            base_msg = msg.rsplit(" (", 1)[0]
            if base_msg in seen_msgs:
                continue
            seen_msgs.add(base_msg)
            picked.append(msg)
            if len(picked) >= top_n:
                break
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


def _averaged_shap(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """Average SHAP values across billing + collection LightGBM models (MOD-18)."""
    s_be_0 = shap.TreeExplainer(bundle["be_ens"]["lgb_l2"][0]).shap_values(X)
    s_be_1 = shap.TreeExplainer(bundle["be_ens"]["lgb_l2"][1]).shap_values(X)
    s_ce_0 = shap.TreeExplainer(bundle["ce_ens"]["lgb_l2"][0]).shap_values(X)
    return 0.40 * s_be_0 + 0.40 * s_be_1 + 0.20 * s_ce_0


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

    anom_X = df[bundle["anom_cols"]].fillna(0)
    anom_flag = (bundle["iso_forest"].predict(anom_X) == -1).astype(int)
    anom_score = -bundle["iso_forest"].decision_function(anom_X)

    shap_vals = _averaged_shap(bundle, X)
    reasons = plain_english_shap_reasons(shap_vals, X, bundle["feat_cols"], top_n=3)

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
        "estimated_pilot_recovery_inr": np.round(revenue_at_risk_inr * 0.002, 0),
        "anomaly_flag": anom_flag,
        "anomaly_score": np.round(anom_score, 4),
        "top_shap_reasons": reasons,
    })

    if "billed_energy_kwh" in df.columns:
        true_be = df["billed_energy_kwh"] / df["input_energy_kwh"]
        true_ce = df["amount_collected_inr"] / df["amount_billed_inr"].replace(0, np.nan)
        out["actual_atc_loss_pct"] = np.round((1.0 - true_be * true_ce.fillna(1.0)) * 100, 2)

    out = out.sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)
    out.insert(0, "priority_rank", np.arange(1, len(out) + 1))
    return out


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
    duan_smear = float(bundle.get("duan_smear", 1.0))
    pred_amt_log = 0.65 * bundle["reg_lgb"].predict(X) + 0.35 * bundle["reg_hgb"].predict(X_num)
    pred_amt = np.expm1(np.clip(pred_amt_log, 0, 16)) * duan_smear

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


def predict_feeder_single(
    month: str,
    feeder_mask_id: str,
    feeder_name: str,
    input_energy_kwh: float,
) -> dict:
    """Score a feeder-month using its stored history first (API-09, API-15, API-16)."""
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

    pred_billed_kwh = pred_be * float(input_energy_kwh)
    pred_billed_inr = pred_billed_kwh * pred_tariff
    pred_collected_inr = pred_billed_inr * pred_ce
    pred_atc_pct = (0.60 * (1.0 - pred_be * pred_ce) + 0.40 * pred_atc_direct) * 100.0
    pred_unbilled_kwh = float(input_energy_kwh) - pred_billed_kwh
    revenue_at_risk_inr = pred_unbilled_kwh * pred_tariff + max(0.0, pred_billed_inr - pred_collected_inr)

    anom_X = row_df[bundle["anom_cols"]].fillna(0)
    anom_flag = bool(bundle["iso_forest"].predict(anom_X)[0] == -1)
    anom_score = float(-bundle["iso_forest"].decision_function(anom_X)[0])

    shap_vals = _averaged_shap(bundle, X)
    reasons = plain_english_shap_reasons(shap_vals, X, bundle["feat_cols"], top_n=3)[0].split("; ")

    warning = None if is_known_feeder else "Unknown feeder_mask_id: scored without historical load series."
    return {
        "month": str(req_month.date()),
        "feeder_mask_id": feeder_mask_id,
        "feeder_name": feeder_name,
        "is_known_feeder": is_known_feeder,
        "warning": warning,
        "input_energy_kwh": round(float(input_energy_kwh), 1),
        "pred_billed_energy_kwh": round(pred_billed_kwh, 1),
        "pred_billing_efficiency_pct": round(pred_be * 100.0, 2),
        "pred_collection_efficiency_pct": round(pred_ce * 100.0, 2),
        "pred_atc_loss_pct": round(pred_atc_pct, 2),
        "pred_avg_tariff_inr": round(pred_tariff, 2),
        "pred_unbilled_kwh": round(pred_unbilled_kwh, 1),
        "revenue_at_risk_inr": round(revenue_at_risk_inr, 0),
        "anomaly_flag": anom_flag,
        "anomaly_score": round(anom_score, 4),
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
    """Score a section/location inspection for likely irregularity type and assessment INR."""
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
    duan_smear = float(bundle.get("duan_smear", 1.0))
    pred_amt_log = float(0.65 * bundle["reg_lgb"].predict(X)[0] + 0.35 * bundle["reg_hgb"].predict(X_num)[0])
    pred_amt = float(np.expm1(np.clip(pred_amt_log, 0, 16)) * duan_smear)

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

    for split in ["val", "test"]:
        print(f"Generating LossRadar outputs for [{split}]...")
        f_out = run_feeder_inference(split, feeder_bundle)
        f_out.to_csv(f"outputs/feeder_risk_board_{split}.csv", index=False)

        e_out = run_enforcement_inference(split, enf_bundle)
        e_out.to_csv(f"outputs/enforcement_priority_{split}.csv", index=False)
        print(f"  Saved outputs/feeder_risk_board_{split}.csv ({len(f_out)} rows) and enforcement_priority_{split}.csv ({len(e_out)} rows)")


if __name__ == "__main__":
    main()

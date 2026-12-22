"""Generate LossRadar ranked feeder risk board (with SHAP reasons) and enforcement priority lists."""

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


def top_shap_reasons(shap_vals: np.ndarray, feat_names: list[str], top_n: int = 3) -> list[str]:
    reasons = []
    for row in shap_vals:
        idx = np.argsort(np.abs(row))[::-1][:top_n]
        parts = []
        for i in idx:
            direction = "increases loss" if row[i] < 0 else "reduces loss"
            parts.append(f"{feat_names[i]} ({direction})")
        reasons.append("; ".join(parts))
    return reasons


def predict_ensemble(ens: dict, X: pd.DataFrame) -> np.ndarray:
    p_l2 = np.mean([m.predict(X) for m in ens["lgb_l2"]], axis=0)
    p_l1 = np.mean([m.predict(X) for m in ens["lgb_l1"]], axis=0)
    p_hgb = np.mean([m.predict(X) for m in ens["hgb"]], axis=0)
    p_et = np.mean([m.predict(X.fillna(0)) for m in ens["et"]], axis=0)
    return 0.35 * p_l2 + 0.30 * p_l1 + 0.20 * p_hgb + 0.15 * p_et


def run_feeder_inference(split: str, bundle: dict) -> pd.DataFrame:
    raw = pd.read_parquet(f"data/statement_3/{split}/feeder_energy_monthly.parquet")
    df, _, _, _ = extract_feeder_features(
        raw, tfidf=bundle["tfidf"], svd=bundle["svd"], fit=False
    )

    te_df = pd.DataFrame(index=df.index)
    for feat_name, info in bundle["te_maps"].items():
        # feat_name format: te_<col>_<target>
        col = feat_name.split("_", 1)[1].rsplit("_", 1)[0]
        te_df[feat_name] = df[col].astype(str).map(info["mapping"]).fillna(info["global_mean"]).values

    X_txt = bundle["char_vec"].transform(df["clean_feeder_name"])
    ridge_df = pd.DataFrame(index=df.index)
    for t_name, r_model in bundle["ridge_models"].items():
        ridge_df[f"ridge_name_{t_name}"] = r_model.predict(X_txt)

    X = pd.concat([df[bundle["base_feat_cols"]], te_df, ridge_df], axis=1)[bundle["feat_cols"]]

    pred_be = np.clip(predict_ensemble(bundle["be_ens"], X), 0.0, 1.0)
    pred_be_s = pd.Series(pred_be).groupby(df["feeder_mask_id"]).transform("mean").values
    pred_be = 0.85 * pred_be + 0.15 * pred_be_s
    pred_tariff = np.clip(predict_ensemble(bundle["tariff_ens"], X), 1.0, 20.0)
    pred_ce = np.clip(predict_ensemble(bundle["ce_ens"], X), 0.05, 2.0)
    pred_atc_direct = np.clip(predict_ensemble(bundle["atc_ens"], X), 0.0, 1.0)

    pred_billed_kwh = pred_be * df["input_energy_kwh"].values
    pred_billed_inr = pred_billed_kwh * pred_tariff
    pred_collected_inr = pred_billed_inr * pred_ce
    pred_atc_pct = (0.60 * (1.0 - pred_be * pred_ce) + 0.40 * pred_atc_direct) * 100.0
    pred_unbilled_kwh = df["input_energy_kwh"].values - pred_billed_kwh
    pred_recoverable_inr = (
        pred_unbilled_kwh * pred_tariff
        + np.maximum(0.0, pred_billed_inr - pred_collected_inr)
    )

    anom_X = df[bundle["anom_cols"]].fillna(0)
    anom_flag = (bundle["iso_forest"].predict(anom_X) == -1).astype(int)
    anom_score = -bundle["iso_forest"].decision_function(anom_X)

    explainer = shap.TreeExplainer(bundle["be_ens"]["lgb_l2"][0])
    shap_vals = explainer.shap_values(X)
    reasons = top_shap_reasons(shap_vals, bundle["feat_cols"], top_n=3)

    out = pd.DataFrame({
        "month": df["month"],
        "feeder_mask_id": df["feeder_mask_id"],
        "feeder_name": df["feeder_name"],
        "input_energy_kwh": df["input_energy_kwh"].round(1),
        "pred_billed_energy_kwh": np.round(pred_billed_kwh, 1),
        "pred_billing_efficiency_pct": np.round(pred_be * 100, 2),
        "pred_collection_efficiency_pct": np.round(pred_ce * 100, 2),
        "pred_atc_loss_pct": np.round(pred_atc_pct, 2),
        "pred_avg_tariff_inr": np.round(pred_tariff, 2),
        "pred_unbilled_kwh": np.round(pred_unbilled_kwh, 1),
        "pred_recoverable_inr": np.round(pred_recoverable_inr, 0),
        "anomaly_flag": anom_flag,
        "anomaly_score": np.round(anom_score, 4),
        "top_shap_reasons": reasons,
    })

    if "billed_energy_kwh" in df.columns:
        true_be = df["billed_energy_kwh"] / df["input_energy_kwh"]
        true_ce = df["amount_collected_inr"] / df["amount_billed_inr"].replace(0, np.nan)
        out["actual_atc_loss_pct"] = np.round((1.0 - true_be * true_ce.fillna(1.0)) * 100, 2)

    out = out.sort_values("pred_recoverable_inr", ascending=False).reset_index(drop=True)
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
    pred_amt_log = 0.65 * bundle["reg_lgb"].predict(X) + 0.35 * bundle["reg_hgb"].predict(X_num)
    pred_amt = np.expm1(np.clip(pred_amt_log, 0, 16))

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
    """Score a single 11 kV feeder-month record and return AT&C loss, recoverable INR, anomaly & SHAP reasons."""
    artifacts = load_artifacts()
    bundle = artifacts["feeder"]

    raw = pd.DataFrame([{
        "month": pd.to_datetime(month),
        "feeder_mask_id": feeder_mask_id,
        "feeder_name": feeder_name,
        "input_energy_kwh": float(input_energy_kwh),
    }])
    df, _, _, _ = extract_feeder_features(
        raw, tfidf=bundle["tfidf"], svd=bundle["svd"], fit=False
    )

    te_df = pd.DataFrame(index=df.index)
    for feat_name, info in bundle["te_maps"].items():
        col = feat_name.split("_", 1)[1].rsplit("_", 1)[0]
        te_df[feat_name] = df[col].astype(str).map(info["mapping"]).fillna(info["global_mean"]).values

    X_txt = bundle["char_vec"].transform(df["clean_feeder_name"])
    ridge_df = pd.DataFrame(index=df.index)
    for t_name, r_model in bundle["ridge_models"].items():
        ridge_df[f"ridge_name_{t_name}"] = r_model.predict(X_txt)

    X = pd.concat([df[bundle["base_feat_cols"]], te_df, ridge_df], axis=1)[bundle["feat_cols"]]

    pred_be = float(np.clip(predict_ensemble(bundle["be_ens"], X)[0], 0.0, 1.0))
    pred_tariff = float(np.clip(predict_ensemble(bundle["tariff_ens"], X)[0], 1.0, 20.0))
    pred_ce = float(np.clip(predict_ensemble(bundle["ce_ens"], X)[0], 0.05, 2.0))

    pred_billed_kwh = pred_be * float(input_energy_kwh)
    pred_billed_inr = pred_billed_kwh * pred_tariff
    pred_collected_inr = pred_billed_inr * pred_ce
    pred_atc_pct = (1.0 - pred_be * pred_ce) * 100.0
    pred_unbilled_kwh = float(input_energy_kwh) - pred_billed_kwh
    pred_recoverable_inr = pred_unbilled_kwh * pred_tariff + max(0.0, pred_billed_inr - pred_collected_inr)

    anom_X = df[bundle["anom_cols"]].fillna(0)
    anom_flag = bool(bundle["iso_forest"].predict(anom_X)[0] == -1)
    anom_score = float(-bundle["iso_forest"].decision_function(anom_X)[0])

    explainer = shap.TreeExplainer(bundle["be_ens"]["lgb_l2"][0])
    shap_vals = explainer.shap_values(X)
    reasons = top_shap_reasons(shap_vals, bundle["feat_cols"], top_n=3)[0].split("; ")

    return {
        "month": str(month),
        "feeder_mask_id": feeder_mask_id,
        "feeder_name": feeder_name,
        "input_energy_kwh": round(float(input_energy_kwh), 1),
        "pred_billed_energy_kwh": round(pred_billed_kwh, 1),
        "pred_billing_efficiency_pct": round(pred_be * 100.0, 2),
        "pred_collection_efficiency_pct": round(pred_ce * 100.0, 2),
        "pred_atc_loss_pct": round(pred_atc_pct, 2),
        "pred_avg_tariff_inr": round(pred_tariff, 2),
        "pred_unbilled_kwh": round(pred_unbilled_kwh, 1),
        "pred_recoverable_inr": round(pred_recoverable_inr, 0),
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
) -> dict:
    """Score a single planned enforcement inspection for irregularity probabilities and expected INR."""
    artifacts = load_artifacts()
    bundle = artifacts["enforcement"]

    raw = pd.DataFrame([{
        "consumer_id": consumer_id,
        "inspection_date": pd.to_datetime(inspection_date),
        "circle_name": circle_name,
        "division": division,
        "sub_division": sub_division,
        "section": section,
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
    pred_amt_log = float(0.65 * bundle["reg_lgb"].predict(X)[0] + 0.35 * bundle["reg_hgb"].predict(X_num)[0])
    pred_amt = float(np.expm1(np.clip(pred_amt_log, 0, 16)))

    return {
        "consumer_id": consumer_id,
        "inspection_date": str(inspection_date),
        "circle_name": circle_name,
        "division": division,
        "sub_division": sub_division,
        "section": section,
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

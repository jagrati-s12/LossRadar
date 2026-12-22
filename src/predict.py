"""LossRadar inference, shared forecast/API scoring, stale flags, and direction-honest SHAP reasons."""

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
    pred_atc_pct: np.ndarray | None = None,
    top_n: int = 3,
) -> list[str]:
    """Plain-English SHAP reasons matching the prediction direction (MOD-17, MOD-21, MOD-24, MOD-29)."""
    reasons = []
    has_lag1 = meta_df["has_lag1"].values if "has_lag1" in meta_df.columns else np.ones(len(X))
    has_lag2 = meta_df["has_lag2"].values if "has_lag2" in meta_df.columns else np.ones(len(X))
    n_months = meta_df["causal_n_months"].values if "causal_n_months" in meta_df.columns else np.full(len(X), 2)
    real_mom = meta_df["real_mom_pct"].values if "real_mom_pct" in meta_df.columns else np.full(len(X), np.nan)

    for r_idx, row in enumerate(loss_shap_vals):
        candidates = []
        for i, val_s in enumerate(row):
            fname = feat_names[i]
            if fname in {"input_mom_ratio", "has_lag1"} and has_lag1[r_idx] == 0:
                continue
            if fname == "input_lag2_ratio" and has_lag2[r_idx] == 0:
                continue
            if fname == "input_roll3_ratio" and n_months[r_idx] <= 1:
                continue
            if fname in BASELINE_FEATS and n_months[r_idx] <= 1:
                continue
            candidates.append((i, float(val_s)))

        inc = sorted([c for c in candidates if c[1] > 0], key=lambda x: x[1], reverse=True)
        dec = sorted([c for c in candidates if c[1] <= 0], key=lambda x: abs(x[1]), reverse=True)

        p_loss = float(pred_atc_pct[r_idx]) if pred_atc_pct is not None else 35.0
        # MOD-29: Low-loss feeders show BOTH / reducing drivers first; high-loss feeders lead with raising drivers
        if p_loss < 25.0:
            ordered = dec[:2] + inc[:1] + dec[2:] + inc[1:]
        else:
            ordered = inc[:2] + dec[:1] + inc[2:] + dec[1:]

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
    s_be_0 = shap.TreeExplainer(bundle["be_ens"]["lgb_l2"][0]).shap_values(X)
    s_be_1 = shap.TreeExplainer(bundle["be_ens"]["lgb_l2"][1]).shap_values(X)
    s_ce_0 = shap.TreeExplainer(bundle["ce_ens"]["lgb_l2"][0]).shap_values(X)
    s_atc_0 = shap.TreeExplainer(bundle["atc_ens"]["lgb_l2"][0]).shap_values(X)
    return -0.35 * s_be_0 - 0.35 * s_be_1 - 0.15 * s_ce_0 + 0.15 * s_atc_0


def _reading_status(months_stale: int) -> str:
    if months_stale <= 1:
        return "Recent (1 mo)"
    if months_stale == 2:
        return "2 mo old"
    return f"Stale ({months_stale} mo old)"


def compute_forecast_row(
    bundle: dict,
    forecast_month: str,
    feeder_mask_id: str,
    feeder_name: str,
    split_tag: str,
    last_obs_dt: pd.Timestamp,
    lag1_inp: float,
    lag1_atc: float,
    lag2_atc: float,
    lag1_be: float,
    lag1_ce: float,
    roll3_atc: float,
    exp_atc: float,
    own_med_atc: float,
    tariff: float,
    prev_inp: float | None = None,
    override_inp: float | None = None,
) -> dict:
    """SINGLE shared function used by BOTH next_month_forecast.csv and live API (API-26, MOD-28, MOD-29)."""
    target_dt = pd.Timestamp(forecast_month)
    p2 = str(feeder_mask_id).replace("*", "")[:2]
    peer_be = float(lookup_peer_be(bundle["peer_lookup"], pd.Series([p2]), pd.Series([last_obs_dt.month]))[0])
    lag1_bep = lag1_be - peer_be
    eff_inp = float(override_inp) if override_inp is not None else float(lag1_inp)
    months_stale = int((target_dt.year - last_obs_dt.year) * 12 + (target_dt.month - last_obs_dt.month))
    is_stale = bool(months_stale >= 3)

    f_row = pd.DataFrame([{
        "lag1_atc": lag1_atc,
        "lag2_atc": lag2_atc,
        "lag1_be": lag1_be,
        "lag1_ce": lag1_ce,
        "lag1_be_vs_peer": lag1_bep,
        "roll3_atc": roll3_atc,
        "expanding_atc": exp_atc,
        "own_med_atc": own_med_atc,
        "log_lag1_input": np.log1p(max(0.0, eff_inp)),
        "sin_month": np.sin(2 * np.pi * target_dt.month / 12.0),
        "cos_month": np.cos(2 * np.pi * target_dt.month / 12.0),
    }])[bundle["forecast_cols"]]

    pred_atc = float(np.clip(exp_atc + bundle["forecast_model"].predict(f_row)[0], 0.0, 100.0))
    tariff_r = round(float(tariff), 2)
    rev_at_risk = eff_inp * (pred_atc / 100.0) * tariff_r
    pilot_rec = eff_inp * 0.002 * tariff_r
    delta = pred_atc - lag1_atc

    # Anomaly: peer billing-efficiency drop OR extreme supply jump/drop (API-16, MOD-09)
    is_override = override_inp is not None and lag1_inp > 0 and abs(eff_inp - lag1_inp) > 1.0
    supply_jump = False
    supply_msg = None
    if is_override:
        ratio = eff_inp / lag1_inp
        if ratio < 0.4 or ratio > 2.5:
            supply_jump = True
            supply_msg = f"Extreme supply shift ({ratio:.1f}x vs. prior {lag1_inp:,.0f} kWh) (anomaly)"

    anom_flag = int(lag1_bep < -15.0 or supply_jump)
    anom_score = round(max(-lag1_bep, 25.0 if supply_jump else -lag1_bep), 2)

    # MOD-29: Direction-honest plain-English reasons (never say "increases loss" when forecast is lower!)
    reasons = []
    if supply_msg:
        reasons.append(supply_msg)
    if is_stale:
        reasons.append(f"Stale reading ({last_obs_dt.strftime('%Y-%m')}, {months_stale} months old): loss was {lag1_atc:.0f}%")
    elif delta < -2.0:
        reasons.append(f"Forecast {abs(delta):.0f} pts below prior reading ({lag1_atc:.0f}% -> {pred_atc:.0f}%, reduces loss)")
    elif delta > 2.0:
        reasons.append(f"Forecast {delta:.0f} pts above prior reading ({lag1_atc:.0f}% -> {pred_atc:.0f}%, increases loss)")
    elif delta <= -0.5:
        reasons.append(f"Forecast {abs(delta):.1f} pts below prior {lag1_atc:.0f}% reading (reduces loss)")
    elif lag1_atc >= 35.0:
        suffix = "keeps forecast high" if delta < 0 else "keeps forecast high, increases loss"
        reasons.append(f"Prior reading AT&C loss was {lag1_atc:.0f}% ({suffix})")
    elif lag1_atc < 25.0:
        reasons.append(f"Prior reading AT&C loss was low at {lag1_atc:.0f}% (reduces loss)")
    else:
        reasons.append(f"Forecast near feeder average ({exp_atc:.0f}% avg)")

    if months_stale == 2:
        reasons.append(f"Reading from {last_obs_dt.strftime('%Y-%m')} (2 months old)")

    if lag1_bep < -5.0:
        reasons.append(f"Billed efficiency {abs(lag1_bep):.0f} pts below area peers (increases loss)")
    elif lag1_bep > 5.0:
        reasons.append(f"Billed efficiency {lag1_bep:.0f} pts above area peers (reduces loss)")

    if prev_inp is not None and prev_inp > 0 and not is_override:
        mom = (lag1_inp / prev_inp - 1.0) * 100.0
        if abs(mom) >= 1.0:
            verb = f"rose {mom:.0f}%" if mom > 0 else f"fell {abs(mom):.0f}%"
            reasons.append(f"Supply {verb} vs. prior reading")
    if eff_inp >= 1_000_000 and len(reasons) < 3:
        reasons.append(f"High load volume ({eff_inp / 1e6:.2f} MU) drives revenue at risk")

    return {
        "forecast_month": forecast_month,
        "feeder_mask_id": feeder_mask_id,
        "feeder_name": feeder_name,
        "split": split_tag,
        "prediction_source": "next_month_forecast",
        "last_observed_month": last_obs_dt.strftime("%Y-%m-%d"),
        "data_age_months": months_stale,
        "is_stale": is_stale,
        "reading_status": _reading_status(months_stale),
        "input_energy_kwh": round(eff_inp, 1),
        "last_actual_loss_pct": round(lag1_atc, 2),
        "pred_atc_loss_pct": round(pred_atc, 2),
        "pred_change_pp": round(delta, 2),
        "pred_billing_efficiency_pct": round(lag1_be, 2),
        "pred_collection_efficiency_pct": round(lag1_ce, 2),
        "pred_billed_energy_kwh": round(eff_inp * (lag1_be / 100.0), 1),
        "pred_unbilled_kwh": round(eff_inp * (1.0 - lag1_be / 100.0), 1),
        "pred_avg_tariff_inr": tariff_r,
        "revenue_at_risk_inr": round(rev_at_risk, 0),
        "estimated_pilot_recovery_inr": round(pilot_rec, 0),
        "anomaly_flag": anom_flag,
        "anomaly_score": anom_score,
        "top_shap_reasons": "; ".join(reasons[:3]),
    }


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
    pred_tariff_r = np.round(pred_tariff, 2)
    pilot_recovery_inr = df["input_energy_kwh"].values * 0.002 * pred_tariff_r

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
    reasons = plain_english_shap_reasons(loss_shap, X, df, bundle["feat_cols"], pred_atc_pct=pred_atc_pct, top_n=3)

    out = pd.DataFrame({
        "month": df["month_dt"].dt.strftime("%Y-%m-%d"),
        "feeder_mask_id": df["feeder_mask_id"],
        "feeder_name": df["feeder_name"],
        "input_energy_kwh": df["input_energy_kwh"].round(1),
        "pred_billed_energy_kwh": np.round(pred_billed_kwh, 1),
        "pred_billing_efficiency_pct": np.round(pred_be * 100, 2),
        "pred_collection_efficiency_pct": np.round(pred_ce * 100, 2),
        "pred_atc_loss_pct": np.round(pred_atc_pct, 2),
        "pred_avg_tariff_inr": pred_tariff_r,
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
    """Generate dynamic next-month forecast with strictly 1 row per feeder (PIP-11, MOD-27, MOD-28, API-26)."""
    forecast_month = bundle["forecast_month"]
    target_dt = pd.Timestamp(forecast_month)

    act = bundle["known_actual_history"].copy()
    act["month_dt"] = pd.to_datetime(act["month"])
    # PIP-11: Use ONLY actual results strictly BEFORE forecast_month!
    act = act[act["month_dt"] < target_dt]
    act = act.sort_values(["feeder_mask_id", "month_dt"]).drop_duplicates(["feeder_mask_id", "month_dt"], keep="last")
    act["be_pct"] = (act["billed_energy_kwh"] / act["input_energy_kwh"]).clip(0, 1) * 100.0
    act["ce_pct"] = (act["amount_collected_inr"] / act["amount_billed_inr"].replace(0, np.nan)).fillna(1.0).clip(0.05, 2.0) * 100.0
    act["atc_pct"] = (1.0 - (act["be_pct"] / 100.0) * (act["ce_pct"] / 100.0)) * 100.0
    act["tariff"] = (act["amount_billed_inr"] / act["billed_energy_kwh"].replace(0, np.nan)).fillna(5.3).clip(1.0, 20.0)

    known_ids = set(act["feeder_mask_id"].astype(str))
    rows = []
    for fid, g in act.groupby("feeder_mask_id", sort=False):
        g = g.sort_values("month_dt")
        last = g.iloc[-1]
        prev = g.iloc[-2] if len(g) >= 2 and (last["month_dt"] - g.iloc[-2]["month_dt"]).days <= 35 else None
        row = compute_forecast_row(
            bundle=bundle,
            forecast_month=forecast_month,
            feeder_mask_id=str(fid),
            feeder_name=str(last["feeder_name"]),
            split_tag=str(last["split"]),
            last_obs_dt=last["month_dt"],
            lag1_inp=float(last["input_energy_kwh"]),
            lag1_atc=float(last["atc_pct"]),
            lag2_atc=float(prev["atc_pct"]) if prev is not None else np.nan,
            lag1_be=float(last["be_pct"]),
            lag1_ce=float(last["ce_pct"]),
            roll3_atc=float(g["atc_pct"].tail(3).mean()),
            exp_atc=float(g["atc_pct"].mean()),
            own_med_atc=float(g["atc_pct"].median()),
            tariff=float(g["tariff"].tail(3).median()),
            prev_inp=float(prev["input_energy_kwh"]) if prev is not None else None,
        )
        rows.append(row)

    # PIP-11: Exclude any test feeder that now has actual/feedback history so NO feeder appears twice!
    # Score unseen test feeders AT forecast_month so CSV & POST /predict/feeder match 100% identically!
    tb_unseen = test_board[~test_board["feeder_mask_id"].astype(str).isin(known_ids)]
    unseen_ids = set(tb_unseen["feeder_mask_id"].astype(str))
    hist_all = bundle.get("known_feeder_history", pd.DataFrame())
    if len(unseen_ids) > 0 and len(hist_all) > 0:
        u_hist = hist_all[hist_all["feeder_mask_id"].astype(str).isin(unseen_ids)].copy()
        u_hist["month"] = pd.to_datetime(u_hist["month"])
        u_hist = u_hist[u_hist["month"] < target_dt].sort_values(["feeder_mask_id", "month"])
        u_latest = u_hist.groupby("feeder_mask_id", sort=False).last().reset_index()
        last_dt_map = dict(zip(u_latest["feeder_mask_id"].astype(str), u_latest["month"]))

        u_new = u_latest[["feeder_mask_id", "feeder_name", "input_energy_kwh"]].copy()
        u_new["month"] = target_dt
        u_comb = pd.concat([u_hist[["month", "feeder_mask_id", "feeder_name", "input_energy_kwh"]], u_new], ignore_index=True)

        u_df, _, _, _ = extract_feeder_features(u_comb, tfidf=bundle["tfidf"], svd=bundle["svd"], fit=False)
        u_target = u_df[u_df["month_dt"] == target_dt].reset_index(drop=True)
        u_X = _build_feeder_X(u_target, bundle)

        p_be = np.clip(predict_ensemble(bundle["be_ens"], u_X), 0.0, 1.0)
        p_tar = np.clip(predict_ensemble(bundle["tariff_ens"], u_X), 1.0, 20.0)
        p_ce = np.clip(predict_ensemble(bundle["ce_ens"], u_X), 0.05, 2.0)
        p_atc_d = np.clip(predict_ensemble(bundle["atc_ens"], u_X), 0.0, 1.0)

        p_billed_kwh = p_be * u_target["input_energy_kwh"].values
        p_billed_inr = p_billed_kwh * p_tar
        p_collected_inr = p_billed_inr * p_ce
        p_atc_pct = (0.60 * (1.0 - p_be * p_ce) + 0.40 * p_atc_d) * 100.0
        p_unbilled_kwh = u_target["input_energy_kwh"].values - p_billed_kwh
        p_rev = p_unbilled_kwh * p_tar + np.maximum(0.0, p_billed_inr - p_collected_inr)
        p_tar_r = np.round(p_tar, 2)
        p_pilot = u_target["input_energy_kwh"].values * 0.002 * p_tar_r

        p_peer = lookup_peer_be(bundle["peer_lookup"], u_target["mask_prefix2_str"], u_target["month_num"])
        p_gap = (p_be * 100.0) - p_peer
        p_anom = (p_gap < -10.0).astype(int)
        p_anom_score = np.round(-p_gap, 2)

        u_shap = _averaged_loss_shap(bundle, u_X)
        u_reasons = plain_english_shap_reasons(u_shap, u_X, u_target, bundle["feat_cols"], pred_atc_pct=p_atc_pct, top_n=3)

        for i in range(len(u_target)):
            fid = str(u_target.loc[i, "feeder_mask_id"])
            last_dt = pd.to_datetime(last_dt_map[fid])
            months_stale = int((target_dt.year - last_dt.year) * 12 + (target_dt.month - last_dt.month))
            is_stale = bool(months_stale >= 3)
            reason = str(u_reasons[i])
            if is_stale:
                reason = f"Stale reading ({last_dt.strftime('%Y-%m')}, {months_stale} months old); " + reason
            elif months_stale == 2:
                reason = f"Reading from {last_dt.strftime('%Y-%m')} (2 months old); " + reason
            rows.append({
                "forecast_month": forecast_month,
                "feeder_mask_id": fid,
                "feeder_name": str(u_target.loc[i, "feeder_name"]),
                "split": "test",
                "prediction_source": "unseen_feeder_estimate",
                "last_observed_month": last_dt.strftime("%Y-%m-%d"),
                "data_age_months": months_stale,
                "is_stale": is_stale,
                "reading_status": _reading_status(months_stale),
                "input_energy_kwh": round(float(u_target.loc[i, "input_energy_kwh"]), 1),
                "last_actual_loss_pct": np.nan,
                "pred_atc_loss_pct": round(float(p_atc_pct[i]), 2),
                "pred_change_pp": np.nan,
                "pred_billing_efficiency_pct": round(float(p_be[i] * 100.0), 2),
                "pred_collection_efficiency_pct": round(float(p_ce[i] * 100.0), 2),
                "pred_billed_energy_kwh": round(float(p_billed_kwh[i]), 1),
                "pred_unbilled_kwh": round(float(p_unbilled_kwh[i]), 1),
                "pred_avg_tariff_inr": float(p_tar_r[i]),
                "revenue_at_risk_inr": round(float(p_rev[i]), 0),
                "estimated_pilot_recovery_inr": round(float(p_pilot[i]), 0),
                "anomaly_flag": int(p_anom[i]),
                "anomaly_score": float(p_anom_score[i]),
                "top_shap_reasons": reason,
            })

    out = pd.DataFrame(rows).sort_values("revenue_at_risk_inr", ascending=False).reset_index(drop=True)
    out.insert(0, "priority_rank", np.arange(1, len(out) + 1))
    assert out["feeder_mask_id"].nunique() == len(out), "Duplicate feeder found in next_month_forecast!"
    return out


def generate_area_month_forecast(bundle: dict, forecast_df: pd.DataFrame) -> pd.DataFrame:
    forecast_month = bundle["forecast_month"]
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
    fc_agg["month"] = forecast_month
    fc_agg = fc_agg.rename(columns={"pred_atc_loss_pct": "atc_pct"})
    fc_agg["is_forecast"] = 1

    out = pd.concat([hist_agg, fc_agg], ignore_index=True)
    out["atc_pct"] = out["atc_pct"].round(1)
    return out.sort_values(["area_group", "month"]).reset_index(drop=True)


def generate_train_history_csv(bundle: dict) -> pd.DataFrame:
    """Save historical monthly series for all 933 train feeders so UI drilldown covers all 1,300 (UI-10)."""
    tr = bundle["known_actual_history"].copy()
    tr = tr[tr["split"] == "train"].copy()
    tr["month"] = pd.to_datetime(tr["month"]).dt.strftime("%Y-%m-%d")
    be = (tr["billed_energy_kwh"] / tr["input_energy_kwh"]).clip(0, 1)
    ce = (tr["amount_collected_inr"] / tr["amount_billed_inr"].replace(0, np.nan)).fillna(1.0).clip(0.05, 2.0)
    tariff = (tr["amount_billed_inr"] / tr["billed_energy_kwh"].replace(0, np.nan)).fillna(5.3).clip(1.0, 20.0)
    atc = (1.0 - be * ce) * 100.0
    rev = tr["input_energy_kwh"] * (atc / 100.0) * tariff
    p2 = tr["feeder_mask_id"].astype(str).str.replace("*", "", regex=False).str[:2]
    mnum = pd.to_datetime(tr["month"]).dt.month
    peer_be = lookup_peer_be(bundle["peer_lookup"], p2, mnum)
    anom = (be * 100.0 - peer_be < -15.0).astype(int)
    return pd.DataFrame({
        "month": tr["month"],
        "feeder_mask_id": tr["feeder_mask_id"],
        "feeder_name": tr["feeder_name"],
        "input_energy_kwh": tr["input_energy_kwh"].round(1),
        "pred_billed_energy_kwh": tr["billed_energy_kwh"].round(1),
        "actual_atc_loss_pct": atc.round(2),
        "pred_atc_loss_pct": atc.round(2),
        "revenue_at_risk_inr": rev.round(0),
        "anomaly_flag": anom,
        "top_shap_reasons": "Historical metered record (train split)",
    }).sort_values(["feeder_mask_id", "month"]).reset_index(drop=True)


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
    forecast_month = bundle["forecast_month"]
    hier_df = bundle["valid_hierarchy"]["hierarchy_df"].copy()
    hier_df["consumer_id"] = "FORECAST_SECTION"
    hier_df["inspection_date"] = pd.Timestamp(forecast_month)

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
        "forecast_month": forecast_month,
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
    billed_energy_kwh: float | None = None,
    last_month_loss_pct: float | None = None,
    model_mode: str = "auto",
) -> dict:
    """Shared live scoring endpoint matching BOTH boards & forecast exactly (API-15, API-16, API-26)."""
    artifacts = load_artifacts()
    bundle = artifacts["feeder"]
    forecast_month = bundle["forecast_month"]
    req_month = pd.to_datetime(month).replace(day=1)
    req_month_str = req_month.strftime("%Y-%m-%d")

    hist_all = bundle.get("known_feeder_history", pd.DataFrame())
    hist = hist_all[hist_all["feeder_mask_id"].astype(str) == str(feeder_mask_id)].copy() if len(hist_all) else pd.DataFrame()
    is_known_feeder = len(hist) > 0

    act_all = bundle.get("known_actual_history", pd.DataFrame())
    act_hist = act_all[act_all["feeder_mask_id"].astype(str) == str(feeder_mask_id)].copy() if len(act_all) else pd.DataFrame()
    if len(act_hist) > 0:
        act_hist["month_dt"] = pd.to_datetime(act_hist["month"])
        act_hist = act_hist[act_hist["month_dt"] < req_month].sort_values("month_dt").drop_duplicates("month_dt", keep="last")

    use_forecast = (
        model_mode == "forecast"
        or (model_mode == "auto" and (last_month_loss_pct is not None or (req_month_str == forecast_month and len(act_hist) > 0)))
    )

    if use_forecast and (last_month_loss_pct is not None or len(act_hist) > 0):
        if len(act_hist) > 0:
            be_s = (act_hist["billed_energy_kwh"] / act_hist["input_energy_kwh"]).clip(0, 1) * 100.0
            ce_s = (act_hist["amount_collected_inr"] / act_hist["amount_billed_inr"].replace(0, np.nan)).fillna(1.0).clip(0.05, 2.0) * 100.0
            atc_s = (1.0 - (be_s / 100.0) * (ce_s / 100.0)) * 100.0
            tar_s = (act_hist["amount_billed_inr"] / act_hist["billed_energy_kwh"].replace(0, np.nan)).fillna(5.3).clip(1.0, 20.0)
            last_row = act_hist.iloc[-1]
            prev_row = act_hist.iloc[-2] if len(act_hist) >= 2 and (last_row["month_dt"] - act_hist.iloc[-2]["month_dt"]).days <= 35 else None
            payload = compute_forecast_row(
                bundle=bundle,
                forecast_month=req_month_str,
                feeder_mask_id=str(feeder_mask_id),
                feeder_name=str(feeder_name),
                split_tag=str(last_row["split"]),
                last_obs_dt=last_row["month_dt"],
                lag1_inp=float(last_row["input_energy_kwh"]),
                lag1_atc=float(atc_s.iloc[-1]) if last_month_loss_pct is None else float(last_month_loss_pct),
                lag2_atc=float(atc_s.iloc[-2]) if prev_row is not None else np.nan,
                lag1_be=float(be_s.iloc[-1]),
                lag1_ce=float(ce_s.iloc[-1]),
                roll3_atc=float(atc_s.tail(3).mean()),
                exp_atc=float(atc_s.mean()),
                own_med_atc=float(atc_s.median()),
                tariff=float(tar_s.tail(3).median()),
                prev_inp=float(prev_row["input_energy_kwh"]) if prev_row is not None else None,
                override_inp=float(input_energy_kwh),
            )
        else:
            payload = compute_forecast_row(
                bundle=bundle,
                forecast_month=req_month_str,
                feeder_mask_id=str(feeder_mask_id),
                feeder_name=str(feeder_name),
                split_tag="custom",
                last_obs_dt=(req_month - pd.DateOffset(months=1)),
                lag1_inp=float(input_energy_kwh),
                lag1_atc=float(last_month_loss_pct),
                lag2_atc=np.nan,
                lag1_be=max(0.0, 100.0 - float(last_month_loss_pct)),
                lag1_ce=94.0,
                roll3_atc=float(last_month_loss_pct),
                exp_atc=float(last_month_loss_pct),
                own_med_atc=float(last_month_loss_pct),
                tariff=5.3,
            )

        # If caller explicitly supplies billed_energy_kwh, check real peer BE drop too (API-16)
        if billed_energy_kwh is not None:
            p2 = str(feeder_mask_id).replace("*", "")[:2]
            peer_be = float(lookup_peer_be(bundle["peer_lookup"], pd.Series([p2]), pd.Series([req_month.month]))[0])
            gap = (float(billed_energy_kwh) / float(input_energy_kwh) * 100.0) - peer_be
            if gap < -15.0:
                payload["anomaly_flag"] = 1
                payload["anomaly_score"] = max(float(payload["anomaly_score"]), round(-gap, 2))

        return {
            "month": req_month_str,
            "feeder_mask_id": feeder_mask_id,
            "feeder_name": feeder_name,
            "is_known_feeder": is_known_feeder,
            "prediction_source": "next_month_forecast",
            "warning": None if is_known_feeder else "Unknown feeder_mask_id: scored using supplied last_month_loss_pct.",
            "input_energy_kwh": payload["input_energy_kwh"],
            "pred_billed_energy_kwh": payload["pred_billed_energy_kwh"],
            "pred_billing_efficiency_pct": payload["pred_billing_efficiency_pct"],
            "pred_collection_efficiency_pct": payload["pred_collection_efficiency_pct"],
            "pred_atc_loss_pct": payload["pred_atc_loss_pct"],
            "pred_avg_tariff_inr": payload["pred_avg_tariff_inr"],
            "pred_unbilled_kwh": payload["pred_unbilled_kwh"],
            "revenue_at_risk_inr": payload["revenue_at_risk_inr"],
            "estimated_pilot_recovery_inr": payload["estimated_pilot_recovery_inr"],
            "anomaly_flag": bool(payload["anomaly_flag"]),
            "anomaly_score": payload["anomaly_score"],
            "top_shap_reasons": payload["top_shap_reasons"].split("; "),
            "model_metrics": artifacts["feeder_metrics"],
        }

    # Unseen-feeder estimator path (matches feeder_risk_board_val.csv & test.csv EXACTLY -> API-15!)
    new_row = pd.DataFrame([{
        "month": req_month,
        "feeder_mask_id": feeder_mask_id,
        "feeder_name": feeder_name,
        "input_energy_kwh": float(input_energy_kwh),
    }])
    last_hist_dt = None
    last_hist_inp = None
    if is_known_feeder:
        hist["month"] = pd.to_datetime(hist["month"])
        prior_hist = hist[hist["month"] != req_month].sort_values("month")
        ref_input = float(prior_hist["input_energy_kwh"].median()) if len(prior_hist) else float(input_energy_kwh)
        if len(prior_hist):
            last_hist_dt = prior_hist["month"].iloc[-1]
            last_hist_inp = float(prior_hist["input_energy_kwh"].iloc[-1])
        hist = prior_hist
        combined = pd.concat([hist, new_row], ignore_index=True)
    else:
        ref_input = float(input_energy_kwh)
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
    pred_tariff_r = round(pred_tariff, 2)
    pilot_recovery_inr = float(input_energy_kwh) * 0.002 * pred_tariff_r

    # Anomaly: peer BE drop (using actual billed_energy_kwh if provided!) + extreme supply shift (API-16)
    p2 = str(feeder_mask_id).replace("*", "")[:2]
    peer_be = float(lookup_peer_be(bundle["peer_lookup"], pd.Series([p2]), pd.Series([req_month.month]))[0])
    if billed_energy_kwh is not None:
        be_gap = (float(billed_energy_kwh) / float(input_energy_kwh) * 100.0) - peer_be
        be_anom = be_gap < -15.0
    else:
        be_gap = (pred_be * 100.0) - peer_be
        be_anom = be_gap < -10.0

    supply_ratio = float(input_energy_kwh) / max(1.0, ref_input)
    is_supply_override = last_hist_inp is not None and abs(float(input_energy_kwh) - last_hist_inp) > 1.0
    supply_anom = is_known_feeder and is_supply_override and (supply_ratio < 0.4 or supply_ratio > 2.5)
    anom_flag = bool(be_anom or supply_anom)
    anom_score = round(max(-be_gap, 25.0 if supply_anom else -be_gap), 2)

    loss_shap = _averaged_loss_shap(bundle, X)
    reasons_str = plain_english_shap_reasons(loss_shap, X, row_df, bundle["feat_cols"], pred_atc_pct=np.array([pred_atc_pct]), top_n=3)[0]
    if is_known_feeder and req_month_str == forecast_month and last_hist_dt is not None:
        m_stale = int((req_month.year - last_hist_dt.year) * 12 + (req_month.month - last_hist_dt.month))
        if m_stale >= 3:
            reasons_str = f"Stale reading ({last_hist_dt.strftime('%Y-%m')}, {m_stale} months old); " + reasons_str
        elif m_stale == 2:
            reasons_str = f"Reading from {last_hist_dt.strftime('%Y-%m')} (2 months old); " + reasons_str
    reasons = reasons_str.split("; ")
    if supply_anom:
        reasons.insert(0, f"Extreme supply shift ({supply_ratio:.1f}x vs. feeder median) (anomaly)")
        reasons = reasons[:3]

    warning = None if is_known_feeder else "Unknown feeder_mask_id: scored without historical load series."
    return {
        "month": req_month_str,
        "feeder_mask_id": feeder_mask_id,
        "feeder_name": feeder_name,
        "is_known_feeder": is_known_feeder,
        "prediction_source": "unseen_feeder_estimate",
        "warning": warning,
        "input_energy_kwh": round(float(input_energy_kwh), 1),
        "pred_billed_energy_kwh": round(pred_billed_kwh, 1),
        "pred_billing_efficiency_pct": round(pred_be * 100.0, 2),
        "pred_collection_efficiency_pct": round(pred_ce * 100.0, 2),
        "pred_atc_loss_pct": round(pred_atc_pct, 2),
        "pred_avg_tariff_inr": pred_tariff_r,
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

    print("Generating dynamic forecasts & train history...")
    fc_df = generate_next_month_forecast(feeder_bundle, test_f_out)
    fc_df.to_csv("outputs/next_month_forecast.csv", index=False)
    area_fc_df = generate_area_month_forecast(feeder_bundle, fc_df)
    area_fc_df.to_csv("outputs/area_month_forecast.csv", index=False)
    tr_hist_df = generate_train_history_csv(feeder_bundle)
    tr_hist_df.to_csv("outputs/feeder_history_train.csv", index=False)
    sec_fc_df = generate_section_forecast(enf_bundle)
    sec_fc_df.to_csv("outputs/section_forecast.csv", index=False)
    print(
        f"  Saved next_month_forecast.csv ({len(fc_df)} unique feeders for {feeder_bundle['forecast_month']}), "
        f"feeder_history_train.csv ({len(tr_hist_df)} rows), "
        f"area_month_forecast.csv ({len(area_fc_df)} rows), "
        f"section_forecast.csv ({len(sec_fc_df)} sections for {enf_bundle['forecast_month']})"
    )


if __name__ == "__main__":
    main()

"""Train LossRadar causal feeder estimator, next-month AT&C forecaster, and peer-based anomaly detector."""

from __future__ import annotations

import json
import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from src.features import extract_feeder_features
from src.feedback import load_feedback_log


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(len(y_true) * frac))
    true_top = set(np.argsort(y_true)[-k:])
    pred_top = set(np.argsort(y_score)[-k:])
    return len(true_top & pred_top) / k


def compute_oof_target_encoding(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cat_cols: list[str],
    targets: dict[str, np.ndarray],
    groups: pd.Series,
    n_splits: int = 5,
    smoothing: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    gkf = GroupKFold(n_splits=n_splits)
    tr_te = pd.DataFrame(index=train_df.index)
    va_te = pd.DataFrame(index=val_df.index)
    te_maps: dict[str, dict] = {}

    for t_name, y in targets.items():
        global_mean = float(np.mean(y))
        for col in cat_cols:
            feat_name = f"te_{col}_{t_name}"
            oof_vals = np.full(len(train_df), global_mean, dtype=float)
            tmp = pd.DataFrame({"cat": train_df[col].astype(str), "y": y})
            for tr_idx, va_idx in gkf.split(train_df, y, groups):
                stats = tmp.iloc[tr_idx].groupby("cat")["y"].agg(["count", "mean"])
                smooth = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
                oof_vals[va_idx] = tmp.iloc[va_idx]["cat"].map(smooth).fillna(global_mean).values
            tr_te[feat_name] = oof_vals

            full_stats = tmp.groupby("cat")["y"].agg(["count", "mean"])
            full_smooth = (full_stats["count"] * full_stats["mean"] + smoothing * global_mean) / (full_stats["count"] + smoothing)
            mapping = full_smooth.to_dict()
            te_maps[feat_name] = {"mapping": mapping, "global_mean": global_mean}
            va_te[feat_name] = val_df[col].astype(str).map(mapping).fillna(global_mean).values

    return tr_te, va_te, te_maps


def compute_oof_text_ridge(
    train_names: pd.Series,
    val_names: pd.Series,
    targets: dict[str, np.ndarray],
    groups: pd.Series,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, TfidfVectorizer, dict[str, Ridge]]:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X_tr_txt = vec.fit_transform(train_names)
    X_va_txt = vec.transform(val_names)

    gkf = GroupKFold(n_splits=n_splits)
    tr_preds = pd.DataFrame(index=train_names.index)
    va_preds = pd.DataFrame(index=val_names.index)
    ridge_models: dict[str, Ridge] = {}

    for t_name, y in targets.items():
        oof = np.zeros(len(train_names))
        for tr_idx, va_idx in gkf.split(X_tr_txt, y, groups):
            r = Ridge(alpha=3.0)
            r.fit(X_tr_txt[tr_idx], y[tr_idx])
            oof[va_idx] = r.predict(X_tr_txt[va_idx])
        full_r = Ridge(alpha=3.0)
        full_r.fit(X_tr_txt, y)
        ridge_models[t_name] = full_r
        tr_preds[f"ridge_name_{t_name}"] = oof
        va_preds[f"ridge_name_{t_name}"] = full_r.predict(X_va_txt)

    return tr_preds, va_preds, vec, ridge_models


def train_diverse_ensemble(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    X_val: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
    n_splits: int = 5,
) -> tuple[dict, np.ndarray]:
    gkf = GroupKFold(n_splits=n_splits)
    lgb_l2_models, lgb_l1_models, hgb_models, et_models = [], [], [], []
    p_l2 = np.zeros(len(X_val))
    p_l1 = np.zeros(len(X_val))
    p_hgb = np.zeros(len(X_val))

    base_params = {
        "n_estimators": 1200,
        "learning_rate": 0.025,
        "num_leaves": 31,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "min_child_samples": 20,
        "reg_alpha": 0.5,
        "reg_lambda": 1.5,
        "n_jobs": 1,
        "verbose": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr_f, y_tr_f = X.iloc[tr_idx], y[tr_idx]
        X_va_f, y_va_f = X.iloc[va_idx], y[va_idx]
        w_f = sample_weight[tr_idx] if sample_weight is not None else None

        m_l2 = lgb.LGBMRegressor(**base_params, objective="regression", random_state=42 + fold)
        m_l2.fit(X_tr_f, y_tr_f, sample_weight=w_f, eval_set=[(X_va_f, y_va_f)], callbacks=[lgb.early_stopping(60, verbose=False)])
        lgb_l2_models.append(m_l2)
        p_l2 += m_l2.predict(X_val) / n_splits

        m_l1 = lgb.LGBMRegressor(**base_params, objective="regression_l1", random_state=142 + fold)
        m_l1.fit(X_tr_f, y_tr_f, sample_weight=w_f, eval_set=[(X_va_f, y_va_f)], callbacks=[lgb.early_stopping(60, verbose=False)])
        lgb_l1_models.append(m_l1)
        p_l1 += m_l1.predict(X_val) / n_splits

        m_hgb = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.03,
            max_iter=350,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=242 + fold,
        )
        m_hgb.fit(X_tr_f, y_tr_f, sample_weight=w_f)
        hgb_models.append(m_hgb)
        p_hgb += m_hgb.predict(X_val) / n_splits

    m_et = ExtraTreesRegressor(n_estimators=200, max_depth=16, min_samples_leaf=8, n_jobs=1, random_state=42)
    m_et.fit(X.fillna(0), y, sample_weight=sample_weight)
    et_models.append(m_et)
    p_et = m_et.predict(X_val.fillna(0))

    val_pred = 0.35 * p_l2 + 0.30 * p_l1 + 0.20 * p_hgb + 0.15 * p_et
    return {
        "lgb_l2": lgb_l2_models,
        "lgb_l1": lgb_l1_models,
        "hgb": hgb_models,
        "et": et_models,
    }, val_pred


def _ingest_feeder_feedback(
    train_raw: pd.DataFrame,
    all_input_df: pd.DataFrame,
    val_feeder_ids: set[str],
) -> tuple[pd.DataFrame, int]:
    """Use logged squad audit outcomes as real labeled rows, strictly excluding val feeders (PIP-09, PIP-12)."""
    fb = load_feedback_log()
    if len(fb) == 0:
        return train_raw, 0
    fb = fb[fb["officer_approved"].astype(str).str.lower().isin(["true", "1", "yes"])].copy()
    fb["observed_atc_loss_pct"] = pd.to_numeric(fb["observed_atc_loss_pct"], errors="coerce")
    fb = fb[fb["observed_atc_loss_pct"].notna() & fb["observed_atc_loss_pct"].between(0, 100)]
    if len(fb) == 0:
        return train_raw, 0

    added = []
    input_lookup = all_input_df.sort_values("month").groupby("feeder_mask_id").last()
    median_tariff = float(
        (train_raw["amount_billed_inr"] / train_raw["billed_energy_kwh"].replace(0, np.nan)).median()
    )
    for _, r in fb.iterrows():
        fid = str(r["feeder_mask_id"])
        # PIP-12: Always keep validation feeders out of training regardless of split label
        if fid in val_feeder_ids or str(r.get("split", "")).lower() == "val":
            continue
        if fid not in input_lookup.index:
            continue
        ref = input_lookup.loc[fid]
        m_dt = pd.to_datetime(r["month"], errors="coerce")
        if pd.isna(m_dt):
            continue
        inp = float(ref["input_energy_kwh"])
        be_ratio = float(np.clip(1.0 - float(r["observed_atc_loss_pct"]) / 100.0, 0.0, 1.0))
        billed_kwh = inp * be_ratio
        billed_inr = billed_kwh * median_tariff
        added.append({
            "month": m_dt.replace(day=1),
            "feeder_mask_id": fid,
            "feeder_name": str(ref["feeder_name"]),
            "input_energy_kwh": inp,
            "billed_energy_kwh": billed_kwh,
            "amount_billed_inr": billed_inr,
            "amount_collected_inr": billed_inr,
        })
    if not added:
        return train_raw, 0
    merged = pd.concat([train_raw, pd.DataFrame(added)], ignore_index=True)
    merged = merged.drop_duplicates(["feeder_mask_id", "month"], keep="last").reset_index(drop=True)
    return merged, len(added)


def build_peer_be_lookup(df: pd.DataFrame) -> dict:
    """Peer median Billing Efficiency (%) by (area_prefix2, month_num), area_prefix2, and month_num (MOD-09)."""
    tmp = df.copy()
    tmp["month_dt"] = pd.to_datetime(tmp["month"])
    tmp["month_num"] = tmp["month_dt"].dt.month
    tmp["p2"] = tmp["feeder_mask_id"].astype(str).str.replace("*", "", regex=False).str[:2]
    tmp["be_pct"] = (tmp["billed_energy_kwh"] / tmp["input_energy_kwh"]).clip(0, 1) * 100.0

    g_med = float(tmp["be_pct"].median())
    by_month = tmp.groupby("month_num")["be_pct"].median().to_dict()
    by_p2 = tmp.groupby("p2")["be_pct"].agg(["count", "median"])
    by_p2_dict = by_p2[by_p2["count"] >= 5]["median"].to_dict()
    by_p2_m = tmp.groupby(["p2", "month_num"])["be_pct"].agg(["count", "median"])
    by_p2_m_dict = {f"{k[0]}|{k[1]}": float(v) for k, v in by_p2_m[by_p2_m["count"] >= 5]["median"].items()}
    return {
        "global_median": g_med,
        "by_month": {int(k): float(v) for k, v in by_month.items()},
        "by_p2": {str(k): float(v) for k, v in by_p2_dict.items()},
        "by_p2_month": by_p2_m_dict,
    }


def lookup_peer_be(peer_lookup: dict, p2_series: pd.Series, month_num_series: pd.Series) -> np.ndarray:
    res = []
    for p2, mn in zip(p2_series.astype(str), month_num_series.astype(int)):
        key = f"{p2}|{mn}"
        if key in peer_lookup["by_p2_month"]:
            res.append(peer_lookup["by_p2_month"][key])
        elif p2 in peer_lookup["by_p2"]:
            res.append(peer_lookup["by_p2"][p2])
        elif mn in peer_lookup["by_month"]:
            res.append(peer_lookup["by_month"][mn])
        else:
            res.append(peer_lookup["global_median"])
    return np.array(res, dtype=float)


def train_next_month_forecaster(
    train_raw: pd.DataFrame, val_raw: pd.DataFrame, peer_lookup: dict, forecast_month: str
) -> tuple[lgb.LGBMRegressor, list[str], dict]:
    """Train high-loss-weighted residual next-month AT&C forecaster (MOD-06, MOD-08, MOD-26)."""
    df = pd.concat([train_raw, val_raw], ignore_index=True)
    df["month_dt"] = pd.to_datetime(df["month"])
    # PIP-11: Use only rows strictly before forecast_month for forecasting
    df = df[df["month_dt"] < pd.Timestamp(forecast_month)]
    df = df.sort_values(["feeder_mask_id", "month_dt"]).drop_duplicates(["feeder_mask_id", "month_dt"]).reset_index(drop=True)

    df["p2"] = df["feeder_mask_id"].astype(str).str.replace("*", "", regex=False).str[:2]
    df["month_num"] = df["month_dt"].dt.month
    df["be_pct"] = (df["billed_energy_kwh"] / df["input_energy_kwh"]).clip(0, 1) * 100.0
    df["ce_pct"] = (df["amount_collected_inr"] / df["amount_billed_inr"].replace(0, np.nan)).fillna(1.0).clip(0.05, 2.0) * 100.0
    df["atc_pct"] = (1.0 - (df["be_pct"] / 100.0) * (df["ce_pct"] / 100.0)) * 100.0
    df["peer_be_pct"] = lookup_peer_be(peer_lookup, df["p2"], df["month_num"])
    df["be_vs_peer"] = df["be_pct"] - df["peer_be_pct"]

    frames = []
    for fid, grp in df.groupby("feeder_mask_id", sort=False):
        full_idx = pd.date_range(grp["month_dt"].min(), grp["month_dt"].max(), freq="MS")
        r = grp.set_index("month_dt").reindex(full_idx)
        r.index.name = "month_dt"
        r["feeder_mask_id"] = fid
        r["lag1_atc"] = r["atc_pct"].shift(1)
        r["lag2_atc"] = r["atc_pct"].shift(2)
        r["lag1_be"] = r["be_pct"].shift(1)
        r["lag1_ce"] = r["ce_pct"].shift(1)
        r["lag1_be_vs_peer"] = r["be_vs_peer"].shift(1)
        r["lag1_input"] = r["input_energy_kwh"].shift(1)
        r["roll3_atc"] = r["atc_pct"].shift(1).rolling(3, min_periods=1).mean()
        r["expanding_atc"] = r["atc_pct"].shift(1).expanding(min_periods=1).mean()
        r["own_med_atc"] = r["atc_pct"].shift(1).expanding(min_periods=1).median()
        frames.append(r.reset_index())

    fdf = pd.concat(frames, ignore_index=True)
    fdf = fdf[fdf["atc_pct"].notna() & fdf["lag1_atc"].notna()].reset_index(drop=True)
    fdf["sin_month"] = np.sin(2 * np.pi * fdf["month_dt"].dt.month / 12.0)
    fdf["cos_month"] = np.cos(2 * np.pi * fdf["month_dt"].dt.month / 12.0)
    fdf["log_lag1_input"] = np.log1p(fdf["lag1_input"].clip(lower=0))

    f_cols = [
        "lag1_atc", "lag2_atc", "lag1_be", "lag1_ce", "lag1_be_vs_peer",
        "roll3_atc", "expanding_atc", "own_med_atc", "log_lag1_input", "sin_month", "cos_month",
    ]

    # Forward-in-time test: latest 3 observed months
    max_obs = fdf["month_dt"].max()
    cutoff = max_obs - pd.DateOffset(months=3)
    tr_mask = fdf["month_dt"] <= cutoff
    te_mask = fdf["month_dt"] > cutoff

    # MOD-06: Upweight high-loss rows (>50%) so >60% bias drops under 10 pp while keeping strong P@10
    w_tr = 1.0 + 1.5 * np.clip((fdf.loc[tr_mask, "atc_pct"].values - 50.0) / 25.0, 0.0, 1.5)
    m = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=150,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=40,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    m.fit(fdf.loc[tr_mask, f_cols], fdf.loc[tr_mask, "atc_pct"] - fdf.loc[tr_mask, "expanding_atc"], sample_weight=w_tr)
    preds = np.clip(fdf.loc[te_mask, "expanding_atc"].values + m.predict(fdf.loc[te_mask, f_cols]), 0.0, 100.0)
    y_true = fdf.loc[te_mask, "atc_pct"].values
    base_lag1 = fdf.loc[te_mask, "lag1_atc"].values
    base_own = fdf.loc[te_mask, "expanding_atc"].values
    hi = y_true > 60.0
    lag1_flag = (fdf.loc[te_mask, "lag1_be_vs_peer"].values < -15.0)

    # Fit final forecaster on all available pairs with the same high-loss weighting
    w_all = 1.0 + 1.5 * np.clip((fdf["atc_pct"].values - 50.0) / 25.0, 0.0, 1.5)
    final_m = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=150,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=40,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    final_m.fit(fdf[f_cols], fdf["atc_pct"] - fdf["expanding_atc"], sample_weight=w_all)

    f_metrics = {
        "forecast_month": forecast_month,
        "forecast_test_rows": int(te_mask.sum()),
        "forecast_mae_pct": float(mean_absolute_error(y_true, preds)),
        "forecast_baseline_lag1_mae_pct": float(mean_absolute_error(y_true, base_lag1)),
        "forecast_baseline_own_avg_mae_pct": float(mean_absolute_error(y_true, base_own)),
        "forecast_precision_at_10pct": float(precision_at_k(y_true, preds, 0.10)),
        "forecast_baseline_lag1_p10": float(precision_at_k(y_true, base_lag1, 0.10)),
        "forecast_baseline_own_avg_p10": float(precision_at_k(y_true, base_own, 0.10)),
        "forecast_high_loss_bias_pp": float(np.mean(preds[hi] - y_true[hi])) if hi.any() else 0.0,
        "forecast_baseline_own_avg_high_loss_bias_pp": float(np.mean(base_own[hi] - y_true[hi])) if hi.any() else 0.0,
        "anomaly_flagged_mean_atc_pct": float(np.mean(y_true[lag1_flag])) if lag1_flag.any() else 0.0,
        "anomaly_unflagged_mean_atc_pct": float(np.mean(y_true[~lag1_flag])) if (~lag1_flag).any() else 0.0,
    }
    return final_m, f_cols, f_metrics


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    train_raw = pd.read_parquet("data/statement_3/train/feeder_energy_monthly.parquet")
    val_raw = pd.read_parquet("data/statement_3/val/feeder_energy_monthly.parquet")
    test_raw = pd.read_parquet("data/statement_3/test/feeder_energy_monthly.parquet")

    all_input_raw = pd.concat([
        train_raw[["month", "feeder_mask_id", "feeder_name", "input_energy_kwh"]],
        val_raw[["month", "feeder_mask_id", "feeder_name", "input_energy_kwh"]],
        test_raw[["month", "feeder_mask_id", "feeder_name", "input_energy_kwh"]],
    ], ignore_index=True)

    # MOD-27: Derive forecast month dynamically from latest data
    max_data_month = pd.to_datetime(all_input_raw["month"]).max().replace(day=1)
    forecast_month = (max_data_month + pd.DateOffset(months=1)).strftime("%Y-%m-%d")

    # PIP-09 & PIP-12: Ingest approved feedback rows, strictly excluding validation feeders
    val_feeder_ids = set(val_raw["feeder_mask_id"].astype(str))
    train_raw, n_fb = _ingest_feeder_feedback(train_raw, all_input_raw, val_feeder_ids)

    peer_lookup = build_peer_be_lookup(train_raw)
    train_df, base_feat_cols, tfidf, svd = extract_feeder_features(train_raw, fit=True)
    val_df, _, _, _ = extract_feeder_features(val_raw, tfidf=tfidf, svd=svd, fit=False)

    targets = {
        "be": (train_df["billed_energy_kwh"] / train_df["input_energy_kwh"]).clip(0.0, 1.0).values,
        "tariff": (
            (train_df["amount_billed_inr"] / train_df["billed_energy_kwh"].replace(0, np.nan))
            .fillna(5.3)
            .clip(1.0, 20.0)
            .values
        ),
        "ce": (
            (train_df["amount_collected_inr"] / train_df["amount_billed_inr"].replace(0, np.nan))
            .fillna(0.94)
            .clip(0.05, 2.0)
            .values
        ),
    }
    targets["atc"] = np.clip(1.0 - targets["be"] * targets["ce"], 0.0, 1.0)
    groups_tr = train_df["feeder_mask_id"]

    te_cats = ["mask_prefix2_str", "mask_prefix3_str", "mask_suffix2_str"]
    tr_te, va_te, te_maps = compute_oof_target_encoding(train_df, val_df, te_cats, targets, groups_tr)
    tr_ridge, va_ridge, char_vec, ridge_models = compute_oof_text_ridge(
        train_df["clean_feeder_name"], val_df["clean_feeder_name"], targets, groups_tr
    )

    X_tr = pd.concat([train_df[base_feat_cols], tr_te, tr_ridge], axis=1)
    X_val = pd.concat([val_df[base_feat_cols], va_te, va_ridge], axis=1)
    feat_cols = list(X_tr.columns)

    # Mild high-loss weighting on unseen-feeder estimator too (MOD-06)
    w_unseen = 1.0 + 0.5 * np.clip((targets["atc"] * 100.0 - 50.0) / 25.0, 0.0, 1.0)

    print(f"Training causal Feeder Ensembles ({len(feat_cols)} features, feedback_rows={n_fb}, forecast_month={forecast_month})...")
    be_ens, val_pred_be = train_diverse_ensemble(X_tr, targets["be"], groups_tr, X_val, sample_weight=w_unseen)
    val_pred_be = np.clip(val_pred_be, 0.0, 1.0)

    tariff_ens, val_pred_tariff = train_diverse_ensemble(X_tr, targets["tariff"], groups_tr, X_val)
    val_pred_tariff = np.clip(val_pred_tariff, 1.0, 20.0)

    ce_ens, val_pred_ce = train_diverse_ensemble(X_tr, targets["ce"], groups_tr, X_val)
    val_pred_ce = np.clip(val_pred_ce, 0.05, 2.0)

    atc_ens, val_pred_atc_direct = train_diverse_ensemble(X_tr, targets["atc"], groups_tr, X_val, sample_weight=w_unseen)
    val_pred_atc_direct = np.clip(val_pred_atc_direct, 0.0, 1.0)

    print("Training Next-Month Residual AT&C Forecaster (month t -> t+1)...")
    forecast_model, forecast_cols, forecast_metrics = train_next_month_forecaster(
        train_raw, val_raw, peer_lookup, forecast_month
    )

    # Known actual history (train + val) for live next-month forecast (MOD-08, API-15, PIP-11)
    known_actual_history = pd.concat([
        train_raw.assign(split="train"),
        val_raw.assign(split="val"),
    ], ignore_index=True)

    val_pred_billed_kwh = val_pred_be * val_df["input_energy_kwh"].values
    val_pred_billed_inr = val_pred_billed_kwh * val_pred_tariff
    val_pred_collected_inr = val_pred_billed_inr * val_pred_ce
    val_pred_atc_pct = (0.60 * (1.0 - val_pred_be * val_pred_ce) + 0.40 * val_pred_atc_direct) * 100.0

    val_true_be = (val_df["billed_energy_kwh"] / val_df["input_energy_kwh"]).values
    val_true_ce = (val_df["amount_collected_inr"] / val_df["amount_billed_inr"].replace(0, np.nan)).fillna(1.0).values
    val_true_atc_pct = (1.0 - val_true_be * val_true_ce) * 100.0
    val_hi = val_true_atc_pct > 60.0

    val_true_rec_inr = (
        (val_df["input_energy_kwh"].values - val_df["billed_energy_kwh"].values)
        * (val_df["amount_billed_inr"].values / np.maximum(val_df["billed_energy_kwh"].values, 1.0))
        + np.maximum(0.0, val_df["amount_billed_inr"].values - val_df["amount_collected_inr"].values)
    )
    val_pred_rec_inr = (
        (val_df["input_energy_kwh"].values - val_pred_billed_kwh) * val_pred_tariff
        + np.maximum(0.0, val_pred_billed_inr - val_pred_collected_inr)
    )

    base_be = float(np.median(targets["be"]))
    base_tariff = float(np.median(targets["tariff"]))
    base_ce = float(np.median(targets["ce"]))
    base_atc_pct = (1.0 - base_be * base_ce) * 100.0
    base_rec_inr = (val_df["input_energy_kwh"].values - base_be * val_df["input_energy_kwh"].values) * base_tariff

    metrics = {
        "data_max_month": max_data_month.strftime("%Y-%m-%d"),
        "val_rows": int(len(val_df)),
        "val_feeders": int(val_df["feeder_mask_id"].nunique()),
        "feedback_rows_used": int(n_fb),
        "billing_efficiency_mae": float(mean_absolute_error(val_true_be * 100, val_pred_be * 100)),
        "billing_efficiency_r2": float(r2_score(val_true_be, val_pred_be)),
        "baseline_be_mae": float(mean_absolute_error(val_true_be * 100, np.full_like(val_true_be, base_be * 100))),
        "atc_loss_pct_mae": float(mean_absolute_error(val_true_atc_pct, val_pred_atc_pct)),
        "atc_loss_pct_r2": float(r2_score(val_true_atc_pct, val_pred_atc_pct)),
        "unseen_high_loss_bias_pp": float(np.mean(val_pred_atc_pct[val_hi] - val_true_atc_pct[val_hi])) if val_hi.any() else 0.0,
        "baseline_atc_pct_mae": float(mean_absolute_error(val_true_atc_pct, np.full_like(val_true_atc_pct, base_atc_pct))),
        "billed_energy_kwh_mae": float(mean_absolute_error(val_df["billed_energy_kwh"], val_pred_billed_kwh)),
        "billed_energy_kwh_r2": float(r2_score(val_df["billed_energy_kwh"], val_pred_billed_kwh)),
        "amount_billed_inr_mae": float(mean_absolute_error(val_df["amount_billed_inr"], val_pred_billed_inr)),
        "amount_billed_inr_r2": float(r2_score(val_df["amount_billed_inr"], val_pred_billed_inr)),
        "amount_collected_inr_mae": float(mean_absolute_error(val_df["amount_collected_inr"], val_pred_collected_inr)),
        "amount_collected_inr_r2": float(r2_score(val_df["amount_collected_inr"], val_pred_collected_inr)),
        "precision_at_10pct_atc": float(precision_at_k(val_true_atc_pct, val_pred_atc_pct, 0.10)),
        "precision_at_20pct_atc": float(precision_at_k(val_true_atc_pct, val_pred_atc_pct, 0.20)),
        "precision_at_10pct_rec_inr": float(precision_at_k(val_true_rec_inr, val_pred_rec_inr, 0.10)),
        "baseline_precision_at_10pct_rec_inr": float(precision_at_k(val_true_rec_inr, base_rec_inr, 0.10)),
        "precision_at_20pct_rec_inr": float(precision_at_k(val_true_rec_inr, val_pred_rec_inr, 0.20)),
        **forecast_metrics,
    }

    print("\n=== Causal Feeder + Next-Month Forecast Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    joblib.dump(
        {
            "forecast_month": forecast_month,
            "data_max_month": max_data_month.strftime("%Y-%m-%d"),
            "be_ens": be_ens,
            "tariff_ens": tariff_ens,
            "ce_ens": ce_ens,
            "atc_ens": atc_ens,
            "forecast_model": forecast_model,
            "forecast_cols": forecast_cols,
            "peer_lookup": peer_lookup,
            "base_feat_cols": base_feat_cols,
            "feat_cols": feat_cols,
            "te_cats": te_cats,
            "te_maps": te_maps,
            "char_vec": char_vec,
            "ridge_models": ridge_models,
            "tfidf": tfidf,
            "svd": svd,
            "known_feeder_history": all_input_raw,
            "known_actual_history": known_actual_history,
        },
        "models/feeder_models.joblib",
    )
    with open("outputs/feeder_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

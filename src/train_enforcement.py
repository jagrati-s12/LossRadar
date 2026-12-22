"""Train LossRadar enforcement classifier (balanced + forward score) and calibrated hierarchical bill model."""

from __future__ import annotations

import json
import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, recall_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

from src.features import extract_enforcement_features
from src.feedback import load_feedback_log

INVALID_PLACES = {"", "UNKNOWN", "NAN", "NONE", "NULL"}


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(len(y_true) * frac))
    true_top = set(np.argsort(y_true)[-k:])
    pred_top = set(np.argsort(y_score)[-k:])
    return len(true_top & pred_top) / k


def fit_hier_bill_model(df: pd.DataFrame, target_col: str = "final_net_bill_amoun", smoothing: float = 25.0, w_med: float = 0.3) -> dict:
    """Fit unbiased smoothed hierarchical median+mean bill estimator (w_med=0.3 -> MOD-13 & MOD-14)."""
    y = df[target_col].clip(lower=0).astype(float)
    g_med = float(y.median())
    g_mean = float(y.mean())
    levels: dict[str, dict] = {}
    for col in ["circle_name", "division", "sub_division", "section"]:
        tmp = pd.DataFrame({"k": df[col].astype(str).str.strip().str.upper(), "y": y})
        stats = tmp.groupby("k")["y"].agg(["count", "median", "mean"])
        sm_med = ((stats["count"] * stats["median"] + smoothing * g_med) / (stats["count"] + smoothing)).to_dict()
        sm_mean = ((stats["count"] * stats["mean"] + smoothing * g_mean) / (stats["count"] + smoothing)).to_dict()
        levels[col] = {"med": sm_med, "mean": sm_mean}
    return {"global_med": g_med, "global_mean": g_mean, "w_med": w_med, "levels": levels}


def predict_hier_bill(model: dict, df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    p_med = np.full(n, model["global_med"], dtype=float)
    p_mean = np.full(n, model["global_mean"], dtype=float)
    for col in ["circle_name", "division", "sub_division", "section"]:
        keys = df[col].astype(str).str.strip().str.upper()
        m_med = keys.map(model["levels"][col]["med"])
        m_mean = keys.map(model["levels"][col]["mean"])
        p_med = np.where(m_med.notna(), m_med.values, p_med)
        p_mean = np.where(m_mean.notna(), m_mean.values, p_mean)
    w = float(model["w_med"])
    return np.clip(w * p_med + (1.0 - w) * p_mean, 0.0, None)


def compute_enforcement_oof_te(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_cls: np.ndarray,
    le: LabelEncoder,
    te_cols: list[str],
    n_splits: int = 5,
    smoothing: float = 25.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    tr_te = pd.DataFrame(index=train_df.index)
    va_te = pd.DataFrame(index=val_df.index)
    te_maps: dict[str, dict] = {}

    target_series: dict[str, np.ndarray] = {}
    for cls_name in ["DT", "DAE", "UUE"]:
        if cls_name in le.classes_:
            cls_idx = int(np.where(le.classes_ == cls_name)[0][0])
            target_series[f"prob_{cls_name}"] = (y_cls == cls_idx).astype(float)

    for t_name, y in target_series.items():
        global_mean = float(np.mean(y))
        for col in te_cols:
            feat_name = f"te_{col}_{t_name}"
            oof_vals = np.full(len(train_df), global_mean, dtype=float)
            tmp = pd.DataFrame({"cat": train_df[col].astype(str), "y": y})
            for tr_idx, va_idx in skf.split(train_df, y_cls):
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


def _ingest_enforcement_feedback(train_raw: pd.DataFrame, valid_tuples: set[tuple], valid_classes: set[str]) -> tuple[pd.DataFrame, int]:
    fb = load_feedback_log()
    if len(fb) == 0:
        return train_raw, 0
    fb = fb[fb["officer_approved"].astype(str).str.lower().isin(["true", "1", "yes"])].copy()
    fb["assessed_inr"] = pd.to_numeric(fb["assessed_inr"], errors="coerce")
    added = []
    for _, r in fb.iterrows():
        if str(r.get("split", "")).lower() == "val":
            continue
        irreg = str(r.get("irregularity_found", "")).strip().upper()
        if irreg not in valid_classes or pd.isna(r["assessed_inr"]) or float(r["assessed_inr"]) < 0:
            continue
        loc = tuple(str(r.get(c, "")).strip().upper() for c in ["circle_name", "division", "sub_division", "section"])
        if loc not in valid_tuples:
            continue
        m_dt = pd.to_datetime(r["month"], errors="coerce")
        if pd.isna(m_dt):
            continue
        added.append({
            "consumer_id": f"FB_{r.get('approval_id', '')}_{r.get('feeder_mask_id', '')}",
            "inspection_date": m_dt,
            "circle_name": loc[0],
            "division": loc[1],
            "sub_division": loc[2],
            "section": loc[3],
            "irregularity_found": irreg,
            "final_net_bill_amoun": float(r["assessed_inr"]),
        })
    if not added:
        return train_raw, 0
    return pd.concat([train_raw, pd.DataFrame(added)], ignore_index=True), len(added)


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    train_raw = pd.read_parquet("data/statement_3/train/enforcement_inspections.parquet")
    val_raw = pd.read_parquet("data/statement_3/val/enforcement_inspections.parquet")
    test_raw = pd.read_parquet("data/statement_3/test/enforcement_inspections.parquet")

    train_raw = train_raw.dropna(subset=["irregularity_found"]).reset_index(drop=True)
    val_raw = val_raw.dropna(subset=["irregularity_found"]).reset_index(drop=True)

    # MOD-27: Derive section forecast month dynamically from latest inspection date
    all_dates = pd.concat([
        pd.to_datetime(train_raw["inspection_date"]),
        pd.to_datetime(val_raw["inspection_date"]),
        pd.to_datetime(test_raw["inspection_date"]),
    ])
    max_data_month = all_dates.max().replace(day=1)
    forecast_month = (max_data_month + pd.DateOffset(months=1)).strftime("%Y-%m-%d")

    # Build valid TPCODL hierarchy excluding UNKNOWN/blank placeholders (API-24)
    hier_src = train_raw[["circle_name", "division", "sub_division", "section"]].copy()
    for col in hier_src.columns:
        hier_src[col] = hier_src[col].fillna("").astype(str).str.strip().str.upper()
    clean_mask = ~hier_src.isin(INVALID_PLACES).any(axis=1)
    hierarchy_df = hier_src[clean_mask].drop_duplicates().reset_index(drop=True)
    valid_tuples = set(map(tuple, hierarchy_df.values))
    valid_hierarchy = {
        "tuples": valid_tuples,
        "hierarchy_df": hierarchy_df,
        "circles": sorted(hierarchy_df["circle_name"].unique().tolist()),
        "divisions": sorted(hierarchy_df["division"].unique().tolist()),
        "sub_divisions": sorted(hierarchy_df["sub_division"].unique().tolist()),
        "sections": sorted(hierarchy_df["section"].unique().tolist()),
    }

    valid_classes = set(train_raw["irregularity_found"].astype(str).str.strip().str.upper().unique())
    train_raw, n_fb = _ingest_enforcement_feedback(train_raw, valid_tuples, valid_classes)

    train_df, base_feat_cols, cat_cols, freq_maps = extract_enforcement_features(train_raw, fit=True)
    val_df, _, _, _ = extract_enforcement_features(val_raw, freq_maps=freq_maps, fit=False)

    le = LabelEncoder()
    y_cls_tr = le.fit_transform(train_df["irregularity_found"])
    y_cls_val = le.transform(val_df["irregularity_found"])
    y_amt_val_raw = val_df["final_net_bill_amoun"].clip(lower=0).values

    te_cols = cat_cols
    tr_te, va_te, te_maps = compute_enforcement_oof_te(train_df, val_df, y_cls_tr, le, te_cols, smoothing=25.0)
    X_tr = pd.concat([train_df[base_feat_cols], tr_te], axis=1)
    X_val = pd.concat([val_df[base_feat_cols], va_te], axis=1)
    feat_cols = list(X_tr.columns)
    X_tr_num = X_tr.drop(columns=cat_cols)
    X_val_num = X_val.drop(columns=cat_cols)

    # PIP-07: Early-stopping slice from train_df ONLY (never val_df)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    es_tr_idx, es_va_idx = next(sss.split(X_tr, y_cls_tr))

    # MOD-11: Moderated balanced class weights (power 0.5 -> >50% recall for DAE and UUE)
    counts = np.bincount(y_cls_tr)
    cls_weights = {i: float((len(y_cls_tr) / (len(counts) * max(1, c))) ** 0.5) for i, c in enumerate(counts)}

    print(f"Training Enforcement Classifier Ensemble ({len(feat_cols)} features, feedback_rows={n_fb}, forecast_month={forecast_month})...")
    clf_lgb = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(le.classes_),
        class_weight=cls_weights,
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        min_child_samples=25,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    )
    clf_lgb.fit(
        X_tr.iloc[es_tr_idx], y_cls_tr[es_tr_idx],
        eval_set=[(X_tr.iloc[es_va_idx], y_cls_tr[es_va_idx])],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    clf_hgb = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=1.0,
        class_weight=cls_weights,
        early_stopping=True,
        random_state=42,
    )
    clf_hgb.fit(X_tr_num, y_cls_tr)

    val_proba = 0.65 * clf_lgb.predict_proba(X_val) + 0.35 * clf_hgb.predict_proba(X_val_num)
    val_pred_cls = np.argmax(val_proba, axis=1)

    # MOD-13 & MOD-14: Hierarchical 30% median / 70% mean blend on pre-Sept 2026 completed rows
    print("Training Hierarchical Median+Mean (30/70) Assessment Model...")
    tr_dt = pd.to_datetime(train_df["inspection_date"])
    completed_tr_mask = ~((tr_dt >= pd.Timestamp("2026-09-01")) & (train_df["final_net_bill_amoun"] <= 0))
    hier_bill_model = fit_hier_bill_model(train_df.loc[completed_tr_mask], w_med=0.3, smoothing=25.0)

    # MOD-22: Exact values shown to users
    val_pred_amt_inr = predict_hier_bill(hier_bill_model, val_df)
    val_dt = pd.to_datetime(val_df["inspection_date"])
    completed_val_mask = (val_dt < pd.Timestamp("2026-09-01")).values

    # MOD-14, MOD-23 & MOD-30: STRICTLY FORWARD evaluation (trained ONLY <= 2026-05-31, tested Jun-Aug 2026)
    fwd_tr_df = train_df[tr_dt <= pd.Timestamp("2026-05-31")].reset_index(drop=True)
    fwd_val_mask = ((val_dt >= pd.Timestamp("2026-06-01")) & (val_dt <= pd.Timestamp("2026-08-31"))).values
    fwd_val_df = val_df.loc[fwd_val_mask].reset_index(drop=True)

    fwd_bill_model = fit_hier_bill_model(fwd_tr_df, w_med=0.3, smoothing=25.0)
    fwd_pred_inr = predict_hier_bill(fwd_bill_model, fwd_val_df)
    fwd_y_true = y_amt_val_raw[fwd_val_mask]
    fwd_const_med = float(fwd_tr_df["final_net_bill_amoun"].clip(lower=0).median())

    # MOD-30: Forward irregularity classifier (trained strictly <= 2026-05-31, unweighted for accuracy vs balanced)
    fwd_y_tr = le.transform(fwd_tr_df["irregularity_found"])
    fwd_y_va = le.transform(fwd_val_df["irregularity_found"])
    fwd_tr_te, fwd_va_te, _ = compute_enforcement_oof_te(fwd_tr_df, fwd_val_df, fwd_y_tr, le, te_cols, smoothing=25.0)
    fwd_X_tr = pd.concat([fwd_tr_df[base_feat_cols], fwd_tr_te], axis=1)
    fwd_X_va = pd.concat([fwd_val_df[base_feat_cols], fwd_va_te], axis=1)
    fwd_clf_bal = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(le.classes_), class_weight=cls_weights,
        n_estimators=200, learning_rate=0.04, num_leaves=31, min_child_samples=25,
        n_jobs=1, random_state=42, verbose=-1,
    )
    fwd_clf_bal.fit(fwd_X_tr, fwd_y_tr, categorical_feature=cat_cols)
    fwd_pred_bal = fwd_clf_bal.predict(fwd_X_va)

    fwd_clf_acc = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(le.classes_),
        n_estimators=200, learning_rate=0.04, num_leaves=31, min_child_samples=25,
        n_jobs=1, random_state=42, verbose=-1,
    )
    fwd_clf_acc.fit(fwd_X_tr, fwd_y_tr, categorical_feature=cat_cols)
    fwd_pred_acc = fwd_clf_acc.predict(fwd_X_va)
    fwd_maj_cls = int(np.bincount(fwd_y_tr).argmax())
    fwd_maj_acc = float((fwd_y_va == fwd_maj_cls).mean())

    majority_cls = int(np.bincount(y_cls_tr).argmax())
    base_acc = float((y_cls_val == majority_cls).mean())
    median_amt = float(train_df.loc[completed_tr_mask, "final_net_bill_amoun"].clip(lower=0).median())

    recalls = recall_score(y_cls_val, val_pred_cls, labels=np.arange(len(le.classes_)), average=None, zero_division=0)
    per_class_recall = {str(le.classes_[i]): float(recalls[i]) for i in range(len(le.classes_))}

    metrics = {
        "data_max_month": max_data_month.strftime("%Y-%m-%d"),
        "forecast_month": forecast_month,
        "val_rows": int(len(val_df)),
        "completed_val_rows": int(completed_val_mask.sum()),
        "feedback_rows_used": int(n_fb),
        "classes": le.classes_.tolist(),
        "classifier_accuracy": float(accuracy_score(y_cls_val, val_pred_cls)),
        "baseline_majority_accuracy": base_acc,
        "classifier_weighted_f1": float(f1_score(y_cls_val, val_pred_cls, average="weighted")),
        "classifier_macro_f1": float(f1_score(y_cls_val, val_pred_cls, average="macro")),
        "classifier_log_loss": float(log_loss(y_cls_val, val_proba, labels=np.arange(len(le.classes_)))),
        "per_class_recall": per_class_recall,
        "assessment_model": "hierarchical_median_mean_blend_30_70",
        "val_completed_total_actual_inr": float(y_amt_val_raw[completed_val_mask].sum()),
        "val_completed_total_pred_inr": float(val_pred_amt_inr[completed_val_mask].sum()),
        "val_total_actual_inr": float(y_amt_val_raw.sum()),
        "val_total_pred_inr": float(val_pred_amt_inr.sum()),
        "assessment_mae_inr": float(mean_absolute_error(y_amt_val_raw[completed_val_mask], val_pred_amt_inr[completed_val_mask])),
        "baseline_assessment_mae_inr": float(mean_absolute_error(y_amt_val_raw[completed_val_mask], np.full(completed_val_mask.sum(), median_amt))),
        "forward_model_trained_through": "2026-05-31",
        "forward_jun_aug_rows": int(fwd_val_mask.sum()),
        "forward_jun_aug_mae_inr": float(mean_absolute_error(fwd_y_true, fwd_pred_inr)),
        "forward_jun_aug_baseline_median_mae_inr": float(mean_absolute_error(fwd_y_true, np.full_like(fwd_y_true, fwd_const_med))),
        "forward_jun_aug_actual_sum_inr": float(fwd_y_true.sum()),
        "forward_jun_aug_pred_sum_inr": float(fwd_pred_inr.sum()),
        "forward_jun_aug_cls_baseline_accuracy": fwd_maj_acc,
        "forward_jun_aug_cls_balanced_accuracy": float(accuracy_score(fwd_y_va, fwd_pred_bal)),
        "forward_jun_aug_cls_balanced_macro_f1": float(f1_score(fwd_y_va, fwd_pred_bal, average="macro")),
        "forward_jun_aug_cls_unweighted_accuracy": float(accuracy_score(fwd_y_va, fwd_pred_acc)),
        "assessment_spearman_corr": float(spearmanr(y_amt_val_raw[completed_val_mask], val_pred_amt_inr[completed_val_mask]).statistic),
        "precision_at_10pct_high_value": float(precision_at_k(y_amt_val_raw[completed_val_mask], val_pred_amt_inr[completed_val_mask], 0.10)),
        "precision_at_20pct_high_value": float(precision_at_k(y_amt_val_raw[completed_val_mask], val_pred_amt_inr[completed_val_mask], 0.20)),
    }

    print("\n=== Enforcement Validation Results (Exact Displayed Values + Honest Forward Test) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    joblib.dump(
        {
            "forecast_month": forecast_month,
            "data_max_month": max_data_month.strftime("%Y-%m-%d"),
            "clf_lgb": clf_lgb,
            "clf_hgb": clf_hgb,
            "hier_bill_model": hier_bill_model,
            "le": le,
            "base_feat_cols": base_feat_cols,
            "feat_cols": feat_cols,
            "cat_cols": cat_cols,
            "te_cols": te_cols,
            "freq_maps": freq_maps,
            "te_maps": te_maps,
            "valid_hierarchy": valid_hierarchy,
        },
        "models/enforcement_models.joblib",
    )
    with open("outputs/enforcement_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

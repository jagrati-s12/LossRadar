"""Train LossRadar enforcement irregularity classifier and calibrated assessment regressor."""

from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, recall_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

from src.features import extract_enforcement_features


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(len(y_true) * frac))
    true_top = set(np.argsort(y_true)[-k:])
    pred_top = set(np.argsort(y_score)[-k:])
    return len(true_top & pred_top) / k


def compute_enforcement_oof_te(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_cls: np.ndarray,
    y_amt_log: np.ndarray,
    le: LabelEncoder,
    te_cols: list[str],
    n_splits: int = 5,
    smoothing: float = 25.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    tr_te = pd.DataFrame(index=train_df.index)
    va_te = pd.DataFrame(index=val_df.index)
    te_maps: dict[str, dict] = {}

    target_series: dict[str, np.ndarray] = {"log_amt": y_amt_log}
    for cls_name in ["DT", "DAE", "UUE"]:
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


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    train_raw = pd.read_parquet("data/statement_3/train/enforcement_inspections.parquet")
    val_raw = pd.read_parquet("data/statement_3/val/enforcement_inspections.parquet")

    train_raw = train_raw.dropna(subset=["irregularity_found"]).reset_index(drop=True)
    val_raw = val_raw.dropna(subset=["irregularity_found"]).reset_index(drop=True)

    train_df, base_feat_cols, cat_cols, freq_maps = extract_enforcement_features(train_raw, fit=True)
    val_df, _, _, _ = extract_enforcement_features(val_raw, freq_maps=freq_maps, fit=False)

    # Save valid location hierarchy for API validation (API-10, API-11, API-18)
    hierarchy_df = (
        train_df[["circle_name", "division", "sub_division", "section"]]
        .astype(str)
        .drop_duplicates()
    )
    valid_hierarchy = {
        "tuples": set(map(tuple, hierarchy_df.values)),
        "circles": sorted(hierarchy_df["circle_name"].unique().tolist()),
        "divisions": sorted(hierarchy_df["division"].unique().tolist()),
        "sub_divisions": sorted(hierarchy_df["sub_division"].unique().tolist()),
        "sections": sorted(hierarchy_df["section"].unique().tolist()),
    }

    le = LabelEncoder()
    y_cls_tr = le.fit_transform(train_df["irregularity_found"])
    y_cls_val = le.transform(val_df["irregularity_found"])

    # DAT-04: Exclude unfinished Sept/Oct 2026 zero-bill rows from regression training
    tr_dt = pd.to_datetime(train_df["inspection_date"])
    unfinished_mask = (tr_dt >= pd.Timestamp("2026-09-01")) & (train_df["final_net_bill_amoun"] <= 0)
    reg_keep = ~unfinished_mask.values

    y_amt_tr_all = np.log1p(train_df["final_net_bill_amoun"].clip(lower=0).values)
    y_amt_val_raw = val_df["final_net_bill_amoun"].clip(lower=0).values

    # Avoid exact-date TE leakage across future years (API-22); use location + month-of-year/YM
    te_cols = cat_cols + ["insp_ym"]
    tr_te, va_te, te_maps = compute_enforcement_oof_te(
        train_df, val_df, y_cls_tr, y_amt_tr_all, le, te_cols, smoothing=25.0
    )

    X_tr = pd.concat([train_df[base_feat_cols], tr_te], axis=1)
    X_val = pd.concat([val_df[base_feat_cols], va_te], axis=1)
    feat_cols = list(X_tr.columns)

    X_tr_num = X_tr.drop(columns=cat_cols)
    X_val_num = X_val.drop(columns=cat_cols)

    # PIP-07: Early-stopping slice from train_df ONLY (never val_df)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    es_tr_idx, es_va_idx = next(sss.split(X_tr, y_cls_tr))

    # MOD-11: Balanced class weights (power 0.5 to boost DAE/UUE/FSMTR without destroying accuracy)
    counts = np.bincount(y_cls_tr)
    cls_weights = {i: float((len(y_cls_tr) / (len(counts) * max(1, c))) ** 0.5) for i, c in enumerate(counts)}

    print(f"Training Enforcement Classifier Ensemble ({len(feat_cols)} features)...")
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

    print("Training Calibrated Assessment Regressor Ensemble (excluding Sept/Oct 2026 zero bills)...")
    X_tr_reg = X_tr.iloc[reg_keep].reset_index(drop=True)
    X_tr_num_reg = X_tr_num.iloc[reg_keep].reset_index(drop=True)
    y_amt_tr_reg = y_amt_tr_all[reg_keep]

    reg_cut = int(0.85 * len(X_tr_reg))
    reg_lgb = lgb.LGBMRegressor(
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
    reg_lgb.fit(
        X_tr_reg.iloc[:reg_cut], y_amt_tr_reg[:reg_cut],
        eval_set=[(X_tr_reg.iloc[reg_cut:], y_amt_tr_reg[reg_cut:])],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    reg_hgb = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=42,
    )
    reg_hgb.fit(X_tr_num_reg, y_amt_tr_reg)

    # MOD-13: Duan's smearing correction for total INR calibration; keep un-smeared median for MAE
    tr_pred_log = 0.65 * reg_lgb.predict(X_tr_reg) + 0.35 * reg_hgb.predict(X_tr_num_reg)
    duan_smear = float(np.clip(np.mean(np.exp(y_amt_tr_reg - tr_pred_log)), 1.0, 3.0))

    val_pred_amt_log = 0.65 * reg_lgb.predict(X_val) + 0.35 * reg_hgb.predict(X_val_num)
    val_pred_amt_median = np.expm1(np.clip(val_pred_amt_log, 0, 16))
    val_pred_amt_inr = val_pred_amt_median * duan_smear

    # Evaluate MAE on completed pre-Sept 2026 validation rows (DAT-04)
    val_dt = pd.to_datetime(val_df["inspection_date"])
    completed_mask = (val_dt < pd.Timestamp("2026-09-01")).values
    fwd_mask = ((val_dt >= pd.Timestamp("2026-06-01")) & (val_dt <= pd.Timestamp("2026-08-31"))).values
    fwd_mae = float(mean_absolute_error(y_amt_val_raw[fwd_mask], val_pred_amt_median[fwd_mask])) if fwd_mask.any() else 0.0

    majority_cls = int(np.bincount(y_cls_tr).argmax())
    base_acc = float((y_cls_val == majority_cls).mean())
    median_amt = float(np.median(train_df.loc[reg_keep, "final_net_bill_amoun"].values))

    recalls = recall_score(y_cls_val, val_pred_cls, labels=np.arange(len(le.classes_)), average=None, zero_division=0)
    per_class_recall = {str(le.classes_[i]): float(recalls[i]) for i in range(len(le.classes_))}

    metrics = {
        "val_rows": int(len(val_df)),
        "classes": le.classes_.tolist(),
        "classifier_accuracy": float(accuracy_score(y_cls_val, val_pred_cls)),
        "baseline_majority_accuracy": base_acc,
        "classifier_weighted_f1": float(f1_score(y_cls_val, val_pred_cls, average="weighted")),
        "classifier_macro_f1": float(f1_score(y_cls_val, val_pred_cls, average="macro")),
        "classifier_log_loss": float(log_loss(y_cls_val, val_proba, labels=np.arange(len(le.classes_)))),
        "per_class_recall": per_class_recall,
        "duan_smear_factor": duan_smear,
        "val_total_actual_inr": float(y_amt_val_raw.sum()),
        "val_total_pred_inr": float(val_pred_amt_inr.sum()),
        "assessment_mae_inr": float(mean_absolute_error(y_amt_val_raw[completed_mask], val_pred_amt_median[completed_mask])),
        "baseline_assessment_mae_inr": float(mean_absolute_error(y_amt_val_raw[completed_mask], np.full(completed_mask.sum(), median_amt))),
        "forward_jun_aug_mae_inr": fwd_mae,
        "assessment_spearman_corr": float(spearmanr(y_amt_val_raw, val_pred_amt_inr).statistic),
        "precision_at_10pct_high_value": float(precision_at_k(y_amt_val_raw, val_pred_amt_inr, 0.10)),
        "precision_at_20pct_high_value": float(precision_at_k(y_amt_val_raw, val_pred_amt_inr, 0.20)),
    }

    print("\n=== Upgraded Enforcement Model Validation Results ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    joblib.dump(
        {
            "clf_lgb": clf_lgb,
            "clf_hgb": clf_hgb,
            "reg_lgb": reg_lgb,
            "reg_hgb": reg_hgb,
            "duan_smear": duan_smear,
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

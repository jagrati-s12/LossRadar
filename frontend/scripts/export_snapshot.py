"""Export read-only JSON snapshots from LossRadar outputs/ into frontend/public/data/.

Does NOT modify src/, models/, or outputs/ in any way.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "frontend" / "public" / "data"


def _clean_val(v):
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if pd.isna(v):
        return None
    if hasattr(v, "item"):
        val = v.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    return v


def df_records(df: pd.DataFrame) -> list[dict]:
    cols = list(df.columns)
    return [{c: _clean_val(row[i]) for i, c in enumerate(cols)} for row in df.itertuples(index=False, name=None)]


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    fc = pd.read_csv(OUT_DIR / "next_month_forecast.csv")
    area = pd.read_csv(OUT_DIR / "area_month_forecast.csv")
    sec = pd.read_csv(OUT_DIR / "section_forecast.csv")
    rb_val = pd.read_csv(OUT_DIR / "feeder_risk_board_val.csv")
    rb_test = pd.read_csv(OUT_DIR / "feeder_risk_board_test.csv")
    tr_hist = pd.read_csv(OUT_DIR / "feeder_history_train.csv")

    with open(OUT_DIR / "feeder_metrics.json", encoding="utf-8") as f:
        fm = json.load(f)
    with open(OUT_DIR / "enforcement_metrics.json", encoding="utf-8") as f:
        em = json.load(f)

    # Compact per-feeder history lookup across train + val + test (all 1,300 feeders)
    hist_cols = [
        "month", "input_energy_kwh", "pred_billed_energy_kwh",
        "pred_atc_loss_pct", "actual_atc_loss_pct", "revenue_at_risk_inr",
        "anomaly_flag", "top_shap_reasons",
    ]
    def _prep_hist(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in hist_cols:
            if c not in out.columns:
                out[c] = None
        return out[["feeder_mask_id"] + hist_cols]

    all_hist = pd.concat([_prep_hist(tr_hist), _prep_hist(rb_val), _prep_hist(rb_test)], ignore_index=True)
    all_hist = all_hist.sort_values(["feeder_mask_id", "month"])
    hist_map: dict[str, list[dict]] = {}
    for fid, grp in all_hist.groupby("feeder_mask_id", sort=False):
        hist_map[str(fid)] = [
            {
                "m": str(r.month),
                "in": round(float(r.input_energy_kwh), 1) if pd.notna(r.input_energy_kwh) else None,
                "bl": round(float(r.pred_billed_energy_kwh), 1) if pd.notna(r.pred_billed_energy_kwh) else None,
                "p": round(float(r.pred_atc_loss_pct), 2) if pd.notna(r.pred_atc_loss_pct) else None,
                "a": round(float(r.actual_atc_loss_pct), 2) if pd.notna(r.actual_atc_loss_pct) else None,
                "rv": round(float(r.revenue_at_risk_inr), 0) if pd.notna(r.revenue_at_risk_inr) else None,
                "an": int(r.anomaly_flag) if pd.notna(r.anomaly_flag) else 0,
                "rs": str(r.top_shap_reasons) if pd.notna(r.top_shap_reasons) else "",
            }
            for r in grp.itertuples(index=False)
        ]

    # Cascading TPCODL location tree for Section Risk / Live Predictor
    hierarchy_tree: dict[str, dict[str, dict[str, list[str]]]] = {}
    for r in sec[["circle_name", "division", "sub_division", "section"]].dropna().itertuples(index=False):
        c, d, sd, s = str(r.circle_name), str(r.division), str(r.sub_division), str(r.section)
        hierarchy_tree.setdefault(c, {}).setdefault(d, {}).setdefault(sd, [])
        if s not in hierarchy_tree[c][d][sd]:
            hierarchy_tree[c][d][sd].append(s)
    for c in hierarchy_tree:
        for d in hierarchy_tree[c]:
            for sd in hierarchy_tree[c][d]:
                hierarchy_tree[c][d][sd].sort()

    # Exact validation scatter sample (800 rows, deterministic seed=42)
    sc_df = rb_val.sample(min(800, len(rb_val)), random_state=42)[
        ["feeder_mask_id", "feeder_name", "month", "actual_atc_loss_pct", "pred_atc_loss_pct", "anomaly_flag"]
    ]

    meta = {
        "feeder_forecast_month": str(fc["forecast_month"].iloc[0]),
        "section_forecast_month": str(sec["forecast_month"].iloc[0]),
        "feeder_count": int(fc["feeder_mask_id"].nunique()),
        "section_count": int(len(sec)),
        "stale_count": int(fc["is_stale"].astype(bool).sum()),
        "anomaly_count": int((fc["anomaly_flag"] == 1).sum()),
        "total_revenue_at_risk_inr": float(fc["revenue_at_risk_inr"].sum()),
        "total_pilot_recovery_inr": float(fc["estimated_pilot_recovery_inr"].sum()),
        "feeder_metrics": fm,
        "enforcement_metrics": em,
        "hierarchy_tree": hierarchy_tree,
        "val_scatter": df_records(sc_df),
    }

    payloads = {
        "meta.json": meta,
        "forecast.json": df_records(fc),
        "val_board.json": df_records(rb_val),
        "test_board.json": df_records(rb_test),
        "area_month.json": df_records(area),
        "sections.json": df_records(sec),
        "history.json": hist_map,
    }
    for name, data in payloads.items():
        target = DATA_DIR / name
        with open(target, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
        print(f"Wrote {target.name:18s} {target.stat().st_size / 1024:>7.1f} KB")


if __name__ == "__main__":
    main()

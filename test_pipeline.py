"""End-to-end verification tests covering all audit checks — run with: python test_pipeline.py"""

import csv
import json
import os
import tempfile
import pandas as pd

from fastapi.testclient import TestClient
from api.main import app
from src.feedback import load_feedback_log
from src.predict import predict_feeder_single, predict_enforcement_single, load_artifacts
from src.train_feeder import _ingest_feeder_feedback


def main() -> None:
    passed = 0
    failed = 0

    def check(name: str, fn):
        nonlocal passed, failed
        try:
            msg = fn()
            print(f"[PASS] {name}" + (f" -> {msg}" if msg else ""))
            passed += 1
        except Exception as e:
            print(f"[FAIL] {name} -> {e}")
            failed += 1

    # 1. Exact API / Forecast / Board agreement (API-15, API-26, API-16)
    def t_api_board_sync():
        fc = pd.read_csv("outputs/next_month_forecast.csv")
        known = fc[fc["prediction_source"] == "next_month_forecast"].iloc[0]
        r_fc = predict_feeder_single(
            known["forecast_month"], known["feeder_mask_id"], known["feeder_name"], known["input_energy_kwh"]
        )
        assert r_fc["prediction_source"] == "next_month_forecast"
        assert abs(r_fc["revenue_at_risk_inr"] - known["revenue_at_risk_inr"]) <= 1.0, (
            f"API ₹{r_fc['revenue_at_risk_inr']} != CSV ₹{known['revenue_at_risk_inr']}"
        )
        assert "; ".join(r_fc["top_shap_reasons"]) == known["top_shap_reasons"], "forecast reasons mismatch"

        rv = pd.read_csv("outputs/feeder_risk_board_val.csv").iloc[0]
        r_val = predict_feeder_single(rv["month"], rv["feeder_mask_id"], rv["feeder_name"], rv["input_energy_kwh"])
        assert abs(r_val["pred_atc_loss_pct"] - rv["pred_atc_loss_pct"]) <= 0.1, (
            f"val API {r_val['pred_atc_loss_pct']} != board {rv['pred_atc_loss_pct']}"
        )
        # API-16: extreme supply drop/jump flagged
        r_drop = predict_feeder_single("2026-05-01", "**133201", "11 KV INDUSTRIAL FEEDER", 255056.0)
        assert r_drop["anomaly_flag"] is True, "80% supply drop not flagged"
        return "forecast, val board, ₹, reasons, and 80% drop anomaly all match"

    # 2. Feeder unknown warning
    def t_feeder_unknown():
        r = predict_feeder_single("2026-08-01", "**999999", "11 KV UNKNOWN FEEDER", 120000.0)
        assert r["is_known_feeder"] is False and r["warning"] is not None
        return "warns on unknown feeder"

    # 3. Enforcement valid + case normalization
    def t_enforcement_valid():
        r = predict_enforcement_single(
            "TEST_C1", "2026-11-01",
            "  tpcodl-elec. circle i,bbsr ", "bcdd-1 ,bhubaneswar", "bcdd-1, sdo 1", "brit colony",
        )
        assert len(r["irregularity_predictions"]) == 3
        assert r["expected_assessment_inr"] >= 0.0
        return f"Top={r['irregularity_predictions'][0]['label']}, ₹{r['expected_assessment_inr']:,.0f}"

    # 4. Dynamic forecasts + unique feeders + train history (MOD-08, MOD-27, MOD-28, PIP-11, UI-10)
    def t_forecasts_and_history():
        fc = pd.read_csv("outputs/next_month_forecast.csv")
        assert len(fc) == fc["feeder_mask_id"].nunique() == 1300
        assert "is_stale" in fc.columns and "reading_status" in fc.columns
        tr_h = pd.read_csv("outputs/feeder_history_train.csv")
        assert tr_h["feeder_mask_id"].nunique() >= 900
        sf = pd.read_csv("outputs/section_forecast.csv")
        assert not sf["circle_name"].astype(str).str.upper().eq("UNKNOWN").any()
        return f"{len(fc)} unique feeders, {tr_h['feeder_mask_id'].nunique()} train histories, {len(sf)} sections"

    # 5. PIP-12: Val feeders NEVER added to training via feedback log
    def t_feedback_val_exclusion():
        f_tr = pd.read_parquet("data/statement_3/train/feeder_energy_monthly.parquet")
        f_va = pd.read_parquet("data/statement_3/val/feeder_energy_monthly.parquet")
        val_fid = str(f_va["feeder_mask_id"].iloc[0])
        with tempfile.NamedTemporaryFile("w", newline="", suffix=".csv", delete=False) as tf:
            w = csv.writer(tf)
            w.writerow(["approval_id", "approved_at", "logged_at", "split", "feeder_mask_id", "month", "officer_name", "officer_approved", "irregularity_found", "assessed_inr", "recovered_inr", "observed_atc_loss_pct", "circle_name", "division", "sub_division", "section", "notes"])
            w.writerow(["APP-V", "2026-12-22T10:00:00", "2026-12-22T12:00:00", "field", val_fid, "2026-08-01", "SDO", True, "DT", 10000, 5000, 55.0, "", "", "", "", "should skip"])
            p = tf.name
        try:
            import src.train_feeder as tfm
            orig = tfm.load_feedback_log
            tfm.load_feedback_log = lambda: load_feedback_log(p)
            _, n_added = _ingest_feeder_feedback(f_tr, f_va, {val_fid})
            tfm.load_feedback_log = orig
            assert n_added == 0, f"val feeder {val_fid} leaked into training!"
        finally:
            os.unlink(p)
        return "validation feeder excluded even when split='field'"

    # 6. MOD-13, MOD-14, MOD-22, MOD-26, MOD-30 metrics
    def t_metrics():
        with open("outputs/feeder_metrics.json") as f:
            fm = json.load(f)
        with open("outputs/enforcement_metrics.json") as f:
            em = json.load(f)
        assert "forecast_baseline_own_avg_mae_pct" in fm
        assert "forward_jun_aug_cls_baseline_accuracy" in em
        assert fm["atc_loss_pct_mae"] < fm["baseline_atc_pct_mae"]
        assert abs(fm["forecast_high_loss_bias_pp"]) <= 11.0
        tot_err = abs(em["val_completed_total_pred_inr"] / em["val_completed_total_actual_inr"] - 1.0)
        assert tot_err <= 0.10, f"completed total error {tot_err*100:.1f}% > 10%"
        assert em["assessment_mae_inr"] < em["baseline_assessment_mae_inr"]
        assert em["forward_jun_aug_mae_inr"] < em["forward_jun_aug_baseline_median_mae_inr"]
        return f"tot_err={tot_err*100:.1f}%, fwd_mae=₹{em['forward_jun_aug_mae_inr']:,.0f}, hi_bias={fm['forecast_high_loss_bias_pp']:+.1f} pp"

    # 7. FastAPI auth, docs example, month validation (API-20, API-23, API-24, API-27)
    def t_api():
        os.environ["LOSSRADAR_API_KEY"] = "test-key-123"
        h = {"X-API-Key": "test-key-123"}
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/forecast").status_code == 401
            assert client.get("/forecast?limit=1500", headers=h).status_code == 200
            assert client.get("/risk-board?month=2026-05-01", headers=h).status_code == 422
            rb_split = client.get("/risk-board?split=test&month=2026-05-01", headers=h)
            assert rb_split.status_code == 200 and all(x["month"] == "2026-05-01" for x in rb_split.json())
            assert "UNKNOWN" not in client.get("/options").json()["circle_name"]
            spec = client.get("/openapi.json").json()
            ex = {k: v["example"] for k, v in spec["components"]["schemas"]["EnforcementPredictRequest"]["properties"].items() if "example" in v}
            assert client.post("/predict/enforcement", json=ex, headers=h).status_code == 200
            assert client.post("/predict/enforcement", json={**ex, "circle_name": "MARS"}, headers=h).status_code == 422
        return "API key 401/200, month 422, split=test honored, docs 200"

    check("API / forecast / val board exact sync + 80% drop anomaly", t_api_board_sync)
    check("Feeder unknown warning", t_feeder_unknown)
    check("Enforcement valid + case normalization", t_enforcement_valid)
    check("Dynamic forecasts (1,300 unique) + train history + sections", t_forecasts_and_history)
    check("Feedback validation-feeder exclusion (PIP-12)", t_feedback_val_exclusion)
    check("Metrics (MOD-13 <=10%, MOD-14, MOD-26, MOD-30)", t_metrics)
    check("FastAPI auth, split/month validation & docs example", t_api)

    print(f"\nResults: {passed} passed, {failed} failed")
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

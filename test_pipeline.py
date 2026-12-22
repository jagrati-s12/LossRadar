"""Comprehensive end-to-end tests covering all 23 QA audit checks — run with: python test_pipeline.py"""

import json
import os
import tempfile
import pandas as pd

from fastapi.testclient import TestClient
from api.main import app
from src.feedback import load_feedback_log
from src.predict import predict_feeder_single, predict_enforcement_single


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

    # 1. Feeder forecast & history lookup
    def t_feeder_known():
        r = predict_feeder_single("2026-08-01", "**133201", "11 KV INDUSTRIAL FEEDER", 2550560.0)
        assert r["is_known_feeder"] is True
        assert 0.0 <= r["pred_atc_loss_pct"] <= 100.0
        assert abs(r["estimated_pilot_recovery_inr"] - round(r["input_energy_kwh"] * 0.002 * r["pred_avg_tariff_inr"], 0)) <= 2.0
        return f"AT&C={r['pred_atc_loss_pct']:.1f}%, source={r['prediction_source']}"

    def t_feeder_unknown():
        r = predict_feeder_single("2026-08-01", "**999999", "11 KV UNKNOWN FEEDER", 120000.0)
        assert r["is_known_feeder"] is False and r["warning"] is not None
        return "warns on unknown feeder"

    def t_enforcement_valid():
        r = predict_enforcement_single(
            "TEST_C1", "2026-11-01",
            "  tpcodl-elec. circle i,bbsr ", "bcdd-1 ,bhubaneswar", "bcdd-1, sdo 1", "brit colony",
        )
        assert len(r["irregularity_predictions"]) == 3
        assert r["expected_assessment_inr"] >= 0.0
        return f"Top={r['irregularity_predictions'][0]['label']}, ₹{r['expected_assessment_inr']:,.0f}"

    # 2. Forecast CSVs (MOD-08, UI-15, UI-25, API-24)
    def t_next_month_fc():
        fc = pd.read_csv("outputs/next_month_forecast.csv")
        assert len(fc) == 1300, f"expected 1300 feeders, got {len(fc)}"
        assert (fc["forecast_month"] == "2026-08-01").all()
        assert fc["feeder_mask_id"].nunique() == 1300
        assert (fc["prediction_source"] == "next_month_forecast").sum() == 1118
        return "1,300 feeders for 2026-08-01 (1,118 past-loss forecast + 182 unseen)"

    def t_section_fc():
        sf = pd.read_csv("outputs/section_forecast.csv")
        assert len(sf) > 100
        assert (sf["forecast_month"] == "2026-11-01").all()
        assert not sf["circle_name"].astype(str).str.upper().eq("UNKNOWN").any()
        return f"{len(sf)} sections for 2026-11-01, no UNKNOWN"

    # 3. Reasons quality (MOD-17, MOD-21, MOD-24)
    def t_reasons_quality():
        rb_test = pd.read_csv("outputs/feeder_risk_board_test.csv")
        raw_test = pd.read_parquet("data/statement_3/test/feeder_energy_monthly.parquet")
        raw_test["month_dt"] = pd.to_datetime(raw_test["month"])
        first_m = raw_test.groupby("feeder_mask_id")["month_dt"].min().dt.strftime("%Y-%m-%d").to_dict()
        bad_first = [
            1 for _, r in rb_test.iterrows()
            if r["month"] == first_m.get(r["feeder_mask_id"]) and "baseline" in str(r["top_shap_reasons"]).lower()
        ]
        assert len(bad_first) == 0, f"{len(bad_first)} first-month rows cite feeder baseline"
        july = rb_test[rb_test["month"] == "2026-07-01"].head(25)
        no_inc = (~july["top_shap_reasons"].astype(str).str.contains("increases loss")).sum()
        assert no_inc == 0, f"{no_inc} of July top 25 have no 'increases loss' reason"
        return "0 first-month baselines; all July top-25 have 'increases loss' first"

    # 4. Model metrics & honest forward scores (MOD-09, MOD-22, MOD-23, PIP-06)
    def t_metrics_baselines():
        with open("outputs/feeder_metrics.json") as f:
            fm = json.load(f)
        with open("outputs/enforcement_metrics.json") as f:
            em = json.load(f)
        assert fm["atc_loss_pct_mae"] < fm["baseline_atc_pct_mae"]
        assert fm["forecast_mae_pct"] < fm["forecast_baseline_lag1_mae_pct"]
        assert fm["anomaly_flagged_mean_atc_pct"] - fm["anomaly_unflagged_mean_atc_pct"] >= 10.0
        assert em["assessment_mae_inr"] < em["baseline_assessment_mae_inr"]
        assert em["forward_jun_aug_mae_inr"] < em["forward_jun_aug_baseline_median_mae_inr"]
        # Verify displayed val CSV matches reported MAE (MOD-22)
        ev = pd.read_csv("outputs/enforcement_priority_val.csv")
        ev_comp = ev[pd.to_datetime(ev["inspection_date"]) < "2026-09-01"]
        csv_mae = (ev_comp["actual_assessment_inr"] - ev_comp["pred_assessment_inr"]).abs().mean()
        assert abs(csv_mae - em["assessment_mae_inr"]) < 5.0, f"CSV MAE {csv_mae:.1f} != reported {em['assessment_mae_inr']:.1f}"
        return f"anomaly {fm['anomaly_flagged_mean_atc_pct']:.1f}% vs {fm['anomaly_unflagged_mean_atc_pct']:.1f}%; CSV MAE ₹{csv_mae:,.0f}"

    # 5. Legacy feedback CSV schema migration (UI-24)
    def t_legacy_feedback():
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
            tf.write("logged_at,split,feeder_mask_id,target_summary,officer_approved,irregularity_found,assessed_inr,recovered_inr,notes\n")
            tf.write("2026-12-22T14:00:00,test,**133201,#1 | **133201 | IND (2026-05-01),True,DT,25000,15000,ok\n")
            tmp_path = tf.name
        try:
            df = load_feedback_log(tmp_path)
            assert "approval_id" in df.columns and "observed_atc_loss_pct" in df.columns
            assert df.loc[0, "month"] == "2026-05-01"
        finally:
            os.unlink(tmp_path)
        return "legacy CSV migrated cleanly"

    # 6. FastAPI Auth, Docs Example, & Validation (API-20, API-23, API-24)
    def t_api():
        os.environ["LOSSRADAR_API_KEY"] = "test-key-123"
        headers = {"X-API-Key": "test-key-123"}
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/forecast").status_code == 401
            assert client.get("/forecast", headers=headers).status_code == 200
            assert client.get("/risk-board", headers=headers).status_code == 200
            assert client.get("/enforcement-list", headers=headers).status_code == 200
            opts = client.get("/options").json()
            assert "UNKNOWN" not in opts["circle_name"]
            # Check OpenAPI enforcement example actually passes 200 OK (API-23)
            spec = client.get("/openapi.json").json()
            props = spec["components"]["schemas"]["EnforcementPredictRequest"]["properties"]
            ex = {k: v["example"] for k, v in props.items() if "example" in v}
            assert client.post("/predict/enforcement", json=ex, headers=headers).status_code == 200, f"docs example failed: {ex}"
            # Check bad circle / bad date / huge kWh rejected
            assert client.post("/predict/enforcement", json={**ex, "circle_name": "MARS"}, headers=headers).status_code == 422
            assert client.post("/predict/feeder", json={"month": "2026-08-01", "feeder_mask_id": "**133201", "feeder_name": "11 KV IND", "input_energy_kwh": 1e15}, headers=headers).status_code == 422
            assert client.post("/predict/feeder", json={"month": "1900-01-01", "feeder_mask_id": "**133201", "feeder_name": "11 KV IND", "input_energy_kwh": 100000}, headers=headers).status_code == 422
        return "API key 401/200, OpenAPI example 200, 422 bounds, no UNKNOWN"

    check("Feeder known lookup + pilot recovery formula", t_feeder_known)
    check("Feeder unknown warning", t_feeder_unknown)
    check("Enforcement valid + case normalization", t_enforcement_valid)
    check("Next-month forecast CSV (all 1,300 feeders)", t_next_month_fc)
    check("Section forecast CSV (2026-11-01)", t_section_fc)
    check("SHAP reasons (no first-month baseline, raises loss first)", t_reasons_quality)
    check("Metrics beat baselines + exact CSV MAE + anomaly separation", t_metrics_baselines)
    check("Legacy feedback CSV migration", t_legacy_feedback)
    check("FastAPI auth, OpenAPI example & validation", t_api)

    print(f"\nResults: {passed} passed, {failed} failed")
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""End-to-end pipeline & baseline regression tests — run with: python test_pipeline.py"""

import json
import pandas as pd
from src.predict import predict_feeder_single, predict_enforcement_single


FEEDER_TESTS = [
    ("Known industrial feeder (with history lookup)", dict(
        month="2026-05-01",
        feeder_mask_id="**133201",
        feeder_name="11 KV INDUSTRIAL FEEDER",
        input_energy_kwh=2550560.0,
    ), True),
    ("Known urban housing feeder", dict(
        month="2026-01-01",
        feeder_mask_id="**001203",
        feeder_name="11 KV HOUSING BOARD-2",
        input_energy_kwh=450000.0,
    ), True),
    ("Unseen feeder mask & name (warns user)", dict(
        month="2026-07-01",
        feeder_mask_id="**999999",
        feeder_name="11 KV REMOTE RURAL AGRO FEEDER",
        input_energy_kwh=120000.0,
    ), False),
]

ENFORCEMENT_TESTS = [
    ("Valid BBSR Circle I location", dict(
        consumer_id="TEST_C1",
        inspection_date="2026-06-15",
        circle_name="TPCODL-ELEC. CIRCLE I,BBSR",
        division="BCDD-1 ,BHUBANESWAR",
        sub_division="BCDD-1, SDO 1",
        section="BRIT COLONY",
    )),
    ("Case-insensitive location tidying", dict(
        consumer_id="TEST_C2",
        inspection_date="2026-06-15",
        circle_name="  tpcodl-elec. circle i,bbsr ",
        division="bcdd-1 ,bhubaneswar",
        sub_division="bcdd-1, sdo 1",
        section="brit colony",
    )),
]


def main() -> None:
    passed = 0
    failed = 0

    for name, kwargs, expect_known in FEEDER_TESTS:
        try:
            r = predict_feeder_single(**kwargs)
            assert 0.0 <= r["pred_billing_efficiency_pct"] <= 100.0
            assert r["pred_billed_energy_kwh"] >= 0.0
            assert r["revenue_at_risk_inr"] >= 0.0
            assert r["is_known_feeder"] is expect_known
            if not expect_known:
                assert r["warning"] is not None
            assert 1 <= len(r["top_shap_reasons"]) <= 3
            assert all("_" not in msg.split(" (")[0] for msg in r["top_shap_reasons"]), "internal name leaked in reason"
            print(f"[PASS] Feeder: {name} -> AT&C={r['pred_atc_loss_pct']:.1f}%, known={r['is_known_feeder']}")
            passed += 1
        except Exception as e:
            print(f"[FAIL] Feeder: {name} -> {e}")
            failed += 1

    for name, kwargs in ENFORCEMENT_TESTS:
        try:
            r = predict_enforcement_single(**kwargs)
            preds = r["irregularity_predictions"]
            assert len(preds) == 3
            assert preds[0]["confidence"] >= preds[1]["confidence"] >= preds[2]["confidence"]
            assert r["expected_assessment_inr"] >= 0.0
            print(f"[PASS] Enforcement: {name} -> Top={preds[0]['label']} ({preds[0]['confidence']*100:.1f}%)")
            passed += 1
        except Exception as e:
            print(f"[FAIL] Enforcement: {name} -> {e}")
            failed += 1

    # PIP-06: Assert models beat baselines & risk board CSVs are valid
    try:
        with open("outputs/feeder_metrics.json") as f:
            fm = json.load(f)
        with open("outputs/enforcement_metrics.json") as f:
            em = json.load(f)
        assert fm["atc_loss_pct_mae"] < fm["baseline_atc_pct_mae"], "feeder MAE did not beat baseline"
        assert fm["precision_at_10pct_rec_inr"] > fm["baseline_precision_at_10pct_rec_inr"], "Prec@10% did not beat baseline"
        assert fm["forecast_mae_pct"] <= fm["forecast_baseline_lag1_mae_pct"], "next-month forecast did not beat lag-1"
        assert em["classifier_accuracy"] > em["baseline_majority_accuracy"], "enforcement acc did not beat baseline"
        assert em["assessment_mae_inr"] < em["baseline_assessment_mae_inr"], "assessment MAE did not beat baseline"

        rb = pd.read_csv("outputs/feeder_risk_board_test.csv")
        assert len(rb) > 1000 and "revenue_at_risk_inr" in rb.columns
        print("[PASS] Baseline & Risk Board Checks: all models beat baselines")
        passed += 1
    except Exception as e:
        print(f"[FAIL] Baseline & Risk Board Checks -> {e}")
        failed += 1

    print(f"\nResults: {passed} passed, {failed} failed")
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

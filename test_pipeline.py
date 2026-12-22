"""End-to-end pipeline test — run with: python test_pipeline.py"""

from src.predict import predict_feeder_single, predict_enforcement_single


FEEDER_TESTS = [
    ("Industrial feeder (summer peak)", dict(
        month="2026-05-01",
        feeder_mask_id="**133201",
        feeder_name="11 KV INDUSTRIAL FEEDER",
        input_energy_kwh=2550560.0,
    )),
    ("Urban housing feeder", dict(
        month="2026-01-01",
        feeder_mask_id="**001203",
        feeder_name="11 KV HOUSING BOARD-2",
        input_energy_kwh=450000.0,
    )),
    ("Unseen feeder mask & name", dict(
        month="2026-07-01",
        feeder_mask_id="**999999",
        feeder_name="11 KV REMOTE RURAL AGRO FEEDER",
        input_energy_kwh=120000.0,
    )),
]

ENFORCEMENT_TESTS = [
    ("BBSR Circle I inspection", dict(
        consumer_id="TEST_C1",
        inspection_date="2026-06-15",
        circle_name="TPCODL-ELEC. CIRCLE I,BBSR",
        division="BCDD-I,BBSR",
        sub_division="CHANDRASEKHARPUR",
        section="CS PUR-I",
    )),
    ("BBSR Circle II inspection", dict(
        consumer_id="TEST_C2",
        inspection_date="2026-08-20",
        circle_name="TPCODL-ELEC. CIRCLE II, BBSR",
        division="KHURDA",
        sub_division="KHURDA",
        section="KHURDA-I",
    )),
    ("Unknown section fallback", dict(
        consumer_id="TEST_C3",
        inspection_date="2026-09-10",
        circle_name="TPCODL-ELEC. CIRCLE, CUTTACK",
        division="UNKNOWN_DIV",
        sub_division="UNKNOWN_SUBDIV",
        section="UNKNOWN_SECTION_XYZ",
    )),
]


def main() -> None:
    passed = 0
    failed = 0

    for name, kwargs in FEEDER_TESTS:
        try:
            r = predict_feeder_single(**kwargs)
            assert 0.0 <= r["pred_billing_efficiency_pct"] <= 100.0
            assert r["pred_billed_energy_kwh"] >= 0.0
            assert r["pred_recoverable_inr"] >= 0.0
            assert len(r["top_shap_reasons"]) == 3
            assert isinstance(r["anomaly_flag"], bool)
            print(
                f"[PASS] Feeder: {name} -> AT&C={r['pred_atc_loss_pct']:.1f}%, "
                f"Recoverable=INR {r['pred_recoverable_inr']:,.0f}, Anomaly={r['anomaly_flag']}"
            )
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
            print(
                f"[PASS] Enforcement: {name} -> Top={preds[0]['label']} "
                f"({preds[0]['confidence']*100:.1f}%), Expected=INR {r['expected_assessment_inr']:,.0f}"
            )
            passed += 1
        except Exception as e:
            print(f"[FAIL] Enforcement: {name} -> {e}")
            failed += 1

    print(f"\nResults: {passed} passed, {failed} failed")
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

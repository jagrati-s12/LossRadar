"""
LossRadar — FastAPI Backend
Run with: uvicorn api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.predict import load_artifacts, predict_feeder_single, predict_enforcement_single


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="LossRadar API",
    description="Feeder AT&C Loss & Theft-Risk Intelligence — Odisha Energy Innovation Hackathon 2027 (Problem 03)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class FeederPredictRequest(BaseModel):
    month: str = Field(..., example="2026-05-01", description="Billing month (YYYY-MM-DD)")
    feeder_mask_id: str = Field(..., example="**133201", description="Masked 11 kV feeder ID")
    feeder_name: str = Field(..., example="11 KV INDUSTRIAL FEEDER", description="11 kV outgoing feeder name")
    input_energy_kwh: float = Field(..., gt=0, example=2550560.0, description="Monthly input energy in kWh")


class FeederPredictResponse(BaseModel):
    month: str
    feeder_mask_id: str
    feeder_name: str
    input_energy_kwh: float
    pred_billed_energy_kwh: float
    pred_billing_efficiency_pct: float
    pred_collection_efficiency_pct: float
    pred_atc_loss_pct: float
    pred_avg_tariff_inr: float
    pred_unbilled_kwh: float
    pred_recoverable_inr: float
    anomaly_flag: bool
    anomaly_score: float
    top_shap_reasons: list[str]
    model_metrics: dict


class EnforcementPredictRequest(BaseModel):
    consumer_id: str = Field(..., example="CONS_TEST_001")
    inspection_date: str = Field(..., example="2026-06-15")
    circle_name: str = Field(..., example="TPCODL-ELEC. CIRCLE I,BBSR")
    division: str = Field(..., example="BCDD-I,BBSR")
    sub_division: str = Field(..., example="CHANDRASEKHARPUR")
    section: str = Field(..., example="CS PUR-I")


class PredictionLabel(BaseModel):
    label: str
    confidence: float


class EnforcementPredictResponse(BaseModel):
    consumer_id: str
    inspection_date: str
    circle_name: str
    division: str
    sub_division: str
    section: str
    irregularity_predictions: list[PredictionLabel]
    expected_assessment_inr: float
    model_metrics: dict


@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "service": "LossRadar"}


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}


@app.post("/predict/feeder", response_model=FeederPredictResponse, tags=["inference"])
def predict_feeder(req: FeederPredictRequest):
    try:
        return predict_feeder_single(
            month=req.month,
            feeder_mask_id=req.feeder_mask_id,
            feeder_name=req.feeder_name,
            input_energy_kwh=req.input_energy_kwh,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/enforcement", response_model=EnforcementPredictResponse, tags=["inference"])
def predict_enforcement(req: EnforcementPredictRequest):
    try:
        return predict_enforcement_single(
            consumer_id=req.consumer_id,
            inspection_date=req.inspection_date,
            circle_name=req.circle_name,
            division=req.division,
            sub_division=req.sub_division,
            section=req.section,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/risk-board", tags=["risk-board"])
def get_risk_board(
    split: str = Query("test", pattern="^(val|test)$"),
    limit: int = Query(25, ge=1, le=500),
    anomalies_only: bool = Query(False),
):
    df = pd.read_csv(f"outputs/feeder_risk_board_{split}.csv")
    if anomalies_only:
        df = df[df["anomaly_flag"] == 1]
    return df.head(limit).to_dict(orient="records")


@app.get("/metrics", tags=["reference"])
def get_metrics():
    artifacts = load_artifacts()
    return {
        "feeder_metrics": artifacts["feeder_metrics"],
        "enforcement_metrics": artifacts["enforcement_metrics"],
    }


@app.get("/options", tags=["reference"])
def get_options():
    return {
        "circle_name": [
            "TPCODL-ELEC. CIRCLE I,BBSR",
            "TPCODL-ELEC. CIRCLE II, BBSR",
            "TPCODL-ELEC. CIRCLE, CUTTACK",
            "TPCODL-ELEC. CIRCLE, DHENKANAL",
            "TPCODL-ELEC. CIRCLE, PARADEEP",
        ],
        "irregularity_classes": ["DAE", "DT", "FSMTR", "NOIRR", "UUE"],
    }

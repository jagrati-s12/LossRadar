"""
LossRadar — FastAPI Backend
Run with: uvicorn api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from datetime import date
import os
from pathlib import Path
import sys
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.predict import load_artifacts, predict_feeder_single, predict_enforcement_single


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Optional API key check when LOSSRADAR_API_KEY env var is configured (API-20)."""
    expected = os.environ.get("LOSSRADAR_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="LossRadar API",
    description="Feeder AT&C Loss & Theft-Risk Intelligence — Odisha Energy Innovation Hackathon 2027 (Problem 03)",
    version="1.1.0",
    lifespan=lifespan,
)

allowed_origins = os.environ.get("LOSSRADAR_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class FeederPredictRequest(BaseModel):
    month: date = Field(..., ge=date(2020, 1, 1), le=date(2030, 12, 31), example="2026-05-01")
    feeder_mask_id: str = Field(..., min_length=2, max_length=32, example="**133201")
    feeder_name: str = Field(..., min_length=2, max_length=120, example="11 KV INDUSTRIAL FEEDER")
    input_energy_kwh: float = Field(..., gt=0, le=50_000_000, example=2550560.0)


class FeederPredictResponse(BaseModel):
    month: str
    feeder_mask_id: str
    feeder_name: str
    is_known_feeder: bool
    warning: str | None
    input_energy_kwh: float
    pred_billed_energy_kwh: float
    pred_billing_efficiency_pct: float
    pred_collection_efficiency_pct: float
    pred_atc_loss_pct: float
    pred_avg_tariff_inr: float
    pred_unbilled_kwh: float
    revenue_at_risk_inr: float
    anomaly_flag: bool
    anomaly_score: float
    top_shap_reasons: list[str]
    model_metrics: dict


class EnforcementPredictRequest(BaseModel):
    consumer_id: str = Field(..., min_length=2, max_length=64, example="CONS_TEST_001")
    inspection_date: date = Field(..., ge=date(2020, 1, 1), le=date(2030, 12, 31), example="2026-06-15")
    circle_name: str = Field(..., min_length=2, example="TPCODL-ELEC. CIRCLE I,BBSR")
    division: str = Field(..., min_length=2, example="BCDD-I,BBSR")
    sub_division: str = Field(..., min_length=2, example="CHANDRASEKHARPUR")
    section: str = Field(..., min_length=2, example="CS PUR-I")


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


@app.post("/predict/feeder", response_model=FeederPredictResponse, tags=["inference"], dependencies=[Depends(verify_api_key)])
def predict_feeder(req: FeederPredictRequest):
    try:
        return predict_feeder_single(
            month=req.month.isoformat(),
            feeder_mask_id=req.feeder_mask_id,
            feeder_name=req.feeder_name,
            input_energy_kwh=req.input_energy_kwh,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/enforcement", response_model=EnforcementPredictResponse, tags=["inference"], dependencies=[Depends(verify_api_key)])
def predict_enforcement(req: EnforcementPredictRequest):
    try:
        return predict_enforcement_single(
            consumer_id=req.consumer_id,
            inspection_date=req.inspection_date.isoformat(),
            circle_name=req.circle_name,
            division=req.division,
            sub_division=req.sub_division,
            section=req.section,
            strict_location=True,
        )
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/risk-board", tags=["risk-board"], dependencies=[Depends(verify_api_key)])
def get_risk_board(
    split: str = Query("test", pattern="^(val|test)$"),
    month: str | None = Query(None),
    limit: int = Query(25, ge=1, le=500),
    anomalies_only: bool = Query(False),
):
    df = pd.read_csv(f"outputs/feeder_risk_board_{split}.csv")
    if month:
        df = df[df["month"].astype(str) == month]
    if anomalies_only:
        df = df[df["anomaly_flag"] == 1]
    return df.head(limit).to_dict(orient="records")


@app.get("/enforcement-list", tags=["risk-board"], dependencies=[Depends(verify_api_key)])
def get_enforcement_list(
    split: str = Query("test", pattern="^(val|test)$"),
    circle_name: str | None = Query(None),
    limit: int = Query(25, ge=1, le=500),
):
    df = pd.read_csv(f"outputs/enforcement_priority_{split}.csv")
    if circle_name:
        df = df[df["circle_name"].astype(str).str.upper() == circle_name.strip().upper()]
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
    artifacts = load_artifacts()
    vh = artifacts["enforcement"].get("valid_hierarchy", {})
    return {
        "circle_name": vh.get("circles", []),
        "division": vh.get("divisions", []),
        "sub_division": vh.get("sub_divisions", []),
        "section": vh.get("sections", []),
        "irregularity_classes": artifacts["enforcement"]["le"].classes_.tolist(),
    }

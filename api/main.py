"""
LossRadar — FastAPI Backend
Required env var for protected routes: LOSSRADAR_API_KEY
Run with:
  $env:LOSSRADAR_API_KEY="your-secret-key"
  uvicorn api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from datetime import date
import os
from pathlib import Path
import sys
from typing import Literal
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.predict import load_artifacts, predict_feeder_single, predict_enforcement_single


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("LOSSRADAR_API_KEY")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Server missing LOSSRADAR_API_KEY environment variable. Set it before calling protected routes.",
        )
    if x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="LossRadar API",
    description="Feeder AT&C Loss & Irregularity-Risk Intelligence — Odisha Energy Innovation Hackathon 2027 (Problem 03)",
    version="2.1.0",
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
    month: date = Field(..., ge=date(2020, 1, 1), le=date(2030, 12, 31), example="2026-08-01")
    feeder_mask_id: str = Field(..., min_length=2, max_length=32, example="**133201")
    feeder_name: str = Field(..., min_length=2, max_length=120, example="11 KV INDUSTRIAL FEEDER")
    input_energy_kwh: float = Field(..., gt=0, le=50_000_000, example=2550560.0)
    billed_energy_kwh: float | None = Field(default=None, ge=0, le=50_000_000, example=None)
    last_month_loss_pct: float | None = Field(default=None, ge=0, le=100, example=None)
    model_mode: Literal["auto", "forecast", "unseen_estimator"] = Field(default="auto")


class FeederPredictResponse(BaseModel):
    month: str
    feeder_mask_id: str
    feeder_name: str
    is_known_feeder: bool
    prediction_source: str
    warning: str | None
    input_energy_kwh: float
    pred_billed_energy_kwh: float
    pred_billing_efficiency_pct: float
    pred_collection_efficiency_pct: float
    pred_atc_loss_pct: float
    pred_avg_tariff_inr: float
    pred_unbilled_kwh: float
    revenue_at_risk_inr: float
    estimated_pilot_recovery_inr: float
    anomaly_flag: bool
    anomaly_score: float
    top_shap_reasons: list[str]
    model_metrics: dict


class EnforcementPredictRequest(BaseModel):
    consumer_id: str = Field(..., min_length=2, max_length=64, example="CONS_TEST_001")
    inspection_date: date = Field(..., ge=date(2020, 1, 1), le=date(2030, 12, 31), example="2026-11-01")
    circle_name: str = Field(..., min_length=2, example="TPCODL-ELEC. CIRCLE I,BBSR")
    division: str = Field(..., min_length=2, example="BCDD-1 ,BHUBANESWAR")
    sub_division: str = Field(..., min_length=2, example="BCDD-1, SDO 1")
    section: str = Field(..., min_length=2, example="BRIT COLONY")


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


def _df_to_json_records(df: pd.DataFrame, limit: int) -> list[dict]:
    sub = df.head(limit).copy()
    sub = sub.replace([np.inf, -np.inf], np.nan)
    return sub.astype(object).where(pd.notna(sub), None).to_dict(orient="records")


@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "service": "LossRadar", "version": "2.1.0"}


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}


@app.post("/predict/feeder", response_model=FeederPredictResponse, tags=["inference"], dependencies=[Depends(verify_api_key)])
def predict_feeder(req: FeederPredictRequest):
    if req.feeder_mask_id.strip() == "" or req.feeder_name.strip() == "":
        raise HTTPException(status_code=422, detail="feeder_mask_id and feeder_name cannot be blank.")
    try:
        return predict_feeder_single(
            month=req.month.isoformat(),
            feeder_mask_id=req.feeder_mask_id.strip(),
            feeder_name=req.feeder_name.strip(),
            input_energy_kwh=req.input_energy_kwh,
            billed_energy_kwh=req.billed_energy_kwh,
            last_month_loss_pct=req.last_month_loss_pct,
            model_mode=req.model_mode,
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


@app.get("/forecast", tags=["forecast"], dependencies=[Depends(verify_api_key)])
def get_forecast(
    limit: int = Query(50, ge=1, le=1500),
    anomalies_only: bool = Query(False),
):
    """Return the latest coming-month feeder forecast ranked by revenue at risk."""
    df = pd.read_csv("outputs/next_month_forecast.csv")
    if anomalies_only:
        df = df[df["anomaly_flag"] == 1]
    return _df_to_json_records(df, limit)


@app.get("/risk-board", tags=["risk-board"], dependencies=[Depends(verify_api_key)])
def get_risk_board(
    source: str | None = Query(None, pattern="^(forecast|val|test)$"),
    split: str | None = Query(None, pattern="^(val|test)$"),
    month: str | None = Query(None),
    limit: int = Query(25, ge=1, le=500),
    anomalies_only: bool = Query(False),
):
    # API-27: Honor legacy `split` query parameter & reject mismatched `month` on forecast
    eff_source = source if source is not None else (split if split is not None else "forecast")
    if eff_source == "forecast":
        df = pd.read_csv("outputs/next_month_forecast.csv")
        fc_month = str(df["forecast_month"].iloc[0]) if len(df) else ""
        if month and month != fc_month:
            raise HTTPException(
                status_code=422,
                detail=f"month '{month}' does not match forecast_month '{fc_month}'. Use source=val or source=test for historical months.",
            )
    else:
        df = pd.read_csv(f"outputs/feeder_risk_board_{eff_source}.csv")
        if month:
            df = df[df["month"].astype(str) == month]
            if len(df) == 0:
                raise HTTPException(status_code=404, detail=f"No rows for month '{month}' in source '{eff_source}'.")
    if anomalies_only:
        df = df[df["anomaly_flag"] == 1]
    return _df_to_json_records(df, limit)


@app.get("/enforcement-list", tags=["risk-board"], dependencies=[Depends(verify_api_key)])
def get_enforcement_list(
    source: str = Query("forecast", pattern="^(forecast|val|test)$"),
    circle_name: str | None = Query(None),
    limit: int = Query(25, ge=1, le=500),
):
    if source == "forecast":
        df = pd.read_csv("outputs/section_forecast.csv")
    else:
        df = pd.read_csv(f"outputs/enforcement_priority_{source}.csv")
    if circle_name:
        df = df[df["circle_name"].astype(str).str.upper() == circle_name.strip().upper()]
    return _df_to_json_records(df, limit)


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
    clean = lambda items: [x for x in items if str(x).strip().upper() not in {"", "UNKNOWN", "NAN", "NONE"}]
    return {
        "circle_name": clean(vh.get("circles", [])),
        "division": clean(vh.get("divisions", [])),
        "sub_division": clean(vh.get("sub_divisions", [])),
        "section": clean(vh.get("sections", [])),
        "irregularity_classes": artifacts["enforcement"]["le"].classes_.tolist(),
    }

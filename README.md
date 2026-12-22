# LossRadar — AT&C Loss & Irregularity-Risk Intelligence

**Odisha Energy Innovation Hackathon 2027 · Problem Statement 03 (TPCODL)**  
Team **Powerranger**

LossRadar estimates AT&C loss for every 11 kV feeder, generates dynamic next-month forecasts for all 1,300 feeders using past loss where available, flags peer-adjusted billing-efficiency drops, explains risk drivers in plain English via SHAP, and ranks next-month TPCODL sections by likely irregularity type and expected assessment value (INR).

---

## Architecture

```mermaid
flowchart TD
    subgraph Data["Data Layer (data/statement_3/)"]
        F_DATA["feeder_energy_monthly.parquet\n(1,300 feeders · 12 months)"]
        E_DATA["enforcement_inspections.parquet\n(68,145 inspections)"]
        FB_DATA["Two-Step Field Feedback\nvisit_approvals.csv -> inspection_feedback_log.csv"]
    end

    subgraph Features["Causal Feature Engineering (src/features.py)"]
        F_FEAT["Feeder Features\n• Contiguous calendar lags (t-1, t-2)\n• Strictly causal expanding/rolling stats\n• Substation/area OOF target encoding\n• TF-IDF + SVD + Char Ridge NLP"]
        E_FEAT["Enforcement Features\n• Normalized location shares (no file-size counts)\n• Location-only OOF target encoding\n• Cyclic calendar features"]
    end

    subgraph Models["Training & Calibration"]
        F_TRAIN["src/train_feeder.py\n• Unseen-Feeder Ensemble (LGBM-L2/L1 + HistGB + ExtraTrees)\n• High-loss-weighted Residual LGBM Forecaster (past loss)\n• Peer-Adjusted Billing-Efficiency Drop Anomaly Rule"]
        E_TRAIN["src/train_enforcement.py\n• Balanced LGBM + HistGB Classifier (5 classes)\n• Hierarchical Median+Mean Bill Model (30/70)\n• Forward Jun-Aug classifier & bill benchmarks"]
        SAVED["models/\n• feeder_models.joblib\n• enforcement_models.joblib"]
    end

    subgraph Inference["Shared Forecast & API Scoring (src/predict.py)"]
        PRED["compute_forecast_row() (shared with API)\nDirection-honest plain-English SHAP\nExact MoM % · Stale reading flags"]
        OUT["outputs/\n• next_month_forecast.csv (dynamic next month, 1,300 feeders)\n• feeder_history_train.csv (drilldown for all 933 train feeders)\n• area_month_forecast.csv\n• section_forecast.csv (dynamic next month, 246 sections)\n• feeder_risk_board_val/test.csv\n• enforcement_priority_val/test.csv"]
    end

    subgraph Serving["Serving & Officer UI"]
        API["FastAPI Backend (api/main.py)\nX-API-Key required (LOSSRADAR_API_KEY)\n/forecast · /risk-board · /enforcement-list\n/predict/feeder (billed_energy_kwh + supply jumps)\n/predict/enforcement · /options"]
        UI["Streamlit Risk Board (app.py)\nDynamic Forecast List · Stale Filter\nFull 1,300-Feeder Drilldown · Area×Month Map\nSection Risk · 2-Step Approval & Logger"]
        TEST["End-to-End Tests (test_pipeline.py)"]
    end

    F_DATA --> F_FEAT --> F_TRAIN --> SAVED
    E_DATA --> E_FEAT --> E_TRAIN --> SAVED
    FB_DATA -. "labeled feedback (val excluded)" .-> F_TRAIN
    FB_DATA -. "labeled feedback" .-> E_TRAIN
    SAVED --> PRED --> OUT
    SAVED --> API
    OUT --> API
    OUT --> UI
    PRED --> TEST
```

---

## Quickstart

### 1. Data & Model Setup
1. Place the Statement 3 Parquet files under `data/statement_3/` (`train/`, `val/`, `test/`). *(Masked utility data is excluded from git via `.gitignore`.)*
2. Install pinned dependencies (includes `httpx2` for `test_pipeline.py`):
   ```powershell
   pip install -r requirements.txt
   ```
3. Train the models (or place pre-trained `.joblib` files shared privately with the jury into `models/`):
   ```powershell
   python -m src.train_feeder
   python -m src.train_enforcement
   ```
4. Generate dynamic forecasts, train drilldown history, and historical risk boards:
   ```powershell
   python -m src.predict
   ```
5. Run end-to-end pipeline, forecast, reason-accuracy, and API tests:
   ```powershell
   python test_pipeline.py
   ```
6. Start the FastAPI backend (**`LOSSRADAR_API_KEY` is required** for protected routes):
   ```powershell
   $env:LOSSRADAR_API_KEY = "change-me-local-key"
   uvicorn api.main:app --reload --port 8000
   ```
   Pass `-H "X-API-Key: change-me-local-key"` on `/forecast`, `/risk-board`, `/enforcement-list`, `/predict/feeder`, and `/predict/enforcement`. (`/`, `/health`, `/metrics`, `/options`, and `/docs` remain public.)
7. Launch the Streamlit Risk Board:
   ```powershell
   streamlit run app.py
   ```

---

## Honest Scope & Additional Data Needed
- **No non-theft labels in Statement 3 (`DAT-07`)**: Only 3 of 10,309 validation inspections are `NOIRR`, so the enforcement model predicts *likely irregularity type and expected assessment value by section* rather than individual theft vs. non-theft. Clean non-theft inspection records from the organisers are needed to distinguish theft from no theft.
- **No feeder-to-section master table (`UI-23`)**: Map areas display masked feeder ID prefixes (`Masked Group XX`). Adding `data/statement_3/reference/feeder_section_map.csv` from DISCOM enables named circle/section mapping automatically.
- **Different forecast months (`MOD-27`)**: Both forecast months are computed dynamically from each table's latest observed date (`feeder_energy_monthly` ends Jul 2026 → `2026-08-01`; `enforcement_inspections` ends Oct 2026 → `2026-11-01`).
- **Pilot recovery formula (`MOD-25`)**: `estimated_pilot_recovery_inr = 0.002 × input_energy_kwh × tariff` (matching the Stage 1 pitch: 0.2% of energy supplied).

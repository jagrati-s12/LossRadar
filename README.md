# LossRadar — Feeder AT&C Loss & Theft-Risk Intelligence

**Odisha Energy Innovation Hackathon 2027 · Problem Statement 03 (TPCODL)**  
Team **Powerranger**

LossRadar estimates AT&C loss for every 11 kV feeder, flags anomalous consumption patterns, explains risk drivers with SHAP, and ranks enforcement targets by recoverable revenue (INR).

---

## Architecture

```mermaid
flowchart TD
    subgraph Data["Data Layer (data/statement_3/)"]
        F_DATA["feeder_energy_monthly.parquet\n(1,300 feeders · 12 months)"]
        E_DATA["enforcement_inspections.parquet\n(68,145 inspections)"]
    end

    subgraph Features["Feature Engineering (src/features.py)"]
        F_FEAT["Feeder Features\n• 12-month load signature\n• Substation/area OOF target encoding\n• Feeder-name TF-IDF + SVD + Char Ridge"]
        E_FEAT["Enforcement Features\n• Circle/Div/Sub-div/Section OOF TE\n• Enforcement drive surge intensity\n• Cyclic calendar features"]
    end

    subgraph Models["ML Training & Ensembles"]
        F_TRAIN["src/train_feeder.py\n5-Fold GroupKFold Ensemble\n(LGBM-L2 + LGBM-L1 + HistGB + ExtraTrees)\n+ Isolation Forest Anomaly Detector"]
        E_TRAIN["src/train_enforcement.py\nLightGBM + HistGB Classifier (5 classes)\n+ Log-Assessment Regressor"]
        SAVED["models/\n• feeder_models.joblib\n• enforcement_models.joblib"]
    end

    subgraph Inference["Inference & Explainability (src/predict.py)"]
        PRED["Batch & Single-Record Scoring\n+ SHAP TreeExplainer Top-3 Reasons"]
        OUT["outputs/\n• feeder_risk_board_val/test.csv\n• enforcement_priority_val/test.csv\n• feeder_metrics.json & enforcement_metrics.json"]
    end

    subgraph Serving["Serving & UI"]
        API["FastAPI Backend (api/main.py)\n/predict/feeder · /predict/enforcement\n/risk-board · /metrics · /options"]
        UI["Streamlit Risk Board (app.py)\nRanked List · ₹ Recoverable · SHAP"]
        TEST["End-to-End Tests (test_pipeline.py)"]
    end

    F_DATA --> F_FEAT --> F_TRAIN --> SAVED
    E_DATA --> E_FEAT --> E_TRAIN --> SAVED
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
2. Install pinned dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Train the models (or place pre-trained `.joblib` artifacts shared with the jury into `models/`):
   ```powershell
   python -m src.train_feeder
   python -m src.train_enforcement
   ```
4. Generate risk boards, run tests, and launch the API / Dashboard:
   ```powershell
   python -m src.predict
   python test_pipeline.py
   uvicorn api.main:app --reload --port 8000
   streamlit run app.py
   ```
"# LossRadar" 

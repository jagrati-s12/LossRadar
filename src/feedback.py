"""Shared schema-safe loaders for visit approvals and squad inspection outcomes (PIP-09, UI-20, UI-24)."""

from __future__ import annotations

import os
import pandas as pd

APPROVALS_PATH = "outputs/visit_approvals.csv"
FEEDBACK_LOG_PATH = "outputs/inspection_feedback_log.csv"

APPROVAL_COLS = [
    "approval_id",
    "approved_at",
    "officer_name",
    "feeder_mask_id",
    "feeder_name",
    "target_month",
    "status",
]

FEEDBACK_COLS = [
    "approval_id",
    "approved_at",
    "logged_at",
    "split",
    "feeder_mask_id",
    "month",
    "officer_name",
    "officer_approved",
    "irregularity_found",
    "assessed_inr",
    "recovered_inr",
    "observed_atc_loss_pct",
    "circle_name",
    "division",
    "sub_division",
    "section",
    "notes",
]


def load_approvals(path: str = APPROVALS_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=APPROVAL_COLS)
    df = pd.read_csv(path)
    for col in APPROVAL_COLS:
        if col not in df.columns:
            df[col] = ""
    return df[APPROVAL_COLS]


def load_feedback_log(path: str = FEEDBACK_LOG_PATH) -> pd.DataFrame:
    """Load feedback CSV and backfill missing columns for backward compatibility (UI-24)."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=FEEDBACK_COLS)
    df = pd.read_csv(path)
    for col in FEEDBACK_COLS:
        if col not in df.columns:
            if col in {"assessed_inr", "recovered_inr", "observed_atc_loss_pct"}:
                df[col] = pd.NA
            elif col == "officer_approved":
                df[col] = False
            else:
                df[col] = ""
    # Backfill month from legacy target_summary if present
    if "target_summary" in df.columns:
        empty_m = df["month"].astype(str).str.strip().isin(["", "nan", "None"])
        if empty_m.any():
            extracted = df.loc[empty_m, "target_summary"].astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
            df.loc[empty_m, "month"] = extracted.fillna("")
    return df[FEEDBACK_COLS]

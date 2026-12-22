"""Causal, leak-free feature engineering for LossRadar (Statement 3)."""

from __future__ import annotations

import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


FEEDER_KEYWORDS = [
    "IND", "INDUSTRIAL", "AGRI", "LI", "PHD", "PHED", "HOUSING", "HB",
    "COLONY", "BAZAR", "MARKET", "TOWN", "CITY", "RURAL", "VILLAGE",
    "MINES", "RAILWAY", "HOSPITAL", "SOLAR", "RMU", "RE", "RES", "COM",
    "BOREWELL", "WATER", "PUMP", "PORT", "STEEL", "CEMENT", "TEMPLE",
    "CHOWK", "NAGAR", "VIHAR", "PADA", "PUR", "GARH",
]

FEEDER_SECTION_MAP_PATH = "data/statement_3/reference/feeder_section_map.csv"


def load_feeder_section_map() -> pd.DataFrame | None:
    """Optional DISCOM-provided feeder-to-section lookup table (UI-23)."""
    if os.path.exists(FEEDER_SECTION_MAP_PATH):
        return pd.read_csv(FEEDER_SECTION_MAP_PATH)
    return None


def _reindex_feeder_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex each feeder onto a contiguous monthly calendar so lag1 = true t-1 month (DAT-05)."""
    frames = []
    for fid, grp in df.groupby("feeder_mask_id", sort=False):
        grp = grp.sort_values("month_dt").drop_duplicates("month_dt")
        full_idx = pd.date_range(grp["month_dt"].min(), grp["month_dt"].max(), freq="MS")
        reidx = grp.set_index("month_dt").reindex(full_idx)
        reidx.index.name = "month_dt"
        reidx["feeder_mask_id"] = fid
        reidx["feeder_name"] = reidx["feeder_name"].ffill().bfill()
        reidx["is_observed_month"] = reidx["input_energy_kwh"].notna().astype(int)
        frames.append(reidx.reset_index())
    return pd.concat(frames, ignore_index=True)


def extract_feeder_features(
    df: pd.DataFrame,
    tfidf: TfidfVectorizer | None = None,
    svd: TruncatedSVD | None = None,
    fit: bool = False,
) -> tuple[pd.DataFrame, list[str], TfidfVectorizer, TruncatedSVD]:
    """Build strictly causal (past-only) features for `feeder_energy_monthly`.

    Fixes MOD-07 (no future months/lead) and DAT-05 (calendar-contiguous lags).
    Preserves `real_mom_pct` and `causal_n_months` for accurate plain-English reasons (MOD-17, MOD-21).
    """
    raw = df.copy()
    raw["month_dt"] = pd.to_datetime(raw["month"])
    cal = _reindex_feeder_calendar(raw)
    cal = cal.sort_values(["feeder_mask_id", "month_dt"]).reset_index(drop=True)

    # Calendar / seasonal features
    cal["month_num"] = cal["month_dt"].dt.month
    cal["quarter"] = cal["month_dt"].dt.quarter
    cal["sin_month"] = np.sin(2 * np.pi * cal["month_num"] / 12.0)
    cal["cos_month"] = np.cos(2 * np.pi * cal["month_num"] / 12.0)
    cal["is_summer"] = cal["month_num"].isin([4, 5, 6]).astype(int)
    cal["is_monsoon"] = cal["month_num"].isin([7, 8, 9]).astype(int)
    cal["is_winter"] = cal["month_num"].isin([11, 12, 1, 2]).astype(int)

    cal["log_input_kwh"] = np.log1p(cal["input_energy_kwh"].clip(lower=0))

    # Strictly CAUSAL (expanding / rolling past-only) feeder input profile
    grp = cal.groupby("feeder_mask_id")["input_energy_kwh"]
    cal["causal_mean_input"] = grp.transform(lambda s: s.expanding(min_periods=1).mean())
    cal["causal_std_input"] = grp.transform(lambda s: s.expanding(min_periods=2).std()).fillna(0.0)
    cal["causal_median_input"] = grp.transform(lambda s: s.expanding(min_periods=1).median())
    cal["causal_min_input"] = grp.transform(lambda s: s.expanding(min_periods=1).min())
    cal["causal_max_input"] = grp.transform(lambda s: s.expanding(min_periods=1).max())
    cal["causal_n_months"] = grp.transform(lambda s: s.expanding(min_periods=1).count())

    cal["causal_cv_input"] = cal["causal_std_input"] / (cal["causal_mean_input"] + 1e-6)
    cal["causal_max_min_ratio"] = cal["causal_max_input"] / (cal["causal_min_input"] + 1e-6)
    cal["causal_log_mean_input"] = np.log1p(cal["causal_mean_input"].clip(lower=0))

    # True calendar lags (t-1, t-2, t-3 months) — NaN if prior calendar month was missing
    cal["lag1_input_kwh"] = grp.shift(1)
    cal["lag2_input_kwh"] = grp.shift(2)
    cal["lag3_input_kwh"] = grp.shift(3)
    cal["has_lag1"] = cal["lag1_input_kwh"].notna().astype(int)
    cal["has_lag2"] = cal["lag2_input_kwh"].notna().astype(int)

    # Exact % change from last calendar month (MOD-21)
    cal["real_mom_pct"] = np.where(
        cal["has_lag1"] == 1,
        (cal["input_energy_kwh"] / (cal["lag1_input_kwh"] + 1e-6) - 1.0) * 100.0,
        np.nan,
    )

    cal["input_mom_ratio"] = (cal["input_energy_kwh"] / (cal["lag1_input_kwh"] + 1e-6)).fillna(1.0)
    cal["input_lag2_ratio"] = (cal["input_energy_kwh"] / (cal["lag2_input_kwh"] + 1e-6)).fillna(1.0)
    cal["causal_roll3_input"] = grp.transform(lambda s: s.rolling(3, min_periods=1).mean())
    cal["input_roll3_ratio"] = (cal["input_energy_kwh"] / (cal["causal_roll3_input"] + 1e-6)).fillna(1.0)
    cal["input_ratio_causal_mean"] = (cal["input_energy_kwh"] / (cal["causal_mean_input"] + 1e-6)).fillna(1.0)
    cal["input_zscore_causal"] = (
        (cal["input_energy_kwh"] - cal["causal_mean_input"]) / (cal["causal_std_input"] + 1e-3)
    ).fillna(0.0)

    # Filter back to observed rows only
    out = cal[cal["is_observed_month"] == 1].reset_index(drop=True)

    # Structural features from feeder_mask_id (prefix2 = masked area group, prefix3 = substation group)
    mask_digits = out["feeder_mask_id"].astype(str).str.replace("*", "", regex=False)
    out["mask_len"] = mask_digits.str.len()
    out["mask_prefix2_str"] = mask_digits.str[:2]
    out["mask_prefix3_str"] = mask_digits.str[:3]
    out["mask_suffix2_str"] = mask_digits.str[-2:]
    out["mask_prefix2"] = pd.to_numeric(out["mask_prefix2_str"], errors="coerce").fillna(-1)
    out["mask_prefix3"] = pd.to_numeric(out["mask_prefix3_str"], errors="coerce").fillna(-1)
    out["mask_suffix2"] = pd.to_numeric(out["mask_suffix2_str"], errors="coerce").fillna(-1)

    # Feeder name domain keywords & text embeddings
    clean_name = (
        out["feeder_name"]
        .astype(str)
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    out["clean_feeder_name"] = clean_name
    out["name_len"] = clean_name.str.len()
    out["name_word_count"] = clean_name.str.split().str.len()
    out["name_has_digit"] = clean_name.str.contains(r"\d", regex=True).astype(int)

    kw_data = {
        f"kw_{kw}": clean_name.str.contains(rf"\b{re.escape(kw)}\b", regex=True).astype(int).values
        for kw in FEEDER_KEYWORDS
    }

    if fit:
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=400, sublinear_tf=True)
        svd = TruncatedSVD(n_components=24, random_state=42)
        tfidf_mat = tfidf.fit_transform(clean_name)
        svd_mat = svd.fit_transform(tfidf_mat)
    else:
        assert tfidf is not None and svd is not None
        tfidf_mat = tfidf.transform(clean_name)
        svd_mat = svd.transform(tfidf_mat)

    svd_cols = [f"name_svd_{i}" for i in range(svd_mat.shape[1])]
    svd_data = {col: svd_mat[:, i] for i, col in enumerate(svd_cols)}
    out = pd.concat([out, pd.DataFrame({**kw_data, **svd_data}, index=out.index)], axis=1)

    feature_cols = [
        "input_energy_kwh", "log_input_kwh",
        "month_num", "quarter", "sin_month", "cos_month",
        "is_summer", "is_monsoon", "is_winter",
        "causal_mean_input", "causal_std_input", "causal_median_input",
        "causal_min_input", "causal_max_input", "causal_n_months",
        "causal_cv_input", "causal_max_min_ratio", "causal_log_mean_input",
        "has_lag1", "input_mom_ratio", "input_lag2_ratio",
        "input_roll3_ratio", "input_ratio_causal_mean", "input_zscore_causal",
        "mask_len", "mask_prefix2", "mask_prefix3", "mask_suffix2",
        "name_len", "name_word_count", "name_has_digit",
    ] + list(kw_data.keys()) + svd_cols

    return out, feature_cols, tfidf, svd


def extract_enforcement_features(
    df: pd.DataFrame,
    freq_maps: dict[str, dict] | None = None,
    fit: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, dict]]:
    """Build leak-free features for `enforcement_inspections` (no file-size counts, normalized text)."""
    out = df.copy()
    for col in ["circle_name", "division", "sub_division", "section"]:
        out[col] = out[col].fillna("UNKNOWN").astype(str).str.strip().str.upper()

    dt = pd.to_datetime(out["inspection_date"])
    out["insp_year"] = dt.dt.year
    out["insp_month"] = dt.dt.month
    out["insp_day"] = dt.dt.day
    out["insp_dow"] = dt.dt.dayofweek
    out["insp_doy"] = dt.dt.dayofyear
    out["sin_doy"] = np.sin(2 * np.pi * out["insp_doy"] / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * out["insp_doy"] / 365.25)
    out["insp_quarter"] = dt.dt.quarter
    out["insp_is_weekend"] = (out["insp_dow"] >= 5).astype(int)

    cat_cols = ["circle_name", "division", "sub_division", "section"]
    if fit:
        total_n = max(1, len(out))
        freq_maps = {col: (out[col].value_counts() / total_n).to_dict() for col in cat_cols}
    assert freq_maps is not None

    for col in cat_cols:
        out[f"{col}_share"] = out[col].map(freq_maps[col]).fillna(0.0).astype(float)
        out[col] = out[col].astype("category")

    num_cols = [
        "insp_year", "insp_month", "insp_day", "insp_dow", "insp_doy",
        "sin_doy", "cos_doy", "insp_quarter", "insp_is_weekend",
        "circle_name_share", "division_share", "sub_division_share", "section_share",
    ]
    feature_cols = cat_cols + num_cols
    return out, feature_cols, cat_cols, freq_maps

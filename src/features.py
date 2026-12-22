"""Feature engineering for LossRadar (Statement 3: Feeder AT&C Loss & Enforcement)."""

from __future__ import annotations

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


def _extract_name_token(name: str) -> str:
    s = re.sub(r"\b11\s*KV\b", "", str(name).upper())
    s = re.sub(r"[-_/]\d+$", "", s).strip()
    toks = [t for t in re.split(r"[^A-Z]+", s) if len(t) >= 3]
    return toks[0] if toks else "OTHER"


def extract_feeder_features(
    df: pd.DataFrame,
    tfidf: TfidfVectorizer | None = None,
    svd: TruncatedSVD | None = None,
    fit: bool = False,
) -> tuple[pd.DataFrame, list[str], TfidfVectorizer, TruncatedSVD]:
    """Build leak-free features for `feeder_energy_monthly` using only test-available columns."""
    out = df.copy()
    out["month_dt"] = pd.to_datetime(out["month"])
    out = out.sort_values(["feeder_mask_id", "month_dt"]).reset_index(drop=True)

    # Calendar / seasonal features
    out["month_num"] = out["month_dt"].dt.month
    out["quarter"] = out["month_dt"].dt.quarter
    out["sin_month"] = np.sin(2 * np.pi * out["month_num"] / 12.0)
    out["cos_month"] = np.cos(2 * np.pi * out["month_num"] / 12.0)
    out["is_summer"] = out["month_num"].isin([4, 5, 6]).astype(int)
    out["is_monsoon"] = out["month_num"].isin([7, 8, 9]).astype(int)
    out["is_winter"] = out["month_num"].isin([11, 12, 1, 2]).astype(int)
    out["log_input_kwh"] = np.log1p(out["input_energy_kwh"].clip(lower=0))

    # Feeder-level input energy profile
    grp = out.groupby("feeder_mask_id")["input_energy_kwh"]
    f_stats = grp.agg(
        feeder_mean_input="mean",
        feeder_std_input="std",
        feeder_min_input="min",
        feeder_max_input="max",
        feeder_median_input="median",
        feeder_q25_input=lambda s: s.quantile(0.25),
        feeder_q75_input=lambda s: s.quantile(0.75),
        feeder_skew_input="skew",
        feeder_n_months="count",
    ).reset_index()
    f_stats["feeder_std_input"] = f_stats["feeder_std_input"].fillna(0.0)
    f_stats["feeder_skew_input"] = f_stats["feeder_skew_input"].fillna(0.0)
    f_stats["feeder_cv_input"] = f_stats["feeder_std_input"] / (f_stats["feeder_mean_input"] + 1e-6)
    f_stats["feeder_max_min_ratio"] = f_stats["feeder_max_input"] / (f_stats["feeder_min_input"] + 1e-6)
    f_stats["feeder_min_med_ratio"] = f_stats["feeder_min_input"] / (f_stats["feeder_median_input"] + 1e-6)
    f_stats["feeder_iqr_ratio"] = (f_stats["feeder_q75_input"] - f_stats["feeder_q25_input"]) / (f_stats["feeder_median_input"] + 1e-6)
    f_stats["feeder_log_mean_input"] = np.log1p(f_stats["feeder_mean_input"].clip(lower=0))

    # Peak & trough month per feeder
    peak_idx = out.groupby("feeder_mask_id")["input_energy_kwh"].idxmax()
    trough_idx = out.groupby("feeder_mask_id")["input_energy_kwh"].idxmin()
    peak_month = out.loc[peak_idx, ["feeder_mask_id", "month_num"]].rename(columns={"month_num": "feeder_peak_month"})
    trough_month = out.loc[trough_idx, ["feeder_mask_id", "month_num"]].rename(columns={"month_num": "feeder_trough_month"})

    # Seasonal profile per feeder
    summer_mean = out[out["is_summer"] == 1].groupby("feeder_mask_id")["input_energy_kwh"].mean().rename("feeder_summer_input")
    winter_mean = out[out["is_winter"] == 1].groupby("feeder_mask_id")["input_energy_kwh"].mean().rename("feeder_winter_input")
    monsoon_mean = out[out["is_monsoon"] == 1].groupby("feeder_mask_id")["input_energy_kwh"].mean().rename("feeder_monsoon_input")

    out = out.merge(f_stats, on="feeder_mask_id", how="left")
    out = out.merge(peak_month, on="feeder_mask_id", how="left")
    out = out.merge(trough_month, on="feeder_mask_id", how="left")
    out = out.merge(summer_mean, on="feeder_mask_id", how="left")
    out = out.merge(winter_mean, on="feeder_mask_id", how="left")
    out = out.merge(monsoon_mean, on="feeder_mask_id", how="left")

    out["feeder_summer_input"] = out["feeder_summer_input"].fillna(out["feeder_mean_input"])
    out["feeder_winter_input"] = out["feeder_winter_input"].fillna(out["feeder_mean_input"])
    out["feeder_monsoon_input"] = out["feeder_monsoon_input"].fillna(out["feeder_mean_input"])

    out["summer_winter_ratio"] = out["feeder_summer_input"] / (out["feeder_winter_input"] + 1e-6)
    out["monsoon_summer_ratio"] = out["feeder_monsoon_input"] / (out["feeder_summer_input"] + 1e-6)

    # Normalized 12-month load signature per feeder
    out["input_ratio_mean"] = out["input_energy_kwh"] / (out["feeder_mean_input"] + 1e-6)
    month_sig = (
        out.pivot_table(index="feeder_mask_id", columns="month_num", values="input_ratio_mean", aggfunc="mean")
        .reindex(columns=list(range(1, 13)))
        .fillna(1.0)
    )
    month_sig.columns = [f"sig_m{m}" for m in range(1, 13)]
    out = out.merge(month_sig.reset_index(), on="feeder_mask_id", how="left")

    # Relative position of this month's input energy within the feeder's own history
    out["input_ratio_median"] = out["input_energy_kwh"] / (out["feeder_median_input"] + 1e-6)
    out["input_zscore"] = (out["input_energy_kwh"] - out["feeder_mean_input"]) / (out["feeder_std_input"] + 1e-3)
    out["months_from_peak"] = np.abs(out["month_num"] - out["feeder_peak_month"])

    # Month-over-month lag/lead ratios & rolling 3-month ratio within feeder
    prev_input = out.groupby("feeder_mask_id")["input_energy_kwh"].shift(1)
    next_input = out.groupby("feeder_mask_id")["input_energy_kwh"].shift(-1)
    roll3 = out.groupby("feeder_mask_id")["input_energy_kwh"].transform(lambda s: s.rolling(3, min_periods=1, center=True).mean())
    out["input_mom_ratio"] = (out["input_energy_kwh"] / (prev_input + 1e-6)).fillna(1.0)
    out["input_lead_ratio"] = (next_input / (out["input_energy_kwh"] + 1e-6)).fillna(1.0)
    out["input_roll3_ratio"] = out["input_energy_kwh"] / (roll3 + 1e-6)

    # Structural features from feeder_mask_id (prefix2 = area, prefix3 = substation)
    mask_digits = out["feeder_mask_id"].astype(str).str.replace("*", "", regex=False)
    out["mask_len"] = mask_digits.str.len()
    out["mask_prefix2_str"] = mask_digits.str[:2]
    out["mask_prefix3_str"] = mask_digits.str[:3]
    out["mask_suffix2_str"] = mask_digits.str[-2:]
    out["mask_prefix2"] = pd.to_numeric(out["mask_prefix2_str"], errors="coerce").fillna(-1)
    out["mask_prefix3"] = pd.to_numeric(out["mask_prefix3_str"], errors="coerce").fillna(-1)
    out["mask_suffix2"] = pd.to_numeric(out["mask_suffix2_str"], errors="coerce").fillna(-1)

    # Feeder input relative to its substation (prefix3) & area (prefix2) peers + rank
    p3_mean = out.groupby("mask_prefix3_str")["feeder_mean_input"].transform("mean")
    p2_mean = out.groupby("mask_prefix2_str")["feeder_mean_input"].transform("mean")
    out["input_vs_p3_mean"] = out["feeder_mean_input"] / (p3_mean + 1e-6)
    out["input_vs_p2_mean"] = out["feeder_mean_input"] / (p2_mean + 1e-6)
    out["feeder_rank_global"] = out["feeder_mean_input"].rank(pct=True)
    out["feeder_rank_p2"] = out.groupby("mask_prefix2_str")["feeder_mean_input"].rank(pct=True)

    # Feeder name domain keywords & text embeddings
    clean_name = (
        out["feeder_name"]
        .astype(str)
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    out["clean_feeder_name"] = clean_name
    out["name_token1"] = clean_name.map(_extract_name_token)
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

    extra_df = pd.DataFrame({**kw_data, **svd_data}, index=out.index)
    out = pd.concat([out, extra_df], axis=1)

    sig_cols = [f"sig_m{m}" for m in range(1, 13)]
    feature_cols = [
        "input_energy_kwh", "log_input_kwh",
        "month_num", "quarter", "sin_month", "cos_month",
        "is_summer", "is_monsoon", "is_winter",
        "feeder_mean_input", "feeder_std_input", "feeder_min_input",
        "feeder_max_input", "feeder_median_input", "feeder_q25_input", "feeder_q75_input",
        "feeder_skew_input", "feeder_n_months", "feeder_cv_input",
        "feeder_max_min_ratio", "feeder_min_med_ratio", "feeder_iqr_ratio",
        "feeder_log_mean_input", "feeder_peak_month", "feeder_trough_month", "months_from_peak",
        "summer_winter_ratio", "monsoon_summer_ratio",
        "input_ratio_mean", "input_ratio_median", "input_zscore",
        "input_mom_ratio", "input_lead_ratio", "input_roll3_ratio",
        "mask_len", "mask_prefix2", "mask_prefix3", "mask_suffix2",
        "input_vs_p3_mean", "input_vs_p2_mean", "feeder_rank_global", "feeder_rank_p2",
        "name_len", "name_word_count", "name_has_digit",
    ] + sig_cols + list(kw_data.keys()) + svd_cols

    return out, feature_cols, tfidf, svd


def extract_enforcement_features(
    df: pd.DataFrame,
    freq_maps: dict[str, dict] | None = None,
    fit: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, dict]]:
    """Build leak-free features for `enforcement_inspections` using only test-available columns."""
    out = df.copy()
    dt = pd.to_datetime(out["inspection_date"])
    out["insp_year"] = dt.dt.year
    out["insp_month"] = dt.dt.month
    out["insp_day"] = dt.dt.day
    out["insp_dow"] = dt.dt.dayofweek
    out["insp_doy"] = dt.dt.dayofyear
    out["days_since_start"] = (dt - pd.Timestamp("2025-04-01")).dt.days
    out["sin_doy"] = np.sin(2 * np.pi * out["insp_doy"] / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * out["insp_doy"] / 365.25)
    out["insp_quarter"] = dt.dt.quarter
    out["insp_is_weekend"] = (out["insp_dow"] >= 5).astype(int)
    out["insp_ym"] = dt.dt.to_period("M").astype(str)
    out["insp_date_str"] = dt.dt.strftime("%Y-%m-%d")

    # Interaction keys for raid-day and monthly target encoding
    out["sec_date"] = out["section"].astype(str) + "|" + out["insp_date_str"]
    out["subdiv_date"] = out["sub_division"].astype(str) + "|" + out["insp_date_str"]
    out["sec_ym"] = out["section"].astype(str) + "|" + out["insp_ym"]
    out["div_ym"] = out["division"].astype(str) + "|" + out["insp_ym"]

    # Enforcement drive intensity
    out["sec_day_count"] = out.groupby(["section", "inspection_date"])["consumer_id"].transform("count")
    out["subdiv_day_count"] = out.groupby(["sub_division", "inspection_date"])["consumer_id"].transform("count")
    out["sec_month_count"] = out.groupby(["section", "insp_ym"])["consumer_id"].transform("count")
    out["subdiv_month_count"] = out.groupby(["sub_division", "insp_ym"])["consumer_id"].transform("count")
    out["div_month_count"] = out.groupby(["division", "insp_ym"])["consumer_id"].transform("count")
    out["circle_month_count"] = out.groupby(["circle_name", "insp_ym"])["consumer_id"].transform("count")
    out["sec_day_share_month"] = out["sec_day_count"] / (out["sec_month_count"] + 1.0)
    out["sec_month_share_div"] = out["sec_month_count"] / (out["div_month_count"] + 1.0)

    cat_cols = ["circle_name", "division", "sub_division", "section"]
    if fit:
        freq_maps = {}
        for col in cat_cols:
            freq_maps[col] = out[col].value_counts().to_dict()
    assert freq_maps is not None

    for col in cat_cols:
        out[f"{col}_freq"] = out[col].map(freq_maps[col]).fillna(0).astype(float)
        out[col] = out[col].astype("category")

    num_cols = [
        "insp_year", "insp_month", "insp_day", "insp_dow", "insp_doy",
        "days_since_start", "sin_doy", "cos_doy", "insp_quarter", "insp_is_weekend",
        "sec_day_count", "subdiv_day_count", "sec_month_count",
        "subdiv_month_count", "div_month_count", "circle_month_count",
        "sec_day_share_month", "sec_month_share_div",
        "circle_name_freq", "division_freq", "sub_division_freq", "section_freq",
    ]
    feature_cols = cat_cols + num_cols
    return out, feature_cols, cat_cols, freq_maps

# features.py

import numpy as np
import pandas as pd
from typing import Tuple

from config import SEQ_LEN


# -------------------------------
# Day columns detection
# -------------------------------
def _detect_day_columns(df: pd.DataFrame):
    """
    Detect columns like D1, D2, ..., D31
    Avoid things like 'Date', 'Duration', etc.
    """
    day_cols = []
    for c in df.columns:
        name = str(c).strip()
        upper = name.upper()
        if upper.startswith("D") and upper[1:].isdigit():
            day_cols.append(c)

    if not day_cols:
        raise ValueError("No day columns detected (expected D1..D31) in daywise data.")

    day_cols = sorted(day_cols, key=lambda x: int(str(x).strip()[1:]))

    print("[DEBUG] Using day columns:", day_cols)
    return day_cols


def _mask_out_of_month_days(daywise: pd.DataFrame, vals: np.ndarray, day_cols: list) -> np.ndarray:
    """
    For 30-day months (Sep/Nov), D31 often appears as 0.
    This function masks day columns beyond actual days_in_month as NaN
    so stats (mean/std/min/max) are not biased.
    """
    if "date" not in daywise.columns:
        return vals

    dim = daywise["date"].dt.days_in_month.to_numpy().reshape(-1, 1)
    day_nums = np.array([int(str(c).strip()[1:]) for c in day_cols]).reshape(1, -1)
    valid_mask = day_nums <= dim  # shape (n_rows, n_days)

    vals_masked = np.where(valid_mask, vals, np.nan)
    return vals_masked


# -------------------------------
# Event normalisation (synthetic + real)
# -------------------------------
def _standardize_event_bucket(event_name: pd.Series, event_class: pd.Series) -> pd.Series:
    """
    Create a stable bucket label from event_name/event_class.
    Works for both synthetic events and (most) real-event naming differences.
    """
    en = event_name.fillna("").astype(str).str.lower()
    ec = event_class.fillna("").astype(str).str.lower()

    bucket = pd.Series(["other"] * len(en), index=en.index)

    bucket = np.where(ec.str.contains("voltage"), "voltage", bucket)
    bucket = np.where(ec.str.contains("current"), "current", bucket)
    bucket = np.where(ec.str.contains("power"), "power", bucket)
    bucket = np.where(ec.str.contains("tamper"), "tamper", bucket)

    bucket = np.where(en.str.contains("low voltage") | en.str.contains("high voltage") | en.str.contains("phase"), "voltage", bucket)
    bucket = np.where(en.str.contains("over current") | en.str.contains("current surge") | en.str.contains("current reversal") | en.str.contains("neutral"), "current", bucket)
    bucket = np.where(en.str.contains("power failure") | en.str.contains("power restoration") | en.str.contains("outage"), "power", bucket)
    bucket = np.where(en.str.contains("magnetic") | en.str.contains("cover open") | en.str.contains("tamper") | en.str.contains("under-registration"), "tamper", bucket)

    return pd.Series(bucket, index=en.index)


def _standardize_event_type(event_name: pd.Series) -> pd.Series:
    """
    Tag key event types that are useful in rules/interpretation.
    """
    en = event_name.fillna("").astype(str).str.lower()

    t = pd.Series(["other"] * len(en), index=en.index)
    t = np.where(en.str.contains("low voltage"), "lv", t)
    t = np.where(en.str.contains("high voltage"), "hv", t)
    t = np.where(en.str.contains("over current") | en.str.contains("current surge"), "overcurrent", t)
    t = np.where(en.str.contains("current reversal"), "current_reversal", t)
    t = np.where(en.str.contains("neutral"), "neutral_disturbance", t)
    t = np.where(en.str.contains("power failure"), "power_failure", t)
    t = np.where(en.str.contains("power restoration"), "power_restoration", t)
    t = np.where(en.str.contains("magnetic"), "magnetic", t)
    t = np.where(en.str.contains("cover open"), "cover_open", t)

    return pd.Series(t, index=en.index)


# -------------------------------
# Feature builder
# -------------------------------
def build_meter_month_features(daywise: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """
    Build features per (meterSerialNo, date (month_start)).
    - daywise: each row = meter-month with D1..D31
    - events: event logs merged across months (already normalized in data_loader)
    """

    # ---- 1) Day columns ----
    day_cols = _detect_day_columns(daywise)

    # ---- 2) Base identity ----
    base = daywise[["meterSerialNo", "date"]].reset_index(drop=True)

    # ---- 3) kWh stats (mask out-of-month days) ----
    vals = daywise[day_cols].to_numpy(dtype=float)  # (n_samples, n_days)
    vals = _mask_out_of_month_days(daywise, vals, day_cols)

    mean_kwh = np.nanmean(vals, axis=1)
    std_kwh = np.nanstd(vals, axis=1)
    min_kwh = np.nanmin(vals, axis=1)
    max_kwh = np.nanmax(vals, axis=1)
    range_kwh = max_kwh - min_kwh

    # Flatline score: % of valid adjacent differences < 0.5 kWh
    diffs = np.abs(np.diff(vals, axis=1))
    valid_pair = (~np.isnan(vals[:, :-1])) & (~np.isnan(vals[:, 1:]))
    diffs = np.where(valid_pair, diffs, np.nan)

    thr = 0.5
    flatline_numer = np.nansum((diffs < thr) & valid_pair, axis=1)
    flatline_denom = np.sum(valid_pair, axis=1)
    flatline_denom = np.where(flatline_denom == 0, 1, flatline_denom)
    flatline_score = flatline_numer / flatline_denom

    zero_days = np.nansum(vals <= 0.01, axis=1)
    spike_days = np.nansum(vals > (mean_kwh.reshape(-1, 1) + 2 * (std_kwh.reshape(-1, 1) + 1e-6)), axis=1)

    kwh_features = pd.DataFrame({
        "mean_kwh": mean_kwh,
        "std_kwh": std_kwh,
        "min_kwh": min_kwh,
        "max_kwh": max_kwh,
        "range_kwh": range_kwh,
        "flatline_score": flatline_score,
        "zero_days": zero_days,
        "spike_days": spike_days,
    })

    feat_df = pd.concat([base, kwh_features], axis=1)
    feat_df = feat_df.loc[:, ~feat_df.columns.duplicated()]

    # ---- 4) Month-over-month change ----
    feat_df = feat_df.sort_values(["meterSerialNo", "date"])
    feat_df["prev_mean_kwh"] = feat_df.groupby("meterSerialNo")["mean_kwh"].shift(1)
    feat_df["mom_change_pct"] = (feat_df["mean_kwh"] - feat_df["prev_mean_kwh"]) / feat_df["prev_mean_kwh"]
    feat_df["mom_change_pct"] = feat_df["mom_change_pct"].replace([np.inf, -np.inf], np.nan)

    # ---- 5) Event-based features (multi-category) ----
    if events is None or events.empty:
        for col in [
            "total_events", "events_days_affected", "avg_event_duration",
            "voltage_events", "current_events", "power_events", "tamper_events",
            "lv_event_count", "hv_event_count", "overcurrent_count", "current_reversal_count",
            "power_failure_count", "magnetic_count", "cover_open_count", "neutral_disturbance_count",
        ]:
            feat_df[col] = 0
        return feat_df

    ev = events.copy()
    ev["month_start"] = ev["occ_time"].dt.to_period("M").dt.to_timestamp()

    # ✅ index-safe fallback series
    ev_event_name = ev.get("event_name", pd.Series("", index=ev.index))
    ev_event_class = ev.get("event_class", pd.Series("", index=ev.index))

    ev["bucket"] = _standardize_event_bucket(ev_event_name, ev_event_class)
    ev["etype"] = _standardize_event_type(ev_event_name)

    total_agg = ev.groupby(["meterSerialNo", "month_start"]).agg(
        total_events=("event_name", "count"),
        events_days_affected=("occ_time", lambda x: x.dt.date.nunique()),
        avg_event_duration=("duration_min", "mean"),
    ).reset_index()

    bucket_pivot = (
        ev.pivot_table(index=["meterSerialNo", "month_start"], columns="bucket", values="event_name", aggfunc="count", fill_value=0)
        .reset_index()
    )
    for b in ["voltage", "current", "power", "tamper"]:
        if b not in bucket_pivot.columns:
            bucket_pivot[b] = 0
    bucket_pivot = bucket_pivot.rename(columns={
        "voltage": "voltage_events",
        "current": "current_events",
        "power": "power_events",
        "tamper": "tamper_events",
    })

    etype_pivot = (
        ev.pivot_table(index=["meterSerialNo", "month_start"], columns="etype", values="event_name", aggfunc="count", fill_value=0)
        .reset_index()
    )
    for t in ["lv", "hv", "overcurrent", "current_reversal", "power_failure", "magnetic", "cover_open", "neutral_disturbance"]:
        if t not in etype_pivot.columns:
            etype_pivot[t] = 0

    etype_pivot = etype_pivot.rename(columns={
        "lv": "lv_event_count",
        "hv": "hv_event_count",
        "overcurrent": "overcurrent_count",
        "current_reversal": "current_reversal_count",
        "power_failure": "power_failure_count",
        "magnetic": "magnetic_count",
        "cover_open": "cover_open_count",
        "neutral_disturbance": "neutral_disturbance_count",
    })

    feat_df = feat_df.merge(
        total_agg,
        left_on=["meterSerialNo", "date"],
        right_on=["meterSerialNo", "month_start"],
        how="left",
    ).drop(columns=["month_start"], errors="ignore")

    feat_df = feat_df.merge(
        bucket_pivot,
        left_on=["meterSerialNo", "date"],
        right_on=["meterSerialNo", "month_start"],
        how="left",
    ).drop(columns=["month_start"], errors="ignore")

    feat_df = feat_df.merge(
        etype_pivot,
        left_on=["meterSerialNo", "date"],
        right_on=["meterSerialNo", "month_start"],
        how="left",
    ).drop(columns=["month_start"], errors="ignore")

    for col in [
        "total_events", "events_days_affected", "avg_event_duration",
        "voltage_events", "current_events", "power_events", "tamper_events",
        "lv_event_count", "hv_event_count", "overcurrent_count", "current_reversal_count",
        "power_failure_count", "magnetic_count", "cover_open_count", "neutral_disturbance_count",
    ]:
        if col not in feat_df.columns:
            feat_df[col] = 0
        feat_df[col] = feat_df[col].fillna(0)

    days_in_month = feat_df["date"].dt.days_in_month.astype(float)
    days_in_month = days_in_month.replace(0, 30.0)

    feat_df["events_per_day"] = feat_df["total_events"] / days_in_month
    feat_df["lv_density"] = feat_df["lv_event_count"] / days_in_month
    feat_df["tamper_density"] = feat_df["tamper_events"] / days_in_month

    feat_df = feat_df.loc[:, ~feat_df.columns.duplicated()]
    return feat_df


# -------------------------------
# AE sequence prep
# -------------------------------
def prepare_sequences_for_ae(daywise: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Prepare daily kWh sequences [D1..DSEQ_LEN] for LSTM AE.

    ✅ Production-friendly scaling:
    - Use log1p(kWh) to reduce scale/skew
    - Use GLOBAL mean/std across the whole dataset (not per-sequence)
      so level changes (drops/under-registration) remain visible.

    Returns:
      X_np: (n_samples, seq_len, 1)
      meta: DataFrame with meterSerialNo, date for each sequence
    """
    day_cols = _detect_day_columns(daywise)
    use_days = day_cols[:SEQ_LEN]  # (D1..D30)

    meta = daywise[["meterSerialNo", "date"]].copy()

    seq = daywise[use_days].values.astype(float)
    seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)
    seq = np.clip(seq, a_min=0.0, a_max=None)

    # log transform to stabilize variance
    seq_log = np.log1p(seq)

    # global scaling (across all samples and timesteps)
    mu = float(np.mean(seq_log))
    sigma = float(np.std(seq_log))
    if sigma < 1e-8:
        sigma = 1.0

    seq_scaled = (seq_log - mu) / sigma

    # store for debugging (optional: useful when you print scaler later)
    prepare_sequences_for_ae.last_scaler = {"mean": mu, "std": sigma}

    X = seq_scaled[..., np.newaxis]  # (n_samples, seq_len, 1)
    return X, meta

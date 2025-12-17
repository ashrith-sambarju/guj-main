# dtr_validation.py
from __future__ import annotations

import numpy as np
import pandas as pd

from config import ALLOWED_TECH_LOSS, THEFT_MARGIN_EXTRA


def _day_cols():
    return [f"D{i}" for i in range(1, 32)]


def _day_num(col: str) -> int:
    try:
        return int(str(col).strip()[1:])
    except Exception:
        return -1


def _mask_invalid_days_by_month(df: pd.DataFrame, day_cols: list[str], month_start_col: str) -> pd.DataFrame:
    """
    For each row, mask day columns beyond that month length as NaN.
    Prevents padded days (like D31 in Sep/Nov) from biasing means.
    """
    out = df.copy()
    dim = out[month_start_col].dt.days_in_month.to_numpy()

    for col in day_cols:
        d = _day_num(col)
        if d < 1:
            continue
        out.loc[dim < d, col] = np.nan

    return out


def validate_dtr(daywise_all: pd.DataFrame, dtr_all: pd.DataFrame, feat_df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds a day-level validation table:
    For each month + day:
      - sum_meter_kwh
      - dtr_kwh
      - expected_max_kwh (meters_sum * (1 + allowed_loss))   -> mismatch threshold
      - theft_threshold_kwh (meters_sum * (1 + allowed_loss + extra_margin))
      - dtr_mismatch_flag (DTR > expected_max_kwh)
      - theft_flag (DTR > theft_threshold_kwh)
      - culprit ranking (only when mismatch exists)
      - priority buckets (high/medium/low)
    """

    all_day_cols = [c for c in _day_cols() if c in daywise_all.columns and c in dtr_all.columns]
    if not all_day_cols:
        raise ValueError("[DTR_VALIDATION] No common D1..D31 columns found between daywise and dtr data.")

    daywise_all = daywise_all.copy()
    dtr_all = dtr_all.copy()
    feat_df = feat_df.copy()

    if "date" not in daywise_all.columns or "date" not in dtr_all.columns:
        raise ValueError("[DTR_VALIDATION] daywise_all and dtr_all must contain 'date' column parsed as datetime.")

    daywise_all["month_start"] = daywise_all["date"].dt.to_period("M").dt.to_timestamp()
    dtr_all["month_start"] = dtr_all["date"].dt.to_period("M").dt.to_timestamp()
    feat_df["month_start"] = feat_df["date"].dt.to_period("M").dt.to_timestamp()

    # Total reported meter energy per month (sum across meters)
    meters_month_sum = daywise_all.groupby("month_start")[all_day_cols].sum().reset_index()

    # DTR per month (typically 1 row per transformer)
    dtr_month = dtr_all[["month_start"] + all_day_cols].copy()

    month_merge = meters_month_sum.merge(
        dtr_month, on="month_start", suffixes=("_meters", "_dtr"), how="inner"
    )
    if month_merge.empty:
        raise ValueError("[DTR_VALIDATION] No overlapping months between meter sums and DTR data after merge.")

    # -----------------------------
    # Build day-wise validation rows
    # -----------------------------
    rows = []
    for _, row in month_merge.iterrows():
        month_start = row["month_start"]
        days_in_month = int(pd.Timestamp(month_start).days_in_month)

        for day in range(1, days_in_month + 1):
            dcol = f"D{day}"
            meters_key = f"{dcol}_meters"
            dtr_key = f"{dcol}_dtr"

            if meters_key not in month_merge.columns or dtr_key not in month_merge.columns:
                continue

            meters_val = float(row[meters_key])
            dtr_val = float(row[dtr_key])

            expected_max = meters_val * (1.0 + ALLOWED_TECH_LOSS)
            theft_threshold = meters_val * (1.0 + ALLOWED_TECH_LOSS + THEFT_MARGIN_EXTRA)

            mismatch_kwh = dtr_val - meters_val
            mismatch_pct = (mismatch_kwh / meters_val) if meters_val > 1e-6 else 0.0

            dtr_mismatch_flag = bool(dtr_val > expected_max)
            theft_flag = bool(dtr_val > theft_threshold)

            # Proper calendar date (D1 = first day of that month)
            actual_date = pd.Timestamp(month_start) + pd.to_timedelta(day - 1, unit="D")

            rows.append({
                "month_start": month_start,
                "day": int(day),
                "date": actual_date,

                "sum_meter_kwh": round(meters_val, 4),
                "dtr_kwh": round(dtr_val, 4),

                "expected_max_kwh": round(expected_max, 4),
                "theft_threshold_kwh": round(theft_threshold, 4),

                "dtr_mismatch_kwh": round(mismatch_kwh, 4),
                "dtr_mismatch_pct": round(float(mismatch_pct), 4),

                "dtr_mismatch_flag": dtr_mismatch_flag,
                "theft_flag": theft_flag,

                "excess_over_threshold_kwh": round(dtr_val - theft_threshold, 4),
            })

    val_df = pd.DataFrame(rows)

    # -----------------------------
    # Culprit attribution (only when mismatch exists)
    # -----------------------------
    meter_month = daywise_all[["meterSerialNo", "month_start"] + all_day_cols].copy()
    meter_month["meterSerialNo"] = meter_month["meterSerialNo"].astype(str).str.strip()

    meter_month = _mask_invalid_days_by_month(meter_month, all_day_cols, "month_start")
    meter_month["month_mean"] = meter_month[all_day_cols].mean(axis=1, skipna=True)

    useful_cols = [
        "meterSerialNo", "month_start",
        "label", "theft_cue", "reason",
        "if_anomaly_score", "ae_anomaly_score",
        "flatline_score",
        "tamper_events",
        "magnetic_count", "cover_open_count",
    ]
    useful_cols = [c for c in useful_cols if c in feat_df.columns]
    model_month = feat_df[useful_cols].copy()
    model_month["meterSerialNo"] = model_month["meterSerialNo"].astype(str).str.strip()

    meter_month = meter_month.merge(model_month, on=["meterSerialNo", "month_start"], how="left")

    suspects = []
    # rank suspects for any mismatch day where "missing energy" is positive
    target_rows = val_df[(val_df["dtr_mismatch_flag"] == True) & (val_df["dtr_mismatch_kwh"] > 0)].copy()

    for _, t in target_rows.iterrows():
        m = t["month_start"]
        day = int(t["day"])
        dcol = f"D{day}"

        temp = meter_month[meter_month["month_start"] == m].copy()
        if dcol not in temp.columns:
            continue

        temp["day_kwh"] = pd.to_numeric(temp[dcol], errors="coerce").fillna(0.0)
        temp["month_mean"] = pd.to_numeric(temp["month_mean"], errors="coerce").fillna(0.0)

        # Under-reporting signal (drop vs monthly mean)
        temp["drop_kwh"] = (temp["month_mean"] - temp["day_kwh"]).clip(lower=0.0)
        denom = temp["month_mean"].replace(0.0, np.nan)
        temp["drop_pct"] = (temp["drop_kwh"] / denom).fillna(0.0).clip(lower=0.0)

        # tamper/freeze
        temp["flatline_score"] = pd.to_numeric(temp.get("flatline_score", 0.0), errors="coerce").fillna(0.0)
        temp["tamper_events"] = pd.to_numeric(temp.get("tamper_events", 0.0), errors="coerce").fillna(0.0)
        temp["magnetic_count"] = pd.to_numeric(temp.get("magnetic_count", 0.0), errors="coerce").fillna(0.0)
        temp["cover_open_count"] = pd.to_numeric(temp.get("cover_open_count", 0.0), errors="coerce").fillna(0.0)

        # model scores (light)
        temp["if_anomaly_score"] = pd.to_numeric(temp.get("if_anomaly_score", 0.0), errors="coerce").fillna(0.0)
        temp["ae_anomaly_score"] = pd.to_numeric(temp.get("ae_anomaly_score", 0.0), errors="coerce").fillna(0.0)

        label = temp.get("label", pd.Series(index=temp.index, dtype="object")).fillna("").astype(str)
        temp["label_bonus"] = np.where(label == "Cat1", 0.40, np.where(label == "Cat2", 0.30, 0.0))

        # Ranking score (tuned for missing-energy cases)
        temp["rank_score"] = (
            1.60 * temp["drop_pct"]
            + 0.30 * temp["if_anomaly_score"]
            + 0.05 * temp["ae_anomaly_score"]
            + 0.70 * temp["flatline_score"]
            + 0.25 * (temp["tamper_events"] > 0).astype(float)
            + 0.15 * (temp["magnetic_count"] > 0).astype(float)
            + 0.10 * (temp["cover_open_count"] > 0).astype(float)
            + temp["label_bonus"]
        )

        top = temp.sort_values("rank_score", ascending=False).head(5).copy()

        def _join_list(xs) -> str:
            xs = [str(x).strip() for x in xs if str(x).strip() and str(x).strip().lower() != "nan"]
            return ", ".join(xs)

        meters = top["meterSerialNo"].astype(str).tolist()
        labels_ = top.get("label", pd.Series("", index=top.index)).fillna("").astype(str).tolist()
        cues_ = top.get("theft_cue", pd.Series("", index=top.index)).fillna("").astype(str).tolist()

        scores_ = top["rank_score"].round(4).astype(str).tolist()
        drop_pct_ = (top["drop_pct"] * 100).round(2).astype(str).tolist()
        flat_ = top["flatline_score"].round(3).astype(str).tolist()

        high = meters[:1]
        medium = meters[1:3]
        low = meters[3:5]

        suspects.append({
            "month_start": m,
            "day": day,

            "top_suspects": _join_list(meters),
            "top_labels": _join_list(labels_),
            "top_cues": _join_list(cues_),

            "top_rank_scores": _join_list(scores_),
            "top_drop_pct": _join_list(drop_pct_),
            "top_flatline": _join_list(flat_),

            "high_priority_suspects": _join_list(high),
            "medium_priority_suspects": _join_list(medium),
            "low_priority_suspects": _join_list(low),
        })

    suspects_df = pd.DataFrame(suspects)
    val_df = val_df.merge(suspects_df, on=["month_start", "day"], how="left")

    for c in ["high_priority_suspects", "medium_priority_suspects", "low_priority_suspects"]:
        if c in val_df.columns:
            val_df[c] = val_df[c].fillna("None")


    return val_df

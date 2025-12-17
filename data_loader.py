# data_loader.py
from __future__ import annotations

import pandas as pd

from config import (
    DAYWISE_FILES,
    EVENT_FILES,
    DTR_FILES,
    MONTHS_ALLOWED,
    YEAR,
)

# -------------------------------
# Helpers
# -------------------------------
def _parse_date_series(s: pd.Series) -> pd.Series:
    """
    Parse dates like '01-09-2024' (dayfirst) or ISO formats.
    """
    return pd.to_datetime(s, dayfirst=True, format="mixed", errors="coerce")


def _parse_event_dt_series(s: pd.Series) -> pd.Series:
    """
    Robust parsing for event timestamps that might be:
      - ISO: YYYY-MM-DD HH:MM:SS
      - dd-mm-YYYY HH:MM
      - mixed formats

    Strategy:
      1) Try format="mixed" WITHOUT dayfirst (best for ISO)
      2) Re-try failures with dayfirst=True (best for dd-mm)
    """
    # Normalize weird values early (optional but safer)
    s = s.astype(str).str.strip()

    # Pass 1: ISO-friendly
    dt = pd.to_datetime(s, errors="coerce", format="mixed")

    # Pass 2: dd-mm fallback
    mask = dt.isna()
    if mask.any():
        dt2 = pd.to_datetime(s[mask], errors="coerce", dayfirst=True, format="mixed")
        dt.loc[mask] = dt2

    return dt


def _ensure_day_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure D1..D31 exist and are numeric.
    """
    for i in range(1, 32):
        col = f"D{i}"
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def _require_file(path, tag: str):
    if not path.exists():
        raise FileNotFoundError(f"[{tag}] File not found: {path}")


# -------------------------------
# Loaders
# -------------------------------
def load_daywise_all() -> pd.DataFrame:
    """
    Load Sep/Oct/Nov daywise CSVs (all meters), concatenate, normalize.
    Each row = meter-month with D1..D31.
    """
    dfs = []

    for m in MONTHS_ALLOWED:
        path = DAYWISE_FILES[m]
        _require_file(path, "DAYWISE")

        df = pd.read_csv(path)

        if "date" not in df.columns:
            raise ValueError(f"[DAYWISE] Missing 'date' column in {path}")
        if "meterSerialNo" not in df.columns:
            raise ValueError(f"[DAYWISE] Missing 'meterSerialNo' column in {path}")

        df["meterSerialNo"] = df["meterSerialNo"].astype(str).str.strip()
        df["date"] = _parse_date_series(df["date"])

        before = df.shape[0]
        df = df.dropna(subset=["date"]).copy()
        after = df.shape[0]

        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year

        df = _ensure_day_columns(df)

        # Safer filter: month + year
        df = df[(df["year"] == YEAR) & (df["month"] == m)].copy()

        print(f"[DAYWISE] Loaded {path.name}: rows {before} -> {after}, kept {YEAR}-{m}: {df.shape[0]}")
        if df.empty:
            print(f"[WARN] [DAYWISE] After filtering, file has 0 rows: {path.name}")

        dfs.append(df)

    daywise = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    print(f"[DAYWISE] Combined shape: {daywise.shape} | unique meters: {daywise['meterSerialNo'].nunique() if not daywise.empty else 0}")
    return daywise


def load_events_all() -> pd.DataFrame:
    """
    Load Sep/Oct/Nov events CSVs (your *_Final.csv), concatenate, normalize.
    """
    dfs = []

    for m in MONTHS_ALLOWED:
        path = EVENT_FILES[m]
        _require_file(path, "EVENTS")

        df = pd.read_csv(path)

        rename_map = {
            "Meter Serial No": "meterSerialNo",
            "EventClassification_Name": "event_class",
            "Event_Name": "event_name",
            "Occ Time": "occ_time",
            "Res Time": "res_time",
            "Duration in Minute": "duration_min",
        }
        df = df.rename(columns=rename_map)

        required = ["meterSerialNo", "event_class", "event_name", "occ_time"]
        for c in required:
            if c not in df.columns:
                raise ValueError(f"[EVENTS] Missing required column '{c}' in {path}")

        df["meterSerialNo"] = df["meterSerialNo"].astype(str).str.strip()
        df["event_class"] = df["event_class"].astype(str).str.strip()
        df["event_name"] = df["event_name"].astype(str).str.strip()

        # ✅ robust parsing (avoids dayfirst warnings on ISO)
        df["occ_time"] = _parse_event_dt_series(df["occ_time"])
        if "res_time" in df.columns:
            df["res_time"] = _parse_event_dt_series(df["res_time"])
        else:
            df["res_time"] = pd.NaT

        # Drop invalid occ_time
        before = df.shape[0]
        df = df.dropna(subset=["occ_time"]).copy()
        after = df.shape[0]
        if after < before:
            print(f"[EVENTS] Dropped {before - after} rows with invalid occ_time in {path.name}")

        # duration_min
        if "duration_min" not in df.columns:
            df["duration_min"] = 0
        df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce").fillna(0).astype(int)
        df.loc[df["duration_min"] < 0, "duration_min"] = 0  # safety

        df["month"] = df["occ_time"].dt.month
        df["year"] = df["occ_time"].dt.year

        df = df[(df["year"] == YEAR) & (df["month"] == m)].copy()

        print(f"[EVENTS] Loaded {path.name}: rows={df.shape[0]}")
        if df.empty:
            print(f"[WARN] [EVENTS] After filtering, file has 0 rows: {path.name}")

        dfs.append(df)

    events = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    print(f"[EVENTS] Combined shape: {events.shape} | unique meters: {events['meterSerialNo'].nunique() if not events.empty else 0}")
    return events


def load_dtr_all() -> pd.DataFrame:
    """
    Load Sep/Oct/Nov DTR daywise files, concatenate.
    Each file has 1 row per transformer per month.
    """
    dfs = []

    for m in MONTHS_ALLOWED:
        path = DTR_FILES[m]
        _require_file(path, "DTR")

        df = pd.read_csv(path)

        if "date" not in df.columns:
            raise ValueError(f"[DTR] Missing 'date' column in {path}")

        df["date"] = _parse_date_series(df["date"])
        before = df.shape[0]
        df = df.dropna(subset=["date"]).copy()
        after = df.shape[0]

        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year

        df = _ensure_day_columns(df)

        df = df[(df["year"] == YEAR) & (df["month"] == m)].copy()

        print(f"[DTR] Loaded {path.name}: rows {before} -> {after}, kept {YEAR}-{m}: {df.shape[0]}")
        if df.empty:
            print(f"[WARN] [DTR] After filtering, file has 0 rows: {path.name}")

        dfs.append(df)

    dtr = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    print(f"[DTR] Combined shape: {dtr.shape}")
    return dtr

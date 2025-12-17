# dtr_injector.py
"""
OPTION 2 (BEST for culprit attribution):
- Inject theft by making ONE meter under-report on selected days.
- DTR is generated from ORIGINAL (true) sum of meters + technical loss,
  so DTR > reported meters on injected days -> theft_flag triggers.
- Writes:
  1) Injected daywise CSVs -> data/Daywise - 3 Months/Injected/
  2) Generated DTR CSVs    -> data/DTRWise - 3 Months/Generated/
  3) Injection log         -> data/DTRWise - 3 Months/DTR_Theft_Injection_Log.csv
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    DAYWISE_FILES,
    MONTHS_ALLOWED,
    YEAR,
    DTR_INJECTION_LOG,
    ALLOWED_TECH_LOSS,
    THEFT_MARGIN_EXTRA,
)

DAY_COLS = [f"D{i}" for i in range(1, 32)]


@dataclass
class InjectCfg:
    seed: int = 42
    loss_min: float = 0.05
    loss_max: float = 0.10
    theft_days_per_month: int = 3
    underreport_min: float = 0.25
    underreport_max: float = 0.70
    min_culprit_day_kwh: float = 5.0
    max_attempts_per_day: int = 30

    out_daywise_dir: Path = DATA_DIR / "Daywise - 3 Months" / "Injected"
    out_dtr_dir: Path = DATA_DIR / "DTRWise - 3 Months" / "Generated"


def _parse_date_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, dayfirst=True, format="mixed", errors="coerce")


def _ensure_day_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in DAY_COLS:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df


def _month_name(m: int) -> str:
    return {9: "Sep", 10: "Oct", 11: "Nov"}.get(m, f"M{m}")


def _threshold(sum_meters_kwh: float) -> float:
    return sum_meters_kwh * (1.0 + ALLOWED_TECH_LOSS + THEFT_MARGIN_EXTRA)


def _pick_days(days_in_month: int, k: int) -> List[int]:
    k = min(k, days_in_month)
    return random.sample(list(range(1, days_in_month + 1)), k=k)


def _choose_culprit(df_month: pd.DataFrame, day: int, cfg: InjectCfg) -> str:
    dcol = f"D{day}"
    candidates = df_month[df_month[dcol] >= cfg.min_culprit_day_kwh]
    if candidates.empty:
        return str(random.choice(df_month["meterSerialNo"].astype(str).tolist()))
    return str(random.choice(candidates["meterSerialNo"].astype(str).tolist()))


def run_injection(cfg: InjectCfg) -> pd.DataFrame:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    cfg.out_daywise_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dtr_dir.mkdir(parents=True, exist_ok=True)
    DTR_INJECTION_LOG.parent.mkdir(parents=True, exist_ok=True)

    log_rows: List[dict] = []

    for m in MONTHS_ALLOWED:
        src_path = DAYWISE_FILES[m]
        df = pd.read_csv(src_path)

        if "meterSerialNo" not in df.columns or "date" not in df.columns:
            raise ValueError(f"[INJECT] Missing meterSerialNo/date in {src_path}")

        df["date"] = _parse_date_series(df["date"])
        df = df.dropna(subset=["date"]).copy()
        df = _ensure_day_cols(df)

        month_start = df["date"].dt.to_period("M").dt.to_timestamp().iloc[0]
        days_in_month = int(pd.Timestamp(month_start).days_in_month)

        df_true = df.copy()

        loss_pct_by_day = {d: float(np.random.uniform(cfg.loss_min, cfg.loss_max)) for d in range(1, days_in_month + 1)}
        theft_days = _pick_days(days_in_month, cfg.theft_days_per_month)

        for day in theft_days:
            dcol = f"D{day}"
            ok = False
            last_debug = {}

            for attempt in range(1, cfg.max_attempts_per_day + 1):
                culprit = _choose_culprit(df_true, day, cfg)
                mask = df["meterSerialNo"].astype(str) == str(culprit)

                culprit_true = float(df_true.loc[mask, dcol].iloc[0]) if mask.any() else 0.0
                ur_pct = float(np.random.uniform(cfg.underreport_min, cfg.underreport_max))
                culprit_reported = max(culprit_true * (1.0 - ur_pct), 0.0)

                df_tmp = df.copy()
                df_tmp.loc[mask, dcol] = culprit_reported

                base_sum_true = float(df_true[dcol].sum())
                reported_sum = float(df_tmp[dcol].sum())
                stolen_kwh = max(base_sum_true - reported_sum, 0.0)

                loss_pct = loss_pct_by_day[day]
                dtr_kwh = base_sum_true * (1.0 + loss_pct)

                theft_thr = _threshold(reported_sum)
                theft_flag = dtr_kwh > theft_thr

                last_debug = dict(
                    attempt=attempt, culprit=culprit, ur_pct=ur_pct,
                    base_sum_true=base_sum_true, reported_sum=reported_sum,
                    stolen_kwh=stolen_kwh, loss_pct=loss_pct,
                    dtr_kwh=dtr_kwh, theft_thr=theft_thr, theft_flag=theft_flag,
                )

                if theft_flag:
                    df.loc[mask, dcol] = culprit_reported
                    ok = True

                    log_rows.append({
                        "year": int(YEAR),
                        "month": int(m),
                        "month_start": month_start,
                        "day": int(day),

                        "base_sum_meters_kwh": round(base_sum_true, 4),
                        "reported_sum_meters_kwh": round(reported_sum, 4),

                        "loss_pct": round(loss_pct, 4),
                        "dtr_kwh": round(dtr_kwh, 4),

                        "stolen_kwh": round(stolen_kwh, 4),
                        "underreport_pct": round(ur_pct, 4),

                        "culprit_meter_suggested": str(culprit),
                        "culprit_day_kwh_true": round(culprit_true, 4),
                        "culprit_day_kwh_reported": round(culprit_reported, 4),

                        "note": "Option2: meter under-report injected; DTR generated from true sum + technical loss.",
                    })
                    break

            if not ok:
                log_rows.append({
                    "year": int(YEAR), "month": int(m), "month_start": month_start, "day": int(day),
                    "note": f"FAILED to inject theft after {cfg.max_attempts_per_day} attempts",
                    **{f"debug_{k}": v for k, v in last_debug.items()},
                })
                print(f"[INJECT][WARN] Could not force theft for {month_start.date()} day={day} (see log debug columns).")

        out_daywise_path = cfg.out_daywise_dir / f"{_month_name(m)}_DayWise_AllMeters.csv"
        df.to_csv(out_daywise_path, index=False)

        dtr_row = {"date": month_start}
        for d in range(1, 32):
            dcol = f"D{d}"
            if d <= days_in_month:
                base_sum_true = float(df_true[dcol].sum())
                loss_pct = loss_pct_by_day[d]
                dtr_row[dcol] = round(base_sum_true * (1.0 + loss_pct), 4)
            else:
                dtr_row[dcol] = 0.0

        out_dtr_path = cfg.out_dtr_dir / f"{_month_name(m)}_DTR_DayWise.csv"
        pd.DataFrame([dtr_row]).to_csv(out_dtr_path, index=False)

        print(f"[INJECT] Month={m}: injected_daywise -> {out_daywise_path.name} | generated_dtr -> {out_dtr_path.name}")

    log_df = pd.DataFrame(log_rows).sort_values(["year", "month", "day"], kind="stable").reset_index(drop=True)
    log_df.to_csv(DTR_INJECTION_LOG, index=False)
    print(f"[INJECT] Injection log saved -> {DTR_INJECTION_LOG}")
    return log_df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--theft-days-per-month", type=int, default=3)
    ap.add_argument("--loss-min", type=float, default=0.05)
    ap.add_argument("--loss-max", type=float, default=0.10)
    ap.add_argument("--underreport-min", type=float, default=0.25)
    ap.add_argument("--underreport-max", type=float, default=0.70)
    ap.add_argument("--min-culprit-day-kwh", type=float, default=5.0)
    args = ap.parse_args()

    cfg = InjectCfg(
        seed=args.seed,
        theft_days_per_month=args.theft_days_per_month,
        loss_min=args.loss_min,
        loss_max=args.loss_max,
        underreport_min=args.underreport_min,
        underreport_max=args.underreport_max,
        min_culprit_day_kwh=args.min_culprit_day_kwh,
    )

    log_df = run_injection(cfg)
    print(log_df.head(15))


if __name__ == "__main__":
    main()

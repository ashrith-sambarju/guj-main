# main.py
from __future__ import annotations

import pandas as pd

from config import (
    METER_MONTH_OUTPUT,
    DTR_VALIDATION_OUTPUT,
    MONTHS_ALLOWED,
    DTR_INJECTION_LOG,
    YEAR,
    USE_INJECTED_DATA,   # evaluate injections only when enabled
)

from data_loader import load_daywise_all, load_events_all, load_dtr_all
from features import build_meter_month_features, prepare_sequences_for_ae
from models.iforest import train_iforest
from models.ae_lstm import train_ae, compute_ae_scores
from rules import apply_rule_layer
from dtr_validation import validate_dtr


def _load_injection_log() -> pd.DataFrame:
    """
    Load DTR theft injection log if available.
    Supports flexible column naming (year/month/day + culprit).
    Returns empty DataFrame if file missing or unreadable.
    """
    try:
        inj = pd.read_csv(DTR_INJECTION_LOG)
    except Exception as e:
        print(f"[WARN] Could not load injection log ({DTR_INJECTION_LOG}): {e}")
        return pd.DataFrame()

    inj.columns = [str(c).strip() for c in inj.columns]
    colmap = {c.lower(): c for c in inj.columns}

    year_col = colmap.get("year")
    month_col = colmap.get("month")
    day_col = colmap.get("day")
    culprit_col = (
        colmap.get("culprit_meter_suggested")
        or colmap.get("culprit")
        or colmap.get("culprit_meter")
        or colmap.get("meter")
    )

    if year_col and month_col and day_col:
        inj["year"] = pd.to_numeric(inj[year_col], errors="coerce")
        inj["month"] = pd.to_numeric(inj[month_col], errors="coerce")
        inj["day"] = pd.to_numeric(inj[day_col], errors="coerce")

        inj = inj.dropna(subset=["year", "month", "day"]).copy()
        inj["year"] = inj["year"].astype(int)
        inj["month"] = inj["month"].astype(int)
        inj["day"] = inj["day"].astype(int)

        inj["month_start"] = pd.to_datetime(dict(year=inj["year"], month=inj["month"], day=1), errors="coerce")

    elif "month_start" in inj.columns and "day" in inj.columns:
        inj["month_start"] = pd.to_datetime(inj["month_start"], errors="coerce")
        inj["day"] = pd.to_numeric(inj["day"], errors="coerce")
        inj = inj.dropna(subset=["month_start", "day"]).copy()
        inj["day"] = inj["day"].astype(int)

        inj["month"] = inj["month_start"].dt.month
        inj["year"] = inj["month_start"].dt.year
    else:
        print("[WARN] Injection log missing recognizable columns (need year/month/day or month_start/day).")
        return pd.DataFrame()

    if culprit_col and culprit_col in inj.columns:
        inj["injected_culprit_meter"] = inj[culprit_col].astype(str)
    else:
        inj["injected_culprit_meter"] = pd.NA

    inj = inj[inj["month"].isin(MONTHS_ALLOWED)].copy()
    inj = inj[inj["year"] == YEAR].copy()

    inj["injected_theft"] = True

    inj = inj[["month_start", "day", "injected_theft", "injected_culprit_meter"]].drop_duplicates()
    print(f"[MAIN] Loaded injection log: {len(inj)} injected theft rows")
    return inj


def _parse_top_list(tops) -> list[str]:
    if tops is None or pd.isna(tops):
        return []
    items = [x.strip() for x in str(tops).split(",")]
    return [x for x in items if x and x.lower() != "nan"]


def _compute_detection_metrics(val_df: pd.DataFrame) -> None:
    """
    Evaluate injected_theft vs theft_flag.
    """
    if "injected_theft" not in val_df.columns:
        print("[INFO] No injection ground-truth merged; skipping detection metrics.")
        return

    injected = val_df["injected_theft"].astype(bool)
    detected = val_df["theft_flag"].astype(bool)

    tp = int((injected & detected).sum())
    fp = int((~injected & detected).sum())  
    fn = int((injected & ~detected).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    print("\n[METRICS] DTR Theft Detection (Injected vs Detected)")
    print(f"  Injected theft days : {int(injected.sum())}")
    print(f"  Detected theft days : {int(detected.sum())}")
    print(f"  TP={tp} | FP={fp} | FN={fn}")
    print(f"  Precision={precision:.3f} | Recall={recall:.3f}\n")


def _compute_culprit_metrics(val_df: pd.DataFrame) -> None:
    """
    Culprit attribution metrics (Top-1 and Top-5) on injected theft days.
    """
    required = {"injected_theft", "injected_culprit_meter", "top_suspects", "theft_flag"}
    if not required.issubset(set(val_df.columns)):
        print("[INFO] Missing columns for culprit metrics; skipping culprit evaluation.")
        return

    inj = val_df[val_df["injected_theft"] == True].copy()
    if inj.empty:
        print("[INFO] No injected theft rows found; skipping culprit evaluation.")
        return

    def _hit(row, k: int) -> bool:
        cul = row.get("injected_culprit_meter", None)
        if cul is None or pd.isna(cul):
            return False
        cul = str(cul).strip()
        if not cul or cul.lower() == "nan":
            return False
        tops = _parse_top_list(row.get("top_suspects", None))
        return cul in tops[:k]

    inj["culprit_in_top1"] = inj.apply(lambda r: _hit(r, 1), axis=1)
    inj["culprit_in_top5"] = inj.apply(lambda r: _hit(r, 5), axis=1)

    top1_hit = float(inj["culprit_in_top1"].mean())
    top5_hit = float(inj["culprit_in_top5"].mean())

    inj_tp = inj[inj["theft_flag"] == True].copy()
    if not inj_tp.empty:
        top1_hit_tp = float(inj_tp["culprit_in_top1"].mean())
        top5_hit_tp = float(inj_tp["culprit_in_top5"].mean())
    else:
        top1_hit_tp = 0.0
        top5_hit_tp = 0.0

    print("[METRICS] Culprit Attribution")
    print(f"  Injected theft days (N)         : {len(inj)}")
    print(f"  Detected injected theft days (N): {len(inj_tp)}")
    print(f"  Top-1 hit rate (Injected)       : {top1_hit:.3f}")
    print(f"  Top-5 hit rate (Injected)       : {top5_hit:.3f}")
    print(f"  Top-1 hit rate (Injected+TP)    : {top1_hit_tp:.3f}")
    print(f"  Top-5 hit rate (Injected+TP)    : {top5_hit_tp:.3f}\n")


def _manager_summary(val_df: pd.DataFrame) -> None:
    """
    Prints a clean dashboard-ready summary:
      - mismatch days per month
      - theft days per month
      - top high-priority suspects frequency
    """
    if "date" in val_df.columns:
        val_df["date"] = pd.to_datetime(val_df["date"], errors="coerce")

    # Month-wise counts
    if "month_start" in val_df.columns:
        grp = val_df.groupby("month_start", dropna=False).agg(
            mismatch_days=("dtr_mismatch_flag", lambda x: int(pd.Series(x).fillna(False).astype(bool).sum()))
            if "dtr_mismatch_flag" in val_df.columns else ("day", "count"),
            theft_days=("theft_flag", lambda x: int(pd.Series(x).fillna(False).astype(bool).sum()))
            if "theft_flag" in val_df.columns else ("day", "count"),
            total_days=("day", "count"),
        ).reset_index()

        print("\n[SUMMARY] Transformer-level Days (per month)")
        print(grp.to_string(index=False))

    # High priority suspects frequency (only on mismatch days)
    if "high_priority_suspects" in val_df.columns and "dtr_mismatch_flag" in val_df.columns:
        mismatch_df = val_df[val_df["dtr_mismatch_flag"] == True].copy()
        if not mismatch_df.empty:
            counts = {}
            for s in mismatch_df["high_priority_suspects"].fillna("").astype(str):
                s = s.strip()
                if not s or s.lower() == "nan":
                    continue
                # can be comma-separated (but for high it should be one)
                for item in [x.strip() for x in s.split(",") if x.strip()]:
                    counts[item] = counts.get(item, 0) + 1

            if counts:
                top10 = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
                print("\n[SUMMARY] Top High-Priority Suspects (frequency on mismatch days)")
                for meter, c in top10:
                    print(f"  {meter}: {c} days")
            else:
                print("\n[SUMMARY] No high-priority suspects found on mismatch days.")
        else:
            print("\n[SUMMARY] No mismatch days found; suspects not generated.")


def main():
    print("[MAIN] Loading data (Daywise + Events + DTR)...")
    print(f"[MAIN] USE_INJECTED_DATA={USE_INJECTED_DATA}")

    daywise = load_daywise_all()
    events = load_events_all()
    dtr = load_dtr_all()

    print("[DEBUG] Daywise shape =", daywise.shape, "| unique meters =", daywise["meterSerialNo"].nunique())
    print("[DEBUG] Events shape  =", events.shape, "| unique meters =", events["meterSerialNo"].nunique())
    print("[DEBUG] DTR shape     =", dtr.shape)

    print("[MAIN] Building meter-month features...")
    feat_df = build_meter_month_features(daywise, events)

    feat_df = feat_df[feat_df["date"].dt.month.isin(MONTHS_ALLOWED)].reset_index(drop=True)
    print("[DEBUG] feat_df after month filter:", feat_df.shape, "| unique meters =", feat_df["meterSerialNo"].nunique())

    if feat_df.empty:
        raise ValueError("[ERROR] feat_df is empty after filtering. Check input CSVs and date parsing.")

    # -----------------------------
    # IsolationForest
    # -----------------------------
    print("[MAIN] Training IsolationForest...")
    feature_cols = [
        "mean_kwh", "std_kwh", "range_kwh", "flatline_score",
        "zero_days", "spike_days", "mom_change_pct",
        "total_events", "events_days_affected", "avg_event_duration",
        "voltage_events", "current_events", "power_events", "tamper_events",
        "lv_event_count", "hv_event_count",
        "overcurrent_count", "current_reversal_count",
        "power_failure_count",
        "magnetic_count", "cover_open_count", "neutral_disturbance_count",
        "events_per_day", "lv_density", "tamper_density",
    ]
    feature_cols = [c for c in feature_cols if c in feat_df.columns]

    iforest, scaler, if_scores, used_cols = train_iforest(
        feat_df, feature_cols, save_dir="outputs/models"
    )
    feat_df["if_anomaly_score"] = if_scores

    # -----------------------------
    # AE
    # -----------------------------
    daywise_filtered = daywise[daywise["date"].dt.month.isin(MONTHS_ALLOWED)].reset_index(drop=True)
    print("[DEBUG] daywise_filtered shape for AE:", daywise_filtered.shape)

    print("[MAIN] Preparing sequences for AE...")
    X_seq, meta_seq = prepare_sequences_for_ae(daywise_filtered)

    print("[MAIN] Training LSTM Autoencoder (PyTorch, GPU if available)...")
    ae_model = train_ae(
        X_seq, epochs=50, lr=1e-3, batch_size=16, save_path="outputs/ae_model.pt"
    )

    print("[MAIN] Computing AE anomaly scores...")
    ae_scores = compute_ae_scores(ae_model, X_seq)

    seq_scores_df = meta_seq.copy()
    seq_scores_df["ae_anomaly_score"] = ae_scores
    feat_df = feat_df.merge(seq_scores_df, on=["meterSerialNo", "date"], how="left")

    # -----------------------------
    # Rules
    # -----------------------------
    print("[MAIN] Applying rule-based theft classification...")
    feat_df = apply_rule_layer(feat_df)

    feat_df.to_csv(METER_MONTH_OUTPUT, index=False)
    print("[MAIN] Saved meter-month output:", METER_MONTH_OUTPUT)

    preview_cols = ["meterSerialNo", "date", "if_anomaly_score", "ae_anomaly_score", "label", "theft_cue"]
    preview_cols = [c for c in preview_cols if c in feat_df.columns]
    print(feat_df[preview_cols].head(10))

    # -----------------------------
    # DTR Validation + attribution
    # -----------------------------
    print("[MAIN] Running DTR validation + culprit attribution...")
    val_df = validate_dtr(daywise_all=daywise, dtr_all=dtr, feat_df=feat_df)

    # Ensure types
    val_df["month_start"] = pd.to_datetime(val_df["month_start"], errors="coerce")
    val_df["day"] = pd.to_numeric(val_df["day"], errors="coerce").fillna(0).astype(int)

    # Summary for manager/dashboard
    _manager_summary(val_df)

    # -----------------------------
    # Injected evaluation (only in synthetic mode)
    # -----------------------------
    if USE_INJECTED_DATA:
        inj_df = _load_injection_log()
        if not inj_df.empty:
            inj_df["month_start"] = pd.to_datetime(inj_df["month_start"], errors="coerce")
            inj_df["day"] = pd.to_numeric(inj_df["day"], errors="coerce").fillna(0).astype(int)

            val_df = val_df.merge(inj_df, on=["month_start", "day"], how="left")

            if "injected_theft" not in val_df.columns:
                val_df["injected_theft"] = False
            val_df["injected_theft"] = val_df["injected_theft"].astype("boolean").fillna(False).astype(bool)

            _compute_detection_metrics(val_df)
            _compute_culprit_metrics(val_df)

    # Save
    val_df.to_csv(DTR_VALIDATION_OUTPUT, index=False)
    print("[MAIN] Saved DTR validation output:", DTR_VALIDATION_OUTPUT)
    print(val_df.head(10))


if __name__ == "__main__":
    main()

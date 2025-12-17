# rules.py
import numpy as np
import pandas as pd


RULE_VERSION = "v2.0-prod"


def apply_rule_layer(feat_df: pd.DataFrame) -> pd.DataFrame:
    """
    Production rule layer: converts anomaly + event + consumption patterns into labels.

    Labels:
      - Cat1: Bypass / Hooking / Direct tapping suspected (sharp drop + disturbance)
      - Cat2: Freeze / Magnetic tamper / Under-registration suspected (flatline + tamper)
      - Non-theft anomaly: legitimate spikes / outages
      - Normal: no strong anomaly or theft signature
      - Uncertain: needs verification (weak or mixed signals)

    Adds columns:
      - label
      - theft_cue
      - reason
      - evidence
      - confidence (0..1)
      - rule_version
    """

    df = feat_df.copy()

    # -----------------------------
    # Safe column helpers
    # -----------------------------
    def _col(name, default=0.0):
        if name in df.columns:
            return df[name]
        df[name] = default
        return df[name]

    # Ensure needed columns exist
    _col("if_anomaly_score", 0.0)
    _col("ae_anomaly_score", 0.0)
    _col("mom_change_pct", np.nan)

    _col("mean_kwh", 0.0)
    _col("std_kwh", 0.0)
    _col("range_kwh", 0.0)
    _col("flatline_score", 0.0)
    _col("zero_days", 0.0)
    _col("spike_days", 0.0)

    _col("total_events", 0.0)
    _col("voltage_events", 0.0)
    _col("current_events", 0.0)
    _col("power_events", 0.0)
    _col("tamper_events", 0.0)

    _col("lv_event_count", 0.0)
    _col("hv_event_count", 0.0)
    _col("overcurrent_count", 0.0)
    _col("current_reversal_count", 0.0)
    _col("neutral_disturbance_count", 0.0)
    _col("power_failure_count", 0.0)
    _col("magnetic_count", 0.0)
    _col("cover_open_count", 0.0)

    # -----------------------------
    # Robust dynamic thresholds
    # -----------------------------
    # Align with IF_CONTAMINATION ~= 0.10 => use top-10% cutoff for "high anomaly"
    if_thr = df["if_anomaly_score"].quantile(0.90) if len(df) else 0.0
    ae_thr = df["ae_anomaly_score"].quantile(0.90) if len(df) else 0.0

    # Percentile ranks (more stable for confidence)
    df["if_pct"] = df["if_anomaly_score"].rank(pct=True, method="average")
    df["ae_pct"] = df["ae_anomaly_score"].rank(pct=True, method="average")

    # AE safety: only trust AE if it has enough spread
    ae_spread_ok = float(df["ae_anomaly_score"].std()) > 1e-3

    # Month-wise low-mean threshold (helps Cat1 even for first month like Sep)
    if "date" in df.columns:
        month_key = df["date"].dt.to_period("M")
        low_mean_by_month = df.groupby(month_key)["mean_kwh"].quantile(0.10)
        df["month_low_mean_thr"] = month_key.map(low_mean_by_month).astype(float)
    else:
        df["month_low_mean_thr"] = df["mean_kwh"].quantile(0.10) if len(df) else 0.0

    # Domain thresholds
    FLATLINE_THR = 0.80
    BIG_DROP_MOM = -0.40
    DROP_FOR_CAT2 = -0.30

    # -----------------------------
    # Classification
    # -----------------------------
    labels, cues, reasons, evidences, confs = [], [], [], [], []

    for _, r in df.iterrows():
        if_score = float(r["if_anomaly_score"])
        ae_score = float(r["ae_anomaly_score"])
        if_pct = float(r["if_pct"])
        ae_pct = float(r["ae_pct"])

        mom_change = float(0.0 if pd.isna(r["mom_change_pct"]) else r["mom_change_pct"])
        mean_kwh = float(r["mean_kwh"])
        low_mean_thr = float(r.get("month_low_mean_thr", 0.0))

        flatline = float(r["flatline_score"])
        spike_days = int(r["spike_days"])
        zero_days = int(r["zero_days"])

        # Event counts
        lv = float(r["lv_event_count"])
        hv = float(r["hv_event_count"])
        overc = float(r["overcurrent_count"])
        crev = float(r["current_reversal_count"])
        neut = float(r["neutral_disturbance_count"])
        pfail = float(r["power_failure_count"])
        mag = float(r["magnetic_count"])
        cover = float(r["cover_open_count"])

        total_events = float(r["total_events"])
        voltage_events = float(r["voltage_events"])
        current_events = float(r["current_events"])
        power_events = float(r["power_events"])
        tamper_events = float(r["tamper_events"])

        # Helpers
        high_if = if_score >= if_thr
        high_ae = (ae_score >= ae_thr) if ae_spread_ok else False
        has_disturbance = (lv > 0) or (neut > 0) or (crev > 0) or (voltage_events > 0) or (current_events > 0)
        has_tamper = (mag > 0) or (cover > 0) or (tamper_events > 0)

        # Low-mean fallback for first month
        low_consumption_monthwise = (mean_kwh <= low_mean_thr) if (low_mean_thr > 0) else False

        # Evidence builder (audit-friendly)
        ev = []
        ev.append(f"rule={RULE_VERSION}")
        ev.append(f"IF={if_score:.4f} (thr≈{if_thr:.4f}, pct={if_pct:.2f})")
        ev.append(f"AE={ae_score:.4f} (thr≈{ae_thr:.4f}, pct={ae_pct:.2f}, spread_ok={ae_spread_ok})")
        ev.append(f"MoM={mom_change:.2f} | mean_kwh={mean_kwh:.2f} | low_mean_thr≈{low_mean_thr:.2f}")
        ev.append(f"flatline={flatline:.2f} | spike_days={spike_days} | zero_days={zero_days}")
        ev.append(f"events: total={int(total_events)}, V={int(voltage_events)}, I={int(current_events)}, P={int(power_events)}, T={int(tamper_events)}")
        ev.append(f"key: LV={int(lv)}, HV={int(hv)}, OC={int(overc)}, CR={int(crev)}, ND={int(neut)}, PF={int(pfail)}, MAG={int(mag)}, COVER={int(cover)}")

        # -----------------------------------------
        # Non-theft anomaly (outage)
        # -----------------------------------------
        if (pfail > 0 and zero_days >= 1):
            labels.append("Non-theft anomaly")
            cues.append("Outage / Supply interruption")
            reasons.append("Power failure events with zero-consumption days suggest outage rather than theft.")
            evidences.append(" | ".join(ev))
            confs.append(0.80)
            continue

        # -----------------------------------------
        # Non-theft anomaly (heavy load)
        # -----------------------------------------
        if (spike_days >= 2 and overc > 0 and mom_change >= -0.15):
            labels.append("Non-theft anomaly")
            cues.append("Heavy load usage (AC / motor / pump)")
            reasons.append("Spikes align with over-current events; likely legitimate high-load behavior.")
            evidences.append(" | ".join(ev))
            confs.append(0.75)
            continue

        # -----------------------------------------
        # Cat2: Freeze / Magnetic / Under-registration
        # Prioritize: flatline + tamper indicators
        # AE used only if stable
        # -----------------------------------------
        cat2_strength = 0.0
        if flatline >= FLATLINE_THR:
            cat2_strength += 0.40
        if has_tamper:
            cat2_strength += 0.25
        if mom_change <= DROP_FOR_CAT2:
            cat2_strength += 0.10
        if high_if:
            cat2_strength += 0.10
        if high_ae:
            cat2_strength += 0.15  # only counts if ae_spread_ok

        if cat2_strength >= 0.60:
            labels.append("Cat2")
            cues.append("Meter Freeze / Magnetic Tamper / Under-registration")
            reasons.append("Flatline behavior with tamper indicators suggests freeze/under-registration.")
            evidences.append(" | ".join(ev) + f" | cat2_strength={cat2_strength:.2f}")
            confs.append(min(0.95, 0.55 + cat2_strength))
            continue

        # -----------------------------------------
        # Cat1: Bypass / Hooking / Direct tapping suspected
        # Accept big MoM drop OR month-wise low mean (helps first month)
        # Requires disturbance signals + high IF
        # -----------------------------------------
        big_drop = (mom_change <= BIG_DROP_MOM) or low_consumption_monthwise

        cat1_strength = 0.0
        if big_drop:
            cat1_strength += 0.35
        if high_if: 
            cat1_strength += 0.30
        if has_disturbance:
            cat1_strength += 0.25
        if (neut > 0 or crev > 0):
            cat1_strength += 0.10

        if cat1_strength >= 0.60:
            labels.append("Cat1")
            cues.append("Bypass / Hooking / Direct tapping suspected")
            reasons.append("Sharp drop / unusually low consumption with disturbance indicators suggests bypass/hooking.")
            evidences.append(" | ".join(ev) + f" | cat1_strength={cat1_strength:.2f}")
            confs.append(min(0.95, 0.55 + cat1_strength))
            continue

        # -----------------------------------------
        # Normal
        # Low anomaly percentiles + no tamper + no strong flatline + stable MoM
        # -----------------------------------------
        if (
            (if_pct < 0.75) and
            ((ae_pct < 0.75) or (not ae_spread_ok)) and
            (flatline < FLATLINE_THR) and
            (has_tamper is False) and
            (abs(mom_change) < 0.25 or pd.isna(r["mom_change_pct"]))
        ):
            labels.append("Normal")
            cues.append("Normal consumption pattern")
            reasons.append("No significant anomaly or theft indicators detected.")
            evidences.append(" | ".join(ev))
            confs.append(0.70)
            continue

        # -----------------------------------------
        # Uncertain (needs verification)
        # -----------------------------------------
        # If it’s anomalous but lacks strong theft cues, keep it uncertain.
        uncertain_strength = 0.0
        if if_pct >= 0.90:
            uncertain_strength += 0.25
        if ae_spread_ok and ae_pct >= 0.90:
            uncertain_strength += 0.20
        if flatline >= 0.70:
            uncertain_strength += 0.15
        if total_events > 0:
            uncertain_strength += 0.10

        labels.append("Uncertain")
        cues.append("Needs verification" if (if_pct >= 0.85 or (ae_spread_ok and ae_pct >= 0.85)) else "No strong theft cue")
        reasons.append("Signals are abnormal or mixed, but theft indicators are not strong enough for Cat1/Cat2.")
        evidences.append(" | ".join(ev) + f" | uncertain_strength={uncertain_strength:.2f}")
        confs.append(min(0.80, 0.35 + uncertain_strength))

    df["label"] = labels
    df["theft_cue"] = cues
    df["reason"] = reasons
    df["evidence"] = evidences
    df["confidence"] = confs
    df["rule_version"] = RULE_VERSION

    # Clean up helper cols if you don't want them in output (optional)
    # keep if_pct/ae_pct; they are useful in dashboard
    return df

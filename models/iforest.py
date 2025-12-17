# models/iforest.py

import os
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

from config import IF_CONTAMINATION, RANDOM_STATE

def train_iforest(feat_df, feature_cols, save_dir: str | None = None):
    """
    Train IsolationForest on feature matrix.
    Auto-filters feature_cols to those that actually exist in feat_df.

    Returns:
      iforest model,
      scaler,
      anomaly_scores (np.ndarray),
      used_feature_cols (list[str])
    """

    # Keep only columns that exist in feat_df
    use_cols = [c for c in feature_cols if c in feat_df.columns]
    missing = [c for c in feature_cols if c not in feat_df.columns]

    if missing:
        print("[WARN] These feature columns are missing and will be ignored:", missing)
    if not use_cols:
        raise ValueError("No valid feature columns available for IsolationForest.")

    X = feat_df[use_cols].copy().fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iforest = IsolationForest(
        n_estimators=300,          # a bit stronger
        contamination=IF_CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1                  # use CPU cores efficiently
    )
    iforest.fit(X_scaled)

    # higher = more anomalous
    anomaly_scores = -iforest.score_samples(X_scaled)

    # Save for later dashboard/API usage
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(iforest, os.path.join(save_dir, "iforest_model.pkl"))
        joblib.dump(scaler, os.path.join(save_dir, "iforest_scaler.pkl"))
        joblib.dump(use_cols, os.path.join(save_dir, "iforest_features.pkl"))
        print(f"[IF] Saved model/scaler/features to: {save_dir}")

    return iforest, scaler, anomaly_scores, use_cols


def predict_iforest(feat_df, iforest, scaler, used_feature_cols):
    """
    Score new data using a trained IsolationForest + scaler.
    Returns anomaly_scores (higher = more anomalous).
    """
    X = feat_df[used_feature_cols].copy().fillna(0)
    X_scaled = scaler.transform(X)
    return -iforest.score_samples(X_scaled)

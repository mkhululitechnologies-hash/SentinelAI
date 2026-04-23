"""
sentinelai/src/model.py
------------------------
XGBoost fraud detection model — training, evaluation, and inference.
"""

import os
import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score,
    precision_recall_curve, average_precision_score,
)
from sklearn.preprocessing import StandardScaler
import joblib

logger = logging.getLogger(__name__)

MODEL_DIR  = Path(__file__).parent.parent / "models"
MODEL_PATH = MODEL_DIR / "sentinelai_xgb.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
MODEL_VERSION = "1.0.0"

FEATURE_COLS = [
    "amount_log", "amount_raw", "hour_of_day", "is_late_night",
    "is_large_amount", "is_new_device", "card_present",
    "is_high_risk_merchant", "country_risk", "velocity_1h",
    "velocity_24h", "velocity_ratio", "distance_from_home_km", "is_weekend",
]


class FraudModel:
    """Wrapper around XGBoost for fraud scoring."""

    def __init__(self):
        self._model: xgb.XGBClassifier | None = None
        self._scaler: StandardScaler | None = None

    def train(self, df: pd.DataFrame, label_col: str = "is_fraud") -> dict:
        """
        Train the XGBoost model.
        df must contain FEATURE_COLS + label_col.
        Returns evaluation metrics.
        """
        X = df[FEATURE_COLS].fillna(0)
        y = df[label_col].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # Scale
        self._scaler = StandardScaler()
        X_train_s = self._scaler.fit_transform(X_train)
        X_test_s  = self._scaler.transform(X_test)

        # Class imbalance ratio
        neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
        scale_pos = neg / max(pos, 1)

        self._model = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="aucpr",
            early_stopping_rounds=20,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )

        self._model.fit(
            X_train_s, y_train,
            eval_set=[(X_test_s, y_test)],
            verbose=False,
        )

        # Evaluate
        y_proba = self._model.predict_proba(X_test_s)[:, 1]
        y_pred  = (y_proba >= 0.5).astype(int)

        auc   = roc_auc_score(y_test, y_proba)
        ap    = average_precision_score(y_test, y_proba)
        report = classification_report(y_test, y_pred, output_dict=True)

        metrics = {
            "roc_auc": round(auc, 4),
            "avg_precision": round(ap, 4),
            "precision_fraud": round(report["1"]["precision"], 4),
            "recall_fraud":    round(report["1"]["recall"], 4),
            "f1_fraud":        round(report["1"]["f1-score"], 4),
        }
        logger.info(f"Training complete. Metrics: {metrics}")

        # Save
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(self._model,  MODEL_PATH)
        joblib.dump(self._scaler, SCALER_PATH)
        logger.info(f"Model saved to {MODEL_PATH}")
        return metrics

    def load(self):
        """Load saved model and scaler from disk."""
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"No model found at {MODEL_PATH}. Run training first.")
        self._model  = joblib.load(MODEL_PATH)
        self._scaler = joblib.load(SCALER_PATH)
        logger.info(f"Model loaded from {MODEL_PATH}")

    def predict(self, features: dict) -> float:
        """
        Score a single transaction.
        features: output of engineer_features()
        Returns fraud probability (0.0 – 1.0).
        """
        if self._model is None:
            self.load()
        X = pd.DataFrame([features])[FEATURE_COLS].fillna(0)
        X_s = self._scaler.transform(X)
        proba = float(self._model.predict_proba(X_s)[0, 1])
        return round(proba, 6)

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        """Score a DataFrame of feature-engineered transactions."""
        if self._model is None:
            self.load()
        X = df[FEATURE_COLS].fillna(0)
        X_s = self._scaler.transform(X)
        return self._model.predict_proba(X_s)[:, 1]

    @staticmethod
    def risk_level(proba: float) -> str:
        if proba >= 0.80:
            return "HIGH"
        if proba >= 0.50:
            return "MEDIUM"
        if proba >= 0.25:
            return "LOW"
        return "MINIMAL"


# Singleton for the API to use
_model_instance: FraudModel | None = None

def get_model() -> FraudModel:
    global _model_instance
    if _model_instance is None:
        _model_instance = FraudModel()
        _model_instance.load()
    return _model_instance

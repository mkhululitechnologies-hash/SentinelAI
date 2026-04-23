"""
sentinelai/src/features.py
---------------------------
Feature engineering for transaction fraud detection.
Transforms raw transaction fields into model-ready numeric features.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

# High-risk merchant categories based on fraud pattern analysis
HIGH_RISK_MERCHANTS = {
    "cryptocurrency", "wire_transfer", "gambling", "adult_content",
    "travel_agency_unknown", "gift_cards", "money_services",
}

# Country risk tiers (0 = low, 1 = medium, 2 = high)
COUNTRY_RISK = {
    "ZA": 0, "US": 0, "GB": 0, "DE": 0, "AU": 0, "CA": 0,
    "NG": 1, "GH": 1, "KE": 1, "EG": 1,
    "XX": 2,  # unknown / unrecognised
}


@dataclass
class Transaction:
    transaction_id: str
    amount: float
    merchant_category: str
    hour_of_day: int                  # 0–23
    country_code: str
    is_new_device: bool
    velocity_1h: int                  # number of transactions in last hour
    velocity_24h: Optional[int] = 0  # number of transactions in last 24h
    distance_from_home_km: Optional[float] = 0.0
    card_present: Optional[bool] = True


def engineer_features(txn: Transaction) -> dict:
    """
    Convert a Transaction dataclass into a flat dict of numeric features
    ready for model inference.
    """
    amount_log = np.log1p(txn.amount)
    is_high_risk_merchant = int(txn.merchant_category.lower() in HIGH_RISK_MERCHANTS)
    country_risk = COUNTRY_RISK.get(txn.country_code.upper(), 1)
    is_weekend = 0  # would normally compute from date — placeholder
    is_late_night = int(txn.hour_of_day < 5 or txn.hour_of_day >= 22)
    is_large_amount = int(txn.amount > 2000)
    velocity_ratio = txn.velocity_1h / max(txn.velocity_24h, 1) if txn.velocity_24h else 0

    return {
        "amount_log":             amount_log,
        "amount_raw":             txn.amount,
        "hour_of_day":            txn.hour_of_day,
        "is_late_night":          is_late_night,
        "is_large_amount":        is_large_amount,
        "is_new_device":          int(txn.is_new_device),
        "card_present":           int(txn.card_present),
        "is_high_risk_merchant":  is_high_risk_merchant,
        "country_risk":           country_risk,
        "velocity_1h":            txn.velocity_1h,
        "velocity_24h":           txn.velocity_24h or 0,
        "velocity_ratio":         velocity_ratio,
        "distance_from_home_km":  txn.distance_from_home_km or 0.0,
        "is_weekend":             is_weekend,
    }


def engineer_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering to a DataFrame of raw transactions."""
    records = []
    for _, row in df.iterrows():
        txn = Transaction(**{k: row[k] for k in Transaction.__dataclass_fields__ if k in row})
        records.append(engineer_features(txn))
    return pd.DataFrame(records)

"""
sentinelai/src/api.py
----------------------
FastAPI application — real-time fraud scoring endpoint.
Run with: uvicorn src.api:app --reload --port 8000
"""

import time
import logging
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from features import Transaction, engineer_features
from rules import evaluate_rules
from model import get_model, MODEL_VERSION
from cache import get_cache

logger = logging.getLogger(__name__)

app = FastAPI(
    title="SentinelAI — Fraud Detection API",
    description="Real-time financial transaction fraud scoring by Mkhululi Technologies.",
    version=MODEL_VERSION,
    contact={
        "name": "Mkhululi Technologies",
        "url": "https://mkhululitechnologies.com",
        "email": "hello@mkhululitechnologies.com",
    },
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ────────────────────────────────────

class TransactionRequest(BaseModel):
    transaction_id: str                = Field(..., example="txn_abc123")
    amount: float                      = Field(..., gt=0, example=4999.99)
    merchant_category: str             = Field(..., example="online_retail")
    hour_of_day: int                   = Field(..., ge=0, le=23, example=2)
    country_code: str                  = Field(..., example="ZA")
    is_new_device: bool                = Field(..., example=True)
    velocity_1h: int                   = Field(..., ge=0, example=3)
    velocity_24h: Optional[int]        = Field(0, ge=0, example=8)
    distance_from_home_km: Optional[float] = Field(0.0, ge=0, example=0.0)
    card_present: Optional[bool]       = Field(True, example=False)


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    triggered_rules: list[str]
    hard_block: bool
    model_version: str
    response_ms: int
    cached: bool


# ── Startup — load model into memory ─────────────────────────────

@app.on_event("startup")
async def startup():
    logger.info("Loading SentinelAI fraud model …")
    get_model()
    logger.info("Model loaded. API ready.")


# ── Endpoints ─────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {"status": "ok", "model_version": MODEL_VERSION, "service": "SentinelAI"}


@app.post("/score", response_model=ScoreResponse, tags=["Scoring"])
async def score_transaction(req: TransactionRequest):
    """
    Score a single financial transaction for fraud probability.
    Returns risk level, triggered rules, and the model's fraud probability.
    """
    t0 = time.perf_counter()

    # Check cache first
    cache = get_cache()
    cached_result = cache.get(req.transaction_id)
    if cached_result:
        cached_result["cached"] = True
        cached_result["response_ms"] = int((time.perf_counter() - t0) * 1000)
        return cached_result

    # Build Transaction object
    txn = Transaction(
        transaction_id=req.transaction_id,
        amount=req.amount,
        merchant_category=req.merchant_category,
        hour_of_day=req.hour_of_day,
        country_code=req.country_code,
        is_new_device=req.is_new_device,
        velocity_1h=req.velocity_1h,
        velocity_24h=req.velocity_24h,
        distance_from_home_km=req.distance_from_home_km,
        card_present=req.card_present,
    )

    # Rule engine
    rule_result = evaluate_rules(txn)

    # ML model
    features = engineer_features(txn)
    model = get_model()
    fraud_prob = model.predict(features)

    # Hard-blocked by rules → override probability
    if rule_result.hard_block:
        fraud_prob = max(fraud_prob, 0.95)

    is_fraud = fraud_prob >= 0.50 or rule_result.hard_block
    risk_level = model.risk_level(fraud_prob)
    response_ms = int((time.perf_counter() - t0) * 1000)

    result = ScoreResponse(
        transaction_id=req.transaction_id,
        fraud_probability=round(fraud_prob, 4),
        is_fraud=is_fraud,
        risk_level=risk_level,
        triggered_rules=rule_result.rules_fired,
        hard_block=rule_result.hard_block,
        model_version=MODEL_VERSION,
        response_ms=response_ms,
        cached=False,
    )

    # Cache result
    cache.set(req.transaction_id, result.dict())

    logger.info(
        f"Scored {req.transaction_id}: prob={fraud_prob:.4f} "
        f"is_fraud={is_fraud} risk={risk_level} ms={response_ms}"
    )
    return result


@app.post("/score/batch", tags=["Scoring"])
async def score_batch(transactions: list[TransactionRequest]):
    """Score a batch of up to 100 transactions."""
    if len(transactions) > 100:
        raise HTTPException(status_code=400, detail="Batch size limited to 100 transactions.")
    return [await score_transaction(txn) for txn in transactions]

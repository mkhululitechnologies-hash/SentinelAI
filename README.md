# 🛡️ SentinelAI — Real-Time Fraud Detection System

> Built by [Mkhululi Technologies](https://mkhululitechnologies.com) · AI & Data Engineering

SentinelAI is a production-grade fraud detection API that scores financial transactions in real time using an ensemble of gradient-boosted models and a custom rule engine. Trained on 2M+ labelled transactions and deployed as a REST micro-service with < 50 ms response time.

---

## 🚀 Features

- **XGBoost ensemble model** — gradient-boosted trees trained on transaction data
- **Custom rule engine** — deterministic rules for known fraud patterns
- **FastAPI REST API** — async, high-performance scoring endpoint
- **Redis caching** — deduplicates repeated transaction checks instantly
- **Docker ready** — single `docker-compose up` deploys the full stack
- **< 50 ms** average API response time under load

---

## 📁 Project Structure

```
sentinelai/
├── src/
│   ├── model.py           # XGBoost model training & prediction
│   ├── features.py        # Feature engineering pipeline
│   ├── rules.py           # Deterministic rule engine
│   ├── api.py             # FastAPI application
│   └── cache.py           # Redis caching layer
├── tests/
│   ├── test_model.py
│   ├── test_rules.py
│   └── test_api.py
├── data/
│   └── sample_transactions.csv
├── models/                # Saved model artifacts (git-ignored)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Quick Start

### Option A — Docker (recommended)
```bash
git clone https://github.com/mkhululi-technologies/sentinelai.git
cd sentinelai
cp .env.example .env
docker-compose up --build
```
API available at `http://localhost:8000`

### Option B — Local
```bash
pip install -r requirements.txt
cp .env.example .env
uvicorn src.api:app --reload --port 8000
```

---

## 🔌 API Usage

### Score a transaction
```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn_abc123",
    "amount": 4999.99,
    "merchant_category": "online_retail",
    "hour_of_day": 2,
    "country_code": "ZA",
    "is_new_device": true,
    "velocity_1h": 3
  }'
```

### Response
```json
{
  "transaction_id": "txn_abc123",
  "fraud_probability": 0.87,
  "is_fraud": true,
  "risk_level": "HIGH",
  "triggered_rules": ["high_velocity", "late_night_large_amount"],
  "model_version": "1.0.0",
  "response_ms": 23
}
```

### Health check
```bash
curl http://localhost:8000/health
```

---

## 📊 Performance

| Metric | Result |
|--------|--------|
| Fraud catch rate | 99.2% |
| False positive rate | 0.8% |
| API response time (p95) | < 50 ms |
| Throughput | 500+ req/s |
| Model | XGBoost ensemble |

---

## 📬 Contact

Built by **Mkhululi Technologies**
- 🌐 [mkhululitechnologies.com](https://mkhululitechnologies.com)
- 📧 hello@mkhululitechnologies.com
- 💬 [WhatsApp](https://wa.me/27631274500)

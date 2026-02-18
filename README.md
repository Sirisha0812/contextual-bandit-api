# Contextual Bandit Recommendation API

A production-grade real-time recommendation system using contextual bandit algorithms (LinUCB, Thompson Sampling, Epsilon-Greedy) with online learning, A/B testing, and progressive reward tracking.

## Architecture

```
┌─────────────┐     ┌──────────────────────────────────────┐     ┌─────────────┐
│   Client     │────▶│         FastAPI Application          │────▶│ PostgreSQL  │
│  (curl/app)  │◀────│                                      │◀────│  (persist)  │
└─────────────┘     │  ┌────────────────────────────────┐  │     └─────────────┘
                    │  │     A/B Traffic Router          │  │
                    │  │  (user_id hash → algorithm)     │  │     ┌─────────────┐
                    │  └─┬──────────┬───────────┬───────┘  │────▶│   Redis     │
                    │    │          │           │           │◀────│ (model state)│
                    │  ┌─▼──┐  ┌───▼───┐  ┌───▼────────┐  │     └─────────────┘
                    │  │Lin │  │Thompson│  │ Epsilon    │  │
                    │  │UCB │  │Sampling│  │ Greedy     │  │
                    │  └────┘  └───────┘  └────────────┘  │
                    └──────────────────────────────────────┘
```

**Data Flow:**
1. Client sends user context → API selects algorithm via A/B test
2. Bandit algorithm scores all candidate products using context features
3. Top-N recommendations returned with UCB scores and exploration bonuses
4. Client sends feedback (click/dwell/cart/purchase) → model updates in real-time
5. No batch retraining needed — the model learns from every interaction

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| API | FastAPI (async) | REST endpoints with auto-generated docs |
| Database | PostgreSQL 16 | Products, interactions, experiments |
| Cache/Model | Redis 7 | Bandit arm state (A matrices, b vectors) |
| Algorithm | NumPy | LinUCB matrix operations |
| Validation | Pydantic v2 | Request/response schemas |
| Container | Docker Compose | Local development environment |

## Quick Start

### Option A: Local test (no Docker required)

Verify core logic works instantly:

```bash
pip install -r requirements.txt
python scripts/test_local.py
```

Uses SQLite (in-memory) + fakeredis — runs the full flow: bootstrap data, get recommendations, send feedback, check metrics, verify learning.

### Option B: Full Docker stack

```bash
bash scripts/start.sh
```

This single command handles everything: creates `.env`, builds containers, waits for healthy services, and bootstraps 1,000 products + 10,000 interactions.

Or run the steps manually:

```bash
cp .env.example .env
docker compose up --build -d
docker compose exec app python -m scripts.bootstrap_data
curl http://localhost:8000/api/v1/health | python -m json.tool
```

### Option C: Streamlit dashboard

After the Docker stack is running:

```bash
bash scripts/install_dashboard_deps.sh
streamlit run dashboard/app.py
```

Or install manually:

```bash
pip3 install streamlit plotly psycopg2-binary streamlit-autorefresh pandas
streamlit run dashboard/app.py
```

Opens a 4-page live dashboard at http://localhost:8501:

| Page | Content |
|------|---------|
| Overview | KPI cards, recent interactions table |
| Algorithm Comparison | CTR bar chart, reward over time, cumulative regret, statistical significance (z-test) |
| MLOps Health | Drift status indicators, retrain history, one-click retrain, alerts list |
| Model Deep Dive | Exploration rate over time, top/bottom arms, regret curve with retrain annotations |

Auto-refreshes every 30 seconds. Falls back to demo data (SQLite) when the Docker stack is not running.

**Bootstrap data includes:**
- 1,000 realistic e-commerce products (7 categories)
- 100 user profiles (5 archetypes: budget_shopper, tech_enthusiast, fitness_focused, home_decorator, impulse_buyer)
- 10,000 historical interactions to warm-start the model
- Initializes LinUCB/Thompson/Epsilon-Greedy arm state in Redis

## API Endpoints

### POST /api/v1/recommend

Get personalized recommendations using contextual bandits.

```bash
curl -X POST http://localhost:8000/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "context": {
      "user_id": "user_0042",
      "age": 28,
      "device": "mobile",
      "time_of_day": "evening",
      "price_sensitivity": "medium",
      "preferred_categories": ["electronics", "books"],
      "previous_purchases": 12,
      "day_of_week": "saturday",
      "session_duration_seconds": 300
    },
    "num_recommendations": 5,
    "price_max": 100.0
  }'
```

**Response:**
```json
{
  "request_id": "a1b2c3d4-...",
  "user_id": "user_0042",
  "recommendations": [
    {
      "item_id": "prod_0123",
      "name": "Wireless Earbuds",
      "category": "electronics",
      "price": 49.99,
      "score": 1.847523,
      "rank": 1,
      "algorithm": "linucb",
      "exploration_bonus": 0.623451
    }
  ],
  "algorithm_used": "linucb",
  "context_dimension": 24,
  "latency_ms": 45.23
}
```

### POST /api/v1/feedback

Submit user interaction feedback. Supports progressive reward upgrades.

```bash
# User clicks a recommended item
curl -X POST http://localhost:8000/api/v1/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "a1b2c3d4-...",
    "user_id": "user_0042",
    "item_id": "prod_0123",
    "reward_type": "click"
  }'

# Same user later purchases (reward upgrades 0.3 → 1.0)
curl -X POST http://localhost:8000/api/v1/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "a1b2c3d4-...",
    "user_id": "user_0042",
    "item_id": "prod_0123",
    "reward_type": "purchase"
  }'
```

### GET /api/v1/metrics

Real-time performance analytics.

```bash
curl http://localhost:8000/api/v1/metrics?hours=24 | python -m json.tool
```

Returns: CTR, cumulative regret, exploration rate, per-algorithm breakdown, hourly trends, top items.

### GET /api/v1/health

```bash
curl http://localhost:8000/api/v1/health
```

## Algorithm Details

### LinUCB (Primary — 70% traffic)

The disjoint LinUCB algorithm maintains per-arm linear models:

- **A_a** = I_d + Σ(x_t · x_t^T) — precision matrix
- **b_a** = Σ(r_t · x_t) — reward-weighted context sum
- **θ_a** = A_a^{-1} · b_a — estimated parameters
- **UCB** = θ_a^T · x + α · √(x^T · A_a^{-1} · x)

The α parameter (default 1.0) controls exploration vs exploitation.

### Thompson Sampling (20% traffic)

Bayesian approach that samples from the posterior distribution of arm parameters, providing natural exploration through posterior uncertainty.

### Epsilon-Greedy (10% traffic)

Baseline: with probability ε (default 0.1), select a random arm; otherwise select the arm with highest estimated reward. Serves as a simple baseline for A/B comparison.

## Context Features (24 dimensions)

| Index | Feature | Encoding |
|-------|---------|----------|
| 0-3 | Age bucket | One-hot (teen/young_adult/adult/senior) |
| 4-6 | Device | One-hot (mobile/desktop/tablet) |
| 7-10 | Time of day | One-hot (morning/afternoon/evening/night) |
| 11-13 | Price sensitivity | One-hot (low/medium/high) |
| 14 | Session duration | Normalized [0,1] |
| 15 | Previous purchases | Log-scaled |
| 16 | Is weekend | Binary |
| 17-23 | Category affinity | Multi-hot (7 categories) |

## Progressive Reward System

| Action | Reward | Description |
|--------|--------|-------------|
| No interaction | 0.0 | Impression with no engagement |
| Click | 0.3 | User clicked the item |
| Dwell > 30s | 0.5 | User spent time viewing |
| Add to cart | 0.7 | Strong purchase intent |
| Purchase | 1.0 | Conversion |

Rewards upgrade progressively — a click (0.3) that leads to a purchase (1.0) sends an incremental update of 0.7 to the model.

## Running Tests

```bash
# Quick local validation (no Docker)
python scripts/test_local.py

# Unit tests (inside container)
docker compose exec app pytest -v

# Unit tests (locally)
pip install -r requirements.txt
pytest -v
```

## Project Structure

```
contextual-bandit-api/
├── app/
│   ├── api/v1/routes.py          # FastAPI endpoints (recommend, feedback, metrics, drift, admin)
│   ├── core/
│   │   ├── bandits/
│   │   │   ├── base.py           # Abstract bandit interface
│   │   │   ├── linucb.py         # LinUCB implementation
│   │   │   ├── thompson_sampling.py
│   │   │   └── epsilon_greedy.py
│   │   ├── config.py             # Pydantic settings
│   │   └── features.py           # Feature engineering
│   ├── db/
│   │   ├── models.py             # SQLAlchemy ORM models (incl. RetrainingLog, Alert)
│   │   └── session.py            # DB/Redis connection management
│   ├── models/
│   │   └── schemas.py            # Pydantic request/response schemas
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── metrics.py            # Prometheus counters, histograms, gauges
│   │   ├── drift_detector.py     # Reward, volume, feature drift detection
│   │   ├── retraining.py         # Automated retrain pipeline with rollback
│   │   └── alerts.py             # Alert rules engine (latency, drift, exploration)
│   ├── services/
│   │   ├── recommendation.py     # Recommendation orchestration
│   │   ├── feedback.py           # Reward processing + model update
│   │   └── metrics.py            # Analytics queries
│   └── main.py                   # FastAPI app factory + background alert loop
├── dashboard/
│   └── app.py                    # 4-page Streamlit dashboard (with SQLite fallback)
├── monitoring/
│   ├── prometheus/prometheus.yml  # Prometheus scrape config
│   └── grafana/
│       ├── datasources/prometheus.yml
│       └── dashboards/
│           ├── dashboard.yml
│           └── bandit_dashboard.json  # 8-panel Grafana dashboard
├── scripts/
│   ├── bootstrap_data.py         # Synthetic data generation
│   ├── install_dashboard_deps.sh # Dashboard dependency installer
│   ├── start.sh                  # Full Docker startup script (Mac-compatible)
│   └── test_local.py             # Local integration test (30 tests, no Docker)
├── tests/
│   └── test_linucb.py            # Algorithm unit tests
├── docker-compose.yml            # 5 services: app, postgres, redis, prometheus, grafana
├── Dockerfile
├── requirements.txt
└── .env.example
```

## Interactive API Docs

Once running, visit:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

"""Prometheus metrics for the Contextual Bandit Recommendation API."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ── Counters ──────────────────────────────────────────────────────────────────

recommendation_requests_total = Counter(
    "recommendation_requests_total",
    "Total recommendation requests served",
    ["algorithm", "experiment_id"],
)

feedback_events_total = Counter(
    "feedback_events_total",
    "Total feedback events received",
    ["action", "algorithm"],
)

model_updates_total = Counter(
    "model_updates_total",
    "Total model parameter updates",
    ["algorithm", "arm_id"],
)

# ── Histograms ────────────────────────────────────────────────────────────────

recommendation_latency_seconds = Histogram(
    "recommendation_latency_seconds",
    "Recommendation endpoint latency in seconds",
    ["algorithm"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

reward_distribution = Histogram(
    "reward_distribution",
    "Distribution of reward values received",
    ["algorithm"],
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

# ── Gauges ────────────────────────────────────────────────────────────────────

active_arms_total = Gauge(
    "active_arms_total",
    "Number of active arms per algorithm",
    ["algorithm"],
)

exploration_rate_gauge = Gauge(
    "exploration_rate",
    "Current exploration rate per algorithm",
    ["algorithm"],
)

average_reward_7d = Gauge(
    "average_reward_7d",
    "7-day rolling average reward per algorithm",
    ["algorithm"],
)

cumulative_regret_gauge = Gauge(
    "cumulative_regret",
    "Cumulative regret per algorithm",
    ["algorithm"],
)

last_retrain_timestamp = Gauge(
    "last_retrain_timestamp",
    "Unix timestamp of last model retrain",
    ["algorithm"],
)

rollback_count = Gauge(
    "rollback_count",
    "Total number of model rollbacks",
    ["algorithm"],
)

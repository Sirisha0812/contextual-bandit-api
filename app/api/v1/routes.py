"""API v1 routes for the contextual bandit recommendation system."""

from __future__ import annotations

import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db, get_redis
from app.models.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MetricsSummary,
    RecommendRequest,
    RecommendResponse,
)
from app.monitoring.metrics import (
    recommendation_requests_total,
    recommendation_latency_seconds,
    feedback_events_total,
    model_updates_total,
    reward_distribution,
    active_arms_total,
    exploration_rate_gauge,
    average_reward_7d,
    cumulative_regret_gauge,
)
from app.services.feedback import FeedbackService
from app.services.metrics import MetricsService
from app.services.recommendation import RecommendationService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["recommendations"])

_start_time = time.time()


@router.post("/recommend", response_model=RecommendResponse)
async def get_recommendations(
    request: RecommendRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> RecommendResponse:
    """Get personalized recommendations using contextual bandits.

    The system automatically selects an algorithm (LinUCB, Thompson Sampling,
    or Epsilon-Greedy) via A/B testing based on user_id hash.
    """
    start = time.time()
    redis = await get_redis()
    service = RecommendationService(db, redis)
    response = await service.recommend(request)

    # ── Prometheus instrumentation ──
    algo = response.algorithm_used.value if response.algorithm_used else "unknown"
    elapsed = time.time() - start
    recommendation_requests_total.labels(algorithm=algo, experiment_id="default").inc()
    recommendation_latency_seconds.labels(algorithm=algo).observe(elapsed)

    # Update gauges (cheap; runs on every request so Grafana always has data)
    try:
        from app.core.bandits.linucb import LinUCB

        linucb = LinUCB(redis)
        arm_count = await linucb.get_arm_count()
        active_arms_total.labels(algorithm="linucb").set(arm_count)
    except Exception:
        pass

    return response


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> FeedbackResponse:
    """Submit user interaction feedback to update the bandit model in real-time.

    Supports progressive reward upgrades:
    click (0.3) -> dwell (0.5) -> add_to_cart (0.7) -> purchase (1.0)
    """
    redis = await get_redis()
    service = FeedbackService(db, redis)
    try:
        response = await service.process_feedback(request)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # ── Prometheus instrumentation ──
    algo = response.algorithm or "unknown"
    action = request.reward_type.value if request.reward_type else "unknown"
    feedback_events_total.labels(action=action, algorithm=algo).inc()
    reward_distribution.labels(algorithm=algo).observe(response.reward)
    if response.model_updated:
        model_updates_total.labels(algorithm=algo, arm_id=request.item_id or "unknown").inc()

    return response


@router.get("/metrics", response_model=MetricsSummary)
async def get_metrics(
    db: Annotated[AsyncSession, Depends(get_db)],
    hours: Annotated[int, Query(ge=1, le=168)] = 24,
) -> MetricsSummary:
    """Get real-time performance metrics for the recommendation system.

    Returns CTR, cumulative regret, exploration rate, algorithm comparison,
    and hourly breakdowns.
    """
    service = MetricsService(db)
    return await service.get_summary(hours=hours)


@router.get("/health", response_model=HealthResponse)
async def health_check(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> HealthResponse:
    """System health check including database, Redis, and model status."""
    from app.core.bandits.linucb import LinUCB

    # Check PostgreSQL
    postgres_status = "healthy"
    try:
        from sqlalchemy import text
        await db.execute(text("SELECT 1"))
    except Exception as e:
        postgres_status = f"unhealthy: {e}"

    # Check Redis
    redis_status = "healthy"
    model_loaded = False
    active_arms = 0
    try:
        redis = await get_redis()
        await redis.ping()
        redis_status = "healthy"
        linucb = LinUCB(redis)
        active_arms = await linucb.get_arm_count()
        model_loaded = active_arms > 0
    except Exception as e:
        redis_status = f"unhealthy: {e}"

    uptime = time.time() - _start_time

    return HealthResponse(
        status="healthy" if postgres_status == "healthy" and redis_status == "healthy" else "degraded",
        postgres=postgres_status,
        redis=redis_status,
        model_loaded=model_loaded,
        uptime_seconds=round(uptime, 1),
        active_arms=active_arms,
    )


# ── MLOps Endpoints ──────────────────────────────────────────────────────────


@router.get("/drift")
async def get_drift_report(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Run all drift checks and return a combined report."""
    from app.monitoring.drift_detector import DriftDetector

    detector = DriftDetector(db)
    return await detector.generate_drift_report()


@router.post("/admin/retrain")
async def trigger_retrain(
    db: Annotated[AsyncSession, Depends(get_db)],
    algorithm: str = Query("linucb", description="Algorithm to retrain"),
) -> dict:
    """Manually trigger model retraining with holdout evaluation."""
    from app.monitoring.retraining import RetrainingPipeline

    redis = await get_redis()
    pipeline = RetrainingPipeline(db, redis)
    return await pipeline.retrain(algorithm=algorithm, reason="manual")


@router.post("/admin/rollback")
async def rollback_model(
    db: Annotated[AsyncSession, Depends(get_db)],
    algorithm: str = Query("linucb", description="Algorithm to rollback"),
    version_id: int | None = Query(None, description="Specific version ID to rollback to"),
) -> dict:
    """Rollback model to a previous version from the retrain log."""
    from app.monitoring.retraining import RetrainingPipeline

    redis = await get_redis()
    pipeline = RetrainingPipeline(db, redis)
    return await pipeline.rollback(algorithm=algorithm, version_id=version_id)


@router.get("/admin/retrain-history")
async def retrain_history(
    db: Annotated[AsyncSession, Depends(get_db)],
    algorithm: str | None = Query(None, description="Filter by algorithm"),
    limit: int = Query(20, ge=1, le=100),
) -> list[dict]:
    """View the retrain log history."""
    from app.monitoring.retraining import RetrainingPipeline

    redis = await get_redis()
    pipeline = RetrainingPipeline(db, redis)
    return await pipeline.get_history(algorithm=algorithm, limit=limit)


@router.get("/admin/alerts")
async def get_alerts(
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: int = Query(50, ge=1, le=200),
) -> list[dict]:
    """Get recent alerts ordered by creation time."""
    from app.monitoring.alerts import AlertManager

    redis = await get_redis()
    manager = AlertManager(db, redis)
    return await manager.get_recent_alerts(limit=limit)

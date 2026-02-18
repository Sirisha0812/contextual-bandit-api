"""FastAPI application entry point for the Contextual Bandit Recommendation API."""

from __future__ import annotations

import asyncio
import logging
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.routes import router as v1_router
from app.core.config import settings
from app.db.session import close_db, init_db

# --- Logging ---
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# Background task handle
_alert_task: asyncio.Task | None = None


async def _update_prometheus_gauges(db: object, redis: object) -> None:
    """Push current system stats into Prometheus gauges."""
    from app.monitoring.metrics import (
        active_arms_total,
        average_reward_7d,
        cumulative_regret_gauge,
        exploration_rate_gauge,
    )
    from app.services.metrics import MetricsService

    try:
        svc = MetricsService(db)  # type: ignore[arg-type]
        summary = await svc.get_summary(hours=168)  # 7 days

        # Per-algorithm gauges
        for algo_name, algo_metrics in summary.algorithm_breakdown.items():
            average_reward_7d.labels(algorithm=algo_name).set(algo_metrics.avg_reward)
            exploration_rate_gauge.labels(algorithm=algo_name).set(algo_metrics.ctr)

        cumulative_regret_gauge.labels(algorithm="all").set(summary.cumulative_regret)

        # Arm counts
        from app.core.bandits.linucb import LinUCB

        linucb = LinUCB(redis)
        arm_count = await linucb.get_arm_count()
        active_arms_total.labels(algorithm="linucb").set(arm_count)
    except Exception as exc:
        logger.debug("Gauge update failed: %s", exc)


async def _alert_check_loop() -> None:
    """Background task that evaluates alert rules every 60 seconds."""
    from app.db.session import async_session_factory, get_redis
    from app.monitoring.alerts import AlertManager

    while True:
        try:
            await asyncio.sleep(60)
            async with async_session_factory() as db:
                redis = await get_redis()
                manager = AlertManager(db, redis)
                firing = await manager.evaluate_all_rules()
                for alert_data in firing:
                    await manager.log_alert(alert_data)
                await db.commit()

                # Update Prometheus gauges
                await _update_prometheus_gauges(db, redis)

                if firing:
                    logger.info("Alert check: %d alert(s) firing", len(firing))

                    # Auto-retrain on critical drift
                    for alert_data in firing:
                        if alert_data["rule_name"] == "reward_drift":
                            from app.monitoring.retraining import RetrainingPipeline

                            pipeline = RetrainingPipeline(db, redis)
                            should, reason = await pipeline.should_retrain()
                            if should:
                                logger.info("Auto-retrain triggered: %s", reason)
                                result = await pipeline.retrain(
                                    reason=f"auto_{reason}"
                                )
                                await db.commit()
                                logger.info("Auto-retrain result: %s", result.get("status"))
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Error in alert check loop")
            await asyncio.sleep(10)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Contextual Bandit Recommendation API",
        description=(
            "Production-grade real-time recommendation system using contextual bandits "
            "(LinUCB, Thompson Sampling, Epsilon-Greedy) with online learning, "
            "A/B testing, and progressive reward tracking."
        ),
        version="2.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Prometheus metrics endpoint
    try:
        from prometheus_client import make_asgi_app

        metrics_app = make_asgi_app()
        app.mount("/metrics", metrics_app)
    except ImportError:
        logger.warning("prometheus_client not installed, /metrics endpoint unavailable")

    # Startup / shutdown
    @app.on_event("startup")
    async def startup() -> None:
        global _alert_task
        logger.info("Starting %s in %s mode", settings.app_name, settings.app_env)
        await init_db()
        _alert_task = asyncio.create_task(_alert_check_loop())
        logger.info("Application ready — background alert loop started")

    @app.on_event("shutdown")
    async def shutdown() -> None:
        global _alert_task
        logger.info("Shutting down")
        if _alert_task is not None:
            _alert_task.cancel()
            try:
                await _alert_task
            except asyncio.CancelledError:
                pass
        await close_db()

    # Routes
    app.include_router(v1_router)

    # Root redirect to docs
    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "service": "Contextual Bandit Recommendation API",
            "version": "2.0.0",
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    return app


app = create_app()

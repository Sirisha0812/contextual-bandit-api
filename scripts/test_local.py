"""Local integration test: validates the full recommendation flow without Docker.

Uses SQLite (in-memory) instead of PostgreSQL and fakeredis instead of Redis.
No external services required.

Usage:
    pip install fakeredis aiosqlite
    python scripts/test_local.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import os
import time
import traceback

# Ensure project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Override settings BEFORE any app imports ─────────────────────────────────
# Set env vars so pydantic-settings picks them up before the module loads
os.environ["POSTGRES_HOST"] = "localhost"
os.environ["POSTGRES_PORT"] = "5432"
os.environ["POSTGRES_USER"] = "test"
os.environ["POSTGRES_PASSWORD"] = "test"
os.environ["POSTGRES_DB"] = "test"
os.environ["REDIS_HOST"] = "localhost"
os.environ["REDIS_PORT"] = "6379"
os.environ["APP_DEBUG"] = "false"
os.environ["LOG_LEVEL"] = "WARNING"


GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"

results: list[tuple[str, bool, str]] = []


def report(name: str, passed: bool, detail: str = "") -> None:
    results.append((name, passed, detail))
    icon = f"{GREEN}PASS{RESET}" if passed else f"{RED}FAIL{RESET}"
    print(f"  [{icon}] {name}")
    if detail and not passed:
        print(f"         {detail}")


async def main() -> None:
    print(f"\n{BOLD}{'='*60}")
    print("  CONTEXTUAL BANDIT API — LOCAL INTEGRATION TEST")
    print(f"{'='*60}{RESET}\n")

    # ── Step 0: Check dependencies ──────────────────────────────────────────
    print(f"{YELLOW}Checking dependencies...{RESET}")
    try:
        import fakeredis
        import aiosqlite  # noqa: F401
        import numpy as np
        from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
        from sqlalchemy import event, text, JSON
        report("Dependencies installed", True)
    except ImportError as e:
        report("Dependencies installed", False, f"Missing: {e.name}. Run: pip install fakeredis aiosqlite")
        _print_summary()
        return

    # ── Step 1: Set up in-memory SQLite + fakeredis ─────────────────────────
    print(f"\n{YELLOW}Setting up in-memory database and Redis mock...{RESET}")

    try:
        # Patch JSONB → JSON for SQLite compatibility before importing models
        import sqlalchemy.dialects.postgresql as pg_dialect
        _original_jsonb = pg_dialect.JSONB
        pg_dialect.JSONB = JSON

        from app.db.models import Base, Product, Interaction, Experiment, RetrainingLog, Alert

        engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
        session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        redis = fakeredis.aioredis.FakeRedis(decode_responses=False)

        report("SQLite in-memory database created", True)
        report("fakeredis mock initialized", True)
    except Exception as e:
        report("Database/Redis setup", False, str(e))
        traceback.print_exc()
        _print_summary()
        return

    # ── Step 2: Insert sample products ──────────────────────────────────────
    print(f"\n{YELLOW}Bootstrapping sample data...{RESET}")

    try:
        sample_products = [
            Product(item_id=f"prod_{i:04d}", name=name, category=cat,
                    price=price, avg_rating=4.2, review_count=100,
                    brand="TestBrand", features={})
            for i, (name, cat, price) in enumerate([
                ("Wireless Earbuds Pro", "electronics", 59.99),
                ("Smart Watch Ultra", "electronics", 199.99),
                ("USB-C Hub 7-in-1", "electronics", 34.99),
                ("Classic Oxford Shirt", "clothing", 49.99),
                ("Athletic Joggers", "clothing", 39.99),
                ("Premium Blazer", "clothing", 129.99),
                ("Kitchen Knife Set", "home", 79.99),
                ("Minimalist Desk Lamp", "home", 29.99),
                ("Natural Face Serum", "beauty", 24.99),
                ("Pro Yoga Mat", "sports", 44.99),
                ("Python Handbook", "books", 29.99),
                ("Gourmet Coffee Beans", "food", 18.99),
                ("Bluetooth Speaker", "electronics", 69.99),
                ("Eco Organic Tee", "clothing", 24.99),
                ("Air Fryer XL", "home", 89.99),
                ("Korean Sheet Masks", "beauty", 14.99),
                ("Resistance Bands Set", "sports", 19.99),
                ("ML Textbook", "books", 44.99),
                ("Protein Bar Box", "food", 29.99),
                ("Portable Monitor", "electronics", 179.99),
            ])
        ]

        async with session_factory() as session:
            session.add_all(sample_products)
            await session.commit()

        report(f"Inserted {len(sample_products)} sample products", True)
    except Exception as e:
        report("Insert products", False, str(e))
        traceback.print_exc()
        _print_summary()
        return

    # ── Step 3: Initialize bandit arms ──────────────────────────────────────
    print(f"\n{YELLOW}Initializing bandit arm state in fakeredis...{RESET}")

    try:
        from app.core.bandits.linucb import LinUCB
        from app.core.bandits.thompson_sampling import ThompsonSampling
        from app.core.bandits.epsilon_greedy import EpsilonGreedy
        from app.core.features import DIMENSION

        linucb = LinUCB(redis, dimension=DIMENSION, alpha=1.0)
        thompson = ThompsonSampling(redis, dimension=DIMENSION)
        epsilon = EpsilonGreedy(redis, dimension=DIMENSION)

        for p in sample_products:
            await linucb.initialize_arm(p.item_id)
            await thompson.initialize_arm(p.item_id)
            await epsilon.initialize_arm(p.item_id)

        arm_count = await linucb.get_arm_count()
        report(f"Initialized {arm_count} arms across all algorithms", arm_count == len(sample_products),
               f"Expected {len(sample_products)}, got {arm_count}")
    except Exception as e:
        report("Initialize bandit arms", False, str(e))
        traceback.print_exc()
        _print_summary()
        return

    # ── Step 4: Test recommendation ─────────────────────────────────────────
    print(f"\n{YELLOW}Testing recommendation endpoint logic...{RESET}")

    try:
        from app.models.schemas import RecommendRequest, UserContext
        from app.services.recommendation import RecommendationService

        request = RecommendRequest(
            context=UserContext(
                user_id="test_user_001",
                age=28,
                device="mobile",
                time_of_day="evening",
                price_sensitivity="medium",
                preferred_categories=["electronics", "books"],
                previous_purchases=12,
                day_of_week="saturday",
                session_duration_seconds=300,
            ),
            num_recommendations=5,
        )

        async with session_factory() as session:
            service = RecommendationService(session, redis)
            t0 = time.perf_counter()
            response = await service.recommend(request)
            latency = (time.perf_counter() - t0) * 1000
            await session.commit()

        has_recs = len(response.recommendations) > 0
        report(f"Got {len(response.recommendations)} recommendations", has_recs)
        report(f"Algorithm used: {response.algorithm_used.value}", True)
        report(f"Latency: {latency:.1f}ms", latency < 5000)

        if has_recs:
            top = response.recommendations[0]
            print(f"         Top pick: {top.name} (${top.price}) score={top.score:.4f}")
            request_id = response.request_id
            top_item_id = top.item_id
        else:
            report("Recommendations returned", False, "Empty list")
            _print_summary()
            return

    except Exception as e:
        report("Recommendation", False, str(e))
        traceback.print_exc()
        _print_summary()
        return

    # ── Step 5: Test feedback (progressive rewards) ─────────────────────────
    print(f"\n{YELLOW}Testing feedback with progressive reward upgrade...{RESET}")

    try:
        from app.models.schemas import FeedbackRequest, RewardType
        from app.services.feedback import FeedbackService

        # Click first
        click_req = FeedbackRequest(
            request_id=request_id,
            user_id="test_user_001",
            item_id=top_item_id,
            reward_type=RewardType.CLICK,
        )

        async with session_factory() as session:
            fb_service = FeedbackService(session, redis)
            click_resp = await fb_service.process_feedback(click_req)
            await session.commit()

        report(f"Click feedback: reward={click_resp.reward}", click_resp.reward == 0.3)
        report("Model updated on click", click_resp.model_updated)

        # Upgrade to purchase
        purchase_req = FeedbackRequest(
            request_id=request_id,
            user_id="test_user_001",
            item_id=top_item_id,
            reward_type=RewardType.PURCHASE,
        )

        async with session_factory() as session:
            fb_service = FeedbackService(session, redis)
            purchase_resp = await fb_service.process_feedback(purchase_req)
            await session.commit()

        report(f"Purchase upgrade: reward={purchase_resp.reward}", purchase_resp.reward == 1.0)
        report("Reward upgraded flag", purchase_resp.reward_upgraded)
        report(f"Previous reward was {purchase_resp.previous_reward}", purchase_resp.previous_reward == 0.3)

        # Try downgrade (should be no-op)
        downgrade_req = FeedbackRequest(
            request_id=request_id,
            user_id="test_user_001",
            item_id=top_item_id,
            reward_type=RewardType.CLICK,
        )

        async with session_factory() as session:
            fb_service = FeedbackService(session, redis)
            downgrade_resp = await fb_service.process_feedback(downgrade_req)
            await session.commit()

        report("Downgrade rejected (no model update)", not downgrade_resp.model_updated)

    except Exception as e:
        report("Feedback", False, str(e))
        traceback.print_exc()

    # ── Step 6: Test metrics (simplified for SQLite — no date_trunc) ──────
    print(f"\n{YELLOW}Testing metrics queries (SQLite-compatible subset)...{RESET}")

    try:
        from sqlalchemy import and_, case, func, select as sa_select

        async with session_factory() as session:
            # Total recommendations
            result = await session.execute(
                sa_select(func.count(Interaction.id))
            )
            total_recs = result.scalar() or 0

            # Total feedback (reward > 0)
            result = await session.execute(
                sa_select(func.count(Interaction.id)).where(Interaction.reward > 0)
            )
            total_feedback = result.scalar() or 0

            # Avg reward
            result = await session.execute(
                sa_select(func.avg(Interaction.reward)).where(Interaction.reward > 0)
            )
            avg_reward = result.scalar() or 0.0

            # Per-algorithm breakdown
            result = await session.execute(
                sa_select(
                    Interaction.algorithm,
                    func.count(Interaction.id),
                    func.sum(case((Interaction.reward > 0, 1), else_=0)),
                ).group_by(Interaction.algorithm)
            )
            algo_rows = result.all()

        ctr = total_feedback / total_recs if total_recs > 0 else 0.0

        report(f"Total recommendations: {total_recs}", total_recs > 0)
        report(f"Total feedback: {total_feedback}", total_feedback > 0)
        report(f"Overall CTR: {ctr:.4f}", True)
        report(f"Avg reward: {avg_reward:.4f}", avg_reward > 0)
        report(f"Algorithm breakdown: {len(algo_rows)} algorithms tracked", len(algo_rows) > 0)

    except Exception as e:
        report("Metrics", False, str(e))
        traceback.print_exc()

    # ── Step 7: Test LinUCB learning ────────────────────────────────────────
    print(f"\n{YELLOW}Testing that LinUCB actually learns from feedback...{RESET}")

    try:
        # Use a fresh bandit with small alpha so exploitation dominates after training
        test_redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
        test_bandit = LinUCB(test_redis, dimension=4, alpha=0.1)

        await test_bandit.initialize_arm("good")
        await test_bandit.initialize_arm("bad")

        ctx = np.array([1.0, 0.5, 0.0, 0.0])

        # Get initial scores (both untrained — should be similar)
        initial = await test_bandit.select_arms(ctx, ["good", "bad"], n=2)
        initial_scores = {arm_id: score for arm_id, score, _ in initial}

        # Train "good" arm with consistent positive reward
        for _ in range(50):
            await test_bandit.update("good", ctx, reward=1.0)

        # Train "bad" arm with zero reward
        for _ in range(50):
            await test_bandit.update("bad", ctx, reward=0.0)

        after = await test_bandit.select_arms(ctx, ["good", "bad"], n=2)
        after_scores = {arm_id: score for arm_id, score, _ in after}

        # After 50 updates with reward=1.0, the exploitation term (theta^T x) should
        # converge toward 1.0 for the "good" context direction
        report(
            "LinUCB exploitation term converges with reward",
            after_scores["good"] > after_scores["bad"],
            f"good={after_scores['good']:.4f} bad={after_scores['bad']:.4f}",
        )
        report("Trained arm ranks #1", after[0][0] == "good")

        await test_redis.aclose()

    except Exception as e:
        report("LinUCB learning", False, str(e))
        traceback.print_exc()

    # ── Step 8: Test Prometheus Metrics Module ──────────────────────────────
    print(f"\n{YELLOW}Testing Prometheus metrics module...{RESET}")

    try:
        from app.monitoring.metrics import (
            recommendation_requests_total,
            feedback_events_total,
            model_updates_total,
            recommendation_latency_seconds,
            reward_distribution,
            active_arms_total,
            exploration_rate_gauge,
            cumulative_regret_gauge,
        )

        # Verify metrics are importable and callable
        recommendation_requests_total.labels(algorithm="linucb", experiment_id="default").inc()
        feedback_events_total.labels(action="click", algorithm="linucb").inc()
        recommendation_latency_seconds.labels(algorithm="linucb").observe(0.045)
        reward_distribution.labels(algorithm="linucb").observe(0.3)
        active_arms_total.labels(algorithm="linucb").set(20)
        exploration_rate_gauge.labels(algorithm="linucb").set(0.15)

        report("Prometheus metrics importable and functional", True)

    except Exception as e:
        report("Prometheus metrics", False, str(e))
        traceback.print_exc()

    # ── Step 9: Test Drift Detection ──────────────────────────────────────
    print(f"\n{YELLOW}Testing drift detection...{RESET}")

    try:
        from app.monitoring.drift_detector import DriftDetector

        async with session_factory() as session:
            detector = DriftDetector(session)

            # Test reward drift (with data we have, should be "none" severity)
            drift = await detector.check_reward_drift(window_hours=24)
            report(
                "Reward drift check returns valid report",
                "drift_detected" in drift and "severity" in drift,
                str(drift),
            )

            # Test volume drift
            vol_drift = await detector.check_request_volume_drift(window_hours=1)
            report(
                "Volume drift check returns valid report",
                "drift_detected" in vol_drift and "severity" in vol_drift,
                str(vol_drift),
            )

            # Test full drift report
            full_report = await detector.generate_drift_report()
            report(
                "Full drift report generated",
                "overall_status" in full_report
                and "reward_drift" in full_report
                and "volume_drift" in full_report
                and "feature_drift" in full_report,
                str(list(full_report.keys())),
            )

    except Exception as e:
        report("Drift detection", False, str(e))
        traceback.print_exc()

    # ── Step 10: Test Retraining Pipeline ─────────────────────────────────
    print(f"\n{YELLOW}Testing retraining pipeline...{RESET}")

    try:
        from app.db.models import RetrainingLog
        from app.monitoring.retraining import RetrainingPipeline

        async with session_factory() as session:
            pipeline = RetrainingPipeline(session, redis)

            # should_retrain() should return True (no previous retrain)
            should, reason = await pipeline.should_retrain("linucb")
            report(
                "should_retrain returns True (no previous retrain)",
                should is True,
                f"should={should}, reason={reason}",
            )

            # Retrain with existing data — may skip due to insufficient data
            # (only 5 interactions from our test), so we'll test the interface
            retrain_result = await pipeline.retrain(algorithm="linucb", reason="test")
            await session.commit()

            # Either "deployed", "rejected", or "skipped" are valid outcomes
            valid_statuses = {"deployed", "rejected", "skipped"}
            report(
                f"Retrain returns valid status: {retrain_result.get('status')}",
                retrain_result.get("status") in valid_statuses,
                str(retrain_result),
            )

            # Get history
            history = await pipeline.get_history(algorithm="linucb")
            report(
                "Retrain history accessible",
                isinstance(history, list),
                f"entries={len(history)}",
            )

    except Exception as e:
        report("Retraining pipeline", False, str(e))
        traceback.print_exc()

    # ── Step 11: Test Alert System ────────────────────────────────────────
    print(f"\n{YELLOW}Testing alert system...{RESET}")

    try:
        from app.db.models import Alert
        from app.monitoring.alerts import AlertManager

        async with session_factory() as session:
            manager = AlertManager(session, redis)

            # Evaluate rules (should return a list, possibly empty)
            firing = await manager.evaluate_all_rules()
            report(
                "Alert rules evaluated successfully",
                isinstance(firing, list),
                f"firing_count={len(firing)}",
            )

            # Manually log an alert
            test_alert = {
                "rule_name": "test_alert",
                "severity": "warning",
                "message": "Test alert from integration test",
                "value": 42.0,
            }
            await manager.log_alert(test_alert)
            await session.commit()

            # Retrieve alerts
            recent = await manager.get_recent_alerts(limit=10)
            has_test_alert = any(a["rule_name"] == "test_alert" for a in recent)
            report(
                "Alert logged and retrievable",
                has_test_alert,
                f"alerts_found={len(recent)}",
            )

    except Exception as e:
        report("Alert system", False, str(e))
        traceback.print_exc()

    # ── Cleanup ─────────────────────────────────────────────────────────────
    await engine.dispose()
    await redis.aclose()

    # Restore JSONB
    pg_dialect.JSONB = _original_jsonb

    _print_summary()


def _print_summary() -> None:
    passed = sum(1 for _, ok, _ in results if ok)
    failed = sum(1 for _, ok, _ in results if not ok)
    total = len(results)

    print(f"\n{BOLD}{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed", end="")
    if failed:
        print(f"  ({RED}{failed} FAILED{RESET}{BOLD})")
    else:
        print(f"  ({GREEN}ALL PASSED{RESET}{BOLD})")
    print(f"{'='*60}{RESET}\n")

    if failed:
        print(f"{RED}Failed tests:{RESET}")
        for name, ok, detail in results:
            if not ok:
                print(f"  - {name}: {detail}")
        print()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

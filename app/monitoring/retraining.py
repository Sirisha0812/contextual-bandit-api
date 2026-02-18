"""Automated retraining pipeline for bandit models."""

from __future__ import annotations

import base64
import io
import logging
import time
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import and_, desc, func, select

from app.core.bandits.linucb import LinUCB, _deserialize_array, _serialize_array
from app.core.bandits.thompson_sampling import ThompsonSampling
from app.core.bandits.epsilon_greedy import EpsilonGreedy
from app.core.config import settings
from app.core.features import encode_context
from app.db.models import Interaction, RetrainingLog
from app.models.schemas import AlgorithmType, UserContext

if TYPE_CHECKING:
    import redis.asyncio as aioredis
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

_ALGO_MAP = {
    "linucb": AlgorithmType.LINUCB,
    "thompson_sampling": AlgorithmType.THOMPSON_SAMPLING,
    "epsilon_greedy": AlgorithmType.EPSILON_GREEDY,
}


class RetrainingPipeline:
    """Handles model retraining with holdout evaluation and rollback support."""

    def __init__(self, db: AsyncSession, redis: aioredis.Redis) -> None:
        self._db = db
        self._redis = redis

    def _get_bandit(self, algorithm: str) -> LinUCB | ThompsonSampling | EpsilonGreedy:
        if algorithm == "linucb":
            return LinUCB(self._redis)
        elif algorithm == "thompson_sampling":
            return ThompsonSampling(self._redis)
        else:
            return EpsilonGreedy(self._redis)

    async def should_retrain(self, algorithm: str = "linucb") -> tuple[bool, str]:
        """Determine if retraining is needed.

        Returns (should_retrain, reason).
        """
        now = datetime.utcnow()

        # Check 1: last retrain time
        result = await self._db.execute(
            select(RetrainingLog.created_at)
            .where(
                and_(
                    RetrainingLog.algorithm == algorithm,
                    RetrainingLog.deployed == True,  # noqa: E712
                )
            )
            .order_by(desc(RetrainingLog.created_at))
            .limit(1)
        )
        last_retrain = result.scalar_one_or_none()

        if last_retrain is None:
            return True, "no_previous_retrain"

        hours_since = (now - last_retrain).total_seconds() / 3600

        # Check 2: More than 24 hours since last retrain
        if hours_since > 24:
            return True, f"time_elapsed_{hours_since:.0f}h"

        # Check 3: New interactions since last retrain
        result = await self._db.execute(
            select(func.count(Interaction.id)).where(
                and_(
                    Interaction.created_at > last_retrain,
                    Interaction.algorithm == algorithm,
                )
            )
        )
        new_interactions = result.scalar() or 0

        if new_interactions >= 1000:
            return True, f"new_interactions_{new_interactions}"

        # Check 4: Reward drift
        from app.monitoring.drift_detector import DriftDetector

        detector = DriftDetector(self._db)
        drift = await detector.check_reward_drift(window_hours=24)
        if drift["drift_detected"]:
            return True, f"reward_drift_{drift['drift_percentage']:.1f}pct"

        return False, "no_retrain_needed"

    async def retrain(
        self,
        algorithm: str = "linucb",
        reason: str = "manual",
    ) -> dict[str, Any]:
        """Execute a full retrain cycle with holdout evaluation.

        1. Pull interactions from last 7 days
        2. Split into train (90%) and holdout (10%)
        3. Re-initialize and train new model
        4. Evaluate new vs current on holdout
        5. Deploy if new model is better
        """
        start_time = time.perf_counter()
        now = datetime.utcnow()
        since = now - timedelta(days=7)

        # 1. Pull interactions
        result = await self._db.execute(
            select(Interaction)
            .where(
                and_(
                    Interaction.created_at >= since,
                    Interaction.algorithm == algorithm,
                    Interaction.reward > 0,
                )
            )
            .order_by(Interaction.created_at)
        )
        interactions = list(result.scalars().all())

        if len(interactions) < 10:
            return {
                "status": "skipped",
                "reason": "insufficient_data",
                "interactions_available": len(interactions),
            }

        # 2. Split into train (90%) and holdout (10%)
        split_idx = int(len(interactions) * 0.9)
        train_set = interactions[:split_idx]
        holdout_set = interactions[split_idx:]

        # 3. Get current model performance on holdout (before retrain)
        bandit = self._get_bandit(algorithm)
        current_ctr = await self._evaluate_holdout(bandit, holdout_set)

        # 4. Snapshot current model state for rollback
        snapshot = await self._snapshot_model(algorithm, train_set)

        # 5. Re-initialize arms and replay training data
        arm_ids = list({i.item_id for i in interactions})
        for arm_id in arm_ids:
            await bandit.initialize_arm(arm_id)

        for interaction in train_set:
            ctx_data = interaction.context or {}
            try:
                user_context = UserContext(**ctx_data)
                context_vector = encode_context(user_context)
                await bandit.update(interaction.item_id, context_vector, interaction.reward)
            except Exception:
                continue  # Skip malformed contexts

        # 6. Evaluate new model on holdout
        new_ctr = await self._evaluate_holdout(bandit, holdout_set)

        # 7. Decide whether to deploy
        deployed = new_ctr >= current_ctr

        if not deployed:
            # Rollback: restore previous model state
            await self._restore_snapshot(algorithm, snapshot)
            logger.warning(
                "Retrain rejected for %s: new_ctr=%.4f < current_ctr=%.4f",
                algorithm, new_ctr, current_ctr,
            )
        else:
            logger.info(
                "Retrain deployed for %s: new_ctr=%.4f >= current_ctr=%.4f",
                algorithm, new_ctr, current_ctr,
            )

        # 8. Log retrain event
        duration_s = time.perf_counter() - start_time
        log_entry = RetrainingLog(
            algorithm=algorithm,
            trigger_reason=reason,
            interactions_used=len(train_set),
            previous_ctr=round(float(current_ctr), 6),
            new_ctr=round(float(new_ctr), 6),
            deployed=deployed,
            model_snapshot=snapshot,
        )
        self._db.add(log_entry)
        await self._db.flush()

        # 9. Update Prometheus gauge
        try:
            from app.monitoring.metrics import last_retrain_timestamp

            last_retrain_timestamp.labels(algorithm=algorithm).set(time.time())
        except Exception:
            pass

        return {
            "status": "deployed" if deployed else "rejected",
            "algorithm": algorithm,
            "reason": reason,
            "interactions_used": len(train_set),
            "holdout_size": len(holdout_set),
            "previous_ctr": round(float(current_ctr), 6),
            "new_ctr": round(float(new_ctr), 6),
            "deployed": deployed,
            "duration_seconds": round(duration_s, 2),
        }

    async def _evaluate_holdout(
        self,
        bandit: LinUCB | ThompsonSampling | EpsilonGreedy,
        holdout: list[Interaction],
    ) -> float:
        """Evaluate a model on holdout set by checking if it would rank rewarded items highly."""
        if not holdout:
            return 0.0

        correct = 0
        total = 0

        for interaction in holdout:
            ctx_data = interaction.context or {}
            try:
                user_context = UserContext(**ctx_data)
                context_vector = encode_context(user_context)
                selections = await bandit.select_arms(
                    context_vector, [interaction.item_id], n=1
                )
                if selections and selections[0][1] > 0:
                    correct += 1
                total += 1
            except Exception:
                continue

        return correct / total if total > 0 else 0.0

    async def _snapshot_model(
        self, algorithm: str, interactions: list[Interaction]
    ) -> dict[str, Any]:
        """Capture current model state as a serializable snapshot."""
        arm_ids = list({i.item_id for i in interactions})
        snapshot: dict[str, Any] = {"arm_ids": arm_ids[:50], "algorithm": algorithm}
        # Store first few arm states for rollback (keep size manageable)
        bandit = self._get_bandit(algorithm)
        for arm_id in arm_ids[:50]:
            try:
                A, b = await bandit._get_arm_state(arm_id)
                snapshot[f"arm:{arm_id}:A"] = base64.b64encode(
                    _serialize_array(A)
                ).decode()
                snapshot[f"arm:{arm_id}:b"] = base64.b64encode(
                    _serialize_array(b)
                ).decode()
            except Exception:
                continue
        return snapshot

    async def _restore_snapshot(
        self, algorithm: str, snapshot: dict[str, Any]
    ) -> None:
        """Restore model state from a snapshot."""
        bandit = self._get_bandit(algorithm)
        arm_ids = snapshot.get("arm_ids", [])
        for arm_id in arm_ids:
            a_key = f"arm:{arm_id}:A"
            b_key = f"arm:{arm_id}:b"
            if a_key in snapshot and b_key in snapshot:
                A = _deserialize_array(base64.b64decode(snapshot[a_key]))
                b = _deserialize_array(base64.b64decode(snapshot[b_key]))
                await bandit._save_arm_state(arm_id, A, b)

    async def rollback(self, algorithm: str, version_id: int | None = None) -> dict[str, Any]:
        """Rollback to a previous model version from the retrain log."""
        if version_id is not None:
            result = await self._db.execute(
                select(RetrainingLog).where(RetrainingLog.id == version_id)
            )
        else:
            # Rollback to last deployed version
            result = await self._db.execute(
                select(RetrainingLog)
                .where(
                    and_(
                        RetrainingLog.algorithm == algorithm,
                        RetrainingLog.deployed == True,  # noqa: E712
                    )
                )
                .order_by(desc(RetrainingLog.created_at))
                .limit(1)
            )

        log_entry = result.scalar_one_or_none()
        if log_entry is None:
            return {"status": "error", "reason": "no_version_found"}

        snapshot = log_entry.model_snapshot or {}
        await self._restore_snapshot(algorithm, snapshot)

        # Update Prometheus
        try:
            from app.monitoring.metrics import rollback_count

            rollback_count.labels(algorithm=algorithm).inc()
        except Exception:
            pass

        logger.info("Rolled back %s to version %d", algorithm, log_entry.id)

        return {
            "status": "rolled_back",
            "algorithm": algorithm,
            "version_id": log_entry.id,
            "original_reason": log_entry.trigger_reason,
            "ctr_at_deploy": log_entry.new_ctr,
        }

    async def get_history(
        self, algorithm: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Get retrain history."""
        stmt = select(RetrainingLog).order_by(desc(RetrainingLog.created_at)).limit(limit)
        if algorithm:
            stmt = stmt.where(RetrainingLog.algorithm == algorithm)

        result = await self._db.execute(stmt)
        entries = result.scalars().all()

        return [
            {
                "id": e.id,
                "algorithm": e.algorithm,
                "trigger_reason": e.trigger_reason,
                "interactions_used": e.interactions_used,
                "previous_ctr": e.previous_ctr,
                "new_ctr": e.new_ctr,
                "deployed": e.deployed,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in entries
        ]

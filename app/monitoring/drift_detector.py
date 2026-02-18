"""Drift detection for reward, request volume, and feature distributions."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import and_, case, func, select

from app.db.models import Interaction

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


class DriftDetector:
    """Detects distributional and performance drift in the recommendation system."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def check_reward_drift(self, window_hours: int = 24) -> dict[str, Any]:
        """Compare average reward this window vs previous window.

        Flags drift if reward drops more than 20%.
        """
        now = datetime.utcnow()
        current_start = now - timedelta(hours=window_hours)
        previous_start = current_start - timedelta(hours=window_hours)

        # Current window average reward
        result = await self._db.execute(
            select(func.avg(Interaction.reward)).where(
                and_(
                    Interaction.created_at >= current_start,
                    Interaction.reward > 0,
                )
            )
        )
        current_avg = result.scalar() or 0.0

        # Previous window average reward
        result = await self._db.execute(
            select(func.avg(Interaction.reward)).where(
                and_(
                    Interaction.created_at >= previous_start,
                    Interaction.created_at < current_start,
                    Interaction.reward > 0,
                )
            )
        )
        previous_avg = result.scalar() or 0.0

        if previous_avg > 0:
            drift_pct = ((previous_avg - current_avg) / previous_avg) * 100
        else:
            drift_pct = 0.0

        if drift_pct > 30:
            severity = "critical"
        elif drift_pct > 20:
            severity = "warning"
        else:
            severity = "none"

        return {
            "drift_detected": drift_pct > 20,
            "current_avg_reward": round(float(current_avg), 4),
            "previous_avg_reward": round(float(previous_avg), 4),
            "drift_percentage": round(drift_pct, 2),
            "severity": severity,
        }

    async def check_request_volume_drift(self, window_hours: int = 1) -> dict[str, Any]:
        """Detect if request volume dropped 50%+ vs same window yesterday."""
        now = datetime.utcnow()
        current_start = now - timedelta(hours=window_hours)
        yesterday_start = current_start - timedelta(hours=24)
        yesterday_end = now - timedelta(hours=24)

        # Current window count
        result = await self._db.execute(
            select(func.count(Interaction.id)).where(
                Interaction.created_at >= current_start
            )
        )
        current_count = result.scalar() or 0

        # Same window yesterday
        result = await self._db.execute(
            select(func.count(Interaction.id)).where(
                and_(
                    Interaction.created_at >= yesterday_start,
                    Interaction.created_at < yesterday_end,
                )
            )
        )
        yesterday_count = result.scalar() or 0

        if yesterday_count > 0:
            drop_pct = ((yesterday_count - current_count) / yesterday_count) * 100
        else:
            drop_pct = 0.0

        if drop_pct > 80:
            severity = "critical"
        elif drop_pct > 50:
            severity = "warning"
        else:
            severity = "none"

        return {
            "drift_detected": drop_pct > 50,
            "current_volume": current_count,
            "yesterday_volume": yesterday_count,
            "drop_percentage": round(drop_pct, 2),
            "severity": severity,
        }

    async def check_feature_drift(self, window_hours: int = 24) -> dict[str, Any]:
        """Check if context feature distributions have shifted using KL divergence.

        Compares current device/time_of_day distributions vs 7-day baseline.
        """
        now = datetime.utcnow()
        current_start = now - timedelta(hours=window_hours)
        baseline_start = now - timedelta(days=7)

        kl_results: dict[str, float] = {}

        for feature_name, feature_values in [
            ("device", ["mobile", "desktop", "tablet"]),
            ("time_of_day", ["morning", "afternoon", "evening", "night"]),
        ]:
            # Current distribution
            current_dist = await self._get_feature_distribution(
                feature_name, feature_values, current_start, now
            )
            # Baseline distribution
            baseline_dist = await self._get_feature_distribution(
                feature_name, feature_values, baseline_start, current_start
            )

            kl = self._kl_divergence(current_dist, baseline_dist)
            kl_results[feature_name] = round(kl, 4)

        max_kl = max(kl_results.values()) if kl_results else 0.0

        if max_kl > 0.5:
            severity = "critical"
        elif max_kl > 0.1:
            severity = "warning"
        else:
            severity = "none"

        return {
            "drift_detected": max_kl > 0.1,
            "kl_divergences": kl_results,
            "max_kl_divergence": max_kl,
            "severity": severity,
        }

    async def _get_feature_distribution(
        self,
        feature_name: str,
        feature_values: list[str],
        start: datetime,
        end: datetime,
    ) -> dict[str, float]:
        """Get the distribution of a context feature from interactions."""
        # Count total interactions in window
        result = await self._db.execute(
            select(func.count(Interaction.id)).where(
                and_(
                    Interaction.created_at >= start,
                    Interaction.created_at < end,
                )
            )
        )
        total = result.scalar() or 0

        if total == 0:
            # Uniform distribution as fallback
            n = len(feature_values)
            return {v: 1.0 / n for v in feature_values}

        dist: dict[str, float] = {}
        for val in feature_values:
            # Count interactions where context->>feature_name == val
            # Using JSONB extraction for PostgreSQL; for SQLite we use a simpler approach
            try:
                result = await self._db.execute(
                    select(func.count(Interaction.id)).where(
                        and_(
                            Interaction.created_at >= start,
                            Interaction.created_at < end,
                            Interaction.context[feature_name].as_string() == val,
                        )
                    )
                )
            except Exception:
                # Fallback for SQLite: parse context as text
                result = await self._db.execute(
                    select(func.count(Interaction.id)).where(
                        and_(
                            Interaction.created_at >= start,
                            Interaction.created_at < end,
                            func.cast(Interaction.context, String).contains(f'"{feature_name}": "{val}"'),
                        )
                    )
                )
            count = result.scalar() or 0
            dist[val] = count / total

        return dist

    @staticmethod
    def _kl_divergence(p: dict[str, float], q: dict[str, float]) -> float:
        """Compute KL divergence D_KL(P || Q) with smoothing."""
        epsilon = 1e-10
        kl = 0.0
        for key in p:
            p_val = max(p.get(key, 0.0), epsilon)
            q_val = max(q.get(key, 0.0), epsilon)
            kl += p_val * math.log(p_val / q_val)
        return max(kl, 0.0)

    async def generate_drift_report(self) -> dict[str, Any]:
        """Generate a full drift report combining all drift checks."""
        reward_drift = await self.check_reward_drift()
        volume_drift = await self.check_request_volume_drift()
        feature_drift = await self.check_feature_drift()

        severities = [
            reward_drift["severity"],
            volume_drift["severity"],
            feature_drift["severity"],
        ]

        if "critical" in severities:
            overall = "critical"
        elif "warning" in severities:
            overall = "warning"
        else:
            overall = "healthy"

        return {
            "overall_status": overall,
            "timestamp": datetime.utcnow().isoformat(),
            "reward_drift": reward_drift,
            "volume_drift": volume_drift,
            "feature_drift": feature_drift,
        }

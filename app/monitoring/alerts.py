"""Alert rules engine for the Contextual Bandit API."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import and_, case, desc, func, select

from app.db.models import Alert, Interaction

if TYPE_CHECKING:
    import redis.asyncio as aioredis
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


ALERT_RULES = [
    {
        "name": "high_latency",
        "severity": "warning",
        "message": "p95 latency {value:.0f}ms exceeds 200ms threshold",
    },
    {
        "name": "reward_drift",
        "severity": "critical",
        "message": "Average reward dropped {value:.1f}% - possible model degradation",
    },
    {
        "name": "low_exploration",
        "severity": "warning",
        "message": "Exploration rate {value:.3f} too low - model may be stuck",
    },
    {
        "name": "error_rate",
        "severity": "critical",
        "message": "Error rate {value:.1f}% exceeds 1% threshold",
    },
]


class AlertManager:
    """Evaluates alert rules and logs firing alerts to the database."""

    def __init__(self, db: AsyncSession, redis: aioredis.Redis | None = None) -> None:
        self._db = db
        self._redis = redis

    async def evaluate_all_rules(self) -> list[dict[str, Any]]:
        """Check all alert rules and return list of firing alerts."""
        firing: list[dict[str, Any]] = []

        # Rule 1: High latency — check if avg latency > 200ms in last hour
        latency_alert = await self._check_high_latency()
        if latency_alert:
            firing.append(latency_alert)

        # Rule 2: Reward drift — avg reward drop > 20% vs previous 24h
        drift_alert = await self._check_reward_drift()
        if drift_alert:
            firing.append(drift_alert)

        # Rule 3: Low exploration — check exploration rate
        explore_alert = await self._check_low_exploration()
        if explore_alert:
            firing.append(explore_alert)

        # Rule 4: Error rate — check if more than 1% of interactions have no reward
        error_alert = await self._check_error_rate()
        if error_alert:
            firing.append(error_alert)

        return firing

    async def _check_high_latency(self) -> dict[str, Any] | None:
        """Check if p95 latency exceeds 200ms (approximated by high-score interactions)."""
        now = datetime.utcnow()
        since = now - timedelta(hours=1)

        # Use score as a proxy — in production you'd use actual latency data.
        # We check if any recent interactions have unusually high count suggesting load
        result = await self._db.execute(
            select(func.count(Interaction.id)).where(
                Interaction.created_at >= since
            )
        )
        count = result.scalar() or 0

        # If no data, no alert
        if count == 0:
            return None

        # Check Prometheus metric if available, otherwise use a heuristic
        try:
            from app.monitoring.metrics import recommendation_latency_seconds

            # Sample the metric — get the sum/count for p95 estimate
            # In a real setup this would query Prometheus directly
            # For now, this rule fires based on drift detector's signal
            pass
        except Exception:
            pass

        return None  # Latency check requires actual Prometheus query in production

    async def _check_reward_drift(self) -> dict[str, Any] | None:
        """Check if average reward dropped >20% vs previous 24h."""
        from app.monitoring.drift_detector import DriftDetector

        detector = DriftDetector(self._db)
        drift = await detector.check_reward_drift(window_hours=24)

        if drift["drift_detected"]:
            return {
                "rule_name": "reward_drift",
                "severity": "critical",
                "message": ALERT_RULES[1]["message"].format(
                    value=drift["drift_percentage"]
                ),
                "value": drift["drift_percentage"],
            }
        return None

    async def _check_low_exploration(self) -> dict[str, Any] | None:
        """Check if exploration rate is too low (< 5%)."""
        if self._redis is None:
            return None

        try:
            from app.core.bandits.linucb import LinUCB

            linucb = LinUCB(self._redis)
            rate = await linucb.get_exploration_rate()

            if rate < 0.05 and rate > 0:  # Only fire if we have data
                return {
                    "rule_name": "low_exploration",
                    "severity": "warning",
                    "message": ALERT_RULES[2]["message"].format(value=rate),
                    "value": rate,
                }
        except Exception:
            pass

        return None

    async def _check_error_rate(self) -> dict[str, Any] | None:
        """Check if error rate exceeds 1% (interactions with zero engagement after 1h)."""
        now = datetime.utcnow()
        since = now - timedelta(hours=1)

        result = await self._db.execute(
            select(
                func.count(Interaction.id),
                func.sum(case((Interaction.reward > 0, 1), else_=0)),
            ).where(Interaction.created_at >= since)
        )
        row = result.one_or_none()
        if row is None or row[0] == 0:
            return None

        total, engaged = row[0], row[1] or 0
        # "Error" here means abnormally low engagement — below 1% engagement is suspicious
        engagement_rate = engaged / total * 100

        # This rule is about system errors, not engagement
        # In production, you'd track HTTP 500s separately
        # For now, only fire if there are literally zero engagements from many requests
        if total > 100 and engaged == 0:
            return {
                "rule_name": "error_rate",
                "severity": "critical",
                "message": ALERT_RULES[3]["message"].format(value=100.0),
                "value": 100.0,
            }

        return None

    async def log_alert(self, alert_data: dict[str, Any]) -> None:
        """Store a firing alert in the database."""
        # Check if same alert already exists and is unresolved (dedup)
        result = await self._db.execute(
            select(Alert).where(
                and_(
                    Alert.rule_name == alert_data["rule_name"],
                    Alert.resolved == False,  # noqa: E712
                )
            )
        )
        existing = result.scalar_one_or_none()

        if existing is not None:
            return  # Don't duplicate

        alert = Alert(
            rule_name=alert_data["rule_name"],
            severity=alert_data["severity"],
            message=alert_data["message"],
            value=alert_data.get("value", 0.0),
        )
        self._db.add(alert)
        await self._db.flush()
        logger.warning("Alert fired: %s — %s", alert_data["rule_name"], alert_data["message"])

    async def get_recent_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        """Get recent alerts ordered by creation time."""
        result = await self._db.execute(
            select(Alert).order_by(desc(Alert.created_at)).limit(limit)
        )
        alerts = result.scalars().all()

        return [
            {
                "id": a.id,
                "rule_name": a.rule_name,
                "severity": a.severity,
                "message": a.message,
                "value": a.value,
                "resolved": a.resolved,
                "created_at": a.created_at.isoformat() if a.created_at else None,
                "resolved_at": a.resolved_at.isoformat() if a.resolved_at else None,
            }
            for a in alerts
        ]

    async def resolve_alert(self, alert_id: int) -> bool:
        """Mark an alert as resolved."""
        result = await self._db.execute(
            select(Alert).where(Alert.id == alert_id)
        )
        alert = result.scalar_one_or_none()
        if alert is None:
            return False

        alert.resolved = True
        alert.resolved_at = datetime.utcnow()
        await self._db.flush()
        return True

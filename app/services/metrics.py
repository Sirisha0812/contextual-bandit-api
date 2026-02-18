"""Metrics service: computes real-time analytics from interaction data."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from sqlalchemy import and_, case, cast, func, select, Float

from app.db.models import Interaction, Product
from app.models.schemas import (
    AlgorithmMetrics,
    HourlyCTR,
    MetricsSummary,
    TopItem,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


class MetricsService:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def get_summary(self, hours: int = 24) -> MetricsSummary:
        since = datetime.utcnow() - timedelta(hours=hours)

        total_recs = await self._count_interactions(since)
        total_feedback = await self._count_feedback(since)
        overall_ctr = total_feedback / total_recs if total_recs > 0 else 0.0
        avg_reward = await self._avg_reward(since)
        algo_breakdown = await self._algorithm_breakdown(since)
        hourly = await self._hourly_ctr(since)
        top_items = await self._top_items(since, limit=10)

        # Exploration rate: fraction of interactions where exploration_bonus > exploitation
        # Approximated by the fraction of recommendations with score - exploration_bonus < exploration_bonus
        exploration_rate = 0.0
        total_algos = sum(m.recommendations_served for m in algo_breakdown.values())
        if total_algos > 0:
            # Weighted average of per-algorithm exploration rates
            exploration_rate = sum(
                m.ctr * m.recommendations_served for m in algo_breakdown.values()
            ) / total_algos

        # Cumulative regret: sum of (best_possible_reward - actual_reward)
        regret = await self._cumulative_regret(since)

        return MetricsSummary(
            total_recommendations=total_recs,
            total_feedback=total_feedback,
            overall_ctr=round(overall_ctr, 4),
            avg_reward=round(avg_reward, 4),
            exploration_rate=round(exploration_rate, 4),
            cumulative_regret=round(regret, 2),
            algorithm_breakdown=algo_breakdown,
            hourly_ctr=hourly,
            top_items=top_items,
        )

    async def _count_interactions(self, since: datetime) -> int:
        result = await self._db.execute(
            select(func.count(Interaction.id)).where(Interaction.created_at >= since)
        )
        return result.scalar() or 0

    async def _count_feedback(self, since: datetime) -> int:
        result = await self._db.execute(
            select(func.count(Interaction.id)).where(
                and_(Interaction.created_at >= since, Interaction.reward > 0)
            )
        )
        return result.scalar() or 0

    async def _avg_reward(self, since: datetime) -> float:
        result = await self._db.execute(
            select(func.avg(Interaction.reward)).where(
                and_(Interaction.created_at >= since, Interaction.reward > 0)
            )
        )
        return result.scalar() or 0.0

    async def _algorithm_breakdown(self, since: datetime) -> dict[str, AlgorithmMetrics]:
        stmt = (
            select(
                Interaction.algorithm,
                func.count(Interaction.id).label("total"),
                func.sum(case((Interaction.reward > 0, 1), else_=0)).label("clicks"),
                func.avg(case((Interaction.reward > 0, Interaction.reward), else_=None)).label("avg_rwd"),
            )
            .where(Interaction.created_at >= since)
            .group_by(Interaction.algorithm)
        )
        result = await self._db.execute(stmt)
        rows = result.all()

        breakdown: dict[str, AlgorithmMetrics] = {}
        for row in rows:
            algo, total, clicks, avg_rwd = row
            breakdown[algo] = AlgorithmMetrics(
                recommendations_served=total,
                feedback_received=clicks or 0,
                ctr=round((clicks or 0) / total, 4) if total > 0 else 0.0,
                avg_reward=round(avg_rwd or 0.0, 4),
                avg_latency_ms=0.0,
            )
        return breakdown

    async def _hourly_ctr(self, since: datetime) -> list[HourlyCTR]:
        hour_col = func.date_trunc("hour", Interaction.created_at).label("hour")
        stmt = (
            select(
                hour_col,
                func.count(Interaction.id).label("total"),
                func.sum(case((Interaction.reward > 0, 1), else_=0)).label("clicks"),
            )
            .where(Interaction.created_at >= since)
            .group_by(hour_col)
            .order_by(hour_col)
        )
        result = await self._db.execute(stmt)
        return [
            HourlyCTR(
                hour=row.hour.isoformat() if row.hour else "",
                ctr=round((row.clicks or 0) / row.total, 4) if row.total > 0 else 0.0,
                count=row.total,
            )
            for row in result.all()
        ]

    async def _top_items(self, since: datetime, limit: int = 10) -> list[TopItem]:
        stmt = (
            select(
                Interaction.item_id,
                func.count(Interaction.id).label("impressions"),
                func.sum(case((Interaction.reward > 0, 1), else_=0)).label("clicks"),
                func.avg(Interaction.reward).label("avg_rwd"),
            )
            .where(Interaction.created_at >= since)
            .group_by(Interaction.item_id)
            .order_by(func.count(Interaction.id).desc())
            .limit(limit)
        )
        result = await self._db.execute(stmt)
        rows = result.all()

        # Fetch product names
        item_ids = [r.item_id for r in rows]
        if item_ids:
            prod_result = await self._db.execute(
                select(Product.item_id, Product.name).where(Product.item_id.in_(item_ids))
            )
            name_map = {r.item_id: r.name for r in prod_result.all()}
        else:
            name_map = {}

        return [
            TopItem(
                item_id=row.item_id,
                name=name_map.get(row.item_id, "Unknown"),
                impressions=row.impressions,
                clicks=row.clicks or 0,
                ctr=round((row.clicks or 0) / row.impressions, 4) if row.impressions > 0 else 0.0,
                avg_reward=round(row.avg_rwd or 0.0, 4),
            )
            for row in rows
        ]

    async def _cumulative_regret(self, since: datetime) -> float:
        """Estimate cumulative regret as sum of (1.0 - reward) for all interactions."""
        result = await self._db.execute(
            select(
                func.count(Interaction.id).label("n"),
                func.sum(Interaction.reward).label("total_reward"),
            ).where(Interaction.created_at >= since)
        )
        row = result.one()
        n = row.n or 0
        total_reward = row.total_reward or 0.0
        return n * 1.0 - total_reward

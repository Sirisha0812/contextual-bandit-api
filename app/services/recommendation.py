"""Recommendation service: orchestrates bandit selection, A/B routing, and persistence."""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
from sqlalchemy import select

from app.core.bandits.epsilon_greedy import EpsilonGreedy
from app.core.bandits.linucb import LinUCB
from app.core.bandits.thompson_sampling import ThompsonSampling
from app.core.config import settings
from app.core.features import encode_context
from app.db.models import Interaction, Product
from app.models.schemas import (
    AlgorithmType,
    RecommendedItem,
    RecommendRequest,
    RecommendResponse,
)

if TYPE_CHECKING:
    import redis.asyncio as aioredis
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


class RecommendationService:
    def __init__(self, db: AsyncSession, redis: aioredis.Redis) -> None:
        self._db = db
        self._redis = redis
        self._linucb = LinUCB(redis)
        self._thompson = ThompsonSampling(redis)
        self._epsilon_greedy = EpsilonGreedy(redis)

    def _select_algorithm(self, user_id: str) -> AlgorithmType:
        """Deterministic A/B assignment based on user_id hash."""
        hash_val = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100
        linucb_threshold = int(settings.ab_traffic_linucb * 100)
        thompson_threshold = linucb_threshold + int(settings.ab_traffic_thompson * 100)

        if hash_val < linucb_threshold:
            return AlgorithmType.LINUCB
        elif hash_val < thompson_threshold:
            return AlgorithmType.THOMPSON_SAMPLING
        else:
            return AlgorithmType.EPSILON_GREEDY

    def _get_bandit(self, algo: AlgorithmType) -> LinUCB | ThompsonSampling | EpsilonGreedy:
        mapping = {
            AlgorithmType.LINUCB: self._linucb,
            AlgorithmType.THOMPSON_SAMPLING: self._thompson,
            AlgorithmType.EPSILON_GREEDY: self._epsilon_greedy,
        }
        return mapping[algo]

    async def recommend(self, request: RecommendRequest) -> RecommendResponse:
        start = time.perf_counter()
        request_id = str(uuid.uuid4())

        # 1. Encode context
        context_vector = encode_context(request.context)

        # 2. Select algorithm via A/B test
        algorithm = self._select_algorithm(request.context.user_id)
        bandit = self._get_bandit(algorithm)

        # 3. Fetch candidate products
        candidates = await self._get_candidates(request)

        if not candidates:
            return RecommendResponse(
                request_id=request_id,
                user_id=request.context.user_id,
                recommendations=[],
                algorithm_used=algorithm,
                context_dimension=len(context_vector),
                latency_ms=0.0,
            )

        candidate_ids = [p.item_id for p in candidates]
        product_map = {p.item_id: p for p in candidates}

        # 4. Run bandit algorithm
        selections = await bandit.select_arms(
            context_vector, candidate_ids, request.num_recommendations
        )

        # 5. Build response and persist interactions
        recommendations: list[RecommendedItem] = []
        interactions: list[Interaction] = []

        for rank, (item_id, score, explore_bonus) in enumerate(selections, 1):
            product = product_map[item_id]
            recommendations.append(
                RecommendedItem(
                    item_id=item_id,
                    name=product.name,
                    category=product.category,
                    price=product.price,
                    score=round(score, 6),
                    rank=rank,
                    algorithm=algorithm,
                    exploration_bonus=round(explore_bonus, 6),
                )
            )
            interactions.append(
                Interaction(
                    request_id=request_id,
                    user_id=request.context.user_id,
                    item_id=item_id,
                    context=request.context.model_dump(),
                    algorithm=algorithm.value,
                    score=score,
                    rank=rank,
                    reward=0.0,
                    reward_type="none",
                )
            )

        self._db.add_all(interactions)
        await self._db.flush()

        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Recommendation served | request_id=%s user=%s algo=%s items=%d latency=%.1fms",
            request_id, request.context.user_id, algorithm.value,
            len(recommendations), latency_ms,
        )

        return RecommendResponse(
            request_id=request_id,
            user_id=request.context.user_id,
            recommendations=recommendations,
            algorithm_used=algorithm,
            context_dimension=len(context_vector),
            latency_ms=round(latency_ms, 2),
        )

    async def _get_candidates(self, request: RecommendRequest) -> list[Product]:
        """Fetch candidate products from DB with optional filters."""
        stmt = select(Product)

        if request.category_filter:
            stmt = stmt.where(Product.category == request.category_filter)
        if request.price_min is not None:
            stmt = stmt.where(Product.price >= request.price_min)
        if request.price_max is not None:
            stmt = stmt.where(Product.price <= request.price_max)
        if request.exclude_item_ids:
            stmt = stmt.where(Product.item_id.notin_(request.exclude_item_ids))

        # Limit candidates to avoid excessive computation
        stmt = stmt.limit(200)

        result = await self._db.execute(stmt)
        return list(result.scalars().all())

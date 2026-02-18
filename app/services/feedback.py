"""Feedback service: processes user rewards and updates bandit models in real-time."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import and_, select

from app.core.bandits.epsilon_greedy import EpsilonGreedy
from app.core.bandits.linucb import LinUCB
from app.core.bandits.thompson_sampling import ThompsonSampling
from app.core.config import settings
from app.core.features import encode_context
from app.db.models import Interaction
from app.models.schemas import (
    AlgorithmType,
    FeedbackRequest,
    FeedbackResponse,
    RewardType,
    REWARD_HIERARCHY,
    REWARD_VALUES,
    UserContext,
)

if TYPE_CHECKING:
    import redis.asyncio as aioredis
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


class FeedbackService:
    def __init__(self, db: AsyncSession, redis: aioredis.Redis) -> None:
        self._db = db
        self._redis = redis
        self._bandits = {
            AlgorithmType.LINUCB: LinUCB(redis),
            AlgorithmType.THOMPSON_SAMPLING: ThompsonSampling(redis),
            AlgorithmType.EPSILON_GREEDY: EpsilonGreedy(redis),
        }

    async def process_feedback(self, request: FeedbackRequest) -> FeedbackResponse:
        # 1. Find the original interaction
        stmt = select(Interaction).where(
            and_(
                Interaction.request_id == request.request_id,
                Interaction.item_id == request.item_id,
                Interaction.user_id == request.user_id,
            )
        )
        result = await self._db.execute(stmt)
        interaction = result.scalar_one_or_none()

        if interaction is None:
            raise ValueError(
                f"No interaction found for request_id={request.request_id}, "
                f"item_id={request.item_id}, user_id={request.user_id}"
            )

        # 2. Calculate reward with progressive upgrade
        new_reward = REWARD_VALUES[request.reward_type]
        previous_reward = interaction.reward
        reward_upgraded = False

        current_type_idx = REWARD_HIERARCHY.index(
            RewardType(interaction.reward_type)
        )
        new_type_idx = REWARD_HIERARCHY.index(request.reward_type)

        if new_type_idx > current_type_idx:
            # Upgrade: only apply the incremental reward to the model
            reward_delta = new_reward - previous_reward
            interaction.reward = new_reward
            interaction.reward_type = request.reward_type.value
            interaction.feedback_at = datetime.utcnow()
            reward_upgraded = previous_reward > 0.0
        else:
            # Same or lower reward type — no update needed
            return FeedbackResponse(
                request_id=request.request_id,
                item_id=request.item_id,
                reward=previous_reward,
                reward_type=RewardType(interaction.reward_type),
                reward_upgraded=False,
                previous_reward=previous_reward,
                model_updated=False,
                algorithm=interaction.algorithm,
            )

        # 3. Reconstruct context vector
        ctx_data = interaction.context or {}
        user_context = UserContext(**ctx_data)
        context_vector = encode_context(user_context)

        # 4. Update the bandit model (incremental reward)
        algo = AlgorithmType(interaction.algorithm)
        bandit = self._bandits[algo]
        await bandit.update(request.item_id, context_vector, reward_delta)

        await self._db.flush()

        logger.info(
            "Feedback processed | request_id=%s item=%s reward=%.2f (delta=%.2f) type=%s algo=%s",
            request.request_id, request.item_id, new_reward,
            reward_delta, request.reward_type.value, algo.value,
        )

        return FeedbackResponse(
            request_id=request.request_id,
            item_id=request.item_id,
            reward=new_reward,
            reward_type=request.reward_type,
            reward_upgraded=reward_upgraded,
            previous_reward=previous_reward if reward_upgraded else None,
            model_updated=True,
            algorithm=algo.value,
        )

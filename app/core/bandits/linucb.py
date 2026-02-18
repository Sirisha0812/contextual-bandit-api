"""LinUCB contextual bandit algorithm with per-arm models.

Implements the disjoint LinUCB algorithm from:
    Li et al., "A Contextual-Bandit Approach to Personalized News Article Recommendation" (2010)

Each arm maintains:
    - A_a: d x d matrix (A = I_d + sum of outer products of context vectors)
    - b_a: d x 1 vector (b = sum of reward * context vectors)

The UCB score for arm a given context x is:
    p_a = theta_a^T * x + alpha * sqrt(x^T * A_a^{-1} * x)
    where theta_a = A_a^{-1} * b_a
"""

from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING

import numpy as np

from app.core.bandits.base import BanditAlgorithm
from app.core.config import settings

if TYPE_CHECKING:
    import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


def _serialize_array(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _deserialize_array(data: bytes) -> np.ndarray:
    buf = io.BytesIO(data)
    return np.load(buf)


class LinUCB(BanditAlgorithm):
    """Disjoint LinUCB with per-arm parameters stored in Redis."""

    def __init__(
        self,
        redis: aioredis.Redis,
        dimension: int = settings.context_dimension,
        alpha: float = settings.linucb_alpha,
    ) -> None:
        self._redis = redis
        self._d = dimension
        self._alpha = alpha
        self._total_selections = 0
        self._greedy_selections = 0

    @property
    def name(self) -> str:
        return "linucb"

    # --- Redis key helpers ---

    @staticmethod
    def _key_A(arm_id: str) -> str:
        return f"bandit:linucb:arm:{arm_id}:A"

    @staticmethod
    def _key_b(arm_id: str) -> str:
        return f"bandit:linucb:arm:{arm_id}:b"

    # --- Arm state management ---

    async def _get_arm_state(
        self, arm_id: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load A and b for an arm from Redis, initializing if absent."""
        pipe = self._redis.pipeline()
        pipe.get(self._key_A(arm_id))
        pipe.get(self._key_b(arm_id))
        raw_A, raw_b = await pipe.execute()

        if raw_A is None or raw_b is None:
            A = np.eye(self._d, dtype=np.float64)
            b = np.zeros((self._d, 1), dtype=np.float64)
            await self._save_arm_state(arm_id, A, b)
        else:
            A = _deserialize_array(raw_A)
            b = _deserialize_array(raw_b)
        return A, b

    async def _save_arm_state(
        self, arm_id: str, A: np.ndarray, b: np.ndarray
    ) -> None:
        pipe = self._redis.pipeline()
        pipe.set(self._key_A(arm_id), _serialize_array(A), ex=settings.model_state_ttl)
        pipe.set(self._key_b(arm_id), _serialize_array(b), ex=settings.model_state_ttl)
        await pipe.execute()

    # --- Core algorithm ---

    async def _compute_ucb(
        self, arm_id: str, context: np.ndarray
    ) -> tuple[float, float, float]:
        """Compute UCB score for a single arm.

        Returns (ucb_score, exploitation_term, exploration_bonus).
        """
        A, b = await self._get_arm_state(arm_id)
        A_inv = np.linalg.inv(A)
        theta = A_inv @ b  # d x 1

        x = context.reshape(-1, 1)  # d x 1
        exploitation = float(theta.T @ x)
        exploration = self._alpha * float(np.sqrt(x.T @ A_inv @ x))
        ucb = exploitation + exploration
        return ucb, exploitation, exploration

    async def select_arms(
        self,
        context: np.ndarray,
        candidate_arm_ids: list[str],
        n: int,
    ) -> list[tuple[str, float, float]]:
        """Select top-n arms by UCB score."""
        scores: list[tuple[str, float, float]] = []

        for arm_id in candidate_arm_ids:
            ucb, _exploit, explore = await self._compute_ucb(arm_id, context)
            scores.append((arm_id, ucb, explore))

        scores.sort(key=lambda t: t[1], reverse=True)
        top_n = scores[:n]

        # Track exploration rate: if exploration_bonus > exploitation for top pick
        self._total_selections += 1
        if top_n:
            _, top_score, top_explore = top_n[0]
            top_exploit = top_score - top_explore
            if top_explore > abs(top_exploit):
                pass  # exploration dominated
            else:
                self._greedy_selections += 1

        return top_n

    async def update(
        self,
        arm_id: str,
        context: np.ndarray,
        reward: float,
    ) -> None:
        """Online update: A += x x^T, b += reward * x."""
        A, b = await self._get_arm_state(arm_id)
        x = context.reshape(-1, 1)

        A += x @ x.T
        b += reward * x

        await self._save_arm_state(arm_id, A, b)
        logger.debug("Updated arm %s with reward %.2f", arm_id, reward)

    async def get_exploration_rate(self) -> float:
        if self._total_selections == 0:
            return 0.0
        return 1.0 - (self._greedy_selections / self._total_selections)

    # --- Batch initialization ---

    async def initialize_arm(self, arm_id: str) -> None:
        """Initialize an arm with identity matrix A and zero vector b."""
        A = np.eye(self._d, dtype=np.float64)
        b = np.zeros((self._d, 1), dtype=np.float64)
        await self._save_arm_state(arm_id, A, b)

    async def get_arm_count(self) -> int:
        """Count how many arms are initialized in Redis."""
        cursor, keys = await self._redis.scan(match="bandit:linucb:arm:*:A", count=1000)
        count = len(keys)
        while cursor != 0:
            cursor, batch = await self._redis.scan(cursor=cursor, match="bandit:linucb:arm:*:A", count=1000)
            count += len(batch)
        return count

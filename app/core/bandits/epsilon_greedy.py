"""Epsilon-greedy contextual bandit baseline.

Simple baseline: with probability epsilon, choose a random arm;
otherwise choose the arm with highest estimated reward.

Uses the same per-arm linear model as LinUCB but without the exploration bonus.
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


class EpsilonGreedy(BanditAlgorithm):
    """Epsilon-greedy contextual bandit baseline."""

    def __init__(
        self,
        redis: aioredis.Redis,
        dimension: int = settings.context_dimension,
        epsilon: float = settings.epsilon_greedy_epsilon,
    ) -> None:
        self._redis = redis
        self._d = dimension
        self._epsilon = epsilon
        self._total_selections = 0
        self._exploration_selections = 0

    @property
    def name(self) -> str:
        return "epsilon_greedy"

    @staticmethod
    def _key_A(arm_id: str) -> str:
        return f"bandit:eg:arm:{arm_id}:A"

    @staticmethod
    def _key_b(arm_id: str) -> str:
        return f"bandit:eg:arm:{arm_id}:b"

    async def _get_arm_state(
        self, arm_id: str
    ) -> tuple[np.ndarray, np.ndarray]:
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

    async def select_arms(
        self,
        context: np.ndarray,
        candidate_arm_ids: list[str],
        n: int,
    ) -> list[tuple[str, float, float]]:
        self._total_selections += 1
        x = context.reshape(-1, 1)

        if np.random.random() < self._epsilon:
            # Explore: random selection
            self._exploration_selections += 1
            chosen = list(np.random.choice(candidate_arm_ids, size=min(n, len(candidate_arm_ids)), replace=False))
            results = []
            for rank, arm_id in enumerate(chosen):
                A, b = await self._get_arm_state(arm_id)
                theta = np.linalg.inv(A) @ b
                score = float(theta.T @ x)
                results.append((arm_id, score, 0.0))
            return results

        # Exploit: pick top-n by estimated reward
        scores: list[tuple[str, float, float]] = []
        for arm_id in candidate_arm_ids:
            A, b = await self._get_arm_state(arm_id)
            theta = np.linalg.inv(A) @ b
            score = float(theta.T @ x)
            scores.append((arm_id, score, 0.0))

        scores.sort(key=lambda t: t[1], reverse=True)
        return scores[:n]

    async def update(
        self,
        arm_id: str,
        context: np.ndarray,
        reward: float,
    ) -> None:
        A, b = await self._get_arm_state(arm_id)
        x = context.reshape(-1, 1)
        A += x @ x.T
        b += reward * x
        await self._save_arm_state(arm_id, A, b)

    async def get_exploration_rate(self) -> float:
        if self._total_selections == 0:
            return self._epsilon
        return self._exploration_selections / self._total_selections

    async def initialize_arm(self, arm_id: str) -> None:
        A = np.eye(self._d, dtype=np.float64)
        b = np.zeros((self._d, 1), dtype=np.float64)
        await self._save_arm_state(arm_id, A, b)

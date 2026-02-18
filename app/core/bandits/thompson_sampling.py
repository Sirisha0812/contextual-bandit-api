"""Thompson Sampling contextual bandit with Bayesian linear regression.

Uses the approach from:
    Agrawal & Goyal, "Thompson Sampling for Contextual Bandits with Linear Payoffs" (2013)

Each arm maintains:
    - B_a: d x d precision matrix
    - mu_a: d x 1 mean vector
    - f_a: d x 1 observation vector

At decision time, sample theta ~ N(mu_a, v^2 * B_a^{-1}) and pick arm with highest theta^T * x.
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


class ThompsonSampling(BanditAlgorithm):
    """Contextual Thompson Sampling with Bayesian linear regression."""

    def __init__(
        self,
        redis: aioredis.Redis,
        dimension: int = settings.context_dimension,
        v_squared: float = 0.25,
    ) -> None:
        self._redis = redis
        self._d = dimension
        self._v2 = v_squared
        self._total_selections = 0
        self._greedy_selections = 0

    @property
    def name(self) -> str:
        return "thompson_sampling"

    @staticmethod
    def _key_B(arm_id: str) -> str:
        return f"bandit:ts:arm:{arm_id}:B"

    @staticmethod
    def _key_mu(arm_id: str) -> str:
        return f"bandit:ts:arm:{arm_id}:mu"

    @staticmethod
    def _key_f(arm_id: str) -> str:
        return f"bandit:ts:arm:{arm_id}:f"

    async def _get_arm_state(
        self, arm_id: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pipe = self._redis.pipeline()
        pipe.get(self._key_B(arm_id))
        pipe.get(self._key_mu(arm_id))
        pipe.get(self._key_f(arm_id))
        raw_B, raw_mu, raw_f = await pipe.execute()

        if raw_B is None or raw_mu is None or raw_f is None:
            B = np.eye(self._d, dtype=np.float64)
            mu = np.zeros((self._d, 1), dtype=np.float64)
            f = np.zeros((self._d, 1), dtype=np.float64)
            await self._save_arm_state(arm_id, B, mu, f)
        else:
            B = _deserialize_array(raw_B)
            mu = _deserialize_array(raw_mu)
            f = _deserialize_array(raw_f)
        return B, mu, f

    async def _save_arm_state(
        self,
        arm_id: str,
        B: np.ndarray,
        mu: np.ndarray,
        f: np.ndarray,
    ) -> None:
        pipe = self._redis.pipeline()
        pipe.set(self._key_B(arm_id), _serialize_array(B), ex=settings.model_state_ttl)
        pipe.set(self._key_mu(arm_id), _serialize_array(mu), ex=settings.model_state_ttl)
        pipe.set(self._key_f(arm_id), _serialize_array(f), ex=settings.model_state_ttl)
        await pipe.execute()

    async def select_arms(
        self,
        context: np.ndarray,
        candidate_arm_ids: list[str],
        n: int,
    ) -> list[tuple[str, float, float]]:
        scores: list[tuple[str, float, float]] = []
        x = context.reshape(-1, 1)

        for arm_id in candidate_arm_ids:
            B, mu, _f = await self._get_arm_state(arm_id)
            B_inv = np.linalg.inv(B)

            # Sample from posterior
            sampled_theta = np.random.multivariate_normal(
                mu.flatten(), self._v2 * B_inv
            ).reshape(-1, 1)

            sampled_score = float(sampled_theta.T @ x)
            mean_score = float(mu.T @ x)
            exploration_bonus = abs(sampled_score - mean_score)
            scores.append((arm_id, sampled_score, exploration_bonus))

        scores.sort(key=lambda t: t[1], reverse=True)
        top_n = scores[:n]

        self._total_selections += 1
        if top_n and top_n[0][2] < abs(top_n[0][1] - top_n[0][2]):
            self._greedy_selections += 1

        return top_n

    async def update(
        self,
        arm_id: str,
        context: np.ndarray,
        reward: float,
    ) -> None:
        B, mu, f = await self._get_arm_state(arm_id)
        x = context.reshape(-1, 1)

        B += x @ x.T
        f += reward * x
        mu = np.linalg.inv(B) @ f

        await self._save_arm_state(arm_id, B, mu, f)
        logger.debug("TS updated arm %s with reward %.2f", arm_id, reward)

    async def get_exploration_rate(self) -> float:
        if self._total_selections == 0:
            return 0.0
        return 1.0 - (self._greedy_selections / self._total_selections)

    async def initialize_arm(self, arm_id: str) -> None:
        B = np.eye(self._d, dtype=np.float64)
        mu = np.zeros((self._d, 1), dtype=np.float64)
        f = np.zeros((self._d, 1), dtype=np.float64)
        await self._save_arm_state(arm_id, B, mu, f)

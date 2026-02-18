from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BanditAlgorithm(ABC):
    """Base class for all contextual bandit algorithms."""

    @abstractmethod
    async def select_arms(
        self,
        context: np.ndarray,
        candidate_arm_ids: list[str],
        n: int,
    ) -> list[tuple[str, float, float]]:
        """Select top-n arms given a context vector.

        Returns list of (arm_id, score, exploration_bonus) tuples sorted by score desc.
        """

    @abstractmethod
    async def update(
        self,
        arm_id: str,
        context: np.ndarray,
        reward: float,
    ) -> None:
        """Update the model for a given arm with observed reward."""

    @abstractmethod
    async def get_exploration_rate(self) -> float:
        """Return the current exploration rate (fraction of non-greedy selections)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Algorithm identifier."""

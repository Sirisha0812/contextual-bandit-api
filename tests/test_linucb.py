"""Unit tests for the LinUCB contextual bandit algorithm."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from app.core.bandits.linucb import LinUCB, _deserialize_array, _serialize_array


# ─── Helpers ──────────────────────────────────────────────────────────────────

class FakeRedis:
    """In-memory Redis mock for testing without a real Redis instance."""

    def __init__(self):
        self._store: dict[str, bytes] = {}

    def pipeline(self):
        return FakePipeline(self)

    async def ping(self):
        return True

    async def get(self, key: str) -> bytes | None:
        return self._store.get(key)

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        self._store[key] = value

    async def scan(self, cursor: int = 0, match: str = "*", count: int = 100):
        import fnmatch
        keys = [k.encode() if isinstance(k, str) else k for k in self._store if fnmatch.fnmatch(k, match)]
        return (0, keys)


class FakePipeline:
    def __init__(self, redis: FakeRedis):
        self._redis = redis
        self._commands: list[tuple[str, tuple]] = []

    def get(self, key: str):
        self._commands.append(("get", (key,)))
        return self

    def set(self, key: str, value: bytes, ex: int | None = None):
        self._commands.append(("set", (key, value)))
        return self

    async def execute(self):
        results = []
        for cmd, args in self._commands:
            if cmd == "get":
                results.append(self._redis._store.get(args[0]))
            elif cmd == "set":
                self._redis._store[args[0]] = args[1]
                results.append(True)
        self._commands.clear()
        return results


# ─── Tests ────────────────────────────────────────────────────────────────────

DIMENSION = 4  # Small dimension for fast tests


class TestSerializationRoundTrip:
    def test_vector(self):
        arr = np.array([1.0, 2.0, 3.0])
        restored = _deserialize_array(_serialize_array(arr))
        np.testing.assert_array_equal(arr, restored)

    def test_matrix(self):
        arr = np.eye(5, dtype=np.float64)
        restored = _deserialize_array(_serialize_array(arr))
        np.testing.assert_array_equal(arr, restored)


class TestLinUCBInitialization:
    @pytest.mark.asyncio
    async def test_initialize_arm_creates_identity_and_zero(self):
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION, alpha=1.0)

        await bandit.initialize_arm("item_001")

        A_raw = redis._store.get("bandit:linucb:arm:item_001:A")
        b_raw = redis._store.get("bandit:linucb:arm:item_001:b")
        assert A_raw is not None
        assert b_raw is not None

        A = _deserialize_array(A_raw)
        b = _deserialize_array(b_raw)
        np.testing.assert_array_equal(A, np.eye(DIMENSION))
        np.testing.assert_array_equal(b, np.zeros((DIMENSION, 1)))

    @pytest.mark.asyncio
    async def test_arm_count(self):
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION)

        for i in range(5):
            await bandit.initialize_arm(f"item_{i:03d}")

        count = await bandit.get_arm_count()
        assert count == 5


class TestLinUCBSelection:
    @pytest.mark.asyncio
    async def test_select_returns_requested_count(self):
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION, alpha=1.0)

        arms = [f"arm_{i}" for i in range(10)]
        for arm in arms:
            await bandit.initialize_arm(arm)

        context = np.random.randn(DIMENSION)
        results = await bandit.select_arms(context, arms, n=3)

        assert len(results) == 3
        for arm_id, score, explore_bonus in results:
            assert arm_id in arms
            assert isinstance(score, float)
            assert isinstance(explore_bonus, float)

    @pytest.mark.asyncio
    async def test_scores_sorted_descending(self):
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION, alpha=1.0)

        arms = [f"arm_{i}" for i in range(20)]
        for arm in arms:
            await bandit.initialize_arm(arm)

        context = np.random.randn(DIMENSION)
        results = await bandit.select_arms(context, arms, n=10)

        scores = [s for _, s, _ in results]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_select_with_fewer_candidates_than_n(self):
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION)

        arms = ["arm_0", "arm_1"]
        for arm in arms:
            await bandit.initialize_arm(arm)

        context = np.ones(DIMENSION)
        results = await bandit.select_arms(context, arms, n=5)
        assert len(results) == 2


class TestLinUCBUpdate:
    @pytest.mark.asyncio
    async def test_update_modifies_arm_state(self):
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION, alpha=1.0)

        await bandit.initialize_arm("arm_0")

        context = np.array([1.0, 0.0, 0.5, -0.3])
        await bandit.update("arm_0", context, reward=1.0)

        # After update, A should no longer be identity
        A = _deserialize_array(redis._store["bandit:linucb:arm:arm_0:A"])
        assert not np.allclose(A, np.eye(DIMENSION))

        # b should be reward * context
        b = _deserialize_array(redis._store["bandit:linucb:arm:arm_0:b"])
        expected_b = (1.0 * context).reshape(-1, 1)
        np.testing.assert_array_almost_equal(b, expected_b)

    @pytest.mark.asyncio
    async def test_update_shifts_scores(self):
        """An arm that receives positive rewards should get higher exploitation scores."""
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION, alpha=0.1)

        await bandit.initialize_arm("good_arm")
        await bandit.initialize_arm("bad_arm")

        context = np.array([1.0, 0.5, 0.0, 0.0])

        # Train good_arm with positive rewards
        for _ in range(20):
            await bandit.update("good_arm", context, reward=1.0)

        # Train bad_arm with zero rewards
        for _ in range(20):
            await bandit.update("bad_arm", context, reward=0.0)

        results = await bandit.select_arms(context, ["good_arm", "bad_arm"], n=2)
        # good_arm should rank first
        assert results[0][0] == "good_arm"
        assert results[0][1] > results[1][1]

    @pytest.mark.asyncio
    async def test_multiple_updates_converge(self):
        """Repeated updates with same context/reward should converge theta toward reward."""
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION, alpha=1.0)

        await bandit.initialize_arm("arm_0")

        context = np.array([1.0, 0.0, 0.0, 0.0])

        for _ in range(50):
            await bandit.update("arm_0", context, reward=0.8)

        A = _deserialize_array(redis._store["bandit:linucb:arm:arm_0:A"])
        b = _deserialize_array(redis._store["bandit:linucb:arm:arm_0:b"])
        theta = np.linalg.inv(A) @ b

        # theta[0] should be close to 0.8 since context is [1,0,0,0]
        assert abs(theta[0, 0] - 0.8) < 0.05


class TestLinUCBExploration:
    @pytest.mark.asyncio
    async def test_alpha_affects_exploration(self):
        """Higher alpha should produce larger exploration bonuses."""
        redis_low = FakeRedis()
        redis_high = FakeRedis()

        bandit_low = LinUCB(redis_low, dimension=DIMENSION, alpha=0.1)
        bandit_high = LinUCB(redis_high, dimension=DIMENSION, alpha=5.0)

        for arm_id in ["a", "b", "c"]:
            await bandit_low.initialize_arm(arm_id)
            await bandit_high.initialize_arm(arm_id)

        context = np.random.randn(DIMENSION)

        results_low = await bandit_low.select_arms(context, ["a", "b", "c"], n=3)
        results_high = await bandit_high.select_arms(context, ["a", "b", "c"], n=3)

        avg_explore_low = np.mean([e for _, _, e in results_low])
        avg_explore_high = np.mean([e for _, _, e in results_high])

        assert avg_explore_high > avg_explore_low

    @pytest.mark.asyncio
    async def test_exploration_rate_starts_at_zero(self):
        redis = FakeRedis()
        bandit = LinUCB(redis, dimension=DIMENSION)
        rate = await bandit.get_exploration_rate()
        assert rate == 0.0


class TestFeatureEncoding:
    def test_encode_produces_correct_dimension(self):
        from app.core.features import encode_context, DIMENSION as FEAT_DIM
        from app.models.schemas import UserContext

        ctx = UserContext(
            user_id="test_user",
            age=28,
            device="mobile",
            time_of_day="evening",
            price_sensitivity="high",
            session_duration_seconds=300,
            previous_purchases=10,
            day_of_week="saturday",
            preferred_categories=["electronics", "books"],
        )
        vec = encode_context(ctx)
        assert vec.shape == (FEAT_DIM,)
        assert vec.dtype == np.float64

    def test_weekend_flag(self):
        from app.core.features import encode_context
        from app.models.schemas import UserContext

        weekend = UserContext(user_id="u", day_of_week="saturday")
        weekday = UserContext(user_id="u", day_of_week="tuesday")

        vec_weekend = encode_context(weekend)
        vec_weekday = encode_context(weekday)

        assert vec_weekend[16] == 1.0
        assert vec_weekday[16] == 0.0

    def test_category_affinity(self):
        from app.core.features import encode_context
        from app.models.schemas import UserContext

        ctx = UserContext(
            user_id="u",
            preferred_categories=["electronics", "sports"],
        )
        vec = encode_context(ctx)
        # electronics = index 0 -> feature 17, sports = index 4 -> feature 21
        assert vec[17] == 1.0
        assert vec[21] == 1.0
        assert vec[18] == 0.0  # clothing not set


class TestRewardSystem:
    def test_reward_values(self):
        from app.models.schemas import REWARD_VALUES, RewardType
        assert REWARD_VALUES[RewardType.NONE] == 0.0
        assert REWARD_VALUES[RewardType.CLICK] == 0.3
        assert REWARD_VALUES[RewardType.DWELL] == 0.5
        assert REWARD_VALUES[RewardType.ADD_TO_CART] == 0.7
        assert REWARD_VALUES[RewardType.PURCHASE] == 1.0

    def test_reward_hierarchy_order(self):
        from app.models.schemas import REWARD_HIERARCHY, REWARD_VALUES
        values = [REWARD_VALUES[r] for r in REWARD_HIERARCHY]
        assert values == sorted(values)

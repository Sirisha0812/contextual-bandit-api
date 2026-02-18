from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# --- Enums ---

class RewardType(str, Enum):
    NONE = "none"
    CLICK = "click"
    DWELL = "dwell"
    ADD_TO_CART = "add_to_cart"
    PURCHASE = "purchase"


REWARD_VALUES: dict[RewardType, float] = {
    RewardType.NONE: 0.0,
    RewardType.CLICK: 0.3,
    RewardType.DWELL: 0.5,
    RewardType.ADD_TO_CART: 0.7,
    RewardType.PURCHASE: 1.0,
}

REWARD_HIERARCHY: list[RewardType] = [
    RewardType.NONE,
    RewardType.CLICK,
    RewardType.DWELL,
    RewardType.ADD_TO_CART,
    RewardType.PURCHASE,
]


class AlgorithmType(str, Enum):
    LINUCB = "linucb"
    THOMPSON_SAMPLING = "thompson_sampling"
    EPSILON_GREEDY = "epsilon_greedy"


class ExperimentStatus(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"


# --- Request Schemas ---

class UserContext(BaseModel):
    user_id: str = Field(..., description="Unique user identifier")
    age: int | None = Field(None, ge=13, le=120)
    gender: str | None = None
    device: str | None = Field(None, description="mobile / desktop / tablet")
    location: str | None = None
    time_of_day: str | None = Field(None, description="morning / afternoon / evening / night")
    day_of_week: str | None = None
    session_duration_seconds: int | None = Field(None, ge=0)
    previous_purchases: int | None = Field(None, ge=0)
    price_sensitivity: str | None = Field(None, description="low / medium / high")
    preferred_categories: list[str] | None = None
    extra: dict[str, Any] | None = Field(None, description="Additional context features")


class RecommendRequest(BaseModel):
    context: UserContext
    num_recommendations: int = Field(10, ge=1, le=50)
    category_filter: str | None = None
    price_min: float | None = Field(None, ge=0)
    price_max: float | None = Field(None, ge=0)
    exclude_item_ids: list[str] | None = None


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., description="Original recommendation request ID")
    user_id: str
    item_id: str
    reward_type: RewardType
    dwell_time_seconds: float | None = Field(None, ge=0)
    extra: dict[str, Any] | None = None


# --- Response Schemas ---

class RecommendedItem(BaseModel):
    item_id: str
    name: str
    category: str
    price: float
    score: float = Field(..., description="UCB score from bandit algorithm")
    rank: int
    algorithm: AlgorithmType
    exploration_bonus: float = Field(..., description="Exploration term contribution")


class RecommendResponse(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    recommendations: list[RecommendedItem]
    algorithm_used: AlgorithmType
    context_dimension: int
    latency_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class FeedbackResponse(BaseModel):
    status: str = "accepted"
    request_id: str
    item_id: str
    reward: float
    reward_type: RewardType
    reward_upgraded: bool = Field(False, description="Whether reward was upgraded from a previous value")
    previous_reward: float | None = None
    model_updated: bool = True
    algorithm: str | None = None


class MetricsSummary(BaseModel):
    total_recommendations: int
    total_feedback: int
    overall_ctr: float
    avg_reward: float
    exploration_rate: float
    cumulative_regret: float
    algorithm_breakdown: dict[str, AlgorithmMetrics]
    hourly_ctr: list[HourlyCTR]
    top_items: list[TopItem]


class AlgorithmMetrics(BaseModel):
    recommendations_served: int
    feedback_received: int
    ctr: float
    avg_reward: float
    avg_latency_ms: float


class HourlyCTR(BaseModel):
    hour: str
    ctr: float
    count: int


class TopItem(BaseModel):
    item_id: str
    name: str
    impressions: int
    clicks: int
    ctr: float
    avg_reward: float


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    postgres: str
    redis: str
    model_loaded: bool
    uptime_seconds: float
    active_arms: int

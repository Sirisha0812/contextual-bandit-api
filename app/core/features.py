"""Feature engineering: converts user context into a fixed-dimension numpy vector.

Output dimension: 24 features
    [0-3]   age bucket one-hot (teen, young_adult, adult, senior)
    [4-6]   device one-hot (mobile, desktop, tablet)
    [7-10]  time_of_day one-hot (morning, afternoon, evening, night)
    [11-13] price_sensitivity one-hot (low, medium, high)
    [14]    session_duration (normalized 0-1, capped at 3600s)
    [15]    previous_purchases (log-scaled)
    [16]    is_weekend (0 or 1)
    [17-23] top category affinity (7 dims)
"""

from __future__ import annotations

import math

import numpy as np

from app.models.schemas import UserContext

DIMENSION = 24

CATEGORIES = [
    "electronics", "clothing", "home", "beauty",
    "sports", "books", "food",
]

CATEGORY_INDEX = {cat: i for i, cat in enumerate(CATEGORIES)}


def _age_bucket(age: int | None) -> int:
    if age is None:
        return 1  # default young_adult
    if age < 20:
        return 0
    if age < 35:
        return 1
    if age < 55:
        return 2
    return 3


def encode_context(ctx: UserContext) -> np.ndarray:
    """Encode UserContext into a 24-dimensional feature vector."""
    features = np.zeros(DIMENSION, dtype=np.float64)

    # Age bucket one-hot [0-3]
    bucket = _age_bucket(ctx.age)
    features[bucket] = 1.0

    # Device one-hot [4-6]
    device_map = {"mobile": 4, "desktop": 5, "tablet": 6}
    device_idx = device_map.get(ctx.device or "mobile", 4)
    features[device_idx] = 1.0

    # Time of day one-hot [7-10]
    tod_map = {"morning": 7, "afternoon": 8, "evening": 9, "night": 10}
    tod_idx = tod_map.get(ctx.time_of_day or "afternoon", 8)
    features[tod_idx] = 1.0

    # Price sensitivity one-hot [11-13]
    ps_map = {"low": 11, "medium": 12, "high": 13}
    ps_idx = ps_map.get(ctx.price_sensitivity or "medium", 12)
    features[ps_idx] = 1.0

    # Session duration normalized [14]
    if ctx.session_duration_seconds is not None:
        features[14] = min(ctx.session_duration_seconds / 3600.0, 1.0)
    else:
        features[14] = 0.1

    # Previous purchases log-scaled [15]
    if ctx.previous_purchases is not None and ctx.previous_purchases > 0:
        features[15] = math.log1p(ctx.previous_purchases) / math.log1p(100)
    else:
        features[15] = 0.0

    # Is weekend [16]
    weekend_days = {"saturday", "sunday"}
    features[16] = 1.0 if (ctx.day_of_week or "").lower() in weekend_days else 0.0

    # Category affinity [17-23]
    if ctx.preferred_categories:
        for cat in ctx.preferred_categories:
            cat_lower = cat.lower()
            if cat_lower in CATEGORY_INDEX:
                features[17 + CATEGORY_INDEX[cat_lower]] = 1.0

    return features

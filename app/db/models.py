from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class Product(Base):
    __tablename__ = "products"

    item_id = Column(String(64), primary_key=True)
    name = Column(String(256), nullable=False)
    category = Column(String(64), nullable=False, index=True)
    subcategory = Column(String(64))
    price = Column(Float, nullable=False)
    avg_rating = Column(Float, default=0.0)
    review_count = Column(Integer, default=0)
    brand = Column(String(128))
    description = Column(Text)
    features = Column(JSONB, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_products_category_price", "category", "price"),
    )


class Interaction(Base):
    __tablename__ = "interactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    item_id = Column(String(64), nullable=False, index=True)
    context = Column(JSONB, default=dict)
    algorithm = Column(String(32), nullable=False)
    score = Column(Float)
    rank = Column(Integer)
    reward = Column(Float, default=0.0)
    reward_type = Column(String(32), default="none")
    created_at = Column(DateTime, default=datetime.utcnow)
    feedback_at = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("ix_interactions_user_item", "user_id", "item_id"),
        Index("ix_interactions_created", "created_at"),
        Index("ix_interactions_algorithm", "algorithm"),
    )


class Experiment(Base):
    __tablename__ = "experiments"

    experiment_id = Column(String(64), primary_key=True)
    name = Column(String(256), nullable=False)
    description = Column(Text)
    algorithms = Column(JSONB, nullable=False)
    traffic_allocation = Column(JSONB, nullable=False)
    status = Column(String(32), default="active")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class MetricsHourly(Base):
    __tablename__ = "metrics_hourly"

    id = Column(Integer, primary_key=True, autoincrement=True)
    hour = Column(DateTime, nullable=False)
    algorithm = Column(String(32), nullable=False)
    impressions = Column(Integer, default=0)
    clicks = Column(Integer, default=0)
    purchases = Column(Integer, default=0)
    total_reward = Column(Float, default=0.0)
    avg_latency_ms = Column(Float, default=0.0)
    exploration_rate = Column(Float, default=0.0)
    cumulative_regret = Column(Float, default=0.0)

    __table_args__ = (
        Index("ix_metrics_hour_algo", "hour", "algorithm", unique=True),
    )


class RetrainingLog(Base):
    __tablename__ = "retraining_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    algorithm = Column(String(50), nullable=False)
    trigger_reason = Column(String(255))
    interactions_used = Column(Integer, default=0)
    previous_ctr = Column(Float, default=0.0)
    new_ctr = Column(Float, default=0.0)
    deployed = Column(Boolean, default=False)
    model_snapshot = Column(JSONB, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_retraining_algo_created", "algorithm", "created_at"),
    )


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    rule_name = Column(String(100), nullable=False)
    severity = Column(String(20), nullable=False)
    message = Column(Text)
    value = Column(Float, default=0.0)
    resolved = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    resolved_at = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("ix_alerts_rule_resolved", "rule_name", "resolved"),
        Index("ix_alerts_created", "created_at"),
    )

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    app_name: str = "contextual-bandit-api"
    app_env: str = "development"
    app_debug: bool = True
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # PostgreSQL
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_user: str = "bandit"
    postgres_password: str = "bandit_secret_2024"
    postgres_db: str = "bandit_recommendations"

    # Redis
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0

    # LinUCB
    linucb_alpha: float = 1.0
    context_dimension: int = 24
    default_num_recommendations: int = 10

    # A/B Testing traffic allocation
    ab_traffic_linucb: float = 0.70
    ab_traffic_thompson: float = 0.20
    ab_traffic_epsilon_greedy: float = 0.10
    epsilon_greedy_epsilon: float = 0.1

    # Caching
    recommendation_cache_ttl: int = 300
    model_state_ttl: int = 86400

    # Prometheus
    prometheus_enabled: bool = True

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_dsn_sync(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()

"""Конфигурация приложения (переменные окружения с префиксом NP_)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from app.ml.learner import LearnerConfig


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NP_", env_file=".env", extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./data/narrative_pulse.db"
    models_dir: Path = Path("./data/models")
    min_segment_words: int = 70
    # гиперпараметры ML
    holdout_every: int = 5
    min_holdout: int = 8
    tolerance: float = 0.05
    replay_size: int = 32
    alpha: float = 1e-3
    prior_strength: float = 20.0
    threshold_lr: float = 0.04
    seed: int = 0

    def learner_config(self) -> LearnerConfig:
        return LearnerConfig(
            holdout_every=self.holdout_every, min_holdout=self.min_holdout, tolerance=self.tolerance,
            replay_size=self.replay_size, alpha=self.alpha, prior_strength=self.prior_strength,
            threshold_lr=self.threshold_lr, seed=self.seed,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()

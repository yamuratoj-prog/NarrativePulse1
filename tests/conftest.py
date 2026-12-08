"""Фикстуры: приложение с временной БД, тестовый клиент и тестовые тексты."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.ml.seed_data import generate_document


@pytest.fixture
def sample_text() -> str:
    return generate_document(3, 8)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}", models_dir=tmp_path / "models")
    with TestClient(create_app(settings)) as c:
        yield c

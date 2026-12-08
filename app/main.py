"""Точка входа FastAPI: lifespan, обработка ошибок, раздача Web UI."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import routes_documents, routes_feedback, routes_reports
from app.config import Settings, get_settings
from app.services.feedback_service import LearnerRegistry
from app.storage.database import make_engine, make_session_factory, migrate

WEB_DIR = Path(__file__).parent / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.models_dir.mkdir(parents=True, exist_ok=True)
        engine = make_engine(cfg.database_url)
        await migrate(engine)
        app.state.settings = cfg
        app.state.engine = engine
        app.state.session_factory = make_session_factory(engine)
        app.state.registry = LearnerRegistry(cfg)
        yield
        await engine.dispose()

    app = FastAPI(title="NarrativePulse", version="1.0.0", lifespan=lifespan,
                  description="Редактор-собеседник для анализа драматургии с обучением на правках автора.")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"error": {"code": exc.status_code, "message": str(exc.detail)}}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse({"error": {"code": 422, "message": "Ошибка валидации", "details": details}}, status_code=422)

    app.include_router(routes_documents.router)
    app.include_router(routes_feedback.router)
    app.include_router(routes_reports.router)

    @app.get("/api/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()

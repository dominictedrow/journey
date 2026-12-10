"""FastAPI application factory for the Quant Pipeline Dashboard."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from qt.common import config
from qt.common.paths import REPO_ROOT
from qt.dashboard import (
    routes_controls,
    routes_health,
    routes_models,
    routes_portfolio,
    ws,
)
from qt.dashboard.db import DashboardState
from qt.db import conn as dbconn


def create_app(
    *,
    profile: str | None = None,
    settings: config.Settings | None = None,
    connect: Callable[[], AbstractContextManager[Any]] | None = None,
) -> FastAPI:
    loaded = settings or config.load(profile=profile)
    pool_holder: list[Any] = []

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if connect is None:
            pool = dbconn.make_pool(loaded)
            pool_holder.append(pool)
            app.state.dashboard = DashboardState(settings=loaded, connect=pool.connection)
        else:
            app.state.dashboard = DashboardState(settings=loaded, connect=connect)
        try:
            yield
        finally:
            for p in pool_holder:
                p.close()

    app = FastAPI(
        title="Quant Pipeline Terminal",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Pre-populate state for sync TestClient usage when lifespan hasn't run yet
    if connect is not None:
        app.state.dashboard = DashboardState(settings=loaded, connect=connect)

    dc = loaded.config.dashboard
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(dc.cors_origins),
        allow_credentials=bool(dc.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(routes_portfolio.router)
    app.include_router(routes_health.router)
    app.include_router(routes_controls.router)
    app.include_router(routes_models.router)
    app.include_router(ws.router)

    dist_dir = (REPO_ROOT / "dashboard" / "dist").resolve()
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            rel = full_path.lstrip("/\\")
            if rel:
                candidate = (dist_dir / rel).resolve()
                if candidate.is_relative_to(dist_dir) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app

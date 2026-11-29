"""Thin HTTP routes; startup is independent of request handling."""

import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

from .config import Settings
from .schemas import ErrorOut, FeatureImportance, GroupStats, Health, PredictIn, PredictOut
from .service import BirdService, ServiceUnavailable, UnknownGroup

LOGGER = logging.getLogger("bird_api")


@asynccontextmanager
async def lifespan(app):
    app.state.service = BirdService(Settings.from_env()).load()
    yield


def create_app():
    app = FastAPI(
        title="INBO · GPS наблюдения чаек",
        version="4.0.0",
        lifespan=lifespan,
        description="ЛР4. Классификатор ЛР3, статистика высоты по видам и важности.",
    )

    @app.exception_handler(ServiceUnavailable)
    async def unavailable(request, error):
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(UnknownGroup)
    async def unknown(request, error):
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        start = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            LOGGER.exception("Unhandled request failure")
            response = JSONResponse(
                status_code=500,
                content={"detail": "Внутренняя ошибка сервиса. См. журнал сервера."},
            )
        # Do not log the body or query values. Uvicorn access logging is disabled in README.
        LOGGER.info(
            "%s %s %d %.3fs",
            request.method,
            request.url.path,
            response.status_code,
            perf_counter() - start,
        )
        return response

    @app.get("/health", response_model=Health, summary="Состояние сервиса")
    def health(request: Request):
        return request.app.state.service.health()

    @app.get(
        "/groups/{name}/stats",
        response_model=GroupStats,
        responses={404: {"model": ErrorOut}, 503: {"model": ErrorOut}},
        summary="Высота наблюдений выбранного вида",
    )
    def group_stats(name: str, request: Request):
        return request.app.state.service.group_stats(name)

    @app.get(
        "/features/top",
        response_model=list[FeatureImportance],
        responses={503: {"model": ErrorOut}},
        summary="Важные признаки классификатора",
    )
    def top_features(request: Request, limit: int = Query(default=10, ge=1, le=10)):
        return request.app.state.service.top_features(limit)

    @app.post(
        "/predict",
        response_model=PredictOut,
        responses={503: {"model": ErrorOut}},
        summary="Предсказание вида по восьми исходным полям",
    )
    def predict(item: PredictIn, request: Request):
        return request.app.state.service.predict(item)

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()

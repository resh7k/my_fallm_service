from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.routes import health


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("Запуск приложения")
    print("Инициализация ресурсов")

    try:
        yield
    finally:
        # Shutdown
        print("Освобождение ресурсов")
        print("Завершение приложения")


app = FastAPI(
    title=settings.app_name,
    description="Многопровайдерный LLM-сервис",
    version=settings.app_version,
    debug=settings.debug,
    lifespan=lifespan,
)


@app.get(
    "/",
    tags=["General"],
    summary="Проверка работы сервера",
)
async def root():
    return {"message": "LLM Service is running"}


app.include_router(health.router)

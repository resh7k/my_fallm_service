from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from request_less import LLMClientFactory

from app.config import llm_settings, settings
from app.routes import chat, health


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Инициализация LLM-клиентов")

    async with AsyncExitStack() as stack:
        clients = {}

        # Определяем модель по умолчанию
        provider, model = LLMClientFactory.resolve(
            llm_settings,
            llm_settings.llm_provider,
        )

        default_model = f"{provider}:{model}"

        # Собираем список моделей без дубликатов
        targets = dict.fromkeys([default_model, *settings.available_models])

        # Создаём клиентов
        for target in targets:
            client = LLMClientFactory.create(
                settings=llm_settings,
                target=target,
            )

            clients[target] = await stack.enter_async_context(client)

        # Сохраняем реестр клиентов
        app.state.llm_clients = clients
        app.state.default_model = default_model

        print("Доступные модели:", list(clients))

        yield

    print("Все LLM-клиенты закрыты")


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
app.include_router(health.router)
app.include_router(chat.router)

from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from request_less import BaseLLMClient, LLMClientFactory, LLMSettings

from app.dependencies import get_llm_client
from app.main import lifespan, settings
from app.schemas.chat import ChatRequest


@pytest.fixture
def test_app(monkeypatch):
    clients = {}
    closed = []

    # Тестовая конфигурация
    llm_settings = LLMSettings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_model="model-a",
    )

    monkeypatch.setattr("app.main.llm_settings", llm_settings)

    monkeypatch.setattr(
        settings,
        "available_models",
        ["openrouter:model-a", "groq:model-b"],
    )

    # Имитация создания LLM-клиента
    @asynccontextmanager
    async def fake_client(target):
        client = Mock(spec=BaseLLMClient)
        clients[target] = client

        try:
            yield client
        finally:
            closed.append(target)

    def fake_create(*, settings, target):
        return fake_client(target)

    monkeypatch.setattr(
        LLMClientFactory,
        "create",
        staticmethod(fake_create),
    )

    # Тестовое приложение с нашим lifespan
    app = FastAPI(lifespan=lifespan)

    @app.post("/test-client")
    async def test_client(
        body: ChatRequest,
        client: BaseLLMClient = Depends(get_llm_client),
    ):
        return {"client_id": id(client)}

    return app, clients, closed


def test_client_lifecycle(test_app):
    app, clients, closed = test_app

    with TestClient(app):
        assert len(app.state.llm_clients) == 2

        assert "openrouter:model-a" in clients
        assert "groq:model-b" in clients

        assert app.state.default_model == "openrouter:model-a"

        assert closed == []

    assert sorted(closed) == ["groq:model-b", "openrouter:model-a"]


def test_default_model(test_app):
    app, clients, _ = test_app

    with TestClient(app) as http:
        response = http.post(
            "/test-client",
            json={"messages": [{"role": "user", "content": "Привет!"}]},
        )

        assert response.status_code == 200
        assert response.json()["client_id"] == id(clients["openrouter:model-a"])


def test_explicit_model(test_app):
    app, clients, _ = test_app

    with TestClient(app) as http:
        response = http.post(
            "/test-client",
            json={
                "model": "groq:model-b",
                "messages": [{"role": "user", "content": "Привет!"}],
            },
        )

        assert response.status_code == 200
        assert response.json()["client_id"] == id(clients["groq:model-b"])


def test_client_reuse(test_app):
    app, clients, _ = test_app

    payload = {
        "model": "groq:model-b",
        "messages": [{"role": "user", "content": "Привет!"}],
    }

    with TestClient(app) as http:
        first = http.post("/test-client", json=payload)
        second = http.post("/test-client", json=payload)

        assert first.status_code == 200
        assert second.status_code == 200

        assert first.json()["client_id"] == second.json()["client_id"]
        assert first.json()["client_id"] == id(clients["groq:model-b"])


def test_unknown_model(test_app):
    app, _, _ = test_app

    with TestClient(app) as http:
        response = http.post(
            "/test-client",
            json={
                "model": "unknown:model",
                "messages": [{"role": "user", "content": "Привет!"}],
            },
        )

        assert response.status_code == 404

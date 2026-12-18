from fastapi import HTTPException, Request
from request_less import BaseLLMClient

from app.schemas.chat import ChatRequest


async def get_llm_client(
    request: Request,
    body: ChatRequest,
) -> BaseLLMClient:

    clients = request.app.state.llm_clients

    model = body.model if body.model is not None else request.app.state.default_model

    if model not in clients:
        raise HTTPException(
            status_code=404,
            detail="Model not found",
        )

    return clients[model]

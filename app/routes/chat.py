from fastapi import APIRouter, Depends
from request_less import (
    BaseLLMClient,
    ChatMessage,
    LLMResponse,
)
from request_less import ChatRequest as LLMChatRequest

from app.dependencies import get_llm_client
from app.schemas.chat import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    Usage,
)

router = APIRouter(
    prefix="/v1",
    tags=["Chat"],
)


@router.post(
    "/chat/completions",
    response_model=ChatResponse,
    summary="Генерация ответа языковой модели",
)
async def chat_completions(
    body: ChatRequest,
    client: BaseLLMClient = Depends(get_llm_client),
) -> ChatResponse:

    # Преобразование входящего запроса
    llm_request = build_llm_request(body)

    # Обращение к LLM
    response = await client.chat(llm_request)

    # Преобразование исходящего ответа
    return build_chat_response(response)


def build_llm_request(body: ChatRequest) -> LLMChatRequest:
    return LLMChatRequest(
        messages=tuple(
            ChatMessage(
                role=message.role,
                content=message.content,
            )
            for message in body.messages
        ),
        temperature=body.temperature,
        max_output_tokens=body.max_tokens,
    )


def build_chat_response(response: LLMResponse) -> ChatResponse:
    usage = None

    # Формирование статистики токенов
    if response.usage is not None:
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        total_tokens = None

        if input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

        usage = Usage(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    # Формирование ответа
    return ChatResponse(
        model=response.model,
        choices=[
            Choice(
                index=0,
                message=AssistantMessage(
                    content=response.text,
                ),
                finish_reason=response.finish_reason,
            )
        ],
        usage=usage,
    )

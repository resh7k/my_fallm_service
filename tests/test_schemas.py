import pytest
from app.schemas.error import ErrorDetail, ErrorResponse
from pydantic import ValidationError

from app.schemas.chat import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    Message,
    Usage,
)


def test_valid_message():
    message = Message(role="user", content="Привет!")

    assert message.role == "user"
    assert message.content == "Привет!"


def test_invalid_role():
    with pytest.raises(ValidationError):
        Message(role="admin", content="Привет!")


def test_empty_content():
    with pytest.raises(ValidationError):
        Message(role="user", content="")


def test_blank_content():
    with pytest.raises(ValidationError):
        Message(role="user", content="   ")


def test_chat_request_defaults():
    request = ChatRequest(messages=[Message(role="user", content="Привет!")])

    assert request.model is None
    assert request.temperature == 0.7
    assert request.max_tokens == 256
    assert request.stream is False


def test_empty_messages():
    with pytest.raises(ValidationError):
        ChatRequest(messages=[])


def test_invalid_message_order():
    with pytest.raises(ValidationError):
        ChatRequest(
            messages=[
                Message(role="user", content="Привет!"),
                Message(role="system", content="Ты помощник."),
            ]
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("temperature", -0.1),
        ("temperature", 2.1),
        ("max_tokens", 0),
        ("max_tokens", 4097),
    ],
)
def test_invalid_generation_parameters(field, value):
    with pytest.raises(ValidationError):
        ChatRequest(
            messages=[Message(role="user", content="Привет!")],
            **{field: value},
        )


def test_chat_response():
    response = ChatResponse(
        model="test-model",
        choices=[
            Choice(
                message=AssistantMessage(content="Привет!"),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )

    assert response.id.startswith("chatcmpl-")
    assert response.object == "chat.completion"
    assert response.model == "test-model"
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].message.content == "Привет!"
    assert response.usage.total_tokens == 15


def test_error_response():
    response = ErrorResponse(
        error=ErrorDetail(
            code="INVALID_REQUEST",
            message="Invalid request",
            type="validation_error",
        )
    )

    assert response.error.code == "INVALID_REQUEST"
    assert response.error.type == "validation_error"

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from request_less import LLMSettings


class Settings(BaseSettings):
    # Настройки приложения
    app_name: str = "My FaLLM Service"
    app_version: str = "0.1.0"
    debug: bool = False

    # Настройки сервера
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)

    # Авторизация
    gateway_api_key: SecretStr = SecretStr("")

    # Ограничение запросов
    rate_limit_max: int = Field(default=30, ge=1)
    rate_limit_window: int = Field(default=60, ge=1)

    # Настройки загрузки конфигурации
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
        hide_input_in_errors=True,
    )

    # Доступные модели
    available_models: list[str] = Field(default_factory=list)


settings = Settings()
llm_settings = LLMSettings()

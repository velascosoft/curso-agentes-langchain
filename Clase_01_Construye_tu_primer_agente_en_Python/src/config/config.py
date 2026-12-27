from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Literal

class Config(BaseSettings):
    app_name: str = Field(default="LR Tourist Agent API")
    app_version: str = "1.0.0"
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO", alias="LOG_LEVEL")
    openrouter_api_key: str = Field(alias="OPENROUTER_API_KEY")
    llm_model: str = Field(default="", alias="LLM_MODEL")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
        env_ignore_empty=True
    )

settings = Config()
import json
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PRICING_JSON = json.dumps(
    {
        "Qwen/Qwen2.5-7B-Instruct": {"input_per_1m": 0.0, "output_per_1m": 0.0},
        "BAAI/bge-small-en-v1.5": {"embedding_per_1m": 0.0},
        "cross-encoder/ms-marco-MiniLM-L-6-v2": {"rerank_per_1k": 0.0},
    },
    separators=(",", ":"),
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://solomon:solomon@localhost:5434/solomon"
    hf_token: str | None = None
    llm_base_url: str = "https://router.huggingface.co/v1"
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    ollama_base_url: str = "http://localhost:11434/v1"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = Field(default=512, gt=0)
    chunk_overlap: int = Field(default=64, ge=0)
    rate_limit_rpm: int = Field(default=60, gt=0)
    request_timeout_s: float = Field(default=60.0, gt=0.0)
    otel_exporter: Literal["none", "console"] = "none"
    otel_service_name: str = "solomon-api"
    pricing_json: str = DEFAULT_PRICING_JSON

    @field_validator("hf_token", mode="before")
    @classmethod
    def normalize_blank_token(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("pricing_json")
    @classmethod
    def validate_pricing_json(cls, value: str) -> str:
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("pricing_json must decode to a JSON object")
        return value

    @model_validator(mode="after")
    def validate_chunk_window(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

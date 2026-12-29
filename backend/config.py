from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="PRESERVER_", extra="ignore")

    llama_base_url: str = "http://127.0.0.1:8080"
    llama_model: str = "local"
    context_limit: int = 8192
    reserve_output_tokens: int = 800
    max_steps: int = 6
    turn_timeout_s: float = 60.0
    default_tool_timeout_s: float = 5.0
    db_path: str = "data/preserver.db"
    trace_dir: str = "traces"
    knowledge_dir: str = "knowledge"
    character_path: str = "characters/presever.md"
    temperature: float = 0.6
    max_tokens_per_turn: int = 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()

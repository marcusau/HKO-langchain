"""Load settings from config.toml, instructions from system_prompt.txt and secrets from .env.

Other modules import `settings` from here instead of reading files or os.environ.
Everything is validated at import, so a bad value fails at startup, not mid-run.
"""

import os
import tomllib
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr

CONFIG_PATH = Path(__file__).with_name("config.toml")


class _Section(BaseModel):
    # extra="forbid" turns a typo in config.toml into an error instead of a silent default.
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMSettings(_Section):
    base_url: str
    model: str
    temperature: float = Field(ge=0, le=2)
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0)


class AgentSettings(_Section):
    keep_turns: int = Field(ge=1)
    max_model_calls: int = Field(ge=1)   # 新增
    system_prompt: str = Field(min_length=1)


class HKOSettings(_Section):
    weather_url: str
    timeout_seconds: float = Field(gt=0)
    rhrread_cache_ttl_seconds: int = Field(ge=0)
    default_lang: Literal["en", "tc", "sc"]

class ServerSettings(_Section):
    max_message_chars: int = Field(ge=1)

class LoggingSettings(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class LangSmithSettings(_Section):
    tracing: bool


class Settings(_Section):
    llm: LLMSettings
    agent: AgentSettings
    hko: HKOSettings
    server: ServerSettings
    logging: LoggingSettings
    langsmith: LangSmithSettings
    # Secrets come only from .env. SecretStr shows "**********" if printed.
    openrouter_api_key: SecretStr
    tavily_api_key: SecretStr | None = None


def load_settings(path: Path = CONFIG_PATH) -> Settings:
    load_dotenv(override=True)
    with path.open("rb") as file:
        data = tomllib.load(file)

    prompt_path = path.with_name("system_prompt.txt")
    data["agent"]["system_prompt"] = prompt_path.read_text(encoding="utf-8").strip()

    settings = Settings(
        **data,
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY"),
        tavily_api_key=os.environ.get("TAVILY_API_KEY"),
    )

    # Must run after load_dotenv, because override=True would reset it from .env.
    tracing = str(settings.langsmith.tracing).lower()
    os.environ["LANGSMITH_TRACING"] = tracing
    os.environ["LANGSMITH_TRACING_V2"] = tracing
    return settings

settings = load_settings()

if __name__ == "__main__":
    print(settings)

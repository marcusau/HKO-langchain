"""The one place that reads settings: non-secret values from config.toml, secrets from .env.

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


class AgentSettings(_Section):
    keep_turns: int = Field(ge=1)
    system_prompt: str


class HKOSettings(_Section):
    weather_url: str
    timeout_seconds: float = Field(gt=0)
    default_lang: Literal["en", "tc", "sc"]


class LangSmithSettings(_Section):
    tracing: bool


class Settings(_Section):
    llm: LLMSettings
    agent: AgentSettings
    hko: HKOSettings
    langsmith: LangSmithSettings
    # Secrets come only from .env. SecretStr shows "**********" if printed.
    openrouter_api_key: SecretStr
    tavily_api_key: SecretStr | None = None


def load_settings(path: Path = CONFIG_PATH) -> Settings:
    load_dotenv(override=True)
    with path.open("rb") as file:
        data = tomllib.load(file)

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
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

from agent_middleware import hong_kong_prompt, keep_recent, log_model_call
from config import settings
from hko_tools import get_available_stations, get_hk_weather

TOOLS = [get_hk_weather, get_available_stations]


def build_model():
    """Create the OpenRouter chat model from config.toml and .env."""
    return init_chat_model(
        settings.llm.model,  # OpenRouter's model slug
        model_provider="openai",  # use the OpenAI-compatible client
        base_url=settings.llm.base_url,
        api_key=settings.openrouter_api_key.get_secret_value(),
        temperature=settings.llm.temperature,
        # Without an explicit timeout the client waits forever, so retries never start.
        timeout=settings.llm.timeout_seconds,
        max_retries=settings.llm.max_retries,
        stream_usage=True,
    )


def build_agent(model=None, checkpointer=None):
    """Create the weather agent. Tests can pass a fake model."""
    if model is None:
        model = build_model()
    if checkpointer is None:
        checkpointer = InMemorySaver()

    return create_agent(
        model,
        tools=TOOLS,
        # Order matters, outermost first; log_model_call is last so it counts trimmed messages.
        middleware=[
            ModelCallLimitMiddleware(
                run_limit=settings.agent.max_model_calls,
                exit_behavior="error",
            ),
            hong_kong_prompt,
            keep_recent,
            log_model_call,
        ],
        checkpointer=checkpointer,
    )

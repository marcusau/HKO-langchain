"""LangChain middleware for the weather agent."""

from datetime import datetime
from zoneinfo import ZoneInfo

import structlog
from langchain.agents.middleware import (
    ModelRequest,
    dynamic_prompt,
    wrap_model_call,
)

from config import settings
from logging_config import Timer

HONG_KONG = ZoneInfo("Asia/Hong_Kong")


@dynamic_prompt
def hong_kong_prompt(request: ModelRequest) -> str:
    """Refresh the Hong Kong date before each model call."""
    today = datetime.now(HONG_KONG)
    return (
        f"{settings.agent.system_prompt}\n"
        f"Today in Hong Kong is {today:%Y-%m-%d (%A)}. "
        "Use this date to interpret relative dates in weather questions."
    )


@wrap_model_call
async def keep_recent(request, handler):
    # Keep the last `keep_turns` turns (default: previous + current). Cut by turns,
    # not by message count, because a turn that uses tools has a variable number of messages.
    keep_turns = settings.agent.keep_turns
    turn_starts = [i for i, m in enumerate(request.messages) if m.type == "human"]
    start = turn_starts[-keep_turns] if len(turn_starts) >= keep_turns else 0
    return await handler(request.override(messages=request.messages[start:]))


@wrap_model_call
async def log_model_call(request: ModelRequest, handler):
    """Log each model call after trimming the conversation history."""
    logger = structlog.get_logger()
    logger.info("model_call_started", message_count=len(request.messages))
    timer = Timer()
    try:
        response = await handler(request)
    except Exception as error:
        logger.error(
            "model_call_failed",
            error_type=type(error).__name__,
            duration_ms=timer.elapsed_ms(),
        )
        raise
    message = response.result[-1]
    usage = message.usage_metadata or {}
    logger.info(
        "model_call_completed",
        tool_calls=[call["name"] for call in message.tool_calls],
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
        duration_ms=timer.elapsed_ms(),
    )
    return response

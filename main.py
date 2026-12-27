from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

import structlog
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelRequest,
    dynamic_prompt,
    wrap_model_call,
)
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from structlog.contextvars import bound_contextvars

from config import settings
from hko_tools import get_available_stations, get_hk_weather
from logging_config import Timer, configure_logging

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
def keep_recent(request, handler):
    # Keep the last `keep_turns` turns (default: previous + current). Cut by turns,
    # not by message count, because a turn that uses tools has a variable number of messages.
    keep_turns = settings.agent.keep_turns
    turn_starts = [i for i, m in enumerate(request.messages) if m.type == "human"]
    start = turn_starts[-keep_turns] if len(turn_starts) >= keep_turns else 0
    return handler(request.override(messages=request.messages[start:]))


@wrap_model_call
def log_model_call(request: ModelRequest, handler):
    """Log each model call after trimming the conversation history."""
    logger = structlog.get_logger()
    logger.info("model_call_started", message_count=len(request.messages))
    timer = Timer()
    try:
        response = handler(request)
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
    

chat_llm = init_chat_model(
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

tools = [get_hk_weather, get_available_stations]
agent = create_agent(
    chat_llm,
    tools=tools,
    middleware=[ModelCallLimitMiddleware( run_limit=settings.agent.max_model_calls, exit_behavior="error",),
                hong_kong_prompt, 
                keep_recent, 
                log_model_call],
    checkpointer=InMemorySaver(),
)


def main() -> None:
    configure_logging()
    logger = structlog.get_logger()
    logger.info(
        "agent_initialized",
        model=settings.llm.model,
        tools=[tool.name for tool in tools],
    )

    thread_id = "abc123"  # 新增：之後改成動態
    config = {"configurable": {"thread_id": thread_id}}  # 改用變數
    # question = "沙田而家幾多度？有冇落雨？"

    # result = agent.invoke(
    #     {"messages": [{"role": "user", "content": question}]},
    #     config
    # )

    # #print(result["messages"][-1].content)
    # for msg in result["messages"]:
    #     msg.pretty_print()
    question = input("請輸入你的問題：")

    with bound_contextvars(thread_id=thread_id, request_id=str(uuid4())):  # 新增
        logger.info("question_received", question_length=len(question))

        logger.info("agent_stream_started")
        timer = Timer()
        first_text_ms = None
        try:
            for token, metadata in agent.stream(
                {"messages": [{"role": "user", "content": question}]},
                config=config,
                stream_mode="messages",
            ):
                if metadata.get("langgraph_node") == "model" and token.text:
                    if first_text_ms is None:
                        first_text_ms = timer.elapsed_ms()
                    print(token.text, end="", flush=True)
        except Exception as error:
            print(flush=True)
            logger.error(
                "agent_stream_failed",
                error_type=type(error).__name__,
                duration_ms=timer.elapsed_ms(),
                first_text_ms=first_text_ms,
            )
            raise

        print(flush=True)
        logger.info(
            "agent_stream_completed",
            duration_ms=timer.elapsed_ms(),
            first_text_ms=first_text_ms,
        )


if __name__ == "__main__":
    main()

from uuid import uuid4

import structlog
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from structlog.contextvars import bound_contextvars

from agent_middleware import hong_kong_prompt, keep_recent, log_model_call
from config import settings
from hko_tools import get_available_stations, get_hk_weather
from logging_config import Timer, configure_logging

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

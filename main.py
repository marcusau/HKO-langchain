from uuid import uuid4

import structlog
from structlog.contextvars import bound_contextvars

from agent_factory import TOOLS, build_agent
from config import settings
from logging_config import Timer, configure_logging


def main() -> None:
    configure_logging()
    logger = structlog.get_logger()
    agent = build_agent()  # 新增
    logger.info(
        "agent_initialized",
        model=settings.llm.model,
        tools=[tool.name for tool in TOOLS],
    )

    thread_id = "abc123"  # 新增：之後改成動態
    config = {"configurable": {"thread_id": thread_id}}  # 改用變數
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

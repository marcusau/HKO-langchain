import asyncio
from uuid import uuid4

import structlog
from structlog.contextvars import bound_contextvars

from agent_factory import TOOLS, build_agent
from chat_service import chat_stream
from config import settings
from logging_config import configure_logging


async def main() -> None:
    configure_logging()
    logger = structlog.get_logger()
    agent = build_agent()  # 新增
    logger.info(
        "agent_initialized",
        model=settings.llm.model,
        tools=[tool.name for tool in TOOLS],
    )

    thread_id = str(uuid4())
    
    question = input("請輸入你的問題：")

    with bound_contextvars(thread_id=thread_id, request_id=str(uuid4())):  # 新增
        try:
            async for event in chat_stream(agent, question, thread_id):
                if event.type == "token":
                    print(event.data["text"], end="", flush=True)
        finally:
            # End the answer line even when the stream fails halfway.
            print(flush=True)


if __name__ == "__main__":
    asyncio.run(main())

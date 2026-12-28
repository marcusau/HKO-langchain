from collections.abc import AsyncIterator
from dataclasses import dataclass

import structlog

from logging_config import Timer


@dataclass(frozen=True)
class ChatEvent:
    """One piece of a streamed answer, free of LangChain types."""

    type: str  # "token" or "status"
    data: dict[str, str]


async def chat_stream(agent, message: str, thread_id: str) -> AsyncIterator[ChatEvent]:
    """Yield answer text and tool status for one question."""
    logger = structlog.get_logger()
    logger.info("chat_started", question_length=len(message))
    timer = Timer()
    first_text_ms = None
    try:
        async for chunk, metadata in agent.astream(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
            stream_mode="messages",
        ):
            # Tool results are streamed too; without this the raw HKO data joins the answer.
            if metadata.get("langgraph_node") != "model":
                continue

            # A tool call arrives in pieces and only the first one carries the name.
            for call in getattr(chunk, "tool_call_chunks", []):
                if call["name"]:
                    yield ChatEvent("status", {"tool": call["name"]})

            if chunk.text:
                if first_text_ms is None:
                    first_text_ms = timer.elapsed_ms()
                yield ChatEvent("token", {"text": chunk.text})
    except Exception as error:
        logger.error(
            "chat_failed",
            error_type=type(error).__name__,
            duration_ms=timer.elapsed_ms(),
            first_text_ms=first_text_ms,
        )
        raise

    logger.info(
        "chat_completed",
        duration_ms=timer.elapsed_ms(),
        first_text_ms=first_text_ms,
    )


async def chat(agent, message: str, thread_id: str) -> str:
    """Return the complete answer for one question."""
    logger = structlog.get_logger()
    logger.info("chat_started", question_length=len(message))
    timer = Timer()
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as error:
        logger.error(
            "chat_failed",
            error_type=type(error).__name__,
            duration_ms=timer.elapsed_ms(),
        )
        raise

    logger.info("chat_completed", duration_ms=timer.elapsed_ms())
    # The result holds the whole conversation; the last message is the final answer.
    return str(result["messages"][-1].text)
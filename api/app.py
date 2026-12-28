from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from structlog.contextvars import bound_contextvars

from agent_factory import TOOLS, build_agent
from api.schemas import ChatRequest, ChatResponse
from chat_service import chat
from config import settings
from logging_config import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]: 
    """Build one agent at startup; its checkpointer holds every conversation."""
    configure_logging()
    app.state.agent = build_agent()
    structlog.get_logger().info(
        "agent_initialized",
        model=settings.llm.model,
        tools=[tool.name for tool in TOOLS],
    )
    yield
    
app = FastAPI(title="HKO Weather Assistant", lifespan=lifespan)

@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the server is running."""
    return {"status": "ok"}


@app.post("/api/chat")
async def post_chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Answer one question and return the whole answer at once."""
    thread_id = body.thread_id or uuid4()
    request_id = str(uuid4())

    with bound_contextvars(thread_id=str(thread_id), request_id=request_id):
        answer = await chat(request.app.state.agent, body.message, str(thread_id))

    return ChatResponse(thread_id=thread_id, answer=answer, request_id=request_id)
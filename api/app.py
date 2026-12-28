from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from agent_factory import TOOLS, build_agent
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
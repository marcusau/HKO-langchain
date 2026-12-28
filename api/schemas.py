from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from config import settings


class ChatRequest(BaseModel):
    # Strip first, so a message of only spaces counts as empty.
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=settings.server.max_message_chars)
    # None starts a new conversation.
    thread_id: UUID | None = None
    
class ChatResponse(BaseModel):
    thread_id: UUID
    answer: str
    request_id: str
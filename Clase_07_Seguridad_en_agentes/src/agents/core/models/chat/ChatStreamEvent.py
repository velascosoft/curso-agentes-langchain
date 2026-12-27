from typing import Any, Literal
from pydantic import BaseModel
from termcolor import colored
from lib import logger

StreamContent = str | list[str | dict[str, Any]]

class ChatStreamEvent(BaseModel):
    event: str

    def to_sse(self) -> str:
        return (
            f"event: {self.event}\n"
            f"data: {self.model_dump_json(exclude={'event'})}\n\n"
        )


class ChatSessionEvent(ChatStreamEvent):
    event: Literal["session"]
    session_id: str | None


class ChatTokenEvent(ChatStreamEvent):
    event: Literal["token"]
    content: StreamContent


class ChatToolCallEvent(ChatStreamEvent):
    event: Literal["tool_call"]
    step: str
    id: str | None
    name: str | None
    args: dict[str, Any] | None


class ChatToolResultEvent(ChatStreamEvent):
    event: Literal["tool_result"]
    step: str
    id: str | None
    name: str | None
    content: StreamContent | None


class ChatDoneEvent(ChatStreamEvent):
    event: Literal["done"]
    session_id: str | None


class ChatErrorEvent(ChatStreamEvent):
    event: Literal["error"]
    message: str
    
    
def make_sse(event: ChatStreamEvent) -> str:
    data = event.model_dump(exclude={"event"})
    color_msg_type = colored("SSE", 'cyan')
    log_detail = f"{color_msg_type} | Event: {event.event} | Content: {data}"

    logger.debug(log_detail)

    return event.to_sse()
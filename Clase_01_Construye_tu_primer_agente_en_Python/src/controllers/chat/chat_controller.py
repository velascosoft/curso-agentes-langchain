from http import HTTPStatus
from uuid import uuid4

from fastapi import HTTPException
from fastapi.requests import Request
from fastapi.responses import StreamingResponse
from langchain.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from termcolor import colored

from lib import logger
from middlewares import rate_limiter
from controllers import BaseHttpController
from .requests import ChatRequest
from agents.tourist_agent import agent as TouristAgent
from agents.core.models import (
    ChatDoneEvent,
    ChatErrorEvent,
    ChatSessionEvent,
    ChatTokenEvent,
    ChatToolCallEvent,
    ChatToolResultEvent,
    make_sse,
)


class ChatController(BaseHttpController):

    _COLORS = {
        "HumanMessage": "cyan",
        "AIMessage": "green",
        "AIMessageChunk": "green",
        "ToolMessage": "yellow",
    }

    def register_routes(self):
        self.router.add_api_route(
            path="/stream",
            endpoint=rate_limiter.apply_limit(time="10/minute", endpoint=self.stream),
            methods=["POST"]
        )

    async def stream(
        self,
        request: Request,
        data: ChatRequest,
    ) -> StreamingResponse:
        """
        Streaming endpoint that returns chunks as Server-Sent Events (SSE).
        """
        if not data.query or not data.query.strip():
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail="query must not be empty"
            )

        thread_id = data.session_id or str(uuid4())

        return StreamingResponse(
            content=self._stream_events(thread_id, data.query.strip()),
            status_code=HTTPStatus.OK,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )

    async def _stream_events(self, thread_id: str, content: str):
        try:
            
            yield make_sse(
                ChatSessionEvent(event="session", session_id=thread_id)
            )

            async for mode, data in TouristAgent.astream(
                {"messages": [HumanMessage(content=content)]},
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    msg, _ = data
                    msg_type = type(msg).__name__
                    color_msg_type = colored(msg_type, self._COLORS.get(msg_type, "white"))
                    log_detail = f"{color_msg_type} | ID: {getattr(msg, 'id', 'None')}"

                    if isinstance(msg, AIMessageChunk) and msg.content:
                        log_detail += f" | Output: {msg.content}"
                        if msg.tool_calls:
                            log_detail += f" | Tool Calls: {msg.tool_calls}"
                        if msg.invalid_tool_calls:
                            log_detail += f" | Invalid Tool Calls: {msg.invalid_tool_calls}"
                        log_detail += f" | Usage: {msg.usage_metadata}"
                        logger.debug(log_detail)

                        yield make_sse(
                            ChatTokenEvent(event="token", content=msg.content)
                        )

                elif mode == "updates":
                    for step, step_data in data.items():
                        messages = (
                            step_data.get("messages", [])
                            if isinstance(step_data, dict)
                            else getattr(step_data, "messages", [])
                        )

                        for msg in messages:
                            msg_type = type(msg).__name__
                            color_msg_type = colored(msg_type, self._COLORS.get(msg_type, "white"))
                            log_detail = f"{color_msg_type} | ID: {getattr(msg, 'id', 'None')}"

                            if isinstance(msg, AIMessage):
                                log_detail += f" | Output: {msg.content}"
                                if msg.tool_calls:
                                    log_detail += f" | Tool Calls: {msg.tool_calls}"
                                if msg.invalid_tool_calls:
                                    log_detail += f" | Invalid Tool Calls: {msg.invalid_tool_calls}"
                                log_detail += f" | Usage: {msg.usage_metadata}"
                                logger.debug(log_detail)

                                for tool_call in getattr(msg, "tool_calls", []):
                                    if isinstance(tool_call, dict):
                                        tool_id = tool_call.get("id")
                                        tool_name = tool_call.get("name")
                                        tool_args = tool_call.get("args")
                                    else:
                                        tool_id = getattr(tool_call, "id", None)
                                        tool_name = getattr(tool_call, "name", None)
                                        tool_args = getattr(tool_call, "args", None)

                                    yield make_sse(
                                        ChatToolCallEvent(
                                            event="tool_call",
                                            step=step,
                                            id=tool_id,
                                            name=tool_name,
                                            args=tool_args,
                                        )
                                    )

                            elif isinstance(msg, ToolMessage):
                                log_detail += f" | Tool Name: {msg.name}"
                                log_detail += f" | Tool Call ID: {msg.tool_call_id}"
                                log_detail += f" | Status: {msg.status}"
                                log_detail += f" | Tool Output: {msg.content}"
                                logger.debug(log_detail)

                                yield make_sse(
                                    ChatToolResultEvent(
                                        event="tool_result",
                                        step=step,
                                        id=getattr(msg, "tool_call_id", None),
                                        name=getattr(msg, "name", None),
                                        content=getattr(msg, "content", None),
                                    )
                                )

            yield make_sse(
                ChatDoneEvent(event="done", session_id=thread_id)
            )

        except Exception as e:
            logger.exception("Error while streaming agent response", exc_info=True)
            yield make_sse(
                ChatErrorEvent(event="error", message=str(e))
            )

chat_router = ChatController().router

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from typing import Callable, List, Optional, Tuple

from autogen_core import CancellationToken, MessageContext, TopicId
from autogen_core.models import (
    AssistantMessage,
    LLMMessage,
    UserMessage,
)
from omegaconf import DictConfig

from autoadapt.agents.messages import (
    BroadcastMessage,
    RequestReplyMessage,
    ResetMessage,
    UserContent,
)

from autoadapt.utils.misc import message_content_to_str
from autoadapt.agents.base_agent import BaseAgent


class BaseWorker(BaseAgent):
    """Base agent that handles the MagenticOne worker behavior protocol."""

    def __init__(
        self,
        cfg: DictConfig,
        description: str,
        handle_messages_concurrently: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            cfg,
            description,
            handle_messages_concurrently=handle_messages_concurrently,
            **kwargs,
        )
        self._chat_history: List[LLMMessage] = []

    async def _handle_broadcast(self, message: BroadcastMessage, ctx: MessageContext) -> None:
        assert isinstance(message.content, UserMessage)
        self._chat_history.append(message.content)

    async def _handle_reset(self, message: ResetMessage, ctx: MessageContext) -> None:
        """Handle a reset message."""
        await self._reset(ctx.cancellation_token)

    async def _handle_request_reply(self, message: RequestReplyMessage, ctx: MessageContext) -> None:
        """Respond to a reply request."""

        request_halt, response = await self._generate_reply(ctx.cancellation_token)

        assistant_message = AssistantMessage(content=message_content_to_str(response), source=self.metadata["type"])
        self._chat_history.append(assistant_message)

        # send the response to the UI
        # avoid the UI event handler if the message is from the user since it is already handled
        if self.ui_event_handler and self.metadata["type"] != "UserProxy":
            self.ui_event_handler(response, source=self.metadata["type"], type="agent")

        user_message = UserMessage(content=response, source=self.metadata["type"])
        topic_id = TopicId("default", self.id.key)
        await self.publish_message(
            BroadcastMessage(content=user_message, request_halt=request_halt),
            topic_id=topic_id,
            cancellation_token=ctx.cancellation_token,
        )

    async def _generate_reply(self, cancellation_token: CancellationToken) -> Tuple[bool, UserContent]:
        """Returns (request_halt, response_message)"""
        raise NotImplementedError()

    async def _reset(self, cancellation_token: CancellationToken) -> None:
        self._chat_history = []

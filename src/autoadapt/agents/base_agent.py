# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import asyncio
import logging
import traceback
from typing import Any, Callable, Optional

from autogen_core import EVENT_LOGGER_NAME, MessageContext, RoutedAgent, message_handler
from omegaconf import DictConfig

from autoadapt.agents.messages import (
    AgentEvent,
    BroadcastMessage,
    DeactivateMessage,
    MagenticOneMessages,
    RequestReplyMessage,
    ResetMessage,
)
from autoadapt.memory.shared_memory import SharedMemory


class BaseAgent(RoutedAgent):
    """An agent that optionally ensures messages are handled non-concurrently in the order they arrive."""

    def __init__(
        self,
        cfg: DictConfig,
        description: str,
        ui_event_handler: Optional[Callable] = None,
        handle_messages_concurrently: bool = False,
        shared_memory: SharedMemory = None,
    ) -> None:
        super().__init__(description)
        self.cfg = cfg
        self._handle_messages_concurrently = handle_messages_concurrently
        self._enabled = True
        # self.logger = logging.getLogger(EVENT_LOGGER_NAME + f".{self.id.key}.agent")
        self.logger = logging.getLogger(EVENT_LOGGER_NAME)
        self.ui_event_handler = ui_event_handler
        self.shared_memory = shared_memory

        if not self._handle_messages_concurrently:
            # TODO: make it possible to stop
            self._message_queue = asyncio.Queue[tuple[MagenticOneMessages, MessageContext, asyncio.Future[Any]]]()
            self._processing_task = asyncio.create_task(self._process())

    def get_agent_name(self) -> str:
        """Get the name of the agent."""
        return self.__class__.__name__

    async def _process(self) -> None:
        while True:
            message, ctx, future = await self._message_queue.get()
            if ctx.cancellation_token.is_cancelled():
                # TODO: Do we need to resolve the future here?
                print(f"Message processing cancelled: {message}")
                future.cancel()
                continue

            try:
                if isinstance(message, RequestReplyMessage):
                    await self._handle_request_reply(message, ctx)
                elif isinstance(message, BroadcastMessage):
                    await self._handle_broadcast(message, ctx)
                elif isinstance(message, ResetMessage):
                    await self._handle_reset(message, ctx)
                elif isinstance(message, DeactivateMessage):
                    await self._handle_deactivate(message, ctx)
                else:
                    raise ValueError("Unknown message type.")
                future.set_result(None)
            except asyncio.CancelledError:
                future.cancel()
            except Exception as e:

                self.logger.error(f"Error generating reply: {e}")

                # Log the exception to the UI
                self.ui_event_handler(
                    f"{traceback.format_exc()}",
                    source="Exception",
                    type="error",
                    message_content=f"⚠️ AutoAdapt encountered the following exception and has been terminated.",
                )
                future.set_exception(e)

    @message_handler
    async def handle_incoming_message(
        self,
        message: BroadcastMessage | ResetMessage | DeactivateMessage | RequestReplyMessage,
        ctx: MessageContext,
    ) -> None:
        if not self._enabled:
            return

        if self._handle_messages_concurrently:
            if isinstance(message, RequestReplyMessage):
                await self._handle_request_reply(message, ctx)
            elif isinstance(message, BroadcastMessage):
                await self._handle_broadcast(message, ctx)
            elif isinstance(message, ResetMessage):
                await self._handle_reset(message, ctx)
            elif isinstance(message, DeactivateMessage):
                await self._handle_deactivate(message, ctx)
        else:
            future = asyncio.Future[Any]()
            await self._message_queue.put((message, ctx, future))
            await future

    async def _handle_broadcast(self, message: BroadcastMessage, ctx: MessageContext) -> None:
        raise NotImplementedError()

    async def _handle_reset(self, message: ResetMessage, ctx: MessageContext) -> None:
        raise NotImplementedError()

    async def _handle_request_reply(self, message: RequestReplyMessage, ctx: MessageContext) -> None:
        raise NotImplementedError()

    async def _handle_deactivate(self, message: DeactivateMessage, ctx: MessageContext) -> None:
        """Handle a deactivate message."""
        self._enabled = False
        self.logger.info(
            AgentEvent(
                f"{self.metadata['type']} (deactivated)",
                "",
            )
        )

    async def on_unhandled_message(self, message: Any, ctx: MessageContext) -> None:
        """Drop the message, with a log."""
        # self.logger.info(
        #     AgentEvent(
        #         f"{self.metadata['type']} (unhandled message)",
        #         f"Unhandled message type: {type(message)}",
        #     )
        # )
        pass

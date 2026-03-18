# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import json
import logging
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, List

from autogen_core.logging import LLMCallEvent

from autoadapt.agents.messages import (
    AgentEvent,
    LogEvent,
    OrchestrationEvent,
    WebSurferEvent,
)

# log event handler
class LogHandler(logging.FileHandler):
    def __init__(self, filename: str = "log.jsonl") -> None:
        super().__init__(filename)
        self.logs_list: List[Dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ts = datetime.fromtimestamp(record.created).isoformat()
            if isinstance(record.msg, OrchestrationEvent):
                console_message = (
                    f"\n{'-'*75} \n"
                    f"\033[91m[{ts}] {record.msg.source}:\033[0m\n"
                    f"\n{record.msg.message}"
                )
                print(console_message, flush=True)
                record.msg = json.dumps(
                    {
                        "timestamp": ts,
                        "source": record.msg.source,
                        "message": record.msg.message,
                        "type": "OrchestrationEvent",
                    }
                )
                self.logs_list.append(json.loads(record.msg))
                super().emit(record)
            elif isinstance(record.msg, AgentEvent):
                console_message = (
                    f"\n{'-'*75} \n"
                    f"\033[91m[{ts}] {record.msg.source}:\033[0m\n"
                    f"\n{record.msg.message}"
                )
                print(console_message, flush=True)
                record.msg = json.dumps(
                    {
                        "timestamp": ts,
                        "source": record.msg.source,
                        "message": record.msg.message,
                        "type": "AgentEvent",
                    }
                )
                self.logs_list.append(json.loads(record.msg))
                super().emit(record)
            elif isinstance(record.msg, WebSurferEvent):
                console_message = (
                    f"\033[96m[{ts}] {record.msg.source}: {record.msg.message}\033[0m"
                )
                print(console_message, flush=True)
                payload: Dict[str, Any] = {
                    "timestamp": ts,
                    "type": "WebSurferEvent",
                }
                payload.update(asdict(record.msg))
                record.msg = json.dumps(payload)
                self.logs_list.append(json.loads(record.msg))
                super().emit(record)
            elif isinstance(record.msg, LLMCallEvent):

                record.msg = json.dumps(
                    {
                        "timestamp": ts,
                        "prompt_tokens": record.msg.prompt_tokens,
                        "completion_tokens": record.msg.completion_tokens,
                        "type": "LLMCallEvent",
                    }
                )
                self.logs_list.append(json.loads(record.msg))
                super().emit(record)
            elif isinstance(record.msg, LogEvent):
                console_message = f"[{ts}] {record.msg.message}\n"
                print(console_message, flush=True)
                record.msg = json.dumps(
                    {
                        "timestamp": ts,
                        "message": record.msg.message,
                        "type": "LogRecord",
                    }
                )
                self.logs_list.append(json.loads(record.msg))
                super().emit(record)
        except Exception:
            self.handleError(record)

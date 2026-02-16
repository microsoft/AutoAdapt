# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from pathlib import Path
from typing import Any, List, Union

from autogen_core.models import (
    LLMMessage,
)
from pydantic import BaseModel


class TaskStart(BaseModel):
    message: str


class UserTask(BaseModel):
    context: List[LLMMessage]


class AgentResponse(BaseModel):
    reply_to_topic_type: str
    context: List[LLMMessage]


class PlanRequest(BaseModel):
    workflow_file: Union[str, Path]
    user_message: str


class PlanResult(BaseModel):
    user_message: str


class FinalResult(BaseModel):
    result: Any

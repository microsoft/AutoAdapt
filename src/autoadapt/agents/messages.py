# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from ast import Str
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from autogen_core import FunctionCall, Image
from autogen_core.models import FunctionExecutionResult, LLMMessage
from pydantic import BaseModel, Field

# Convenience type
UserContent = Union[str, List[Union[str, Image]]]
AssistantContent = Union[str, List[FunctionCall]]
FunctionExecutionContent = List[FunctionExecutionResult]
SystemContent = str



# used by all agents to send messages
class BroadcastMessage(BaseModel):
    content: LLMMessage
    request_halt: bool = False

# used by orchestrator to obtain a response from an agent
@dataclass
class RequestReplyMessage:
    pass


# used by orchestrator to reset an agent
@dataclass
class ResetMessage:
    pass


# used by orchestrator to deactivate an agent
@dataclass
class DeactivateMessage:
    pass


@dataclass
class SelectionRequest:
    """Select message is used to select next nodes"""

    description: str
    candidates: List[str]
    selection_type: str  #
    min_choices: int | None = None


@dataclass
class ParameterRequest:
    """Parameter request used to select next set of parameters"""

    user_task: str
    base_llm: List[str]
    configs_selected_sofar: Dict[str, Any]
    cur_node_parameter_defaults: Dict[str, Any]
    model_card_options: List[Dict[str, Any]]

@dataclass
class ParameterRangeRequest:
    """Parameter range request used to select next ranges for parameters"""

    user_task: str
    dataset_statistics: Dict[str, Any]
    base_llm: List[str]
    configs_selected_sofar: Dict[str, Any]
    cur_node_parameter_defaults: Dict[str, Any]
    model_card_options: List[Dict[str, Any]]

@dataclass
class DirectParameterRequest:
    """Direct parameter request used to select exact parameter values (no ranges)"""

    user_task: str
    dataset_statistics: Dict[str, Any]
    base_llm: str
    configs_selected_sofar: Dict[str, Any]
    cur_node_parameter_defaults: Dict[str, Any]
    model_card_options: List[Dict[str, Any]]

# result classes


class FinalAnswer(BaseModel):
    """Base class for node answer"""

    pass


class SelectionAnswer(FinalAnswer):
    """Final answer for selection tasks"""

    justification: str = Field(
        description="Justification for the selection, explaining why the selected nodes are appropriate for the task."
    )
    next_nodes: List[str] = Field(
        description="The list of next node IDs, ensuring that only candidate nodes are included."
    )


class ParameterAnswer(FinalAnswer):
    """Final answer for parameter recommendation tasks"""

    justification: str = Field(
        description="Justification for the parameter recommendation, explaining why the selected parameters are appropriate for the task."
    )
    parameters: Optional[Dict[str, Any]] = Field(
        description="A dictionary of all the parameter keys and their values."
    )


class ParameterRangeAnswer(FinalAnswer):
    """Final answer for parameter recommendation tasks"""

    justification: str = Field(
        description="Justification for the parameter recommendation, explaining why the selected parameters are appropriate for the task."
    )
    parameter_range: str = Field(
        description="A JSON object specifying each parameter key and its value range recommended by the agent. The range can be expressed as a list, interval, or categorical options, depending on the parameter type."
    )


class DirectParameterAnswer(FinalAnswer):
    """Final answer for direct parameter value tasks (not ranges)"""

    justification: str = Field(
        description="Justification for the parameter recommendation, explaining why the selected parameter values are appropriate for the task."
    )
    parameters: str = Field(
        description="A JSON object specifying each parameter key and its recommended single value."
    )


# log events
@dataclass
class LogEvent:
    message: str


# orchestrator events
@dataclass
class OrchestrationEvent:
    source: str
    message: str


MagenticOneMessages = RequestReplyMessage | BroadcastMessage | ResetMessage | DeactivateMessage


@dataclass
class AgentEvent:
    source: str
    message: str


# used by the web surfer agent
@dataclass
class WebSurferEvent:
    source: str
    message: str
    url: str
    action: str | None = None
    arguments: Dict[str, Any] | None = None

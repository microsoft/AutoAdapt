# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from pydantic import BaseModel, Field
import requests
from bs4 import BeautifulSoup

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

import logging
from typing import Dict, List, Optional, Tuple, Any

import json
import tqdm

from langchain_text_splitters import RecursiveCharacterTextSplitter

import numpy as np

from autogen_core import CancellationToken, default_subscription
from autogen_core.models import SystemMessage
from omegaconf import DictConfig

from autoadapt.agents.base_worker import BaseWorker
from autoadapt.utils import llm
from autoadapt.agents.messages import DirectParameterAnswer, FinalAnswer, ParameterAnswer, ParameterRangeAnswer, SelectionAnswer, UserContent

from autoadapt.utils.llm import ChatCompletionModel

AGGREGATOR_AGENT_PROMPT = """
### Proposals from the Solver Agents
{proposals}

### Critiques from the Critique Agents
{critiques}

### Valid Candidates
{valid_candidates}

### Instructions for Aggregator Agent
You are an expert agent with deep domain knowledge in machine learning training pipelines. Your role is to aggregate the proposals from solver agents using your own reasoning capabilities. No external or retrieved knowledge is provided.
Always prioritize preferences or constraints specified by the data agent or user above all other considerations.

IMPORTANT: You MUST only select from the valid candidates listed above. Do not return any names that are not in the valid candidates list.

Provide a concise and structured response that includes:
1. Justification for the recommended approach based on logical reasoning and synthesis of the given proposals.
2. A final recommendation with key configuration or design suggestions aligned with user or data agent preferences.
"""

@default_subscription
class AggregatorAgent(BaseWorker):
    """Aggregator Agent"""

    DEFAULT_DESCRIPTION = "Aggregator agent to provide knowledge and recommendation based on the LLM reasoning. This agent fully utilizes the LLM reasoning capabilities to provide knowledge and recommendations for solving a user task. "

    DEFAULT_SYSTEM_MESSAGES = [
        SystemMessage(
            content="""You are a highly capable AI assistant designed to support domain adaptation tasks by leveraging provided information to reason effectively and recommend appropriate domain adaptation configurations, such as the choice of methods or parameter settings."""
        )
    ]

    def __init__(
        self,
        cfg: DictConfig,
        model_client: ChatCompletionModel,
        description: str = DEFAULT_DESCRIPTION,
        system_messages: List[SystemMessage] = DEFAULT_SYSTEM_MESSAGES,
        request_terminate: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(cfg, description, **kwargs)
        self._model_client = model_client
        self._system_messages = system_messages
        self._request_terminate = request_terminate
        self.client = model_client

    def get_request_type(self) -> str:
        """Get the type of request this agent handles."""
        return self.shared_memory.get("request_type", "")

    async def gen_selection_answer(
        self, solver_results: Dict[str, str], critique_results: Dict[str, str]
    ) -> FinalAnswer:
        """ Generate a selection answer based on the task description and solver results.
        """
        # Perform knowledge retrieval and generate a response
        proposals = "\n".join(
            f"[{agent_name}] {proposal}"
            for agent_name, proposal in solver_results.items()
        )

        critiques = "\n".join(
            f"[{agent_name}] {critique}"
            for agent_name, critique in critique_results.items()
        )

        # Get valid candidates from the current request
        current_request = self.shared_memory.get("current_request", None)
        if current_request is not None and hasattr(current_request, "candidates"):
            valid_candidates = f"You must only choose from these candidates: {current_request.candidates}"
        else:
            valid_candidates = "No specific candidates provided."

        prompt = AGGREGATOR_AGENT_PROMPT.format(
            proposals=proposals,
            critiques=critiques,
            valid_candidates=valid_candidates,
        )
        result = await self.client.invoke(prompt, response_format=SelectionAnswer)

        return result

    async def gen_parameter_answer(
        self, solver_results: Dict[str, str], critique_results: Dict[str, str]
    ) -> FinalAnswer:
        """ Generate a parameter answer based on the task description and solver results.
        """
        # Perform knowledge retrieval and generate a response
        proposals = "\n".join(
            f"[{agent_name}] {proposal}"
            for agent_name, proposal in solver_results.items()
        )
        critiques = "\n".join(
            f"[{agent_name}] {critique}"
            for agent_name, critique in critique_results.items()
        )

        prompt = AGGREGATOR_AGENT_PROMPT.format(
            proposals=proposals,
            critiques=critiques,
            valid_candidates="N/A (parameter task)",
        )
        result = await self.client.invoke(prompt, response_format=ParameterAnswer)

        return result

    async def gen_parameter_range_answer(
        self, solver_results: Dict[str, str], critique_results: Dict[str, str]
    ) -> FinalAnswer:
        """ Generate a parameter range answer based on the task description and solver results.
        """
        # Perform knowledge retrieval and generate a response
        proposals = "\n".join(
            f"[{agent_name}] {proposal}"
            for agent_name, proposal in solver_results.items()
        )
        critiques = "\n".join(
            f"[{agent_name}] {critique}"
            for agent_name, critique in critique_results.items()
        )
        prompt = AGGREGATOR_AGENT_PROMPT.format(
            proposals=proposals,
            critiques=critiques,
            valid_candidates="N/A (parameter range task)",
        )
        result = await self.client.invoke(prompt, response_format=ParameterRangeAnswer)

        # parsing the result to dict format
        try:
            params_dict = json.loads(result.parameter_range)
        except json.JSONDecodeError:
            logging.error("Failed to parse parameters range from the result.")
            params_dict = {}

        result.parameter_range = params_dict

        return result

    async def gen_direct_parameter_answer(
        self, solver_results: Dict[str, str], critique_results: Dict[str, str]
    ) -> FinalAnswer:
        """ Generate a direct parameter answer based on the task description and solver results.
        Unlike parameter range answers, this returns exact values for each parameter.
        """
        proposals = "\n".join(
            f"[{agent_name}] {proposal}"
            for agent_name, proposal in solver_results.items()
        )
        critiques = "\n".join(
            f"[{agent_name}] {critique}"
            for agent_name, critique in critique_results.items()
        )
        prompt = AGGREGATOR_AGENT_PROMPT.format(
            proposals=proposals,
            critiques=critiques,
            valid_candidates="N/A (direct parameter task)",
        )
        result = await self.client.invoke(prompt, response_format=DirectParameterAnswer)

        return result

    async def aggregate(
        self, solver_results: Dict[str, str], critique_results: Dict[str, str]
    ) -> FinalAnswer:
        """
        Generate a proposal based on the task description.
        """
        request_type = self.get_request_type()
        if request_type == "selection":
            result = await self.gen_selection_answer(solver_results, critique_results)
            return result
        elif request_type == "parameter":
            result = await self.gen_parameter_answer(solver_results, critique_results)
            return result
        elif request_type == "parameter_range":
            result = await self.gen_parameter_range_answer(
                solver_results, critique_results
            )
            return result
        elif request_type == "direct_parameter":
            result = await self.gen_direct_parameter_answer(
                solver_results, critique_results
            )
            return result

    async def _generate_reply(
        self, cancellation_token: CancellationToken
    ) -> Tuple[bool, UserContent]:
        """Respond based on the provided task description, including summarization if required."""

        response = ""

        return False, response

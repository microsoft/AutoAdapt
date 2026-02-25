# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import os
from pydantic import BaseModel, Field
from pydash import last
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
from autoadapt.agents.messages import DirectParameterAnswer, ParameterAnswer, ParameterRangeAnswer, SelectionAnswer, UserContent

from autoadapt.utils.llm import ChatCompletionModel

# Get the absolute path to acg.json relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_PATH = os.path.join(BASE_DIR, "../config/knowledge.md")

RESEARCH_AGENT_PROMPT = """
### Task Description
{task_description}

### Retrieved Knowledge
{retrieved_knowledge}

### Last round of proposal from the solver agents
{last_round_proposals}

### Last round of critique from the critique agents
{last_round_critique}

### Instruction for ResearchAgent
You are a research agent with deep domain knowledge in machine learning training pipelines. \
You can reason using both the retrieved knowledge and your own LLM capabilities.

Provide a concise and structured response that includes:
1. Justification of the recommended approach using both the retrieved knowledge and logical inference.
2. A final recommendation with key configuration or design suggestions.
"""

@default_subscription
class ResearchAgent(BaseWorker):
    """Research Agent"""

    DEFAULT_DESCRIPTION = "Research agent to provide knowledge and recommendation based on the LLM reasoning. This agent fully utilizes the LLM reasoning capabilities to provide knowledge and recommendations for solving a user task. "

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

    async def solve(self, task_description: str, last_debate: Dict[str, str]) -> str:
        """
        Generate a proposal based on the task description.
        """
        # Perform knowledge retrieval and generate a response
        
        # load the knowledge from the file
        if os.path.exists(KNOWLEDGE_PATH):
            with open(KNOWLEDGE_PATH, "r") as f:
                retrieved_knowledge = f.read()
        else:
            logging.warning(f"Knowledge file {KNOWLEDGE_PATH} not found. Using placeholder knowledge.")
            retrieved_knowledge = "No knowledge found"

        request_type = self.get_request_type()
        if request_type == "selection":
            response_format = SelectionAnswer
        elif request_type == "parameter_range":
            response_format = ParameterRangeAnswer
        elif request_type == "direct_parameter":
            response_format = DirectParameterAnswer
        else:
            response_format = ParameterRangeAnswer

        # prepare the last round proposals
        if last_debate:
            last_round_proposals = "\n".join(
                f"[{solver}] {proposal}"
                for solver, proposal in last_debate["proposal"].items()
            )
            last_round_critique = "\n".join(
                f"[{critique}] {critique_text}"
                for critique, critique_text in last_debate["critique"].items()
            )
        else:
            last_round_proposals = "No previous proposals found."
            last_round_critique = "No previous critiques found."

        # Prepare the prompt for the research agent
        prompt = RESEARCH_AGENT_PROMPT.format(
            task_description=task_description,
            retrieved_knowledge=retrieved_knowledge,
            last_round_proposals=last_round_proposals,
            last_round_critique=last_round_critique,
        )

        # Invoke the model client with the prompt
        response = await self.client.invoke(prompt, response_format=response_format)

        response = str(response)
        return response

    async def _generate_reply(
        self, cancellation_token: CancellationToken
    ) -> Tuple[bool, UserContent]:
        """Respond based on the provided task description, including summarization if required."""

        response = ""

        return False, response

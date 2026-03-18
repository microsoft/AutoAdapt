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
from autoadapt.agents.messages import ParameterAnswer, ParameterRangeAnswer, SelectionAnswer, UserContent

from autoadapt.utils.llm import ChatCompletionModel

from autoadapt.agents.knowledge_retriever import knowledge_retriever
 
# Get the absolute path to acg.json relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@default_subscription
class KnowledgeRetrieverAgent(BaseWorker):
    """KNowledge Retriever Agent"""

    DEFAULT_DESCRIPTION = "Knowledge Retriever agent to provide knowledge based on dynamically querying web sources such as arxiv, huggingface, papers with code, github etc. This agent retrieves information relevant to the user task from relevant web sources to summarize useful knowledge for solving a user task. "

    DEFAULT_SYSTEM_MESSAGES = [
        SystemMessage(
            content="""You are a highly capable AI assistant designed to support domain adaptation tasks by querying from web sources to effectively summarize relevant knowledge for the user's task."""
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
        self.cfg = cfg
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

        user_requirements = {
            "task_description": self.cfg.general.task_description,
            "domain": self.cfg.general.domain
        }
        summarized_knowledge = await knowledge_retriever.retrieve_knowledge(self.shared_memory.get("user_task"), self._model_client, self.cfg, user_requirements=user_requirements, base_llm=self.shared_memory.get("selected_base_llm", ""))
        return summarized_knowledge

    async def _generate_reply(
        self, cancellation_token: CancellationToken
    ) -> Tuple[bool, UserContent]:
        """Respond based on the provided task description, including summarization if required."""

        response = ""

        return False, response

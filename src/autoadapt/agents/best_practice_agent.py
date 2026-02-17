# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import logging
from typing import Dict, List, Tuple, Any

from autogen_core import CancellationToken, default_subscription
from autogen_core.models import SystemMessage
from omegaconf import DictConfig

from autoadapt.agents.base_worker import BaseWorker
from autoadapt.agents.best_practices.best_practice_retriever import BestPracticesRetriever
from autoadapt.agents.messages import UserContent
from autoadapt.utils import llm

import os
import sys
import json


import Levenshtein
import numpy as np

from autoadapt.utils.llm import ChatCompletionModel, get_openai_chat_completion_client

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


BP_REC_PROMPT = """
You are an expert in machine learning.
{orchestrator_ask} 

Following is the user query: {task_description}
Below is the context from the retrieved database of the datasets/tasks and models best practices based on the user query:

{best_practice}

We need to get back to the user with a concrete recommendation and a reasoning.
Please answer with reason the following:
{orchestrator_ask} 
"""

BP_REC_PROMPT_WITH_HISTORY = """
You are an expert in machine learning. We are working in a multi-agent framework for finding the best LLM model/config for a user dataset/task. An orchestrating agent would ask certain questions from you. In order to provide the response you need to read through the historic message content and the current ask from the orchestrator. You will be given user task, the orchestrating LLM ask and also the historic message content. Please provide the answer to the orchestrator request adhering to the user request in the history  in order to solve the broader user task.

Following are the historic messages: {chat_history}
Following is the user task: {task_description}
Following is the Orchestrator ask: {orchestrator_ask} 

Below is the context from the retrieved database of the datasets/tasks and models best practices based on the user query:
{best_practice}

### Last round of proposal from the solver agents
{last_round_proposals}

### Last round of critique from the critique agents
{last_round_critique}

We need to get back to the user with a concrete recommendation and a reasoning.
Please answer with reason the following Orchestrator ask keeping the history and best practices in context:
{orchestrator_ask}
"""

BEST_PRACTICE_PROMPT = """You are a machine learning expert. Your task is to read through a web page and summarize the best practices needed to solve the user task. We are working in a multi-agent framework for finding the best LLM model/config for a user dataset/task. An orchestrating agent would ask certain broad questions from you. In order to provide the response you need to read through the web page content and summarize the information. You will be given user task, the orchestrating LLM ask and also the web page content. Please provide a concise summary that could be used the downstream agents in order to solve the broader user task.

Below are the inputs:
User task: {user_task}
Orchestrator ask: {ocrh_ask}

### Start of web page content

{web_page_content}. 

### End of web page content

Your task is to analyze the web page and return a response to the orchestrator LLM. Note if the orchestrator directly asks for parameters do not give much consideration to the request and focus on the user task. Web search can only provide broad guidelines and information on the task and not task specific details.
In addition, Identify the best practices of the models trained or evaluated on this dataset. Specifically I am looking for the following information: the tokenizers and base LLM(s) used, the training technique that worked for the data like supervised fine-tuning, contnual pretraining, DPO, PPO, ORPO, RLHF, RAG etc., the model parameter size, whether quantization is used, if any parameter efficient fine tuning methods such as LORA, prefix tuning etc. are used. Please also include dataset discussions if any that will be helpful in deciding what best practices could be adopted for the user dataset and task. Please DONOT hallucinate if there is no relevant information.
Begin:

"""

@default_subscription
class BestPracticeAgent(BaseWorker):
    """Best Practice Agent"""

    DEFAULT_DESCRIPTION = "Best practice agent to provide knowledge and recommendation based on the best practices. This agent has access to the model cards and data cards that can help finding best practices for similar datasets/tasks and can also help with model parameters used by models to perform similar tasks. Use this agent to help with the prior knowledge from similar models, datasets and tasks."

    DEFAULT_SYSTEM_MESSAGES = [
        SystemMessage(
            content="""You are a highly capable AI assistant designed to assist with domain adaptation tasks. Your primary function is to provide knowledge based on the best practices."""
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
        self.best_practices_in_memory_cache = {}
        self.best_practice_retriever = BestPracticesRetriever(datadir=self.cfg.agent.models_data_database_path, top_k=10)

        base_llm_file = os.path.join(
            self.cfg.agent.models_data_database_path,
            "base_llm_list.json",
        )
        with open(base_llm_file, "r") as f:
            self.base_llm_list = json.load(f)["base_llm_list"]
        self.shared_memory.set("base_llm_list", self.base_llm_list)

        self.client = get_openai_chat_completion_client(cfg)

        param_distribution_file = os.path.join(
            self.cfg.agent.models_data_database_path,
            "model_card_parameter_distribution.json",
        )
        with open(param_distribution_file, "r") as f:
            parameter_distribution = json.load(f)
        self.shared_memory.set("parameter_distribution", parameter_distribution)

    async def get_base_llm_model_from_best_practice(self, best_practice: str, user_query: str) -> str:
        """
        Utility to get the base llm from best practices
        Args:
            best_practice (str): The retrieved best practices
            user_query (str): User input query or task
        Returns: str
            The base llm
        """

        prompt_args = {
            "user_task": user_query,
            "best_practice": best_practice,
            "base_llm_list": self.base_llm_list
        }
        response_content = await self._model_client.invoke(
            input=llm.BASE_LLM_PROMPT,
            prompt_args=prompt_args,
            response_format=llm.BASE_LLM_PROMPT_ResponseClass,
        )
        response_content = response_content.__dict__ # TODO: validate
        # TODO: have in utils
        result_list = []
        for sel_option in response_content["recommended_base_llm"]:
            similarity_scores = []
            for option in self.base_llm_list:
                str_sim = Levenshtein.ratio(sel_option, option)
                similarity_scores.append(str_sim)
            closest_matching_index = np.argmax(similarity_scores)
            closest_option = self.base_llm_list[closest_matching_index]
            result_list.append(closest_option)      
        return result_list[0]  

    async def get_best_practices_from_user_query(self, user_query: str) -> Dict[str, Any]:
        """
        Wrapper function to get the best practices
        Args:
            user_query (str): User input query or task
        Returns: Dict[str, Any]
            The best practices
        """

        best_practice = self.best_practice_retriever.retrieve_models_configs_from_best_practice_database_v2(user_query)
        return best_practice

    async def solve(
        self,
        task_description: str,
        orchestrator_ask: str = "",
        last_debate: Dict[str, str] = {},
    ) -> Dict[str, Any]:
        """
        Generate the best practice proposal based on the user query
        Args:
            task_description (str): task description
        Returns: Dict[str, Any]
            The best practices proposal
        """

        if task_description in self.best_practices_in_memory_cache:
            best_practice = self.best_practices_in_memory_cache[task_description]
        else:
            best_practice = await self.get_best_practices_from_user_query(task_description)
            self.best_practices_in_memory_cache[task_description] = best_practice

        # TODO: truncate long histories
        chat_history = ""
        for chat_obj in self._chat_history[:-1]:
            chat_history += f"{chat_obj.source}: {chat_obj.content} \n\n"

        # prepare the last round proposals and critiques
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

        prompt_args = {
            "chat_history": chat_history,
            "orchestrator_ask": orchestrator_ask,
            "task_description": task_description,
            "best_practice": best_practice,
            "last_round_proposals": last_round_proposals,
            "last_round_critique": last_round_critique,
        }
        response_content = await self._model_client.invoke(
            input=BP_REC_PROMPT_WITH_HISTORY, prompt_args=prompt_args
        )
        references = ""
        for ref in best_practice["references"]:
            references += ref + "\n\n"
        if references!="":
            response_content = response_content + f"\n\n **References:** \n\n{references}"

        return response_content

    async def _generate_reply(
        self, cancellation_token: CancellationToken
    ) -> Tuple[bool, UserContent]:
        """Respond based on the provided task description, including summarization if required."""

        orchestrator_ask = self._chat_history[-1].content
        task_description = self.shared_memory.get("user_task")
        if task_description is None:
            print("User Query from memory is None, so using previous chat")
            task_description = self._chat_history[-1].content

        response_content = await self.solve(
            task_description, orchestrator_ask=orchestrator_ask
        )

        return False, response_content

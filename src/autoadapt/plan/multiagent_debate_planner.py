# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import json
import logging
from typing import Any
from omegaconf import DictConfig
from autoadapt.agents.aggregator_agent import AggregatorAgent
from autoadapt.agents.best_practice_agent import BestPracticeAgent
from autoadapt.agents.knowledge_retriever_agent import KnowledgeRetrieverAgent
from autoadapt.agents.data_agent import DataAgent
from autoadapt.agents.research_agent import ResearchAgent
from autoadapt.agents.user_preference_agent import UserPreferenceAgent
from autoadapt.plan.base_planner import BasePlanner
from autoadapt.utils.llm import ChatCompletionModel
from autoadapt.agents.messages import (
    DirectParameterAnswer,
    DirectParameterRequest,
    ParameterAnswer,
    ParameterRangeAnswer,
    ParameterRequest,
    ParameterRangeRequest,
    SelectionAnswer,
    SelectionRequest,
)


closure_agent_type = "collect_result_agent"
task_results_topic_type = "task-results"


class MultiAgentDebatePlanner(BasePlanner):

    def __init__(self, config: DictConfig, model_client: ChatCompletionModel, **kwargs):

        super().__init__(config, model_client, **kwargs)

    async def init_team(self):
        # Implement the team building logic here
        # This could involve setting up agents, resources, and other components

        """
        Initialize the runtime and register the agents.
        """

        # fact collection agents

        # proposal agents
        self.solver_agents = [
            BestPracticeAgent(
                cfg=self.cfg,
                model_client=self._model_client,
                shared_memory=self.shared_memory,
            ),
            ResearchAgent(
                cfg=self.cfg,
                model_client=self._model_client,
                shared_memory=self.shared_memory,
            ),
            KnowledgeRetrieverAgent(
                cfg=self.cfg,
                model_client=self._model_client,
                shared_memory=self.shared_memory,
            ),
        ]

        self.critique_agents = [
            UserPreferenceAgent(
                cfg=self.cfg,
                model_client=self._model_client,
                shared_memory=self.shared_memory,
            ),
            DataAgent(
                cfg=self.cfg,
                model_client=self._model_client,
                shared_memory=self.shared_memory,
            ),
        ]

        self.aggregator_agent = AggregatorAgent(
            cfg=self.cfg,
            model_client=self._model_client,
            shared_memory=self.shared_memory,
        )

    async def launch_agent_discussion(self, request: Any, context: str = "") -> str:
        """
        Launch the agent discussion with the given message.
        This function initializes the runtime and starts the discussion.
        
        
        """

        if not self.runtime:
            await self.init_team()

        # init the request message content
        if isinstance(request, SelectionRequest):
            message_content = self._format_select_request(request)
            self.shared_memory.set("request_type", "selection")
        elif isinstance(request, ParameterRequest):
            message_content = self._format_parameter_request(request)
            self.shared_memory.set("request_type", "parameter")
        elif isinstance(request, ParameterRangeRequest):
            message_content = self._format_parameter_range_request(request)
            self.shared_memory.set("request_type", "parameter_range")
        elif isinstance(request, DirectParameterRequest):
            message_content = self._format_direct_parameter_request(request)
            self.shared_memory.set("request_type", "direct_parameter")
        else:
            raise ValueError("Unsupported request type.")

        # Store the original request context so the aggregator can validate against it
        self.shared_memory.set("current_request", request)

        # step-1: prepare the facts

        # step-2: collect the proposals
        num_rounds = self.cfg.plan.round_debate
        assert num_rounds > 0, "Number of rounds must be greater than 0."

        last_debate = {}
        for _ in range(num_rounds):

            # step-2.1: collect the proposals
            solver_results = {}
            for proposal_agent in self.solver_agents:

                result = await proposal_agent.solve(task_description=message_content, last_debate=last_debate)

                self.ui_event_handler(
                    f"### Agent {proposal_agent.get_agent_name()} result:\n```{result}```",
                    type="markdown",
                )
                solver_results[proposal_agent.get_agent_name()] = result

            # step-2.2: critique the proposals
            critique_results = {}
            for critique_agent in self.critique_agents:

                result = await critique_agent.critique(proposals=solver_results)

                self.ui_event_handler(
                    f"### Agent {critique_agent.get_agent_name()} critique result:\n```{result}```",
                    type="markdown",
                )
                critique_results[critique_agent.get_agent_name()] = result

            # update the last round results
            last_debate = {
                "proposal": solver_results,
                "critique": critique_results,
            }

        self.shared_memory.set("multiagent_debate_summary", last_debate)

        # step-3: discuss and make a decision
        result = await self.aggregator_agent.aggregate(solver_results, critique_results)
        if isinstance(result, SelectionAnswer):
            result = result.next_nodes
        elif isinstance(result, ParameterRangeAnswer):
            result = result.parameter_range
        elif isinstance(result, DirectParameterAnswer):
            # Parse the JSON string into a dict
            try:
                result = json.loads(result.parameters)
            except json.JSONDecodeError:
                logging.error("Failed to parse direct parameters from the result.")
                result = {}
        elif isinstance(result, ParameterAnswer):
            result = result.parameters

        return result

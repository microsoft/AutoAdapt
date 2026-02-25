# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from abc import abstractmethod
import os
from typing import Any, Dict, List
from omegaconf import DictConfig
from pydantic import BaseModel, Field
from autoadapt.adapt.adapt_pipeline import AdaptPipeline
from autoadapt.adapt.adapt_step import AdaptStep
from autoadapt.adapt.base_executor import Executor
from autoadapt.memory.shared_memory import SharedMemory
from autoadapt.plan.adapt_config_graph import AdaptConfigGraph, AdaptConfigNode
from autoadapt.utils.llm import ChatCompletionModel
from autoadapt.agents.messages import (
    DirectParameterRequest,
    ParameterRequest,
    ParameterRangeRequest,
    SelectionRequest,
)
from autoadapt.utils import llm

import json
import traceback


closure_agent_type = "collect_result_agent"
task_results_topic_type = "task-results"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HPARAMS_KNOWLEDGE_PATH = os.path.join(BASE_DIR, "../config/model_selection_kb.md")
with open(HPARAMS_KNOWLEDGE_PATH, 'r') as f:
    MODEL_SELECTION_KB = f.read()


DIRECT_PARAMS_PROMPT = """
You are an expert in machine learning.
Your task is to help with selecting the optimal parameter values for a given user task/dataset, with a selected configuration. Unlike hyperparameter tuning where ranges are needed, here you must return a single best value for each parameter. You will be given the candidate LLMs and parameter values of models performing similar tasks along with the default parameter values. You have to return the optimal single value for each parameter for the task in a JSON format. Please think step by step and use your best reasoning from your pretraining and the provided best practices from model card to identify the optimal parameter values for the task.

Below is a sample input and output for the task:
Sample input:
User task: I have a dataset of math qa containing around 1k samples
Dataset Summary and Statistics: {{}}
Base LLM: Qwen/Qwen2.5-Math-1.5B-Instruct
Model card parameters of related models:
{{}}
Configs selected thus far:
{{}}
Parameters to select from with default values:
{{
    "retriever_top_k": {{
        "description": "The number of top-ranked documents or contexts to retrieve.",
        "default": 1,
        "type": "integer"
    }},
    "embedding_model": {{
        "description": "The embedding model used to generate vector representations.",
        "default": "text-embedding-3-large",
        "type": "string"
    }},
    "model_name_or_path": {{
        "description": "The base model used for generating responses.",
        "default": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "type": "string"
    }}
}}

Sample output:
{{
    "parameters": {{
        "retriever_top_k": 3,
        "embedding_model": "text-embedding-3-large",
        "model_name_or_path": "Qwen/Qwen2.5-Math-1.5B-Instruct"
    }}
}}


Now, for the current case the parameters to be selected from with their default values and configurations are given below:
User task: {user_task}
Dataset Summary and Statistics: {dataset_statistics}
Base LLM: {base_llm}
Model card parameters of related models:
{model_card_options}
Configs selected thus far:
{configs_selected_sofar}
Parameters to select from with default values:
{cur_node_parameter_defaults}

Please output the best identified single value for each parameter for optimal performance/accuracy in the JSON format mentioned above. Do NOT return ranges or choices; return exactly one value per parameter.
Begin:

"""

PARAMS_RANGE_PROMPT = """
You are an expert in machine learning.
Your task is to help with selecting the optimal hyperparameter ranges to perform hyperparameter tuning on a selected base LLM (eg: LLama3-7B) for a given user task/dataset, with a selected configuration (such as SFT with LoRA etc.). You will be given the candidate LLMs and parameter values of models performing similar tasks along with the default parameter values. You have to return the search space these parameters for the task in the below provided json format. Please think step by step and use your best reasoning from your pretraining and the provided best practices from model card to identify the optimal parameter ranges/choices for the task.

Please note the supported variable types and only use the below for suggesting the sub-space for hyperparameter optimization.
Below is a list of the supported (non-deprecated) variable types for the hyperparameter optimization framework:
1) categorical (name, choices): The framework suggests a value from a list of discrete objects. Very flexible interface.
2) float (name, low, high): The framework suggests a floating point value. The range is inclusive, so both endpoints can be sampled.
3) int (name, low, high): The framework suggests an integer value. The range is inclusive.

Below is a sample input and output for the task:
Sample input:
User task: I have a dataset of math qa containing around 1k samples
Dataset Summary and Statistics: {{}}
Base LLM Options: ['Bert', 'RoBerta', 'AlBerta']
Model card parameters of related models:
{{}}
Configs selected thus far:
{{}}
Parameter distribution/range from model card:
{{"epochs": {{"type": "int", "low": 0, "high": 90}}, "learning_rate": {{"type": "int", "low": 1e-06, "high": 0.001}}, "batch_size": {{"type": "categorical", "choices": [1, 2, 4, 8, 12, 16, 64, 128]}}, "dropout": {{"type": "categorical", "choices": [0, 0.05, 0.1]}},...
}}
Parameters to select from with default values:
{{
    "epochs": {{
        "description": "Number of training epochs for fine-tuning.",
        "default": 3,
        "type": "int"
    }},
    "learning_rate": {{
        "description": "Initial learning rate for the optimizer during fine-tuning.",
        "default": 2e-5,
        "type": "float"
    }},
    "batch_size": {{
        "description": "Batch size for training.",
        "default": 2,
        "type": "int"
    }},
    "dropout": {{
        "description": "Dropout for training.",
        "default": 0.3,
        "type": "float"
    }},...
}}

Sample output:
{{
    "parameters": {{
        "learning_rate": {{
            "type": "float",
            "low": 1e-6,
            "high": 5e-4,
        }},
        "batch_size": {{
            "type": "categorical",
            "choices": [2, 4, 8, 16]
        }},
        "epochs": 3,  # fixed value
        "dropout": {{
            "type": "float",
            "low": 0.05,
            "high": 0.3
        }}...
    }}
}}


Now, for the current case the parameters to be selected from with their default values and configurations are given below:
User task: {user_task}
Dataset Summary and Statistics: {dataset_statistics}
Base LLM Options: {base_llm}
Model card parameters of related models: 
{model_card_options}
Configs selected thus far:
{configs_selected_sofar}
Parameter distribution/range from model card:
{parameter_distribution}
Parameters to select from with default values:
{cur_node_parameter_defaults}

Please output the best identified parameters along with reasoning for optimal performance/accuracy in the format mentioned above. Adhere to the supported variables accepted by the hyperparameter optimization framework. It is fine if you do not output the exact json but do ensure the parameters needed are given with their optimal ranges/choices.
Begin:

"""

PARAMS_RANGE_PROMPT_WITH_BASE_LLM = """
You are an expert in machine learning.
Your task is to help with selecting the optimal base LLM option and the optimal hyperparameter ranges to perform hyperparameter tuning on the selected base LLM (eg: LLama3-7B) for a given user task/dataset, with a selected configuration (such as SFT with LoRA etc.). You will be given the candidate LLMs along with the list of LLMs and parameter values of models performing similar tasks along with the default parameter values. You have to return the base LLM to finetune and the search space the parameters for the task in the below provided json format. Please think step by step and use your best reasoning from your pretraining and the provided best practices from model card to identify the base LLM and the optimal parameter ranges/choices for the task.

Please note the supported variable types and only use the below for suggesting the sub-space for hyperparameter optimization.
Below is a list of the supported (non-deprecated) variable types for the hyperparameter optimization framework:
1) categorical (name, choices): The framework suggests a value from a list of discrete objects. Very flexible interface.
2) float (name, low, high): The framework suggests a floating point value. The range is inclusive, so both endpoints can be sampled.
3) int (name, low, high): The framework suggests an integer value. The range is inclusive.

Below is a sample input and output for the task:
Sample input:
User task: I have a dataset of math qa containing around 1k samples
Dataset Summary and Statistics: {{}}
Base LLM Options: ['Bert', 'RoBerta', 'AlBerta',...]
Model card parameters of related models:
{{}}
Configs selected thus far:
{{}}
Parameter distribution/range from model card:
{{"epochs": {{"type": "int", "low": 0, "high": 90}}, "learning_rate": {{"type": "int", "low": 1e-06, "high": 0.001}}, "batch_size": {{"type": "categorical", "choices": [1, 2, 4, 8, 12, 16, 64, 128]}}, "dropout": {{"type": "categorical", "choices": [0, 0.05, 0.1]}},...
}}
Parameters to select from with default values:
{{
    "epochs": {{
        "description": "Number of training epochs for fine-tuning.",
        "default": 3,
        "type": "int"
    }},
    "learning_rate": {{
        "description": "Initial learning rate for the optimizer during fine-tuning.",
        "default": 2e-5,
        "type": "float"
    }},
    "batch_size": {{
        "description": "Batch size for training.",
        "default": 2,
        "type": "int"
    }},
    "dropout": {{
        "description": "Dropout for training.",
        "default": 0.3,
        "type": "float"
    }},...
}}

Sample output:
{{
    "parameters": {{
        "model_name_or_path": [<base_llm_name1>,<base_llm_name1>,...], # list of top candidate models for the customer data/task
        "learning_rate": {{
            "type": "float",
            "low": 1e-6,
            "high": 5e-4,
        }},
        "batch_size": {{
            "type": "categorical",
            "choices": [2, 4, 8, 16]
        }},
        "epochs": 3,  # fixed value
        "dropout": {{
            "type": "float",
            "low": 0.05,
            "high": 0.3
        }}...
    }}
}}


Now, for the current case the parameters to be selected from with their default values and configurations are given below:
User task: {user_task}
Dataset Summary and Statistics: {dataset_statistics}
Base LLM Options to select from: {base_llm}
Model card parameters of related models: 
{model_card_options}
Configs selected thus far:
{configs_selected_sofar}
Parameter distribution/range from model card:
{parameter_distribution}
Parameters to select from with default values:
{cur_node_parameter_defaults}

Please output the best identified model/config/parameters along with reasoning for optimal performance/accuracy in the format mentioned above. Adhere to the supported format accepted by the hyperparameter optimization framework. 
Begin:

"""


BASE_LLM_PROMPT = """
Your task is to return a base LLM from a list of llms and best practices retrieved for a user task. Please only return a single llm name from the list provided in a JSON format. Please think step by step and use your best reasoning from your pretraining to identify the best llm from the list to use for the task.

Below is a sample input and output:
Sample input:
User task: I have a dataset of math qa containing around 1k samples
Base LLM Options: ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
Best practices for user task:
{{
    "best_practice": {{...}},
    "selected_models": ["llama3-7B"]
}}

Sample output:
{{"recommended_base_llm": "meta-llama/Llama-3.2-3B-Instruct"}}


Now, for the current case the list of the base llms to select, the user task and the best practices retrieved for the user task are given below:
User task: {user_task}
Base LLM Options: {base_llm_list}
Best practices for user task:
{best_practice}

Please output the best identified base llm for optimal  performance/accuracy in the JSON format mentioned above. Please only give the JSON output.
Begin:

"""

# TODO: Give preference to instruct models in case of tie?
BASE_LLM_PROMPT_v2 = """
You are an expert in machine learning.
Your task is to return a base LLM from a list of llms and best practices retrieved for a user task. Please only return a single llm name from the list provided in a JSON format. Please think step by step and use your best reasoning from your pretraining and the selected LLM name provided from previous agentic conversations to identify the best llm from the list to use for the task.

Below is a sample input and output:
Sample input:
User task: I have a dataset of math qa containing around 1k samples
Dataset statistics: {{...}}
Base LLM Options: ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
Final selected model name: "llama3-3B"

Sample output:
{{"recommended_base_llm": "meta-llama/Llama-3.2-3B-Instruct"}}


Now, for the current case the list of the base llms to select, the user task and the best practices retrieved for the user task are given below:
User task: {user_task}
Dataset statistics: {dataset_statistics}
Base LLM Options: {base_llm_list}
Final selected model name: {model_name_or_path}

Please output the best identified base llm from the "Base LLM Options" list for optimal  performance/accuracy in the JSON format mentioned above. In case of ties in model names with "Final selected model name" give preference to the Instruct variant of the model. Please strictly adhere to the JSON output.
Begin:

"""

BASE_LLM_PROMPT_REASONING = """
You are an expert in machine learning.
Your task is to return top candidate base LLMs from a list of llms and best practices retrieved for a user task. Please only return top {topk} llm name from the list provided in a JSON format. Please think step by step and decide the llm in the following manner:
1) Select few families of LLM for the user task (eg: llama, mistral, qwen, phi, gemma etc.)
2) Within each family, decide whether to use an instruction tuned model or a reasoning model (if available). Give preference to instruction tuned model over a simple finetuned model.
3) Within each family and selected training type, from the budget, give preference to the largest model.

Below is the model selection KB:

{model_selection_kb}

Now, for the current case the list of the base llms to select, the user task and the best practices retrieved for the user task are given below:
User task: {user_task}
Dataset statistics: {dataset_statistics}
Base LLM Options: {base_llm_list}

Please think step by step and provide your reasoning for the best model family candidates for this task and within each family whether to use instruction tuned model or reasoning model and of what size. Finally provide the candidate model names that you feel would be apt for the task and customer dataset.
Begin:

"""

BASE_LLM_PROMPT_v3 = """
You are an expert in machine learning.
Your task is to return top candidate base LLMs from a list of llms and best practices retrieved for a user task. Please only return top {topk} llm name from the list provided in a JSON format. Please think step by step and decide the llm in the following manner:
1) Select few families of LLM for the user task (eg: llama, mistral, qwen, phi, gemma etc.)
2) Within each family, decide whether to use an instruction tuned model or a reasoning model (if available). Give preference to instruction tuned model over a simple finetuned model.
3) Within each family and selected training type, from the budget, give preference to the largest model.

Below is the model selection KB:

{model_selection_kb}


Use your best reasoning from your pretraining, the above KB and the selected LLM name provided from previous agentic conversations to identify the best llm from the list to use for the task.

Below is a sample input and output:
Sample input:
User task: I have a dataset of math qa containing around 1k samples
Dataset statistics: {{...}}
Base LLM Options: ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
Final selected model name: "llama3-3B"

Sample output:
{{"recommended_base_llm_options": ["meta-llama/Llama-3.2-3B-Instruct"]}}


Now, for the current case the list of the base llms to select, the user task and the best practices retrieved for the user task are given below:
User task: {user_task}
Dataset statistics: {dataset_statistics}
Base LLM Options: {base_llm_list}
Final selected model names list: {model_name_or_path} (Note: feel free to ignore these selected models list if you think it is not relevant to the user task and from the above mentioned 3 step selection guide)
Reasoning of base llms to select from above 3 step method: {base_llm_reasoning} (ignore this and the above if user has explicitly set a preference on the model)
User preference (if user has set some model preference then use that): {user_preference}

Please output the top {topk} best identified base llm from the above for optimal  performance/accuracy in the JSON format mentioned above. Give preference to the Instruct variant of the model. If user preference states a model only use that. The selection order is User preference > Reasoning of base llms > Final selected model names list. Please strictly adhere to the JSON output.
Begin:

"""

class BasePlanner(Executor):

    def __init__(self, config: DictConfig, model_client: ChatCompletionModel, **kwargs):

        super().__init__(config, **kwargs)

        # Initialize ACG graph
        self.graph = AdaptConfigGraph(config=config)

        # runtime
        self.runtime = None

        # shared memory
        self.shared_memory = SharedMemory()
        self.shared_memory.set("user_task", config.data.user_task)

        self._model_client = model_client

        self.cfg = config

    @abstractmethod
    async def init_team(self):
        """
        This should be implemented by subclasses to set up necessary agents,
        resources, or context required for planning execution.
        """
        pass

    def _format_parameter_range_request(
        self,
        request: ParameterRangeRequest,
    ) -> str:
        """
        formats the parameter request message for the agent.
        This function takes the description, children, and selection type
        and formats them into a user message.

        Args:
            user_task (str): The description of the task.
            dataset_statistics_summary (Dict[str, Any]): The summary and statistics of the dataset
            base_llm (str): The base_llm to be used.
            configs_selected_sofar (Dict[str, Any]): The configurations selected till this point.
            cur_node_parameter_defaults (Dict[str, Any]): The default value of the parameters
            model_card_options (List[Dict[str, Any]]): The parameters in the model card
        Returns:
            str: The formatted user message.
        """

        user_task = request.user_task
        dataset_statistics = request.dataset_statistics
        base_llm = request.base_llm
        configs_selected_sofar = request.configs_selected_sofar
        cur_node_parameter_defaults = request.cur_node_parameter_defaults
        model_card_options = request.model_card_options

        parameter_distribution = self.shared_memory.get("parameter_distribution")
        prompt_args = {
            "user_task": user_task,
            "dataset_statistics": dataset_statistics,
            "base_llm": base_llm,
            "configs_selected_sofar": configs_selected_sofar,
            "cur_node_parameter_defaults": cur_node_parameter_defaults,
            "model_card_options": model_card_options,
            "parameter_distribution": parameter_distribution
        }
        if self.shared_memory.get("selected_base_llm", "")=="":
            # Find base llm to tune if not already decided
            user_message = PARAMS_RANGE_PROMPT_WITH_BASE_LLM.format(**prompt_args)
        else:
            user_message = PARAMS_RANGE_PROMPT.format(**prompt_args)

        return user_message

    def _format_parameter_request(
        self,
        request: ParameterRequest,
    ) -> str:
        """
        formats the parameter request message for the agent.
        This function takes the description, children, and selection type
        and formats them into a user message.

        Args:
            user_task (str): The description of the task.
            base_llm (str): The base_llm to be used.
            configs_selected_sofar (Dict[str, Any]): The configurations selected till this point.
            cur_node_parameter_defaults (Dict[str, Any]): The default value of the parameters
            model_card_options (List[Dict[str, Any]]): The parameters in the model card
        Returns:
            str: The formatted user message.
        """

        user_task = request.user_task
        base_llm = request.base_llm
        configs_selected_sofar = request.configs_selected_sofar
        cur_node_parameter_defaults = request.cur_node_parameter_defaults
        model_card_options = request.model_card_options

        prompt_args = {
            "user_task": user_task,
            "base_llm": base_llm,
            "configs_selected_sofar": configs_selected_sofar,
            "cur_node_parameter_defaults": cur_node_parameter_defaults,
            "model_card_options": model_card_options
        }
        user_message = llm.PARAMS_PROMPT.format(**prompt_args)

        return user_message

    def _format_direct_parameter_request(
        self,
        request: DirectParameterRequest,
    ) -> str:
        """
        Formats the direct parameter request message for the agent.
        This function takes the user task, dataset statistics, base LLM, configurations,
        parameter defaults, and model card options, and formats them into a user message
        for direct parameter value selection (not ranges).

        Args:
            request (DirectParameterRequest): The direct parameter request containing all needed info.
        Returns:
            str: The formatted user message.
        """

        user_task = request.user_task
        dataset_statistics = request.dataset_statistics
        base_llm = request.base_llm
        configs_selected_sofar = request.configs_selected_sofar
        cur_node_parameter_defaults = request.cur_node_parameter_defaults
        model_card_options = request.model_card_options

        prompt_args = {
            "user_task": user_task,
            "dataset_statistics": dataset_statistics,
            "base_llm": base_llm,
            "configs_selected_sofar": configs_selected_sofar,
            "cur_node_parameter_defaults": cur_node_parameter_defaults,
            "model_card_options": model_card_options,
        }
        user_message = DIRECT_PARAMS_PROMPT.format(**prompt_args)

        return user_message

    def _format_select_request(
        self,
        request: SelectionRequest,
    ) -> str:
        """
        formats the select request message for the agent.
        This function takes the description, children, and selection type
        and formats them into a user message.

        Args:
            description (str): The description of the task.
            children (List[str]): The list of children nodes.
            select_type (str): The selection type (e.g., "select:2").
            constraints (Dict[str, Any]): Additional constraints for selection.
        Returns:
            str: The formatted user message.
        """

        description = request.description
        candidates = request.candidates
        select_type = request.selection_type
        min_choices = request.min_choices

        if select_type.isdigit():
            instruction = f"You must select exactly {select_type} nodes from the available candidates."
        elif min_choices > 0:
            instruction = f"You must select at least {min_choices} nodes from the available candidates."
        else:
            instruction = f"You may choose from any of the available candidate nodes. If there is only one candidate, decide whether to select it or not."

        user_message = f"""
        You are an intelligent agent designed to assist in selecting one or multiple candidates for the next phase of the domain adaptation process in the ACG graph.
        The following information are provided to you.
        Description: {description}
        Candidates: {candidates}
        Instruction: {instruction}
        """

        return user_message

    @abstractmethod
    async def launch_agent_discussion(self, request: Any, context: str = "") -> str:
        """
        Asynchronously launch a multi-agent discussion based on the given request and optional context.

        Args:
            request (Any): The input request or task specification for which the agents should collaborate.
            context (str, optional): Additional context or background information to guide the discussion.

        Returns:
            str: A summarized decision or final output derived from the agent discussion.
        """

        pass

    def validate_hyperparameters(self, range_result: Any, param_ranges_from_llm: Any, param: str) -> Any:
        """
        Validation and post processing of the hyperparameter ranges returned from LLM
        Args:
            range_result (Any): parameter dict/list returned by the LLM
            param_ranges_from_llm (Any): parameter dict/list in which to validate and post process the result 
            param (str): parameter name returned by LLM
        Returns: Any
            param_ranges_from_llm
        """
        if not isinstance(range_result[param], dict):
            param_ranges_from_llm[param] = range_result[param]
        elif "default" in range_result[param]:
            param_ranges_from_llm[param] = range_result[param]["default"]
        else:
            types_mapping = {
                "string": "categorical",
                "integer": "int"
            }
            if 'min' in range_result[param] and "low" not in range_result[param]:
                range_result[param]["low"] = range_result[param]["min"]
            if 'max' in range_result[param] and "high" not in range_result[param]:
                range_result[param]["high"] = range_result[param]["max"]
            supported_types = ["categorical", "int", "float"]
            if "type" in range_result[param]:
                param_type = types_mapping.get(range_result[param]["type"], range_result[param]["type"])
            else:
                param_type = "unknown"
            if param_type not in supported_types:
                if "choices" in range_result[param]:
                    param_type = "categorical"
                elif "values" in range_result[param] and isinstance(range_result[param]["values"], list):
                    param_type = "categorical"
                elif "low" in range_result[param]:
                    if isinstance(range_result[param]["low"], int):
                        param_type = "int"
                    elif isinstance(range_result[param]["low"], float):
                        param_type = "float"
                    else:
                        # TODO: handle
                        pass
                else:
                    # TODO: handle
                    pass
            if param_type=="categorical":
                if "choices" in range_result[param]:
                    param_ranges_from_llm[param] = {
                        "type": param_type,
                        "choices": range_result[param]["choices"]
                    }
                elif "value" in range_result[param]:
                    param_ranges_from_llm[param] = {
                        "type": param_type,
                        "choices": [range_result[param]["value"]] # TODO: validate
                    }
                elif "values" in range_result[param]:
                    param_ranges_from_llm[param] = {
                        "type": param_type,
                        "choices": [range_result[param]["values"]] # TODO: validate
                    }
                else:
                    # TODO: handle this case
                    raise
            elif param_type=="fixed":
                param_ranges_from_llm[param] = range_result[param]["value"]
                param_type = 'string' #supported? TODO: check based on type
            elif param_type=="boolean":
                if "values" in range_result[param] and isinstance(range_result[param]["values"], list):
                    param_type = 'categorical'
                    param_ranges_from_llm[param] = {
                        "type": param_type,
                        "choices": range_result[param]["values"] # TODO: validate
                    }   
                else:
                    param_ranges_from_llm[param] = range_result[param]["value"] #TODO: field could change
            else:
                try:
                    param_ranges_from_llm[param] = {
                        "type": param_type,
                        "low": range_result[param]["low"],
                        "high": range_result[param]["high"]
                    }
                except KeyError as e:
                    # Handle the case where low or high is not present
                    # This could be due to the LLM not returning the expected format
                    traceback.print_exc()
                    raise ValueError(f"Invalid parameter range for {param}: {range_result[param]}") from e

        return param_ranges_from_llm

    async def _handle_selection_request(self, node: AdaptConfigNode) -> List[str]:
        """
        Handles the selection request for a node in the graph.
        This function processes the selection request based on the node type,
        description, children, and constraints. It uses multi-agent discussion
        to select the appropriate children based on the selection type and constraints.
        Args:
            node (AdaptConfigNode): The node for which the selection request is being handled.
        Returns:
            List[str]: A list of selected children based on the selection request.
        """
        node_type = node.type
        description = node.description
        children = node.children
        constraints = node.constraints

        selection_type = node_type.split(":")[1]

        self.shared_memory.set("planner_current_options_to_select", selection_type)

        if not children:
            return None  # No children to select from

        # Handle "required_children" constraint
        required_children = constraints.get("required_children", [])

        # initialize the selected children set
        selected_children = list(required_children)

        # if selection_type is digit, check if the number of selected children matches
        if selection_type.isdigit():
            n = int(selection_type)
            if len(selected_children) == n:
                return selected_children
        elif selection_type == "all":  # All children are selected
            return list(children)

        # use multi-agent solution to select children
        candidates = [item for item in children if item not in required_children]
        min_choices = constraints.get("min_choices", -1)
        selection_request = SelectionRequest(
            description=description,
            candidates=candidates,
            selection_type=selection_type,
            min_choices=min_choices,
        )
        self.shared_memory.set("update_task", True)

        # launch the agent discussion
        result = await self.launch_agent_discussion(selection_request)
        selected_children.extend(result)

        # Ensure "min_choices" constraint is satisfied
        min_choices = constraints.get("min_choices", 0)
        if len(selected_children) < min_choices:
            additional_needed = min_choices - len(selected_children)
            raise ValueError(
                f"Minimum choices not satisfied. Need {additional_needed} more choices."
            )

        # check whether selected children are valid
        for child in selected_children:
            if child not in children:
                raise ValueError(f"Selected child '{child}' is not valid.")

        return selected_children  # Return the selected children list

    async def _handle_direct_parameter_request(self, node: AdaptConfigNode, results_by_node: Dict[str, Any] = None, hparam_results_by_node: Dict[str, Any] = None) -> List[str]:
        """
        Handles the direct parameter request for a node in the graph.
        Unlike _handle_parameter_request which obtains hyperparameter ranges for HPO,
        this function obtains direct single values for each parameter.
        Args:
            node (AdaptConfigNode): The node for which the direct parameter request is being handled.
            results_by_node (Dict[str, Any]): A dictionary to store results by node.
            hparam_results_by_node (Dict[str, Any]): A dictionary to store hyperparameter results by node.
        Returns:
            List[str]: A list of children nodes that are selected based on the parameter request.
        """

        children = node.children
        parameters = node.parameters

        self.shared_memory.set("cur_node_parameter_defaults", parameters)
        user_query = self.shared_memory.get("user_task")
        base_llm = self.shared_memory.get("selected_base_llm", "")
        configs_selected_sofar = self.shared_memory.get("configs_selected_sofar")
        model_card_options = self.shared_memory._data.get('base_llm_options', {})

        direct_parameter_request = DirectParameterRequest(
            user_task=user_query,
            dataset_statistics=self.shared_memory.get("dataset_statistics"),
            base_llm=base_llm,
            configs_selected_sofar=configs_selected_sofar,
            cur_node_parameter_defaults=parameters,
            model_card_options=model_card_options,
        )
        self.shared_memory.set("update_task", True)
        result = await self.launch_agent_discussion(direct_parameter_request)

        # Post validation: extract direct values from LLM result
        direct_params = {}
        for param, details in parameters.items():
            if param in result:
                if param == "model_name_or_path":
                    selected_model = result[param]
                    # For direct_parameter nodes, use the model selection pipeline
                    # similar to _handle_parameter_request if base_llm is not set
                    if not base_llm:
                        try:
                            reasoning_prompt_args = {
                                "user_task": user_query,
                                "model_selection_kb": MODEL_SELECTION_KB,
                                "dataset_statistics": self.shared_memory.get("dataset_statistics"),
                                "base_llm_list": self.shared_memory.get("base_llm_list"),
                                "topk": self.cfg.hpo.get('model_topk', 1),
                            }
                            base_llm_reasoning_response = await self._model_client.invoke(
                                input=BASE_LLM_PROMPT_REASONING,
                                prompt_args=reasoning_prompt_args,
                            )
                            if os.path.exists(self.cfg.data.user_preference_file):
                                with open(self.cfg.data.user_preference_file, 'r') as f:
                                    user_preference = f.read()
                            else:
                                user_preference = "User has not specified any preference."

                            class BASE_LLM_PROMPT_v3_ResponseClass(BaseModel):
                                """Class for json response from llms"""
                                recommended_base_llm_list: List[str] = Field(
                                    description="A list of string describing the base llm model names."
                                )

                            prompt_args = {
                                "user_task": user_query,
                                "topk": self.cfg.hpo.get('model_topk', 1),
                                "model_selection_kb": MODEL_SELECTION_KB,
                                "dataset_statistics": self.shared_memory.get("dataset_statistics"),
                                "base_llm_list": self.shared_memory.get("base_llm_list"),
                                "model_name_or_path": selected_model,
                                "base_llm_reasoning": base_llm_reasoning_response,
                                "user_preference": user_preference,
                            }
                            model_name_response = await self._model_client.invoke(
                                input=BASE_LLM_PROMPT_v3,
                                prompt_args=prompt_args,
                                response_format=BASE_LLM_PROMPT_v3_ResponseClass,
                            )
                            final_selected_model = model_name_response.recommended_base_llm_list[0]
                        except Exception as e:
                            print("Exception: ", e)
                            traceback.print_exc()
                            final_selected_model = selected_model
                    else:
                        final_selected_model = selected_model

                    direct_params["model_name_or_path"] = final_selected_model
                    self.shared_memory.set("selected_base_llm", final_selected_model)
                else:
                    # For direct parameters, accept the value as-is (single value, not a range)
                    if isinstance(result[param], dict):
                        # LLM may have wrapped value in a dict; extract the value
                        if "value" in result[param]:
                            direct_params[param] = result[param]["value"]
                        elif "default" in result[param]:
                            direct_params[param] = result[param]["default"]
                        else:
                            direct_params[param] = result[param]
                    else:
                        direct_params[param] = result[param]
            else:
                # Use default value if LLM did not return this parameter
                direct_params[param] = parameters[param]["default"]

        # Store results (direct params go into results_by_node but NOT hparam_results_by_node
        # since these are fixed values, not ranges for HPO)
        results_by_node[node.name] = direct_params
        hparam_results_by_node[node.name] = direct_params
        configs_selected_sofar = self.shared_memory.get("configs_selected_sofar")
        if configs_selected_sofar is None:
            configs_selected_sofar = {}
        configs_selected_sofar.update(direct_params)
        self.shared_memory.set("configs_selected_sofar", configs_selected_sofar)

        return children

    async def _handle_parameter_request(self, node: AdaptConfigNode, results_by_node: Dict[str, Any] = None, hparam_results_by_node: Dict[str, Any] = None) -> List[str]:
        """
        Handles the parameter request for a node in the graph.
        This function processes the parameter request based on the node type,
        description, children, and parameters. It uses multi-agent discussion
        to select the appropriate parameters based on the provided defaults and constraints.
        Args:
            node (AdaptConfigNode): The node for which the parameter request is being handled.
            results_by_node (Dict[str, Any]): A dictionary to store results by node.
            hparam_results_by_node (Dict[str, Any]): A dictionary to store hyperparameter results by node.
        Returns:
            List[str]: A list of children nodes that are selected based on the parameter request.
        """

        children = node.children
        parameters = node.parameters

        self.shared_memory.set("cur_node_parameter_defaults", parameters)
        user_query = self.shared_memory.get("user_task")
        base_llm = self.shared_memory.get("selected_base_llm")
        configs_selected_sofar = self.shared_memory.get("configs_selected_sofar")
        model_card_options = self.shared_memory._data.get('base_llm_options', {})
        prompt_args = {
            "user_task": user_query,
            "base_llm": base_llm,
            "configs_selected_sofar": configs_selected_sofar,
            "cur_node_parameter_defaults": parameters,
            "model_card_options": model_card_options
        }

        # Obtain parameter range
        if base_llm == "":
            parameter_range_request = ParameterRangeRequest(
                user_task=user_query,
                dataset_statistics=self.shared_memory.get("dataset_statistics"),
                base_llm=self.shared_memory.get("base_llm_list"),
                configs_selected_sofar=configs_selected_sofar,
                cur_node_parameter_defaults=parameters,
                model_card_options=model_card_options,
            )
        else:
            parameter_range_request = ParameterRangeRequest(
                user_task=user_query,
                dataset_statistics=self.shared_memory.get("dataset_statistics"),
                base_llm=base_llm,
                configs_selected_sofar=configs_selected_sofar,
                cur_node_parameter_defaults=parameters,
                model_card_options=model_card_options,
            )                
        self.shared_memory.set("update_task", True)
        result = await self.launch_agent_discussion(parameter_range_request)

        class BASE_LLM_PROMPT_v2_ResponseClass(BaseModel):
            """Class for json response from llms"""

            recommended_base_llm: str = Field(
                description="A string describing the base llm model name."
            )   
        class BASE_LLM_PROMPT_v3_ResponseClass(BaseModel):
            """Class for json response from llms"""

            recommended_base_llm_list: List[str] = Field(
                description="A list of string describing the base llm model names."
            )   

        # Post validation
        param_ranges_from_llm = {}
        for param, details in parameters.items():
            if param in result:

                if param == "model_name_or_path":
                    selected_model = result[param]

                    try:
                        reasoning_prompt_args = {
                            "user_task": user_query,
                            "model_selection_kb": MODEL_SELECTION_KB,
                            "dataset_statistics": self.shared_memory.get("dataset_statistics"),
                            "base_llm_list": self.shared_memory.get("base_llm_list"),
                            "topk": self.cfg.hpo.get('model_topk', 1),
                        }
                        base_llm_reasoning_response = await self._model_client.invoke(
                            input = BASE_LLM_PROMPT_REASONING,
                            prompt_args = reasoning_prompt_args,
                        )
                        if os.path.exists(self.cfg.data.user_preference_file):
                            with open(self.cfg.data.user_preference_file, 'r') as f:
                                user_preference = f.read()
                        else:
                            user_preference = "User has not specified any preference."
                        prompt_args = {
                            "user_task": user_query,
                            "topk": self.cfg.hpo.get('model_topk', 1),
                            "model_selection_kb": MODEL_SELECTION_KB,
                            "dataset_statistics": self.shared_memory.get("dataset_statistics"),
                            "base_llm_list": self.shared_memory.get("base_llm_list"),
                            "model_name_or_path": selected_model,
                            "base_llm_reasoning": base_llm_reasoning_response,
                            "user_preference": user_preference,
                        }
                        model_name_response = await self._model_client.invoke(
                            input = BASE_LLM_PROMPT_v3,
                            prompt_args = prompt_args,
                            response_format = BASE_LLM_PROMPT_v3_ResponseClass,
                        )
                        final_selected_model = model_name_response.recommended_base_llm_list[0]
                    except Exception as e:
                        print("Exception: ", e)
                        traceback.print_exc()
                        final_selected_model = selected_model

                    param_ranges_from_llm["model_name_or_path"] = final_selected_model
                    self.shared_memory.set("selected_base_llm", final_selected_model)

                    continue

                param_distribution = self.shared_memory.get('parameter_distribution', {})
                if param in param_distribution:
                    try:
                        param_ranges_from_llm[param] = {}
                        param_ranges_from_llm[param]["type"] = param_distribution[param]["type"]
                        if param_ranges_from_llm[param]["type"]=="categorical":
                            param_ranges_from_llm[param]["choices"] = result[param]["choices"]
                        elif param_ranges_from_llm[param]["type"]=="int":
                            param_ranges_from_llm[param]["low"] = result[param]["low"]
                            param_ranges_from_llm[param]["high"] = result[param]["high"]
                        elif param_ranges_from_llm[param]["type"]=="float":
                            param_ranges_from_llm[param]["low"] = result[param]["low"]
                            param_ranges_from_llm[param]["high"] = result[param]["high"]
                        else:
                            raise ValueError
                    except Exception as e:
                        param_ranges_from_llm = self.validate_hyperparameters(result, param_ranges_from_llm, param)
                else:
                    param_ranges_from_llm = self.validate_hyperparameters(result, param_ranges_from_llm, param)
            else:
                param_ranges_from_llm[param] = parameters[param]["default"]
        hyperparameter_ranges_memory = self.shared_memory.get("hyperparameter_ranges", {})
        hyperparameter_ranges_memory.update(param_ranges_from_llm)
        self.shared_memory.set("hyperparameter_ranges", hyperparameter_ranges_memory)

        hparam_results_by_node[node.name] = param_ranges_from_llm
        results_by_node[node.name] = param_ranges_from_llm
        configs_selected_sofar = self.shared_memory.get("configs_selected_sofar")
        if configs_selected_sofar is None:
            configs_selected_sofar = {}
        configs_selected_sofar.update(param_ranges_from_llm)
        self.shared_memory.set("configs_selected_sofar", param_ranges_from_llm)

        return children

    async def process_node(
        self, node: AdaptConfigNode, results_by_node: Dict[str, Any] = None, hparam_results_by_node: Dict[str, Any] = None
    ) -> Any:
        # Implement the logic to process each node in the graph
        # This could involve executing tasks, checking conditions, etc.

        # For demonstration, we'll just return the node name
        """Handles different node types and applies constraints."""
        if not node:
            return None

        node_type = node.type
        description = node.description
        children = node.children
        constraints = node.constraints

        # update the UI
        self.ui_event_handler(node, type="node")

        self.shared_memory.set("planner_current_options", children)

        if node_type.startswith("select:"):
            # Handle selection request
            return await self._handle_selection_request(node)

        elif node_type == "not_available":
            return None  # Return None for unavailable nodes

        elif node_type == "parameter":
            return await self._handle_parameter_request(node, results_by_node, hparam_results_by_node)

        elif node_type == "direct_parameter":
            return await self._handle_direct_parameter_request(node, results_by_node, hparam_results_by_node)

        return None

    async def generate_pipeline(self):
        # Implement the planning logic here

        pipeline = AdaptPipeline(cfg=self.cfg)

        if not self.runtime:
            await self.init_team()

        visited = set()
        results_by_node = {}
        hparam_results_by_node = {}

        root = self.graph.get_root()
        stack = [root]

        print(f"DFS traversal starting from '{root}':")
        while stack:
            node_name = stack.pop()
            if node_name not in visited:
                node = self.graph.get_node(node_name)

                self.ui_event_handler(
                    f"Processing on node: {node_name}\n{"=" * 3}",
                    type="markdown",
                )

                # process the node
                children = await self.process_node(node, results_by_node, hparam_results_by_node)

                if "select" in node.type and len(children) > 0:
                    self.ui_event_handler(
                        "**Selection Result:**\n" + "\n".join([f"- {item}" for item in children]),
                        type="info",
                    )
                if "parameter" in node.type and node_name in hparam_results_by_node:
                    stringified_json = json.dumps(hparam_results_by_node[node_name], indent=4)
                    self.ui_event_handler(
                        f"**Parameter Result:**\n\n ```json \n {stringified_json} \n ```",
                        type="info",
                    )

                # mark the node as visited
                visited.add(node_name)

                # set the runtime children
                node.runtime_children = children

                if isinstance(
                    children, list
                ):  # If a list of children is returned, add them to stack
                    stack.extend(reversed(children))

        # Gather children results for each executable node
        for node_name in visited:
            node = self.graph.get_node(node_name)
            if node.executable:
                child_results, child_hparam_results = self.collect_descendant_results(
                    node_name, results_by_node, hparam_results_by_node
                )

                # Check if all descendant parameter nodes are direct_parameter type
                # If so, skip HPO since we have fixed values, not ranges
                skip_hpo = self._should_skip_hpo(node_name)

                # prepare the adapt step
                adapt_step = AdaptStep(
                    name=node_name,
                    description=node.description,
                    step_config=child_results,
                    step_hparam_config=child_hparam_results,
                    skip_hpo=skip_hpo,
                )
                pipeline.add_step(adapt_step)

        return pipeline

    def _should_skip_hpo(self, node_name: str) -> bool:
        """
        Check whether HPO should be skipped for a given executable node.
        HPO is skipped when all descendant parameter nodes are of type 'direct_parameter',
        meaning they produce fixed values rather than ranges for optimization.
        Args:
            node_name (str): The name of the executable node.
        Returns:
            bool: True if HPO should be skipped, False otherwise.
        """
        def _collect_param_node_types(name: str) -> List[str]:
            node = self.graph.get_node(name)
            types = []
            if node.type in ("parameter", "direct_parameter"):
                types.append(node.type)
            children = node.runtime_children or []
            for child in children:
                types.extend(_collect_param_node_types(child))
            return types

        param_types = _collect_param_node_types(node_name)
        # Skip HPO if there are parameter nodes and ALL of them are direct_parameter
        if param_types and all(t == "direct_parameter" for t in param_types):
            return True
        return False

    # Helper to recursively collect all descendant results
    def collect_descendant_results(
        self, node_name: str, results_by_node: Dict[str, Any], hparam_results_by_node: Dict[str, Any]
    ) -> List[Any]:
        """
        Collects all descendant results for a given node name.
        This function traverses the graph and collects results from all
        descendants of the specified node.
        """
        collected = {}
        collected_hparam = {}
        children = self.graph.get_node(node_name).runtime_children

        # If no children, return the collected results
        if not children:
            return collected, collected_hparam

        for child in children:
            if child in results_by_node:
                collected[child] = results_by_node[child]
            if child in hparam_results_by_node:
                collected_hparam[child] = hparam_results_by_node[child]
            child_collected, child_collected_hparam = self.collect_descendant_results(child, results_by_node, hparam_results_by_node)
            collected.update(child_collected)
            collected_hparam.update(child_collected_hparam)
        return collected, collected_hparam

    def get_plan_path(self) -> str:
        """
        Get the path to the plan file.
        Returns:
            str: The path to the plan file.
        """
        return os.path.join(self.cfg.general.workspace_path, "plan")

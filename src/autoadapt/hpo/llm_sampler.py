# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from __future__ import annotations

import asyncio
import threading
from typing import Any, Dict, List
from typing import TYPE_CHECKING
from unicodedata import category

from optuna.distributions import FloatDistribution, CategoricalDistribution
from optuna._transform import _SearchSpaceTransform
from optuna.distributions import BaseDistribution
from optuna.samplers import BaseSampler
from optuna.samplers._lazy_random_state import LazyRandomState
from optuna.trial import FrozenTrial
from pydantic import BaseModel, Field
from sympy import Float

from autoadapt.utils.llm import ChatCompletionModel
from autoadapt.utils.misc import run_async_in_thread


if TYPE_CHECKING:
    from optuna.study import Study


LLM_SAMPLER_PROMPT_TEMPLATE = """\
You are an expert in hyperparameter optimization.
You are given a set of hyperparameters and their corresponding values.
Please suggest a value for the following parameters:
{parameters}

Here is the past history of the hyperparameters and their values and the corresponding results:
{history}

Now you can provide your recommended hyperparameters and their values. Make sure the results included all the hyperparameters you are requested to suggest.
"""

LLM_SAMPLER_PROMPT_TEMPLATE_v2 = """\
You are an expert in hyperparameter optimization.
You are given a set of hyperparameters and their corresponding search space. There are also some parameters whose values have been fixed. You are also provided with history of parameter values and the results. Your task is to recommend some sample values for the hyperparameters for optimization along with the expected result for each trial.

Please suggest {num_trials} trials to experiment with values for the following parameters:
search_space = {variable_parameters}
Below are the fixed set of parameters:
{fixed_parameters}

Here is the past history of the hyperparameters and their values and the corresponding results ({metrics}):

{history}

Please provide the suggested parameter and the expected result in the following format ({num_trials} trials):
{
    "suggested_trials_to_experiment": [
        {
            "<parameter_1>": <value>,
            "<parameter_2>": <value>,
            ...
            "<parameter_n>": <value>,
            "result": <value>,
            "reasoning": ""
        },
        ...
    ]
}


Please strictly adhere to the above JSON format only. Now you can provide your recommended hyperparameters and their values for {num_trials} trials. Make sure the results included all the hyperparameters you are requested to suggest to run {num_trials} experiments.

"""

class LLMSampler(BaseSampler):
    """Sampler using LLM sampling.

    This sampler uses an LLM to recommend values for each hyperparameter based on the hyperparameter definitions,
    suggested ranges, and past trial results.
    """

    def __init__(
        self, model_client: ChatCompletionModel, search_space: Dict[str, Any]
    ) -> None:
        self.model_client = model_client
        self.search_space = search_space

    def infer_relative_search_space(
        self, study: Study, trial: FrozenTrial
    ) -> dict[str, BaseDistribution]:

        """
        Infer the search space. For LLM sampling, we use all the parameters in the search space.

        Args:
            study: Optuna study object.
            trial: Optuna trial object.
        Returns:
            A dictionary of search space for the trial.

            For example, it returns:
            search_space = {
                "sft_train.learning_rate": FloatDistribution(
                    low=1e-6,
                    high=5e-4,
                    log=False,
                ),
                "sft_train.per_device_train_batch_size": CategoricalDistribution(
                    choices=[4, 8, 16]
                ),
                "sft_train.lora_dropout": FloatDistribution(
                    low=0.05,
                    high=0.3,
                )
            }
        """

        # directly use the entire search space
        return self.search_space

    def sample_relative(
        self, study: Study, trial: FrozenTrial, search_space: dict[str, BaseDistribution]
    ) -> dict[str, Any]:
        """
        sample a set of parameters from the search space using LLM.
        
        Args:
            study: Optuna study object.
            trial: Optuna trial object.
            search_space: Search space for the trial.
        Returns:
            A dictionary of sampled parameters.
        """

        parameters = str(search_space)
        history = str(study.get_trials()[:-1])

        class HPValue(BaseModel):
            param_name: str = Field(description="The hyperparameter name")
            param_value: str = Field(description="The hyperparameter value")

        class HPOResult(BaseModel):
            analysis: str = Field(
                description="The analysis of the hyperparameter recommendation"
            )
            results: List[HPValue]

        if not history:
            history = "No history available."

        response = run_async_in_thread(
            self.model_client.invoke(
                input=LLM_SAMPLER_PROMPT_TEMPLATE,
                prompt_args={
                    "parameters": parameters,
                    "history": history,
                },
                response_format=HPOResult,
                source="hpo_sampler",
            )
        )

        # Generate the hyperparameter values
        hpo_result = {}
        for result in response.results:
            # Convert the parameter value to the correct type
            if isinstance(search_space[result.param_name], FloatDistribution):
                result.param_value = float(result.param_value)
            elif isinstance(search_space[result.param_name], CategoricalDistribution):
                category = search_space[result.param_name].choices
                category_type = type(category[-1])
                result.param_value = category_type(result.param_value)
            hpo_result[result.param_name] = result.param_value

        return hpo_result

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        """
        Sample a parameter independently from the search space.
        For LLM sampling, this is not used since all parameters are sampled via relative sampling.
        
        Args:
            study: Optuna study object.
            trial: Optuna trial object.
            param_name: Name of the parameter to sample.
            param_distribution: Distribution of the parameter to sample.
        Returns:
            Sampled parameter value.
        """

        # NOTE: This method should not be invoked for LLM sampling.
        search_space = {param_name: param_distribution}
        trans = _SearchSpaceTransform(search_space)
        trans_params = self._rng.rng.uniform(trans.bounds[:, 0], trans.bounds[:, 1])

        return trans.untransform(trans_params)[param_name]

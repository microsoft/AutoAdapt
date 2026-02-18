# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import asyncio
import threading
from typing import Any, Dict, List
from typing import TYPE_CHECKING
from unicodedata import category

import os
import sys
curdir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(curdir)

# Get the absolute path to acg.json relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HPARAMS_KNOWLEDGE_PATH = os.path.join(BASE_DIR, "../config/knowledge_hparams.md")
DEFAULT_HPARAMS_PATH = os.path.join(BASE_DIR, "../config/default_params_to_bootstrap.json")
with open(HPARAMS_KNOWLEDGE_PATH, 'r') as f:
    HPARAM_KNOWLEDGE = f.read()

from optuna.distributions import FloatDistribution, CategoricalDistribution
from optuna._transform import _SearchSpaceTransform
from optuna.distributions import BaseDistribution
from optuna.samplers import BaseSampler
from optuna.samplers._lazy_random_state import LazyRandomState
from optuna.trial import FrozenTrial
from pydantic import BaseModel, Field
from sympy import Float
from omegaconf import DictConfig
import numpy as np
import time
import json
import re

from autoadapt.utils.llm import ChatCompletionModel
from autoadapt.utils.misc import run_async_in_thread

from gaussian_process import GPWrapper
import torch
from sklearn.preprocessing import LabelEncoder
from torch.optim import LBFGS

import math

import gpytorch
import optuna

if TYPE_CHECKING:
    from optuna.study import Study


# This sampler uses the LLM to bootstrap samples (one param at a time) which is used to fit a GP model. The GP model is then used to suggest the next best sample.

LLM_SAMPLER_FOR_GP_PROMPT_TEMPLATE = """\
You are an expert in hyperparameter optimization.
You are given a set of hyperparameters and their corresponding search space. You are also provided with history of parameter values and the results. Your task is to recommend some sample values for the hyperparameters for optimization along with the expected result (min and max) along with the confidence (0-1) for each trial.

Below are some guidelines and best practices for sampling some of the hyperparameters

{hparam_knowledge}

Below is some information on the model, optimizer, dataset and user task:
Model: {model_name}
Optimizer: {optimizer}
User task: {user_task}
Dataset statistics:
{data_stats}

Please suggest {num_trials} trials to experiment with values for the following parameters:
search_space = {parameters}

Here is the past history of the hyperparameters and their values and the corresponding results ({metrics} ({metrics_desc})):

{history}

Following is the derived parameter wise trend data from the above historical evaluation:
{paramwise_result_trends}

If the historical results are available, ONLY VARY ONE PARAMETER at a time to estimate the results. For example, if results from at least one run are provided above, keep varying ONE parameter like epoch (or batch size or learning rate and so on) and estimate the result from the trend you notice or estimate from knowledge. The aim is to use your ML knowledge and historical data to predict the trend parameter wise and reduce hallucination in the estimated result.

Below are the approaches already tried:
{tried_approaches}
Please explore newer and diverse parameter spaces than the ones above.

Please provide the suggested parameter and the expected minimum and maximum result along with the confidence in the following format ({num_trials} trials):
[
        {{
            "<parameter_1>": <value>,
            "<parameter_2>": <value>,
            ...
            "<parameter_n>": <value>,
            "result_metric_min": <value>,
            "result_metric_max": <value>,
            "reasoning": "",
            "result_metric_confidence": <float between 0 and 1> # higher the better confidence
        }},
        ...
]
Please ensure to have all the parameter keys as in the historical data specifically:
{param_names}.

Now you can provide your recommended hyperparameters and their values for {num_trials} trials. Make sure the results include all the hyperparameters you are requested to suggest to run {num_trials} experiments and keep changing  one parameter per trial from the historical data if available.

"""

LLM_SAMPLER_PROMPT_TEMPLATE = """\
You are an expert in hyperparameter optimization.
You are given a set of hyperparameters and their corresponding search space. You are also provided with history of parameter values and the results. Your task is to recommend some sample values for the hyperparameters for optimization along with the expected result for each trial.

Below are some guidelines and best practices for sampling some of the hyperparameters

{hparam_knowledge}

Below is some information on the model, optimizer, dataset and user task:
Model: {model_name}
Optimizer: {optimizer}
User task: {user_task}
Dataset statistics:
{data_stats}

Please suggest {num_trials} trials to experiment with values for the following parameters:
search_space = {parameters}

Here is the past history of the hyperparameters and their values and the corresponding results ({metrics} ({metrics_desc})):

{history}

Following is the derived parameter wise trend data from the above historical evaluation:
{paramwise_result_trends}

Please provide the suggested parameter and the expected result in the following format ({num_trials} trials):
[
        {{
            "<parameter_1>": <value>,
            "<parameter_2>": <value>,
            ...
            "<parameter_n>": <value>,
            "result_metric": <value>,
            "reasoning": ""
        }},
        ...
]
Please ensure to have all the parameter keys as in the historical data specifically:
{param_names}.


Now you can provide your recommended hyperparameters and their values for {num_trials} trials. Make sure the results included all the hyperparameters you are requested to suggest to run {num_trials} experiments.

"""

LLM_SAMPLER_FROM_GPRESULTS_PROMPT_TEMPLATE = """\
You are an expert in hyperparameter optimization.
You are given a set of hyperparameters and their corresponding search space. You are also provided with history of parameter values and the results using actual finetuning and evaluation of the model using corresponding parameters. Further you will be given a set of parameters on which the results have been estimated using a Gaussian Process (GP) model. Your task is to select ONE parameter set for actual finetuning and evaluation.

Below are some guidelines and best practices for sampling some of the hyperparameters

{hparam_knowledge}

Below is some information on the model, optimizer, dataset and user task:
Model: {model_name}
Optimizer: {optimizer}
User task: {user_task}
Dataset statistics:
{data_stats}

Below are the parameters:
search_space = {parameters}

Here is the past history of the hyperparameters and their values and the corresponding results ({metrics} ({metrics_desc})):

{history}

Following is the derived parameter wise trend data from the above historical evaluation:
{paramwise_result_trends}

Below is the parameters and the results as estimated by the GP (we refer to them as "GP estimates"). It also contains the "index" of the GP estimate, which is to be used when recommending the corresponding parameter set.

{gp_estimates}

Please provide the recommended parameter set index in the following format:
{{
    "index": <integer index of the parmeter set corresponding to the GP estimates>
    "parameter_set_list": [ # copy from the corresponding GP parameter
        {{ 
        "param_name": <value>,
        "param_value": <value>,
        }},
    ...]
    "reasoning": ""
}}


Consider the mean and variance (uncertainty) of the gp estimated results when making the decision. Ensure to balance exploitation with exploration. For example if two parameter sets have almost similar values that are optimal for estimated results prefer the parameter set which is further away from the parameter sets that is explored. Consider that finetuning and evaluation is costly and so the results greatly depend on the judgement made at this step. So think step by step and provide the recommendation. Now you can provide your recommended hyperparameter set index in the JSON format above.

Begin:

"""

def optimize_GP(model, likelihood, x_param, contraints={}, var_scale=1.0):
    """
    Optimize the input to maximize the GP's posterior mean using L-BFGS.
    Args:
        model: Trained GP model.
        likelihood: Likelihood associated with the GP model.
        x_param: Initial input tensor to optimize (1D tensor).
    Returns:
        optimal_x: Optimized input tensor that maximizes the GP's posterior mean.
    """
    # Define UCB objective: maximize posterior mean + variance ⇒ minimize negative (mean + variance)
    def objective_function(x_param):
        x_in = x_param.unsqueeze(0)  # shape (1, 1) for 1D input
        # Keep autograd ON to get ∂/∂x
        with gpytorch.settings.fast_pred_var():
            pred = likelihood(model(x_in))
        # loss = -pred.mean.squeeze()   # scalar
        loss = -(pred.mean + var_scale * pred.variance).squeeze()   # scalar
        return loss

    # Optimizable input
    x = torch.nn.Parameter(torch.tensor(x_param, dtype=torch.float32))

    optimizer = LBFGS([x], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = objective_function(x)
        loss.backward()               # computes ∂loss/∂x
        return loss

    # One `step` runs up to `max_iter` inner iterations, so no outer loop is required.
    optimizer.step(closure)

    optimal_x = x.detach()
    print(f"Optimal input: {optimal_x}")

    return optimal_x



class LLMGPSampler(BaseSampler):
    """Sampler using LLM sampling.

    This sampler uses an LLM to recommend values for each hyperparameter based on the hyperparameter definitions,
    suggested ranges, and past trial results.
    """

    def __init__(
        self, model_client: ChatCompletionModel, search_space: Dict[str, Any], cfg: DictConfig, code_config: DictConfig, shared_memory: SharedMemory = {}
    ) -> None:
        self.model_client = model_client
        self.search_space = search_space
        self.cfg = cfg
        self.code_config = code_config
        self.shared_memory = shared_memory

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

    def obtain_parameters_from_list(self, param_list: List, default_params_dict: dict = {}):
        if len(default_params_dict)==0:
            param_names = [param.param_name for param in param_list]
        else:
            param_names = [key for key in default_params_dict.keys()]
        param_names.sort()
        param_dict = {}
        param_values = []
        for param in param_list:
            param_dict[param.param_name] = param.param_value
        for param_name in param_names:
            param_values.append(param_dict.get(param_name, default_params_dict[param_name]))
        return param_values

    def obtain_result_trends(self, hpo_trials):

        trend_dict = {}
        for trial in hpo_trials:
            param_dict = trial._params
            if len(param_dict)==0:
                continue
            result = trial.values[0]
            for param_name, param_value in param_dict.items():
                if param_name not in trend_dict:
                    trend_dict[param_name] = {
                        "param_values": [],
                        "results": [],
                        "trend": ""
                    }
                trend_dict[param_name]["param_values"].append(param_value)
                trend_dict[param_name]["results"].append(result)
        for param_name, trend_data in trend_dict.items():
            sorted_indices = np.argsort(trend_data["param_values"])
            sorted_trend_param_values = []
            sorted_trend_results = []
            for idx in sorted_indices:
                sorted_trend_param_values.append(trend_data["param_values"][idx])
                sorted_trend_results.append(trend_data["results"][idx])
            trend_data["param_values"] = sorted_trend_param_values
            trend_data["results"] = sorted_trend_results
            
            # Check if parameter values are numeric before computing gradient
            try:
                # Attempt to convert to float array
                numeric_param_values = np.array(trend_data["param_values"], dtype=float)
                grad = np.gradient(trend_data["results"], numeric_param_values)
                pos_trend = (grad>=0).all()
                neg_trend = (grad<=0).all()
                low = trend_data["param_values"][0]
                high = trend_data["param_values"][-1]
                if pos_trend and neg_trend:
                    trend_data["trend"] = f"No variation in results for parameter {param_name} in range {low} to {high}"
                elif pos_trend:
                    trend_data["trend"] = f"Increasing trend in results for parameter {param_name} in range {low} to {high}"
                elif neg_trend:
                    trend_data["trend"] = f"Decreasing trend in results for parameter {param_name} in range {low} to {high}"
                else:
                    trend_data["trend"] = f"Non-monotonic variation in results for parameter {param_name} in range {low} to {high}"
            except (ValueError, TypeError):
                # Parameter is categorical/non-numeric, skip gradient computation
                unique_values = len(set(trend_data["param_values"]))
                trend_data["trend"] = f"Categorical parameter {param_name} with {unique_values} unique value(s) explored"
            
        return trend_dict

    def obtain_parameters_from_dict(self, param_dict: Dict, default_params_dict: dict = {}):
        if len(default_params_dict)==0:
            param_names = list(param_dict.keys())
        else:
            param_names = list(default_params_dict.keys())
        param_names.sort()
        param_values = []
        for param_name in param_names:
            param_values.append(param_dict.get(param_name, default_params_dict[param_name]))
        return param_values, param_names

    def obtain_gp(self, hpo_trials: List, llm_bootstrapped_results_list, upsampling_factor: int = 1.0, best_trial={}):
        train_x = []
        train_y = []
        bootstrapped_train_x = []
        bootstrapped_train_y = []
        label_encoder_dict = {}
        for idx, result in enumerate(llm_bootstrapped_results_list):
            try:
                cur_train_y = float(result.result_metric_min) + (float(result.result_metric_max)-float(result.result_metric_min))*float(result.result_metric_confidence)
            except Exception as e:
                print("Exception: ", e)
                import traceback;traceback.print_exc()
                continue
            cur_train_x = self.obtain_parameters_from_list(result.results, default_params_dict=best_trial)
            for param_idx, value in enumerate(cur_train_x):
                if param_idx in label_encoder_dict:
                    cur_train_x[param_idx] = label_encoder_dict[param_index]["encoder"].fit([value])
                else:
                    if cur_train_x[param_idx].lower()=='true':
                        cur_train_x[param_idx] = 1.0
                    elif cur_train_x[param_idx].lower()=='false':
                        cur_train_x[param_idx] = 0.0
                    else:
                        cur_train_x[param_idx] = float(cur_train_x[param_idx])
            bootstrapped_train_x.append(cur_train_x)
            bootstrapped_train_y.append(cur_train_y)
        
        param_names = []
        for trial in hpo_trials:
            param_dict = trial._params
            if len(param_dict)==0:
                continue
            param_values, param_names = self.obtain_parameters_from_dict(param_dict, default_params_dict=best_trial)
            float_values = []
            for param_index, value in enumerate(param_values):
                try:
                    float_values.append(float(value))
                except Exception as e:
                    float_values.append(value)
                    if param_index not in label_encoder:
                        label_encoder_dict[param_index] = {
                            "values": [],
                            "encoder": LabelEncoder(),
                            "transformed_values": []
                        }
                    label_encoder_dict[param_index]["values"].append(value)
            train_x.append(param_values)
            train_y.append(trial.values[0]) # TODO: handle multiple metrics
        train_x = train_x*math.ceil(upsampling_factor*len(bootstrapped_train_x)*1.0/len(train_x))
        train_y = train_y*math.ceil(upsampling_factor*len(bootstrapped_train_y)*1.0/len(train_y))
        np_train_x = np.array(train_x)
        for param_idx, le_data in label_encoder_dict.items():
            le_data["encoder"] = le_data["encoder"].fit(le_data["values"])
            transformed_param_values = le_data["encoder"].transform(le_data["values"])
            np_train_x[:,param_idx] = transformed_param_values
        np_train_x = np_train_x.astype(np.float32)
        np_bootstrapped_train_x = np.array(bootstrapped_train_x)
        all_train_x = np.concatenate((np_train_x, np_bootstrapped_train_x), axis=0).astype(np.float32)
        train_y.extend(bootstrapped_train_y)
        all_train_y = np.array(train_y)
        indices = np.arange(0,len(all_train_y))
        np.random.shuffle(indices)
        all_train_x_shuffled = all_train_x[indices]
        all_train_y_shuffled = all_train_y[indices]
        torch_train_x = torch.tensor(all_train_x_shuffled).to(torch.float32)
        torch_train_y = torch.tensor(all_train_y_shuffled).to(torch.float32)
        gp = GPWrapper(torch_train_x, torch_train_y)
        return gp, label_encoder_dict, param_names

    def iterative_llm_prompting_for_sampling(self, prompt_template, prompt_args, source, format, max_samples=100, max_bootstrap_iter=12, **kwargs):

        llm_bootstrapped_results_list = []
        iter_num = 0
        max_bootstrap_iter = max_bootstrap_iter
        num_bootstrap_trials = max_samples
        while True:
            gp_bootstrap_response = run_async_in_thread(
                self.model_client.invoke(
                    input=prompt_template,
                    prompt_args=prompt_args,
                    response_format=format,
                    source=source,
                )
            )
            llm_bootstrapped_results_list.extend(gp_bootstrap_response.results_list)
            iter_num += 1
            if len(llm_bootstrapped_results_list) >= num_bootstrap_trials or iter_num >= max_bootstrap_iter:
                break
            if "tried_approaches" in prompt_args:
                _tried_approaches = []
                for result in gp_bootstrap_response.results_list:
                    _tried_approaches.append(result.reasoning)
                prompt_args["tried_approaches"].extend(_tried_approaches)
        return llm_bootstrapped_results_list

    def obtain_best_trial_from_history(self, trials, search_space={}):
        result_values = []
        for trial in trials:
            result_values.append(trial.values[0])
        best_trial_index = np.argmax(result_values)
        best_trial = trials[best_trial_index]
        best_params = {}
        if len(search_space)>0:
            params = search_space
            for param in params:
                best_params[param] = best_trial.params[param]
        else:
            best_params = best_trial.params
        return best_params

    def project_optimal_sol_to_search_space(self, optimal_val, search_space, ordered_param_names):
        projection = []
        if len(ordered_param_names)==0:
            return optimal_val
        for idx, param_name in enumerate(ordered_param_names):
            param_val = optimal_val[idx]
            if param_name in search_space:
                distribution = search_space[param_name]
                if isinstance(distribution, optuna.distributions.FloatDistribution):
                    projection.append(float(param_val.clamp(distribution.low, distribution.high).item()))
                elif isinstance(distribution, optuna.distributions.IntDistribution):
                    projection.append(int(param_val.clamp(distribution.low, distribution.high).item()))
                elif isinstance(distribution, optuna.distributions.CategoricalDistribution):
                    # TODO: handle string choices
                    if isinstance(distribution.choices[0], bool):
                        distribution_choices = [1.0 if choice else 0.0 for choice in distribution.choices]
                    else:
                        distribution_choices = distribution.choices
                    closest_choice = min(distribution_choices, key=lambda x: abs(x - param_val))
                    projection.append(closest_choice)
                else:
                    projection.append(param_val)
        return projection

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

        if len(study.get_trials()[:-1])>=2:
            paramwise_result_trends = self.obtain_result_trends(study.get_trials()[:-1])
        else:
            paramwise_result_trends = "No trend data yet as we need at least two evaluatio points to obtain the trend. Please rely on best practices and your ML knowledge."

        class HPValue(BaseModel):
            param_name: str = Field(description="The hyperparameter name")
            param_value: str = Field(description="The hyperparameter value")
        class HPOSingleResult(BaseModel):
            reasoning: str = Field(
                description="The reason and analysis of the hyperparameter recommendation"
            )
            result_metric: str = Field(
                description=f"The output metric value ({self.cfg.hpo.hpo_metric}) predicted by the LLM using the current set of hyperparameter recommendation"
            )
            results: List[HPValue]
        class HPOResult(BaseModel):
            results_list: List[HPOSingleResult]


        class BootstrapSingleResult(BaseModel):
            reasoning: str = Field(
                description="The reason and analysis of the hyperparameter recommendation"
            )
            result_metric_min: str = Field(
                description=f"The minimum of the output metric value ({self.cfg.hpo.hpo_metric}) predicted by the LLM using the current set of hyperparameter recommendation"
            )
            result_metric_max: str = Field(
                description=f"The maximum of the output metric value ({self.cfg.hpo.hpo_metric}) predicted by the LLM using the current set of hyperparameter recommendation"
            )
            result_metric_confidence: str = Field(
                description=f"The confidence of the output metric value ({self.cfg.hpo.hpo_metric}) predicted by the LLM using the current set of hyperparameter recommendation (0-1)"
            )
            results: List[HPValue]
        class BootstrapResult(BaseModel):
            results_list: List[BootstrapSingleResult]

        class SelectionResult(BaseModel):
            reasoning: str = Field(
                description="The reason and analysis of the selected hyperparameter recommendation"
            )
            index: int = Field(
                description=f"The index of the GP estimate to select for finetuning and evaluation"
            )
            parameter_set_list: List[HPValue]

        if not history:
            history = "No history available."

        metric = self.cfg.hpo.hpo_metric
        metric_desc = self.cfg.hpo.hpo_metric_desc
        if metric_desc is None:
            metric_desc = "higher the better"

        if hasattr(self.code_config, "dpo_train"):
            model_name = self.code_config.dpo_train.model_name_or_path
        else:
            model_name = self.code_config.sft_train.model_name_or_path

        llm_bootstrapped_results_list = []
        tried_approaches = []
        if len(study.get_trials()[:-1])>self.cfg.hpo.min_exploration_before_gp:
            prompt_args={
                            "parameters": parameters,
                            "history": history,
                            "param_names": search_space.keys(),
                            "tried_approaches": tried_approaches,
                            "num_trials": 30,
                            "metrics": metric,
                            "metrics_desc": metric_desc,
                            "hparam_knowledge": HPARAM_KNOWLEDGE,
                            "model_name": model_name,
                            "optimizer": "AdamW", # TODO: set in config
                            "user_task": self.shared_memory.get("user_task"),
                            "data_stats": self.shared_memory.get("dataset_statistics"),
                            "paramwise_result_trends": paramwise_result_trends
                        }
            llm_bootstrapped_results_list = self.iterative_llm_prompting_for_sampling(LLM_SAMPLER_FOR_GP_PROMPT_TEMPLATE, prompt_args, "bootstrap_hpo_sampler", BootstrapResult, max_samples=100, max_bootstrap_iter=3, tried_approaches=tried_approaches)

        prompt_args={
                    "parameters": parameters,
                    "history": history,
                    "param_names": search_space.keys(),
                    "num_trials": 100,
                    "metrics": metric,
                    "metrics_desc": metric_desc,
                    "hparam_knowledge": HPARAM_KNOWLEDGE,
                    "model_name": model_name,
                    "optimizer": "AdamW", # TODO: set in config,
                    "user_task": self.shared_memory.get("user_task"),
                    "data_stats": self.shared_memory.get("dataset_statistics"),
                    "paramwise_result_trends": paramwise_result_trends
                }
        sampler_response_results_list = self.iterative_llm_prompting_for_sampling(LLM_SAMPLER_PROMPT_TEMPLATE, prompt_args, "hpo_sampler", HPOResult, max_samples=10, max_bootstrap_iter=1)

        if history=='[]' or len(study.get_trials()[:-1])<=self.cfg.hpo.min_exploration_before_gp:
            gp_preds_list = []
            gp_estimates = []
        else:
            best_trial = self.obtain_best_trial_from_history(study.get_trials()[:-1], search_space=search_space)
            gaussian_process, label_encoder_dict, ordered_param_names = self.obtain_gp(study.get_trials()[:-1], llm_bootstrapped_results_list, upsampling_factor=1.0, best_trial=best_trial) 
            gaussian_process.train()
            gp_preds_list = []
            gp_estimates = []
            for idx, result in enumerate(sampler_response_results_list):
                test_x = self.obtain_parameters_from_list(result.results, default_params_dict=best_trial)
                for param_idx, value in enumerate(test_x):
                    if param_idx in label_encoder_dict:
                        test_x[param_idx] = label_encoder_dict[param_index]["encoder"].fit([value])
                    else:
                        if test_x[param_idx].lower()=='true':
                            test_x[param_idx] = 1.0
                        elif test_x[param_idx].lower()=='false':
                            test_x[param_idx] = 0.0
                        else:
                            test_x[param_idx] = float(test_x[param_idx])
                y_guess = torch.tensor(self.get_float(result.result_metric))
                np_test_x = np.array([test_x]).astype(np.float32)
                test_x = torch.tensor(np_test_x).to(torch.float32)
                gp_preds = gaussian_process.infer_preds(test_x)
                gp_preds_list.append(gp_preds.mean)
                gp_estimates.append({
                    "index": idx,
                    "parameters_list": result.results,
                    "gp_estimated_result_mean": gp_preds.mean,
                    "gp_estimated_result_variance": gp_preds.variance
                })

        # Generate the hyperparameter values
        hpo_result = {}
        result_metrics = []
        raw_result_metrics = []
        for idx, result in enumerate(sampler_response_results_list):
            if len(gp_preds_list)==0:
                result_metrics.append(self.get_float(result.result_metric))
            else:
                result_metrics.append(gp_preds_list[idx].detach().numpy())
            raw_result_metrics.append(result.result_metric)
        print("***"*10)
        print("Raw result metrics predicted by LLM: ", raw_result_metrics)
        print("GP guessed results: ", result_metrics)

        max_idx = np.argmax(result_metrics)
        best_result = sampler_response_results_list[max_idx].results
        print("best result val, params: ", result_metrics[max_idx], best_result)
        print("***"*10)

        if len(gp_estimates)==0:
            selected_results = best_result
        else:
            optimized_x_list = []
            optimized_gp_estimates = []
            for sampled_param_idx in range(test_x.shape[0]):
                cur_test_x = test_x[sampled_param_idx,:]
                optimized_x = optimize_GP(gaussian_process.model, gaussian_process.likelihood, cur_test_x)
                optimized_x_projected = self.project_optimal_sol_to_search_space(optimized_x, search_space, ordered_param_names)
                org_gp_preds = gaussian_process.infer_preds(cur_test_x.unsqueeze(0))
                projected_gp_preds = gaussian_process.infer_preds(torch.tensor([optimized_x_projected]))
                optimized_gp_estimates.append({
                    "index": sampled_param_idx,
                    "sampled_parameters_list": cur_test_x,
                    "sampled_gp_estimated_result_mean": org_gp_preds.mean,
                    "sampled_gp_estimated_result_variance": org_gp_preds.variance,
                    "projected_parameters_list": optimized_x_projected,
                    "projected_gp_estimated_result_mean": projected_gp_preds.mean,
                    "projected_gp_estimated_result_variance": projected_gp_preds.variance
                })
            print("optimized_gp_estimates: ", optimized_gp_estimates)

            selection_response = run_async_in_thread(
                self.model_client.invoke(
                    input=LLM_SAMPLER_FROM_GPRESULTS_PROMPT_TEMPLATE,
                    prompt_args={
                        "parameters": parameters,
                        "history": history,
                        "gp_estimates": optimized_gp_estimates,
                        "metrics": metric,
                        "metrics_desc": metric_desc,
                        "hparam_knowledge": HPARAM_KNOWLEDGE,
                        "model_name": model_name,
                        "optimizer": "AdamW", 
                        "user_task": self.shared_memory.get("user_task"),
                        "data_stats": self.shared_memory.get("dataset_statistics"),
                        "paramwise_result_trends": paramwise_result_trends
                    },
                    response_format=SelectionResult,
                    source="selection_sampler",
                )
            )
            selected_result_index = selection_response.index
            print("Selected index: ", selected_result_index)
            print("Output selected params: ", selection_response.parameter_set_list)
            print("Gp estimates: ", gp_estimates[selected_result_index])
            selected_results = gp_estimates[selected_result_index]["parameters_list"]

        for result in selected_results:
            # Convert the parameter value to the correct type
            if isinstance(search_space[result.param_name], FloatDistribution):
                result.param_value = float(result.param_value)
            elif isinstance(search_space[result.param_name], CategoricalDistribution):
                category = search_space[result.param_name].choices
                category_type = type(category[-1])
                result.param_value = category_type(result.param_value)
            hpo_result[result.param_name] = result.param_value

        if len(study.get_trials()[:-1])==0 and self.cfg.hpo.use_default_params_to_bootstrap:
            with open(DEFAULT_HPARAMS_PATH, 'r') as f:
                default_params_dict = json.load(f)
            print(f"Checking default params in {DEFAULT_HPARAMS_PATH} for model {model_name}...")
            if model_name in default_params_dict:
                default_params = default_params_dict[model_name]
                for param_name, _ in hpo_result.items():
                    base_param_name = param_name.split(".")[-1]
                    if base_param_name in default_params:
                        hpo_result[param_name] = default_params[base_param_name]

                self.shared_memory.set("default_params", hpo_result)

        print("== hpo_result:")
        print(hpo_result)
        return hpo_result

    def get_float(self, text: str) -> float:
        """
        Returns the float metric from a string (eg. 90.4% -> 90.4)
        """
        pattern = r"[-+]?\d*\.\d+|\d+"
        floats = re.findall(pattern, text)
        float_list = [float(f) for f in floats]
        return float_list[0]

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
        _rng = np.random.default_rng(int(time.time()))
        trans_params = _rng.uniform(trans.bounds[:, 0], trans.bounds[:, 1])
        # trans_params = self._rng.rng.uniform(trans.bounds[:, 0], trans.bounds[:, 1])

        return trans.untransform(trans_params)[param_name]

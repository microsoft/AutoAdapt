# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import code
import contextlib
import copy
import os
import shutil
from omegaconf import DictConfig, OmegaConf
import optuna
import optunahub
from optuna.samplers import RandomSampler
from autoadapt.adapt.adapt_step import AdaptStep
from autoadapt.adapt.base_executor import Executor
from autoadapt.evaluate.evaluator import Evaluator
from autoadapt.hpo.llm_sampler import LLMSampler
from autoadapt.hpo.llm_surrogate_sampler import LLMSurrogateSampler
from autoadapt.hpo.llm_gp_sampler import LLMGPSampler
from autoadapt.utils.code import load_code_mapping, mapping_code_template
from autoadapt.utils.hpo import extract_search_space, nest_flat_dict, suggest_from_cfg
from autoadapt.utils.misc import copy_folder_excluding_subfolder, tee_output
from autoadapt.utils.llm import ChatCompletionModel
from autoadapt.hpo.coreset_selection import RandomCoresetSelector, EmbeddingCoresetSelector
from autoadapt.memory.shared_memory import SharedMemory
import torch
import json

import runpy
from pathlib import Path
import traceback

import gc

# Get the absolute path to code_mapping and code template relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_MAPPING_PATH = os.path.join(BASE_DIR, "../config/code_mapping.yaml")
CODE_TEMPLATE_PATH = os.path.join(BASE_DIR, "../template")


class HpoExecutor(Executor):

    def __init__(self, cfg: DictConfig, model_client: ChatCompletionModel, shared_memory: SharedMemory = {}, **kwargs):

        # initialize the base class
        super().__init__(cfg, **kwargs)

        # load code_mapping config
        self.code_mapping_config = load_code_mapping(CODE_MAPPING_PATH)

        # initialize the model client
        self.model_client = model_client

        # coreset selector
        if cfg.hpo.coreset_selection_method == "random":
            self.coreset_selector = RandomCoresetSelector(cfg)
        else:
            self.coreset_selector = EmbeddingCoresetSelector(cfg) # uncomment this line if embedding based submodular coreset selection to be used

        # evaluator
        self.evaluator = Evaluator(cfg)

        self.shared_memory = shared_memory

    def get_execution_status(self, step: AdaptStep):
        """
        Get the status of the step.
        Args:
            step (AdaptStep): The step to check.
        Returns:
            str: The status of the step. Four possible values:
                - "Not started": The step has not been started yet.
                - "Running": The step is currently running.
                - "Success": The step has completed successfully.
                - "Failed": The step has failed.
        """
        # return the status in the status file
        status_file = os.path.join(self.get_hpo_path(step), "status.txt")
        if os.path.exists(status_file):
            with open(status_file, "r") as f:
                status = f.read()
                return status
        return "Not started"

    def run_step(self, step: AdaptStep):
        """
        Run the step with hyperparameter otimization.
        Args:
            step (AdaptStep): The step to run.
        Returns:
            None
        """
        # clean the HPO path before execution
        hpo_path = self.get_hpo_path(step)
        if os.path.exists(hpo_path):
            shutil.rmtree(hpo_path)
        os.makedirs(hpo_path, exist_ok=True)

        # prepare the HPO environment including code and config
        code_config: DictConfig = self.prepare_code(step)

        # write the in progress status to the status file
        status_file = os.path.join(self.get_hpo_path(step), "status.txt")
        with open(status_file, "w") as f:
            f.write(f"In Process")

        # execute the code
        output_log = os.path.join(self.get_hpo_path(step), "log.txt")
        status = "Success"
        with tee_output(output_log):
            try:
                self.execute(step, code_config)
            except Exception as e:
                status = "Failed"
                traceback.print_exc()

        # write the status to the status file
        with open(status_file, "w") as f:
            f.write(f"{status}")

    def prepare_code(self, step: AdaptStep) -> DictConfig:
        """
        Prepare the code for the step.
        Args:
            step (AdaptStep): The step to prepare the code for.
            dst_path (str): The destination path for the code.
        Returns:
            DictConfig: The configuration for the step.
        """

        # prepare the code for the step
        template_code_base = mapping_code_template(self.code_mapping_config, step)
        template_code_path = os.path.join(CODE_TEMPLATE_PATH, template_code_base)

        hpo_code_path = os.path.join(self.get_hpo_path(step), "code")

        # copy the code excluding the original configuration
        copy_folder_excluding_subfolder(
            src=template_code_path, dst=hpo_code_path, exclude_subfolder="conf"
        )

        # generate the new configuration file by merging the default configuration with the user configuration
        config_path = os.path.join(hpo_code_path, "conf")
        os.makedirs(config_path, exist_ok=True)

        # prepare the code configuration
        code_config = self._prepare_hpo_config(self.cfg, step)

        # save the default configuration to a file
        config_file_path = os.path.join(hpo_code_path, "conf", "config.yaml")
        OmegaConf.save(code_config, config_file_path)

        self.ui_event_handler("HPO code and configuration created")
        self.ui_event_handler(OmegaConf.to_container(code_config, resolve=True), type="json")
        return code_config

    def _prepare_hpo_config(self, app_config: DictConfig, step: AdaptStep) -> DictConfig:
        """Generate the configuration for the step."""

        # default configuration
        hpo_path = self.get_hpo_path(step)
        default_config = {
            "general": {
                "project_path": app_config.general.project_path,
                "output_path": hpo_path,
                "model_path": os.path.join(hpo_path, "model"),
                "debug": app_config.general.debug,
                "save_model": False,
                "use_gpu": app_config.general.use_gpu,
                "logs_path": app_config.general.logs_path,
                "workspace_path": app_config.general.workspace_path,
                "task_description": app_config.general.task_description,
            },
            "data": app_config["data"],
            "llm": app_config["llm"],
            "user_task": app_config["data"]["user_task"],
            "hpo": app_config["hpo"],
            "evaluation": app_config["evaluation"],
        }
        default_config = OmegaConf.create(default_config)

        # merge the default configuration with the step configuration
        code_config = OmegaConf.merge(step.step_hparam_config, default_config)

        return code_config

    def export_optimized_config(self, study: optuna.Study, original_cfg: DictConfig, output_file: str):
        """
        Export the optimized configuration to a file.
        Args:
            study (optuna.Study): The Optuna study object containing the optimization results.
            step (AdaptStep): The step for which the configuration is being optimized.
        Returns:
            None
        """
        # Get the best trial
        best_trial = study.best_trial

        # Create a dictionary to store the best parameters
        best_params = {key: value for key, value in best_trial.params.items()}

        # convert the best parameters to a DictConfig
        nested_dict = nest_flat_dict(best_params)
        best_params_cfg = OmegaConf.create(nested_dict)

        # Merge the best parameters with the original configuration
        merged_cfg = OmegaConf.merge(original_cfg, best_params_cfg)

        # Save the best parameters to a config file
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            OmegaConf.save(merged_cfg, f)

    def get_hpo_path(self, step: AdaptStep) -> str:
        """
        Get the path to the HPO execution directory.
        Args:
            step (AdaptStep): The step for which to get the execution path.
        Returns:
            str: The path to the HPO execution directory.
        """
        return os.path.join(self.cfg.general.workspace_path, step.name, "hpo")

    def execute(self, step: AdaptStep, code_config: DictConfig):
        """Execute the step."""

        # prepare the code and config for the step
        code_path = os.path.join(self.get_hpo_path(step), "code")
        code_file = os.path.join(code_path, "main.py")

        # testing the code config with optuna
        config_dict = {
            "hpo_runtime": True,
        }
        code_config = OmegaConf.merge(code_config, config_dict)

        def objective(trial, cfg: DictConfig):
            trial_number = trial.number
            n_trials = self.cfg.hpo.n_trials
            self.ui_event_handler(
                f"AutoRefine trial {trial_number + 1}/{n_trials} started",
                type="info",
            )

            try:
                # Override cfg parameters using trial suggestions
                cfg_copy = copy.deepcopy(cfg)
                suggest_cfg = suggest_from_cfg(cfg_copy, trial)

                # Import the script dynamically. This allows us to run the script as if it were a standalone script
                # without modifying the original script
                globals_dict = runpy.run_path(code_file)
                result = globals_dict["run"](
                    suggest_cfg,
                    data_filter_fn=self.coreset_selector.select, 
                    eval_fn=self.evaluator.hpo_evaluate,
                )  # dynamically call run(cfg, **kwargs)
                gc.collect()
                if torch.cuda.is_available():                    
                    torch.cuda.empty_cache()

                metric_value = float(result[self.cfg.hpo.hpo_metric_column_name])
                self.ui_event_handler(
                    f"AutoRefine trial {trial_number + 1}/{n_trials} finished — metric: {metric_value:.4f}",
                    type="info",
                )
                # Optuna uses the value returned here for optimization
                return metric_value
            except Exception as e:
                print('Exception: ', e)
                import traceback; 
                traceback.print_exc()
                print("Skipping this trial...")
                self.ui_event_handler(
                    f"AutoRefine trial {trial_number + 1}/{n_trials} failed, skipping",
                    type="warning",
                )
                return 0.0

        # run HPO
        if not os.path.isfile(code_file):
            raise FileNotFoundError(f"Code file {code_file} does not exist.")

        # initialize the sampler
        if self.cfg.hpo.use_default_params_to_bootstrap:
            DEFAULT_HPARAMS_PATH = os.path.join(BASE_DIR, "../config/default_params_to_bootstrap.json")
            with open(DEFAULT_HPARAMS_PATH, 'r') as f:
                default_params_dict = json.load(f)
            model_name = code_config.dpo_train.model_name_or_path if step.name == "dpo" else code_config.sft_train.model_name_or_path
            default_config = default_params_dict.get(model_name, {})
        else:
            default_config = {}
        search_space = extract_search_space(code_config, default_config=default_config)
        sampler = LLMGPSampler(self.model_client, search_space, self.cfg, code_config, shared_memory=self.shared_memory)

        self.ui_event_handler("Running HPO...", type="info")
        study = optuna.create_study(direction="maximize", sampler=sampler)
        hpo_attempt_num = 0
        max_hpo_attempts = 3
        while hpo_attempt_num < max_hpo_attempts:
            try:
                study.optimize(
                    lambda trial: objective(trial, code_config), n_trials=self.cfg.hpo.n_trials
                )
                break
            except Exception as e:
                print('Exception: ', e)
                traceback.print_exc()
                hpo_error_log = traceback.format_exc()
                hpo_attempt_num += 1
        if hpo_attempt_num==max_hpo_attempts:
            raise Exception(f"Unable to run hpo trials. Please see trace below: \n {hpo_error_log}")


        self.ui_event_handler("Best trial found")
        self.ui_event_handler(study.best_trial.params, type="json")
        self.ui_event_handler("HPO finished", type="success")

        print("Best trial:")
        print(study.best_trial)
        self.shared_memory.set("final_parameters", study.best_trial)

        # Export the optimized configuration
        output_file = os.path.join(
            self.get_hpo_path(step), "code", "conf/best_config.yaml"
        )
        self.export_optimized_config(study, code_config, output_file)

        # show the best configuration
        self.ui_event_handler(code_config, type="best_config")

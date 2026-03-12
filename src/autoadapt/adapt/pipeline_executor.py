# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import asyncio
import os
import shutil
import subprocess
import sys
from omegaconf import DictConfig, OmegaConf
from autoadapt.adapt.adapt_pipeline import AdaptPipeline
from autoadapt.adapt.adapt_step import AdaptStep
from autoadapt.adapt.base_executor import Executor
from autoadapt.utils.code import load_code_mapping, mapping_code_template
from autoadapt.utils.misc import copy_folder_excluding_subfolder, tee_output
from autoadapt.hpo.hpo_executor import HpoExecutor

from autoadapt.utils.llm import ChatCompletionModel
from autoadapt.utils import llm

import json

# Get the absolute path to code_mapping and code template relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_MAPPING_PATH = os.path.join(BASE_DIR, "../config/code_mapping.yaml")
CODE_TEMPLATE_PATH = os.path.join(BASE_DIR, "../template")


class PipelineExecutor(Executor):

    def __init__(self, cfg: DictConfig, model_client: ChatCompletionModel,  **kwargs):

        super().__init__(cfg, **kwargs)

        # load code_mapping config
        self.code_mapping_config = load_code_mapping(CODE_MAPPING_PATH)
        self._model_client = model_client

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
        status_file = os.path.join(self.get_execution_path(step), "status.txt")
        if os.path.exists(status_file):
            with open(status_file, "r") as f:
                status = f.read()
                return status
        return "Not started"

    async def run_step(self, step: AdaptStep):
        """
        Run the step.
        Args:
            step (AdaptStep): The step to run.
        Returns:
            None
        """

        execution_path = self.get_execution_path(step)
        if os.path.exists(execution_path):
            shutil.rmtree(execution_path)
        os.makedirs(execution_path, exist_ok=True)

        # prepare the code and config for the step
        self.prepare_code(step)

        # execute the code
        self.ui_event_handler(f"Running step: {step.name}...", type="info")

        # write the in progress status to the status file
        status_file = os.path.join(self.get_execution_path(step), "status.txt")
        with open(status_file, "w") as f:
            f.write(f"In Process")

        # execute the code
        output_log = os.path.join(self.get_execution_path(step), "log.txt")
        status = "Success"
        with tee_output(output_log):
            try:
                attempt_num = 0
                max_attempts = 3
                while attempt_num<max_attempts:
                    exc_succeeded = await asyncio.to_thread(self.execute, step)
                    # import pdb;pdb.set_trace()
                    if exc_succeeded:
                        break
                    else:
                        self.ui_event_handler(f"Step: {step.name} failed. Analyzing the failure...", type="info")
                        param_related_config_keys = ['sft_train','lora','prefix_tuning'] # TODO: read from ACG
                        model_params = {key: step.step_config[key] for key in param_related_config_keys if key in step.step_config}
                        with open(output_log, 'r') as f:
                            output_log = f.read()
                        prompt_args = {
                            "model_params": model_params,
                            "error_log": output_log
                        }
                        param_res = await self._model_client.invoke(
                            input=llm.PARAMS_PROMPT_UPDATE_POST_ERRORS, prompt_args=prompt_args
                        ) 
                        param_res = json.loads(param_res.strip("```").strip("json"))
                        if not param_res["error_related_to_model_params"]:
                            # TODO: handle messaging
                            self.ui_event_handler(f"Failure is unlikely due to model parameters: {param_res["reason"]}. User is requested to check the issue.", type="info")
                            break
                        else:
                            self.ui_event_handler(f"Failure is likely due to model parameters: {param_res["reason"]}. Rerunning the training with updated parameters (attempt {attempt_num+2}).", type="info")
                        # TODO: verify if all the original params are returned
                        for key in param_related_config_keys:
                            step.step_config[key] = param_res[key]
                        stringified_json = json.loads(param_res)
                        self.ui_event_handler(
                            f"**Updated Parameters:**\n\n ```json \n {stringified_json} \n ```",
                            type="info",
                        )
                            
                    attempt_num += 1
            except Exception as e:
                status = "Failed"

        # write the status to the status file
        with open(status_file, "w") as f:
            f.write(f"{status}")

    def prepare_code(self, step: AdaptStep):
        """
        Prepare the code for the step.
        Args:
            step (AdaptStep): The step to prepare the code for.
            dst_path (str): The destination path for the code.
        Returns:
            None
        """
        template_code_base = mapping_code_template(self.code_mapping_config, step)
        template_code_path = os.path.join(CODE_TEMPLATE_PATH, template_code_base)

        execution_code_path = os.path.join(self.get_execution_path(step), "code")

        # copy the code excluding the original configuration
        copy_folder_excluding_subfolder(
            src=template_code_path,
            dst=execution_code_path,
            exclude_subfolder="conf",
        )

        # generate the configuration file if it does not exist
        config_path = os.path.join(execution_code_path, "conf")
        config_file = os.path.join(config_path, "config.yaml")
        os.makedirs(config_path, exist_ok=True)
        # if not os.path.exists(config_file):
        # generate the new configuration file by merging the default configuration with the user configuration

        # prepare the code configuration
        code_config = self.prepare_config(step)
        code_config["hpo_runtime"] = False

        # debug line
        # code_config["sft_train"]["model_name_or_path"] = "Qwen/Qwen2-0.5B"
        
        OmegaConf.save(config=code_config, f=config_file)

    def prepare_config(self, step: AdaptStep) -> DictConfig:
        """Generate the configuration for the step."""

        # check the hpo config
        best_hpo_config = os.path.join(
            self.cfg.general.workspace_path, step.name, "hpo/code/conf/best_config.yaml"
        )
        if os.path.exists(best_hpo_config):
            hpo_config = OmegaConf.load(best_hpo_config)
            step.step_config = hpo_config

        # default configuration
        execution_path = self.get_execution_path(step)
        default_config = {
            "general": {
                **self.cfg.general,
                "output_path": execution_path,
                "model_path": os.path.join(execution_path, "model"),
                "debug": self.cfg.general.debug,
                "save_model": True,
            },
            "data": self.cfg["data"],
            "llm" : self.cfg["llm"],
            "user_task": self.cfg["data"]["user_task"],
            "hpo": self.cfg["hpo"],
            "evaluation": self.cfg["evaluation"],
        }
        if "rag_data" in self.cfg:
            default_config["rag_data"] = self.cfg["rag_data"]
        default_config = OmegaConf.create(default_config)

        # merge the default configuration with the step configuration
        code_config = OmegaConf.merge(step.step_config, default_config)
        return code_config

    def get_execution_path(self, step: AdaptStep) -> str:
        """Get the execution path for the step."""
        return os.path.join(self.cfg.general.workspace_path, step.name, "execution")

    def execute(self, step: AdaptStep):
        """Execute the step."""

        code_path = os.path.join(self.get_execution_path(step), "code")
        code_file = os.path.join(code_path, "main.py")
        if os.path.isfile(code_file):
            try:
                subprocess.run([sys.executable, code_file], check=True)
                exc_succeeded = True
            except subprocess.CalledProcessError as e:
                exc_succeeded = False
                print("Error running the script:\n", e.stderr)
                
        else:
            print(f"Script {code_file} does not exist.")
        
        return exc_succeeded

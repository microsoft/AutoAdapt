# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import asyncio
import os
import shutil

import signal
import subprocess
import threading
from typing import List, Dict

from autogen_core import EVENT_LOGGER_NAME, Image
import sys
import logging
import contextlib

from omegaconf import DictConfig
import optuna

from autoadapt.agents.messages import (
    AssistantContent,
    FunctionExecutionContent,
    SystemContent,
    UserContent,
)
from autoadapt.utils.log import LogHandler

from pydantic import BaseModel, Field
from autoadapt.utils.llm import INSIGHTS_PROMPT_TEMPLATE

import json

async def generate_insights(shared_memory, model_client, step_name, pipeline_data):

    class InsightFormat(BaseModel):
        insights: str = Field(description="The insights on why the individual params were selected")

    default_parameters = shared_memory.get("default_parameters", "Default parameters were not used")
    final_parameters = shared_memory.get("final_parameters")
    multiagent_debate_summary = shared_memory.get("multiagent_debate_summary")

    if shared_memory.get("insights_report", None) is None:
        shared_memory.set("insights_report", {}) 
    insights_report = shared_memory.get("insights_report")

    insights_response = await model_client.invoke(
        input=INSIGHTS_PROMPT_TEMPLATE,
        prompt_args={
            "default_parameters": default_parameters,
            "final_parameters": final_parameters,
            "multiagent_debate_summary": multiagent_debate_summary,
            "pipeline_data": pipeline_data
        },
        response_format=InsightFormat,
        source="insights_generator",
    )
    insights = insights_response.insights
    insights_report[step_name] = insights

    shared_memory.set("insights_report", insights_report) 

    return insights

def copy_folder_excluding_subfolder(src: str, dst: str, exclude_subfolder: str):
    """
    Copy a folder to another location excluding a specific subfolder.
    Args:
        src (str): Source folder path.
        dst (str): Destination folder path.
        exclude_subfolder (str): Subfolder to exclude from copying.
    Returns:
        None
    """
    # delete the destination folder if it exists
    if os.path.exists(dst):
        shutil.rmtree(dst)

    # copy the source folder to the destination folder
    os.makedirs(dst, exist_ok=True)
    for item in os.listdir(src):
        if item == exclude_subfolder:
            continue
        src_path = os.path.join(src, item)
        dst_path = os.path.join(dst, item)
        (
            shutil.copytree(src_path, dst_path)
            if os.path.isdir(src_path)
            else shutil.copy2(src_path, dst_path)
        )

# Convert UserContent to a string
def message_content_to_str(
    message_content: (
        UserContent | AssistantContent | SystemContent | FunctionExecutionContent
    ),
) -> str:
    if isinstance(message_content, str):
        return message_content
    elif isinstance(message_content, List):
        converted: List[str] = list()
        for item in message_content:
            if isinstance(item, str):
                converted.append(item.rstrip())
            elif isinstance(item, Image):
                converted.append("<Image>")
            else:
                converted.append(str(item).rstrip())
        return "\n".join(converted)
    else:
        raise AssertionError("Unexpected response type.")


def run_async_in_thread(awaitable):
    """
    Run an async function in a separate thread and return the result.
    The function is used for running LLM call in optuna sampler.
    Args:
        awaitable: The async function to run.
    Returns:
        The result of the async function.
    """
    result_container = {}
    exception_container = {}

    def runner():
        try:
            # Reset the event loop policy to default so a new asyncio loop is
            # created instead of inheriting the parent's uvloop, which is
            # incompatible with nest_asyncio.
            asyncio.set_event_loop_policy(None)
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result_container["result"] = loop.run_until_complete(awaitable)
            finally:
                loop.close()
        except Exception as exc:
            exception_container["error"] = exc

    thread = threading.Thread(target=runner, name="async-runner")
    thread.start()
    thread.join()
    if "error" in exception_container:
        raise exception_container["error"]
    return result_container["result"]


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


@contextlib.contextmanager
def tee_output(log_file_path):
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    original_handlers = logging.getLogger().handlers[:]

    with open(log_file_path, "w+") as log_file:
        # Create tee streams
        tee_stdout = TeeStream(original_stdout, log_file)
        tee_stderr = TeeStream(original_stderr, log_file)

        try:
            # Redirect stdout/stderr to both console and file
            sys.stdout = tee_stdout
            sys.stderr = tee_stderr

            # Redirect logging to both console and file
            logger = logging.getLogger()
            logger.handlers = []

            console_handler = logging.StreamHandler(original_stdout)
            file_handler = logging.StreamHandler(log_file)

            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            console_handler.setFormatter(formatter)
            file_handler.setFormatter(formatter)

            logger.addHandler(console_handler)
            logger.addHandler(file_handler)

            # add Optuna logging config
            optuna_logger = optuna.logging.get_logger("optuna")
            optuna_logger.handlers = []
            optuna_logger.addHandler(console_handler)
            optuna_logger.addHandler(file_handler)
            optuna.logging.set_verbosity(optuna.logging.INFO)

            # Add Hugging Face logging
            transformers_logger = logging.getLogger("transformers")
            transformers_logger.handlers = []
            transformers_logger.addHandler(console_handler)
            transformers_logger.addHandler(file_handler)
            transformers_logger.setLevel(logging.INFO)

            yield

        finally:
            # Restore original streams and logging
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            logging.getLogger().handlers = original_handlers


def get_status(status_file: str) -> str:
    """
    Get the status of the AutoAdapt process.
    Args:
        status_file (str): Path to the status file.
    Returns:
        str: Status message.
    """
    status = ""
    if os.path.exists(status_file):
        with open(status_file, "r") as f:
            status = f.read()
    return status


def write_status(status_file: str, status: str):
    """
    Write the status to the status file.
    Args:
        status_file (str): Path to the status file.
        status (str): Status message.
    """
    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(status_file), exist_ok=True)

    with open(status_file, "w") as f:
        f.write(status)

def write_insights(insights_file: str, insights: Dict, final_parameters: Dict):
    """
    Write the insights to the insights file.
    Args:
        insights_file (str): Path to the insights file.
        insights (str): Insights message.
    """
    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(insights_file), exist_ok=True)

    with open(insights_file, "w") as f:
        json.dump(insights, f, indent=4)

    keys_to_show_on_top = ["execution_time", "token_usage"]
    insights_md_content = ""
    for key in keys_to_show_on_top:
        if key in insights:
            insights_md_content += insights[key] + "\n--- \n\n"
    for key, value in insights.items():
        if key in keys_to_show_on_top:
            continue
        insights_md_content += insights[key] + "\n--- \n\n"

    directory = os.path.dirname(insights_file)
    insights_md_filename = os.path.splitext(os.path.basename(insights_file))[0] + '.md'
    insights_md_filepath = os.path.join(directory, insights_md_filename)
    with open(insights_md_filepath, "w") as f:
        f.write(insights_md_content)

    final_parameters_file = os.path.join(directory, "final_parameters.json")
    with open(final_parameters_file, "w") as f:
        json.dump(final_parameters, f, indent=4)
        
def kill_process_by_name(name):
    try:
        # Run ps aux and filter with grep
        result = subprocess.run(["ps", "aux"], stdout=subprocess.PIPE, text=True)
        for line in result.stdout.splitlines():
            if name in line and "grep" not in line:
                parts = line.split()
                pid = int(parts[1])  # The PID is typically the second column
                print(f"Killing process {pid}: {line}")
                os.kill(pid, signal.SIGKILL)
    except Exception as e:
        print(f"Error: {e}")


def get_logger(cfg: DictConfig) -> logging.Logger:
    """
    Get a logger configured with the specified configuration.
    Args:
        cfg (DictConfig): Configuration for the logger.
    Returns:
        logging.Logger: Configured logger.
    """
    logger = logging.getLogger(EVENT_LOGGER_NAME)
    # logger = logging.getLogger()
    os.makedirs(cfg.general.logs_path, exist_ok=True)
    log_handler = LogHandler(filename=os.path.join(cfg.general.logs_path, "log.jsonl"))
    logger.handlers = [log_handler]

    # set the logging level
    logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(
        logging.WARNING
    )
    logging.getLogger("azure.identity").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("autogen_core.events").setLevel(logging.WARNING)
    logging.getLogger("faiss").setLevel(logging.WARNING)

    return logger
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import os, sys, logging, json, uuid
from typing import List, Any
import pandas as pd
import chromadb
from chromadb.config import Settings
from openai import OpenAI
from omegaconf import DictConfig
from hydra import initialize, compose
from hydra.core.global_hydra import GlobalHydra
import azureml.fsspec            # registers the 'azureml://' protocol
import regex as re
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
import contextlib
import gc
import ray
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    destroy_distributed_environment,
)
from tqdm import tqdm
import time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (          
    chunk,
    extract_score_from_evaluation,
    load_test_prompts,
    build_or_load_index,
    embed,
    get_llm_config,
    retrieve_to_prompt,
    get_managed_identity_token_provider,
    get_llm_output,
    get_answer_matching_prompt,
    get_RCA_eval_prompt,
    get_answer_extraction_prompt,
    get_gpu_utilization,
    load_model,
    generate_outputs,
    get_predictions_vllm,
)
from datasets import DatasetDict, Dataset
from typing import Callable, Optional

import torch 
import numpy as np
import random
from transformers import set_seed
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

set_seed(seed)

def load_user_data_json(
    file_path: str,
    prompt_column: str = "question",
    completion_column: str = "gt_answer",
    data_filter_fn: Optional[Callable] = None,
    debug: bool = False
) -> DatasetDict:
    """
    Load and prepare dataset from a JSON file for evaluation.

    Args:
        file_path: Path to the JSON file containing the dataset.
        prompt_column: Column to use as prompt.
        completion_column: Column to use as completion.
        data_filter_fn: Optional function to filter dataset.
        debug: If True, loads a small subset for debugging.

    Returns:
        DatasetDict with formatted train split.
    """
    with open(file_path, 'r') as f:
        data = json.load(f)

    # Create a dataset from the JSON data
    dataset = Dataset.from_list([
        {prompt_column: entry[prompt_column], completion_column: entry[completion_column]}
        for entry in data  # Skip the first entry if needed
    ])

    # Apply filtering if provided
    if data_filter_fn:
        dataset = data_filter_fn(DatasetDict({"validation": dataset}))["validation"]

    # Create smaller subset for debugging
    if debug:
        dataset = dataset.select(range(min(50, len(dataset))))

    return DatasetDict({"validation": dataset}), data

def evaluate_pw(coll, cfg, baseModelPath, data_filter_fn):
    file_path = cfg.rag_data.test_dataset
    endpoint, model_name = get_llm_config("gpt4o")

    # Load and structure data using the new function
    dataset_dict, data = load_user_data_json(
        file_path=file_path,
        prompt_column="question",
        completion_column="gt_answer",
        data_filter_fn=data_filter_fn
    )

    total = 0
    correct = 0
    questions = [entry["question"] for entry in dataset_dict["validation"]]
    prompts = retrieve_to_prompt(questions, coll, cfg, baseModelPath)
    outputs = get_predictions_vllm(prompts, baseModelPath)

    for i in tqdm(range(len(dataset_dict["validation"]))):
        entry = dataset_dict["validation"][i]
        question = entry["question"]
        gt_answer = entry["gt_answer"]
        generated_text = outputs[i]

        total += 1

        prompt = get_answer_extraction_prompt(generated_text)
        extracted_answer = get_llm_output(endpoint, model_name, prompt)
        data[i]['extracted_answer'] = extracted_answer  # Adjust index to match original data

        prompt = get_answer_matching_prompt(question, gt_answer, extracted_answer)
        try:
            output = get_llm_output(endpoint, model_name, prompt)
        except:
            output = "no"
        if output.strip().lower() == 'yes':
            correct += 1
        data[i]['answer_matching_boxed'] = output  # Adjust index to match original data

    print(f"Accuracy for {os.path.basename(baseModelPath)} model: ", correct / total)
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)

    return correct / total, 0

def run(cfg: DictConfig, **kwargs: Any):
    coll = build_or_load_index(cfg)

    baseModelPath = cfg.rag_params.base_model_path
    acc, stdev = evaluate_pw(coll, cfg, baseModelPath, kwargs.get("data_filter_fn", None))
    print(f"Average Accuracy: {acc:.3f}, Std-dev: {stdev:.3f}")

    result = {
        "average_accuracy": acc,
        "standard_deviation": stdev
    }

    return result

if __name__ == "__main__":
    GlobalHydra.instance().clear()
    initialize(version_base=None, config_path="./conf")  # reuse conf folder
    cfg = compose(config_name="config")
    run(cfg)

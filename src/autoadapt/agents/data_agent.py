# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import logging
import random
from typing import Any, Dict, List

from autogen_core import default_subscription
from autogen_core.models import SystemMessage
from omegaconf import DictConfig
import numpy as np
import os
import sys
import pickle
import tiktoken

from autoadapt.agents.base_worker import BaseWorker
from autoadapt.memory.shared_memory import SharedMemory
from autoadapt.utils.llm import ChatCompletionModel
from transformers import AutoTokenizer
from datasets import load_dataset
from typing import Optional


import hydra
import re

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DATA_CRITICIZE_PROMPT = """
You are a strict reviewer for AI training proposals. The user has provided the following information:
{data_statistics}

Below are proposals from other agents:
{proposals}

Your job is to:
- Identify where each proposal violates user data assumptions, such as distribution mismatch, inappropriate model choice, incorrect input formatting, or unrealistic training configurations.
- Recommend the most aligned proposal (if any)

Output a structured review in markdown with:
1. Per-agent critique
2. Final recommendation
"""


class DataAgent:
    """
    DataAgent specializes in extracting, processing, and summarizing user-provided data.
    It leverages AI-driven techniques to analyze structured and unstructured information,
    providing insights, categorization, and relevant summaries.
    """

    DEFAULT_DESCRIPTION = (
        "An AI-powered assistant designed to extract, analyze, and structure user data. "
        "It facilitates data-driven decision-making by providing insightful summaries, "
        "categorization, and key information extraction. Please do not use this agent for directly querying model parameters or asking generic questions. It is ONLY meant to answer questions pertaining to the CONCERNED DATA"
    )

    DEFAULT_SYSTEM_MESSAGES = [
        SystemMessage(
            content=(
                "You are an AI assistant trained to extract and analyze user-provided data. "
                "Your primary objective is to process and structure the given information, "
                "identifying key details, categorizing content, and summarizing it effectively. "
                "Ensure accuracy and relevance while maintaining clarity and conciseness."
            )
        )
    ]

    def __init__(
        self,
        cfg: DictConfig,
        model_client: ChatCompletionModel,
        shared_memory: SharedMemory = None,
        tokenizer_name: str = "gpt2",
        description: str = DEFAULT_DESCRIPTION,
        system_messages: List[SystemMessage] = DEFAULT_SYSTEM_MESSAGES,
        request_terminate: bool = False,
        **kwargs,
    ) -> None:
        """
        Initialize the DataAgent with necessary configurations and model client.

        Args:
            cfg (DictConfig): Configuration settings for the agent.
            model_client (ChatCompletionClient): Language model client for generating responses.
            description (str): Agent description.
            system_messages (List[SystemMessage]): Default system messages for guiding AI behavior.
            request_terminate (bool): Flag to indicate if the agent should stop processing.
        """
        self.cfg = cfg
        self.shared_memory = shared_memory
        self._model_client = model_client
        self._system_messages = system_messages
        self._request_terminate = request_terminate

        self.dataset_dict = self.load_data(
            cfg.data.dataset_name_or_path, cfg.data.dataset_format
        )

        self.input_field = cfg.data.input_column
        self.output_field = cfg.data.response_column

        # by default, we use the gpt2 tokenizer, but this can be overridden
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def load_data(self,     
        dataset_name: str,
        dataset_format: str = "hf_dataset",
        dataset_config: Optional[str] = None
    ) -> None:
        """
        load the dataset from the given path or name and store it in-memory (in a dict against the dataset name/path)

        Args:
            dataset_name (str): The name or path of the dataset.
            dataset_config (str): The configuration of the dataset.

        Returns:
            None.
        """

        if dataset_format == "hf_dataset":
            dataset_dict = load_dataset(dataset_name)
        else:
            dataset_dict = load_dataset(dataset_format, data_files=dataset_name)

        return dataset_dict

    def get_agent_name(self) -> str:
        return self.__class__.__name__

    async def retrieve_stat(self) -> Dict[str, Any]:
        """
        Retrieve statistics from the loaded dataset, including token lengths, word counts,
        character counts, language distributions, and special token coverage.
        Returns:
            Dict[str, Any]: A dictionary containing various statistics about the dataset.
        """

        # check if the statistics have already been computed
        cache_file = os.path.join(self.cfg.general.cache_path, f"cached_data_stats.pkl")
        if os.path.exists(cache_file):
            logger.info(f"Loading cached statistics from {cache_file}")
            with open(cache_file, "rb") as f:
                return pickle.load(f)

        # Initialize variables
        stats = {}
        inputs, outputs = [], []
        token_input_lengths, token_output_lengths = [], []
        word_input_lengths, word_output_lengths = [], []
        char_input_lengths, char_output_lengths = [], []
        special_token_count = 0
        duplicates = set()
        seen_pairs = set()
        missing_inputs = 0
        missing_outputs = 0

        # Iterate through dataset
        dataset = (
            self.dataset_dict["train"]
            if "train" in self.dataset_dict
            else self.dataset_dict
        )
        for i, example in enumerate(dataset):

            input_text = str(example.get(self.input_field, "")).strip()
            output_text = str(example.get(self.output_field, "")).strip()

            # Count missing inputs/outputs
            if not input_text:
                missing_inputs += 1
            if not output_text:
                missing_outputs += 1
            if not input_text or not output_text:
                continue

            # Store valid input/output
            inputs.append(input_text)
            outputs.append(output_text)

            # Token length
            token_input_lengths.append(len(self.tokenizer(input_text)["input_ids"]))
            token_output_lengths.append(len(self.tokenizer(output_text)["input_ids"]))

            # Word and character lengths
            word_input_lengths.append(len(input_text.split()))
            word_output_lengths.append(len(output_text.split()))
            char_input_lengths.append(len(input_text))
            char_output_lengths.append(len(output_text))

            # Special characters (indicate format like code, markup, etc.)
            if re.search(r"[<>{}\[\]#@\\]", input_text + output_text):
                special_token_count += 1

            # Duplicate input/output pairs
            pair_hash = hash((input_text, output_text))
            if pair_hash in seen_pairs:
                duplicates.add(pair_hash)
            else:
                seen_pairs.add(pair_hash)

        # Store count information
        stats["num_samples_analyzed"] = len(inputs)
        stats["missing_inputs"] = missing_inputs
        stats["missing_outputs"] = missing_outputs

        # Function to compute basic distribution stats
        def compute_length_stats(lengths):
            return {
                "avg": float(np.mean(lengths)),
                "std": float(np.std(lengths)),
                "min": int(np.min(lengths)),
                "max": int(np.max(lengths)),
                "p95": int(np.percentile(lengths, 95)),
            }

        # Add token-level stats
        stats["input_token_length"] = compute_length_stats(token_input_lengths)
        stats["output_token_length"] = compute_length_stats(token_output_lengths)

        # Add word-level stats
        stats["input_word_length"] = compute_length_stats(word_input_lengths)
        stats["output_word_length"] = compute_length_stats(word_output_lengths)

        # Add character-level stats
        stats["input_char_length"] = compute_length_stats(char_input_lengths)
        stats["output_char_length"] = compute_length_stats(char_output_lengths)

        # Add format token coverage (e.g., special symbols)
        stats["special_token_coverage"] = (
            f"{special_token_count}/{len(inputs)} ({100 * special_token_count / len(inputs):.2f}%)"
        )

        # Add duplication statistics
        stats["duplicate_ratio"] = (
            f"{len(duplicates)}/{len(inputs)} ({100 * len(duplicates) / len(inputs):.2f}%)"
        )

        # Add 1 random samples for inspection
        sample_indices = random.sample(range(len(inputs)), min(1, len(inputs)))
        stats["samples"] = [
            {"input": inputs[i], "output": outputs[i]} for i in sample_indices
        ]

        # Ensure the directory exists
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "wb") as f:
            pickle.dump(stats, f)
        return stats

    async def critique(self, proposals: Dict[str, str]) -> str:

        data_statistics = await self.retrieve_stat()
        prompt = DATA_CRITICIZE_PROMPT.format(
            data_statistics=data_statistics,
            proposals=proposals,
        )
        result = await self._model_client.invoke(prompt)

        return result

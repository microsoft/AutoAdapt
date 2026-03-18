# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from datasets import load_dataset
from typing import Optional
from omegaconf import DictConfig
from datasets import DatasetDict

import os
import sys
curdir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(curdir)
sys.path.append(os.path.join(curdir, '../../../src'))

from autoadapt.agents.base_worker import BaseWorker
from autoadapt.agents.messages import UserContent
from autoadapt.utils.llm import ChatCompletionModel
from autoadapt.utils import llm

import numpy as np
import math
import scipy
import tqdm
from sklearn.feature_extraction.text import CountVectorizer
from collections import Counter

from typing import Dict, Any

import nltk
# Please run below command to download stopwords
#   >>> import nltk
#   >>> nltk.download('stopwords')
try:
    nltk.data.find('stopwords')
    from nltk.corpus import stopwords
except Exception as e:
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords

class DatasetStats():

    def __init__(self, cfg: DictConfig, model_client: ChatCompletionModel) -> None:
        
        self.dataset = self.load_data(cfg.data.dataset_name_or_path, dataset_format = cfg.data.dataset_format)
        self.cfg = cfg
        self.vectorizer = CountVectorizer(stop_words="english", ngram_range=(1,1))
        self._model_client = model_client

    async def compute_dataset_statistics(self) -> Dict[str, Any]:
        """
        Compute dataset statistics.
        Returns: Dict
            the dataset statistics dict
        """

        dataset_summary_stats = await self.compute_dataset_summary()
        input_stats = self.compute_stats(self.cfg.data.input_column)
        output_stats = self.compute_stats(self.cfg.data.response_column)

        self.dataset_statistics_summary = {
            "dataset summary": dataset_summary_stats.data_summary,
            "dataset domain": dataset_summary_stats.data_domain,
            "dataset difficulty level": dataset_summary_stats.data_difficulty,
            "mean words per input sentence": input_stats["mean_words"],
            "median words per input sentence": input_stats["median_words"],
            "mode words per input sentence": input_stats["mode_words"],
            "histogram of number of words per input sentence": input_stats["histogram_words"],
            "most frequent input words": input_stats["frequent_words"],
            "mean words per output sentence": output_stats["mean_words"],
            "median words per output sentence": output_stats["median_words"],
            "mode words per output sentence": output_stats["mode_words"],
            "histogram of number of words per output sentence": output_stats["histogram_words"],
            "most frequent output words": output_stats["frequent_words"]
        }
        return self.dataset_statistics_summary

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
            dataset = load_dataset(dataset_name)
        else:
            dataset = load_dataset(dataset_format, data_files=dataset_name)
        
        return dataset

    async def compute_dataset_summary(self) -> llm.DATA_SUMMARIZATION_PROMPT_ResponseClass:
        """
        compute dataset summary

        Returns: llm.DATA_SUMMARIZATION_PROMPT_ResponseClass
            summary of the dataset.    
        """

        # Get a random subset from each split
        sample_dataset_for_prompts = DatasetDict(
            {
                split: self.dataset[split].shuffle(seed=42).select(range(3))
                for split in self.dataset.keys()
                if split in self.dataset
            }
        )
        sample_examples = ""
        input_text = []
        output_text = []
        for split in  self.dataset.keys():
            sample_data_split = sample_dataset_for_prompts[split]
            for text in sample_data_split[self.cfg.data.input_column]:
                input_text.append(text)
            for text in sample_data_split[self.cfg.data.response_column]:
                output_text.append(text)
        for idx in range(len(input_text)):
            sample_examples += f"""
Input example {idx}: {input_text[idx]}
Response example {idx}: {output_text[idx]}

"""

        prompt_args = {
            "sample_examples": sample_examples
        }
        data_summary_res = await self._model_client.invoke(
            input=llm.DATA_SUMMARIZATION_PROMPT, prompt_args=prompt_args, response_format=llm.DATA_SUMMARIZATION_PROMPT_ResponseClass
        )

        return data_summary_res


    def compute_stats(self, data_variable_name: str) -> Dict[str, Any]:
        """
        compute data statistics

        Args:
            data_variable_name (str): The name of the key to read input/output text from the DatasetDict.

        Returns: Dict
            the dictionary of the data statistics.        
        """
        
        text_list = []
        for split in  self.dataset.keys():
            sample_data_split = self.dataset[split]
            for text in sample_data_split[data_variable_name]:
                text_list.append(text)

        word_counts = []
        stop_words = set(stopwords.words('english'))
        word_counter = Counter()
        for text in tqdm.tqdm(text_list):
            # TODO: use word tokenizer
            sent_words = text.split(" ")
            word_counts.append(len(sent_words))
            
            # remove stopwords
            words = [word for word in sent_words if word not in stop_words]
            word_counter.update(words)
        frequent_words = word_counter.most_common(10)
        
        # np.sort(word_counts)
        mean_words = np.mean(word_counts)
        median_words = np.median(word_counts)
        mode_words = scipy.stats.mode(word_counts).mode
        # cumsum_word_counts = np.cumsum(word_counts)
        num_buckets = 5
        hist, division = np.histogram(word_counts, bins=num_buckets)
        histogram_words = {}
        for bucket in range(num_buckets):
            _min = division[bucket]
            _max = division[bucket+1]
            num_sentences = hist[bucket]
            histogram_words[f"#sentences with {_min}-{_max} words/sentence"] = num_sentences

        self.vectorizer.fit(text_list)
        vocab = self.vectorizer.vocabulary_

        data_stats = {
            "mean_words": mean_words,
            "median_words": median_words,
            "mode_words": mode_words,
            "histogram_words": histogram_words,
            "frequent_words": frequent_words
        }
        return data_stats

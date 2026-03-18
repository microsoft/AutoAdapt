# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import json
import os
import random

from autoadapt.adapt.adapt_step import AdaptStep

from omegaconf import DictConfig

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from trl import get_kbit_device_map
from peft import PeftModel
from datasets import load_dataset
import evaluate
from tqdm import tqdm

from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
from typing import List, Tuple, Any, Union


class Evaluator:
    def __init__(self, cfg: DictConfig):
        """Initialize the evaluator with the given configuration.

        Args:
            cfg (DictConfig): The configuration object.
        """
        self.cfg = cfg

    def evaluate(self, step: AdaptStep) -> None:
        """Run evaluation on the provided AdaptStep and save results.

        Args:
            step (AdaptStep): The AdaptStep instance to evaluate.

        Returns:
            None
        """
        model, tokenizer = self._get_model_for_evaluation(step)
        test_dataset = self._get_test_dataset_for_evaluation(step)
        metrics = self._get_eval_metrics()
        predictions = self._get_predictions(model, tokenizer, test_dataset)
        ground_truth = test_dataset[self.cfg.data.response_column]
        results = {}
        for metric in metrics:
            results[metric] = self.evaluate_with_metric(
                predictions, ground_truth, metric
            )

        print(f"Evaluation results for step {step.name}:")
        print(results)

        # Save results to a file
        with open(self.cfg.general.eval_path, "w") as f:
            json.dump(results, f, indent=2)

    def hpo_evaluate(self, trainer, test_dataset) -> float:
        """Evaluate the predictions against the ground truth using the specified metric.

        Args:
            predictions (List[str]): The generated predictions.
            ground_truth (List[str]): The actual ground truth responses.
            metric (str): The evaluation metric to use.

        Returns:
            float: The computed metric score.
        """

        metrics = self.cfg.evaluation.metrics
        # TODO: explore multiple metrics; for now only handling one metric
        metric = metrics[0]
        
        metric_fn = evaluate.load(metric)

        eval_results = trainer.predict(test_dataset)

        tokenizer = trainer.tokenizer
        predictions = tokenizer.batch_decode(eval_results.predictions, skip_special_tokens=True)
        references = tokenizer.batch_decode(eval_results.label_ids, skip_special_tokens=True)

        # Preprocess if needed (e.g., strip whitespace)
        predictions = [pred.strip() for pred in predictions]
        references = [ref.strip() for ref in references]
        
        if metric=="llm_eval":
            pass
        else:
            result = metric_fn.compute(predictions=predictions, references=references)
        return result[metric]

    def _get_predictions(self, model, tokenizer, test_dataset) -> List[str]:
        """Generate predictions for a dataset using the given model and tokenizer.

        Args:
            model: A language model for text generation.
            tokenizer: Tokenizer for encoding and decoding text.
            test_dataset: Dataset used to generate text predictions.

        Returns:
            A list of generated text responses.
        """
        device = model.device
        encodings = tokenizer(test_dataset[self.cfg.data.input_column], return_tensors="pt", padding=True, truncation=True).to(device)
        tensor_dataset = TensorDataset(encodings["input_ids"], encodings["attention_mask"])
        data_loader = DataLoader(tensor_dataset, batch_size=4)
        generated_ids_list = []
        with torch.no_grad():
            for batch in data_loader:
                input_ids, attention_mask = batch
                batch_encodings = {
                    "input_ids": input_ids.to(device),
                    "attention_mask": attention_mask.to(device),
                }
                generated_ids = model.generate(**batch_encodings)
                generated_ids_list.append(generated_ids)    

        max_length = max(tensor.size(1) for tensor in generated_ids_list) 
        padded_tensors = [F.pad(tensor, (0, max_length - tensor.size(1)), 'constant', tokenizer.pad_token_id) for tensor in generated_ids_list]
        padded_tensors = torch.cat(padded_tensors, dim=0)
        responses = tokenizer.batch_decode(padded_tensors, skip_special_tokens=True)

        return responses                       

    def _get_eval_metrics(self) -> List[str]:
        """Get the list of evaluation metrics from the configuration.

        Returns:
            A list of metric names.
        """
        if hasattr(self.cfg, 'evaluation') and hasattr(self.cfg.evaluation, 'metrics'):
            return self.cfg.evaluation.metrics
        return ["accuracy"] 

    def _get_model_for_evaluation(self, step: AdaptStep) -> Tuple[Any, Any]:
        """Load and prepare the model and tokenizer for evaluation.

        Args:
            step (AdaptStep): Contains details about the model setup.

        Returns:
            A tuple containing the model and tokenizer.
        """
        # Load the model for evaluation
        model_path = os.path.join(self.cfg.general.workspace_path, step.name)

        if hasattr(step.step_config, "lora") and step.step_config["lora"]["lora"]:
            if step.step_config["lora"]["quantization"] and torch.cuda.is_available():
                if step.step_config["lora"]["quantization_type"] == "4bit":
                    from transformers import BitsAndBytesConfig
                    model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        quantization_config=BitsAndBytesConfig(load_in_4bit=True),
                        device_map=get_kbit_device_map(),
                    )
                elif step.step_config["lora"]["quantization_type"] == "8bit":
                    from transformers import BitsAndBytesConfig
                    model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                        device_map=get_kbit_device_map(),
                    )
                else:
                    raise ValueError("Quantization type must be either '4bit' or '8bit'.")
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    device_map="auto",
                )

            model = PeftModel.from_pretrained(
                model,
                model_path
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
            )

        if hasattr(step.step_config, "prefix_tuning") and step.step_config["prefix_tuning"]["prefix_tuning"]:
            if step.step_config["prefix_tuning"]["quantization"] and torch.cuda.is_available():
                if step.step_config["prefix_tuning"]["quantization_type"] == "4bit":
                    from transformers import BitsAndBytesConfig
                    model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        quantization_config=BitsAndBytesConfig(load_in_4bit=True),
                        device_map=get_kbit_device_map(),
                    )
                elif step.step_config["prefix_tuning"]["quantization_type"] == "8bit":
                    from transformers import BitsAndBytesConfig
                    model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                        device_map=get_kbit_device_map(),
                    )
                else:
                    raise ValueError("Quantization type must be either '4bit' or '8bit'.")
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    device_map="auto",
                )

            model = PeftModel.from_pretrained(
                model,
                model_path
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
            )

        # Load the tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.padding_side = "left"

        return model, tokenizer

    def _get_test_dataset_for_evaluation(self, step: AdaptStep) -> Any:
        """Get or create the test dataset based on the provided configuration.

        Args:
            step (AdaptStep): Used to determine the dataset path or setup.

        Returns:
            A dataset object containing test samples.
        """
        dataset_path = self.cfg.data.dataset_name_or_path
        dataset = load_dataset(dataset_path)

        has_test = "test" in dataset

        if has_test:
            test_dataset = dataset["test"]
        else:
            original_train = dataset["train"]
            train_test_split = original_train.train_test_split(
                test_size=self.cfg.data.test_ratio, seed=self.cfg.data.seed
            )
            test_dataset = train_test_split["test"]

        return test_dataset

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import asyncio
import contextlib
import gc
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import evaluate as hf_evaluate
import pandas as pd
import pynvml
import ray
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from datasets import DatasetDict, load_dataset, Dataset
from omegaconf import DictConfig
from peft import (
    LoraConfig,
    PrefixTuningConfig,
    TaskType,
    prepare_model_for_kbit_training,
)
from torch.nn.parallel import DataParallel, DistributedDataParallel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from vllm.lora.request import LoRARequest

from autoadapt.utils.llm import (
    ChatCompletionModel,
    LLM_EVALUATION_PROMPT,
    LLM_EVALUATION_PROMPT_ResponseClass,
)

import nest_asyncio
try:
    nest_asyncio.apply()
except ValueError:
    pass  # uvloop is active; nest_asyncio cannot patch it

def get_gpu_utilization() -> Union[Dict[str, float], str]:
    """Get the current GPU memory utilization.

    Returns:
        Union[Dict[str, float], str]: Dictionary mapping GPU indices to memory
            utilization ratios (0.0-1.0), or an error string if NVML fails.
    """
    try:
        # Initialize NVML
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        utilization_info = {}

        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

            utilization_info[f'GPU_{i}'] = (mem_info.used / mem_info.total)

        # Shutdown NVML
        pynvml.nvmlShutdown()
        return utilization_info

    except pynvml.NVMLError as e:
        return f"Error: {str(e)}"

def generate_outputs(
    inputs: List[str], 
    model: Any, 
    max_new_tokens: int = 512, 
    temperature: float = 1.5, 
    top_k: int = 50, 
    top_p: float = 0.90, 
    repetition_penalty: float = 1.2, 
    generationEngine: str = 'VLLM', 
    lora_checkpoint_path: str = '', 
    use_tqdm: bool = False,
    n: int = 1
) -> Any:
    """Generate text outputs using either HuggingFace or VLLM generation engines.

    Args:
        inputs (List[str]): List of input prompts or tokenized inputs.
        model (Any): The model used for generation.
        max_new_tokens (int, optional): Maximum number of tokens to generate. Defaults to 512.
        temperature (float, optional): Sampling temperature. Defaults to 1.5.
        top_k (int, optional): Top-k sampling parameter. Defaults to 50.
        top_p (float, optional): Top-p sampling parameter. Defaults to 0.90.
        repetition_penalty (float, optional): Penalty for token repetition. Defaults to 1.2.
        generationEngine (str, optional): Generation engine to use ('HF' or 'VLLM'). Defaults to 'VLLM'.
        lora_checkpoint_path (str, optional): Path to LoRA checkpoint. Defaults to ''.
        use_tqdm (bool, optional): Whether to show progress bar. Defaults to False.
        n (int, optional): Number of sequences to generate. Defaults to 1.

    Returns:
        Any: Generated outputs in the format specific to the generation engine.
    """
    if(generationEngine == 'HF'):
        if(isinstance(model, DataParallel) or isinstance(model, DistributedDataParallel)):
            model = model.module
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,        # Enable sampling for randomness
            temperature=temperature,       # Increase randomness
            top_k=top_k,              # Consider top 50 tokens
            top_p=top_p,             # Ensure cumulative probability ~90%
            repetition_penalty=repetition_penalty, # Avoid repeated tokens
            output_scores=True,     # Include token scores
            return_dict_in_generate=True
        )
        return outputs
    elif(generationEngine == 'VLLM'):
        sampling_params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, detokenize=False,top_k=50)

        if(lora_checkpoint_path == ''):
            outputs = model.generate(inputs, sampling_params, use_tqdm=use_tqdm)
        else:
            outputs = model.generate(inputs, sampling_params, lora_request=LoRARequest('lora_request', 1, lora_checkpoint_path), use_tqdm=use_tqdm)
        return outputs

def load_model(
    model_name: str, 
    gpu_id: Optional[Union[str, int]] = None, 
    generationEngine: str = 'VLLM', 
    lora_checkpoint_path: str = '', 
    tensor_parallelism: bool = True
) -> Tuple[Any, Any]:
    """Load a language model with the specified generation engine.

    Args:
        model_name (str): Name or path of the model to load.
        gpu_id (Optional[Union[str, int]], optional): Specific GPU to use. Defaults to None.
        generationEngine (str, optional): Generation engine to use ('HF' or 'VLLM'). Defaults to 'VLLM'.
        lora_checkpoint_path (str, optional): Path to LoRA checkpoint. Defaults to ''.
        tensor_parallelism (bool, optional): Whether to use tensor parallelism. Defaults to True.

    Returns:
        Tuple[Any, Any]: Tuple containing the loaded model and tokenizer.
    """
    if(generationEngine == "VLLM"):
        utilization_info = get_gpu_utilization()
        print("GPU Utilization: ", utilization_info)
        num_gpus = len(utilization_info.keys())
        max_utilization = max(list(utilization_info.values()))
        gpu_memory_available = 1 - max_utilization
        gpu_memory_utilization = gpu_memory_available - 0.1
        print(f"Loading VLLM model with GPU memory utilization: ", gpu_memory_utilization)

        if tensor_parallelism:
            if(lora_checkpoint_path == ''):
                llm = LLM(model=model_name, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True, tensor_parallel_size=num_gpus)
            else:
                llm = LLM(model=model_name, enable_lora=True, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True, tensor_parallel_size=num_gpus, max_lora_rank=64)
        else:
            if(lora_checkpoint_path == ''):
                llm = LLM(model=model_name, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True, pipeline_parallel_size=1)
            else:
                llm = LLM(model=model_name, enable_lora=True, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True, pipeline_parallel_size=1, max_lora_rank=64)

        return llm, llm.get_tokenizer()
    elif(generationEngine == "HF"):
        if(lora_checkpoint_path == ''):
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
        elif(lora_checkpoint_path != ''):
            model = AutoModelForCausalLM.from_pretrained(lora_checkpoint_path, torch_dtype=torch.bfloat16, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        return model, tokenizer

def evaluate_with_llm(cfg: DictConfig, prompts: List[str], predictions: List[str], ground_truth: List[str]) -> float:
    """Evaluate predictions against ground truth using an LLM-as-judge approach.

    Each prediction is independently compared to the corresponding ground truth
    by invoking the LLM evaluator, and the fraction of correct answers is returned.

    Args:
        cfg (DictConfig): The configuration object containing LLM settings.
        prompts (List[str]): The original input prompts.
        predictions (List[str]): The model-generated predictions.
        ground_truth (List[str]): The expected ground truth responses.

    Returns:
        float: The accuracy score (0.0-1.0).
    """
    # Use LLM for evaluation
    llm = ChatCompletionModel(cfg)
    correct_count = 0
    total = min(len(predictions), len(ground_truth))
    
    # Process each example one by one
    results = []
    for i in range(total):
        try:
            result = asyncio.run(llm.invoke(
                LLM_EVALUATION_PROMPT,
                prompt_args={
                    "question": prompts[i] if i < len(prompts) else "",
                    "ground_truth": ground_truth[i],
                    "generated_response": predictions[i]
                },
                response_format=LLM_EVALUATION_PROMPT_ResponseClass,
                source="Evaluator"
            ))
            results.append(result)
        except json.JSONDecodeError as e:
            # Log the error
            print(f"JSON decode error for example {i}: {e}")
            # Create a default response with is_correct=False as fallback
            fallback_result = LLM_EVALUATION_PROMPT_ResponseClass(is_correct=False, reason="Failed to parse LLM response")
            results.append(fallback_result)
    
    # Count correct responses
    correct_count = sum(1 for eval_result in results if eval_result.is_correct)
    
    # Return accuracy as percentage
    return correct_count / total if total > 0 else 0.0

def evaluate_with_llm_v2(cfg: DictConfig, prompts: List[str], predictions: List[str], ground_truth: List[str]) -> float:
    """Evaluate predictions against ground truth using an LLM-as-judge approach (v2).

    Uses the Azure OpenAI client directly (instead of the autogen wrapper) for
    evaluation.  Each prediction is compared to the corresponding ground truth
    and the fraction of correct answers is returned.

    Args:
        cfg (DictConfig): The configuration object containing LLM settings.
        prompts (List[str]): The original input prompts.
        predictions (List[str]): The model-generated predictions.
        ground_truth (List[str]): The expected ground truth responses.

    Returns:
        float: The accuracy score (0.0-1.0).
    """
    # Use Azure OpenAI client directly for LLM evaluation
    from openai import AzureOpenAI

    def get_managed_identity_token_provider() -> Callable:
        credential = DefaultAzureCredential(
            managed_identity_client_id=cfg.llm.managed_identity
        )
        token_provider = get_bearer_token_provider(
            credential, "https://cognitiveservices.azure.com/.default"
        )
        return token_provider

    token_provider = get_managed_identity_token_provider()
    client = AzureOpenAI(
        api_version=cfg.llm.llm_api_version,
        azure_endpoint=cfg.llm.llm_api_base,
        azure_ad_token_provider=token_provider,
    )
    correct_count = 0
    total = min(len(predictions), len(ground_truth))
    
    # Process each example one by one
    results = []
    for i in range(total):
        try:
            prompt = LLM_EVALUATION_PROMPT.format(**{
                "question": prompts[i] if i < len(prompts) else "",
                "ground_truth": ground_truth[i],
                "generated_response": predictions[i]                
            })
            response = client.chat.completions.create(
                model=cfg.llm.deployment_name,  # model = "deployment_name".
                messages=[
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
            )
            response_content = response.choices[0].message.content
            json_output = json.loads(response_content)
            
            results.append(json_output)


        except json.JSONDecodeError as e:
            # Log the error
            print(f"JSON decode error for example {i}: {e}")
            # Create a default response with is_correct=False as fallback
            fallback_result = {"is_correct": False}
            results.append(fallback_result)
    
    # Count correct responses
    correct_count = sum(1 for eval_result in results if eval_result['is_correct'])
    
    # Return accuracy as percentage
    return correct_count / total if total > 0 else 0.0

def get_peft_config(cfg: DictConfig) -> Optional[Union[LoraConfig, PrefixTuningConfig]]:
    """Get PEFT configuration based on the provided config.

    Args:
        cfg (DictConfig): The configuration object.

    Returns:
        Optional[Union[LoraConfig, PrefixTuningConfig]]: The PEFT configuration or None.
    """
    peft_config = None
    if hasattr(cfg, 'lora') and cfg.lora.lora:
        peft_config = LoraConfig(
            r=cfg.lora.lora_r,
            lora_alpha=cfg.lora.lora_alpha,
            target_modules="all-linear",  # you may need to tune this for specific models
            lora_dropout=cfg.lora.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )

    if hasattr(cfg, 'prefix_tuning') and cfg.prefix_tuning.prefix_tuning:
        peft_config = PrefixTuningConfig(
            peft_type="PREFIX_TUNING",
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=cfg.prefix_tuning.num_virtual_tokens,
        )
    
    return peft_config


def get_model(
    cfg: DictConfig, 
    device_string: Optional[Union[str, int]] = None
) -> Tuple[Optional[BitsAndBytesConfig], Any]:
    """Get model with optional quantization.

    Args:
        cfg (DictConfig): The configuration object.
        device_string (Optional[Union[str, int]], optional): The device string or index for model loading. Defaults to None.

    Returns:
        Tuple[Optional[BitsAndBytesConfig], Any]: A tuple containing quantization config and loaded model.
    """
    # Prepare quantization config and load model
    kbit = False
    quantization_config = None
    if hasattr(cfg, 'lora'):
        if cfg.lora.quantization and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            if cfg.lora.quantization_type == 'int4':
                quantization_config = BitsAndBytesConfig(
                                            load_in_4bit=True,
                                            bnb_4bit_quant_type="nf4",
                                            bnb_4bit_use_double_quant=True,
                                            bnb_4bit_compute_dtype=torch.bfloat16,
                                        )
                kbit = True

            elif cfg.lora.quantization_type == 'int8':
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
                kbit = True
            else:
                quantization_config = None
    
    if hasattr(cfg, 'prefix_tuning'):
        if cfg.prefix_tuning.quantization and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            if cfg.prefix_tuning.quantization_type == 'int4':
                quantization_config = BitsAndBytesConfig(
                                            load_in_4bit=True,
                                            bnb_4bit_quant_type="nf4",
                                            bnb_4bit_use_double_quant=True,
                                            bnb_4bit_compute_dtype=torch.bfloat16,
                                        )
                kbit = True
            elif cfg.prefix_tuning.quantization_type == 'int8':
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
                kbit = True
            else:
                quantization_config = None

    token = os.environ.get("HF_ACCESS_TOKEN", "")
    
    if hasattr(cfg, "sft_train"):
        model_name_or_path = cfg.sft_train.model_name_or_path
    else:
        model_name_or_path = cfg.dpo_train.model_name_or_path

    if token=="":
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            quantization_config=quantization_config,
            trust_remote_code=True,
            torch_dtype="auto",
            device_map={'':device_string}
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            token=token,
            quantization_config=quantization_config,
            trust_remote_code=True,
            torch_dtype="auto",
            device_map={'':device_string}
        )   

    if kbit:
        model = prepare_model_for_kbit_training(model)

    return quantization_config, model


def get_metrics(cfg: DictConfig) -> Dict[str, Any]:
    """Get evaluation metrics based on the configuration.

    Args:
        cfg (DictConfig): The configuration object.

    Returns:
        Dict[str, Any]: Dictionary of metric names and their corresponding objects.
    """
    if hasattr(cfg, 'evaluation') and hasattr(cfg.evaluation, 'metrics'):
        custom_metrics = ["trained_model_accuracy"]
        metric_names = cfg.evaluation.metrics
        metrics_dict = {m: hf_evaluate.load(m) for m in metric_names if m not in custom_metrics}
    else:
        metric_names = ["accuracy"]
        metrics_dict = {m: hf_evaluate.load(m) for m in metric_names}
    return metrics_dict

def evaluate_model(
    model_path: str, 
    tokenizer: Any, 
    user_dataset: DatasetDict, 
    cfg: DictConfig, 
    trained: str = "trained"
) -> float:
    """Evaluate a model on the test set, save predictions to CSV, and return LLM accuracy.

    Args:
        model_path (str): The path or name of the model to evaluate.
        tokenizer (Any): The tokenizer to use.
        user_dataset (DatasetDict): The dataset containing 'prompt' and 'completion' fields.
        cfg (DictConfig): The configuration object (must have general.use_gpu, general.output_path).
        trained (str, optional): Label for the model status ('trained' or 'base'). Defaults to "trained".

    Returns:
        float: The LLM evaluation accuracy (0.0-1.0).
    """

    prompts = user_dataset["prompt"]
    completions = user_dataset["completion"]

    if cfg.general.use_gpu:
        # Tensor parallelism does not work with quantized models
        predictions = get_predictions_vllm(prompts, model_path, tensor_parallelism=(trained == "base"))
    else:
        predictions = get_predictions_cpu(prompts, model_path, tokenizer)

    df = pd.DataFrame({
        "prompt": prompts,
        "predicted_response": predictions,
        "ground_truth": completions
    })

    # Save predictions alongside ground truth for inspection
    df.to_csv(os.path.join(cfg.general.output_path, f"{trained}_{os.path.basename(model_path)}_test_predictions.csv"), index=False)
    result = evaluate_with_llm(cfg, prompts, predictions, completions)

    return result

def evaluate_model_v2(
    model_path: str, 
    tokenizer: Any, 
    user_dataset: DatasetDict, 
    cfg: DictConfig, 
    trained: str = "trained"
) -> float:
    """Evaluate a model on the test set, save predictions to CSV, and return LLM accuracy (v2).

    Uses the v2 LLM evaluator (Azure OpenAI client directly).

    Args:
        model_path (str): The path or name of the model to evaluate.
        tokenizer (Any): The tokenizer to use.
        user_dataset (DatasetDict): The dataset containing 'prompt' and 'completion' fields.
        cfg (DictConfig): The configuration object (must have general.use_gpu, general.output_path).
        trained (str, optional): Label for the model status ('trained' or 'base'). Defaults to "trained".

    Returns:
        float: The LLM evaluation accuracy (0.0-1.0).
    """

    prompts = user_dataset["prompt"]
    completions = user_dataset["completion"]

    if cfg.general.use_gpu:
        # Tensor parallelism does not work with quantized models
        predictions = get_predictions_vllm(prompts, model_path, tensor_parallelism=(trained == "base"))
    else:
        predictions = get_predictions_cpu(prompts, model_path, tokenizer)

    df = pd.DataFrame({
        "prompt": prompts,
        "predicted_response": predictions,
        "ground_truth": completions
    })

    # Save predictions alongside ground truth for inspection
    df.to_csv(os.path.join(cfg.general.output_path, f"{trained}_{os.path.basename(model_path)}_test_predictions.csv"), index=False)
    result = evaluate_with_llm_v2(cfg, prompts, predictions, completions)

    return result

def load_user_data(
    dataset_name: str,
    test_dataset: Optional[str] = None,
    prompt_column: str = "question",
    completion_column: str = "answer",
    rejected_column: Optional[str] = None,
    test_ratio: float = 0.2,
    validation_ratio: float = 0.1,
    seed: int = 42,
    debug: bool = False,
    data_filter_fn: Optional[Callable] = None,
    dataset_format: str = "csv",
    train_split: str = "train",
    validation_split: str = "validation",
    test_split: str = "test",
    cfg: DictConfig = None
) -> DatasetDict:
    """
    Load and prepare dataset for SFT/DPO with prompt and completion format.
    
    Args:
        dataset_name (str): Name or path of the dataset.
        test_dataset (Optional[str]): Optional separate test dataset path.
        prompt_column (str): Column name to use as prompt.
        completion_column (str): Column name to use as completion.
        test_ratio (float): Ratio for test set if splitting is needed.
        validation_ratio (float): Ratio for validation set if splitting is needed.
        seed (int): Random seed for reproducibility.
        debug (bool): If True, loads a small subset for debugging.
        data_filter_fn (Optional[Callable]): Optional function to filter the dataset.
        dataset_format (str): Format of the dataset ("hf_dataset" or other, e.g. "csv").
        train_split (str): Name of the train split.
        validation_split (str): Name of the validation split.
        test_split (str): Name of the test split.
        rejected_column (Optional[str]): Column name to use as rejected responses.
        cfg (DictConfig): Configuration object (currently unused, reserved for future use).
    
    Returns:
        DatasetDict: Dataset with formatted train, validation, and test splits.
    """
    # Load dataset with appropriate format
    if dataset_format == "hf_dataset":
        dataset = load_dataset(test_dataset)
    elif dataset_format == "json":
        with open(test_dataset) as f:
            dataset = json.load(f)
        dataset = Dataset.from_list(dataset)
        dataset = DatasetDict({"train": dataset})
    elif dataset_format == "jsonl":
        with open(test_dataset) as f:
            dataset = [json.loads(line) for line in f if line.strip()]
        dataset = Dataset.from_list(dataset)
        dataset = DatasetDict({"train": dataset})
    else:
        dataset = load_dataset(dataset_format, data_files=test_dataset)

    # Load dataset with appropriate format
    if dataset_format == "hf_dataset":
        dataset = load_dataset(dataset_name)
    else:
        dataset = load_dataset(dataset_format, data_files=dataset_name)
    
    # Function to format dataset for SFT/DPO
    def format_data(dataset):
        if rejected_column:
            return dataset.map(
                lambda example: {
                    "prompt": example[prompt_column],
                    "chosen": example[completion_column],
                    "completion": example[completion_column],
                    "rejected": example[rejected_column] 
                }
            )
        else:
            return dataset.map(
                lambda example: {
                    "prompt": example[prompt_column],
                    "completion": example[completion_column]
                }
            )
    
    if test_dataset is None:
        # Check if required splits exist
        has_train = train_split in dataset
        has_validation = validation_split in dataset
        has_test = test_split in dataset

        if not has_train:
            raise ValueError("Dataset must have a 'train' split or raw data for splitting.")

        # Split dataset if needed
        if not has_test or not has_validation:
            original_train = dataset["train"]
            train_test_split = original_train.train_test_split(test_size=test_ratio, seed=seed)
            train_dataset = train_test_split["train"]
            test_dataset = train_test_split["test"]

            train_eval_split = train_dataset.train_test_split(test_size=validation_ratio, seed=seed)
            train_dataset = train_eval_split["train"]
            validation_dataset = train_eval_split["test"]
        else:
            train_dataset = dataset[train_split]
            test_dataset = dataset[test_split]
            validation_dataset = dataset[validation_split]
        
        # Format all splits
        train_dataset = format_data(train_dataset)
        validation_dataset = format_data(validation_dataset)
        test_dataset = format_data(test_dataset)

        # Create final dataset dictionary
        result = DatasetDict({
            "train": train_dataset, 
            "validation": validation_dataset, 
            "test": test_dataset
        })
    else:
        # Load separate test dataset
        if dataset_format == "hf_dataset":
            test_data = load_dataset(test_dataset)
        else:
            test_data = load_dataset(dataset_format, data_files=test_dataset)
        
        # Split train dataset to create validation set
        train_val_split = dataset["train"].train_test_split(
            test_size=validation_ratio, seed=seed
        )
        train_dataset = train_val_split["train"]
        validation_dataset = train_val_split["test"]
        
        # Format all splits
        train_dataset = format_data(train_dataset)
        validation_dataset = format_data(train_val_split["test"])
        test_dataset = format_data(test_data["train"])

        # Create dataset with train, validation, and test
        result = DatasetDict({
            "train": train_dataset,
            "validation": validation_dataset,
            "test": test_dataset
        })

    # Create smaller subset for debugging
    if debug:
        result = DatasetDict({
            "train": result["train"].select(range(50)),
            "test": result["test"].select(range(5)),
            "validation": result["validation"].select(range(5))
        })
    
    # Apply filter if provided
    if data_filter_fn:
        result = data_filter_fn(result)

    return result

def load_test_data(
    test_dataset: Optional[str] = None,
    prompt_column: str = "question",
    completion_column: str = "answer",
    seed: int = 42,
    debug: bool = False,
    data_filter_fn: Optional[Callable] = None,
    dataset_format: str = "csv",
    cfg: DictConfig = None
) -> DatasetDict:
    """Load and prepare a test dataset with prompt and completion format.
    
    Args:
        test_dataset (Optional[str]): Path to the test dataset.
        prompt_column (str): Column name to use as prompt.
        completion_column (str): Column name to use as completion.
        seed (int): Random seed for reproducibility (unused, kept for API consistency).
        debug (bool): If True, loads a small subset for debugging.
        data_filter_fn (Optional[Callable]): Optional function to filter the dataset.
        dataset_format (str): Format of the dataset ("hf_dataset" or other, e.g. "csv").
        cfg (DictConfig): Configuration object (currently unused, reserved for future use).
    
    Returns:
        DatasetDict: Dataset with a formatted 'test' split.
    """
    # Load dataset with appropriate format
    if dataset_format == "hf_dataset":
        dataset = load_dataset(test_dataset)
        split_name = "test" if "test" in dataset else list(dataset.keys())[0]
        dataset = dataset[split_name]
    elif dataset_format == "json":
        with open(test_dataset) as f:
            dataset = json.load(f)
        dataset = Dataset.from_list(dataset)
    elif dataset_format == "jsonl":
        with open(test_dataset) as f:
            dataset = [json.loads(line) for line in f if line.strip()]
        dataset = Dataset.from_list(dataset)
    else:
        dataset = load_dataset(dataset_format, data_files=test_dataset)
        split_name = "test" if "test" in dataset else list(dataset.keys())[0]
        dataset = dataset[split_name]
    
    # Function to format dataset
    def format_data(dataset):
        return dataset.map(
            lambda example: {
                "prompt": example[prompt_column],
                "completion": example[completion_column]
            }
        )

    test_dataset = format_data(dataset)

    # Create test dataset
    result = DatasetDict({
        "test": test_dataset
    })

    # Create smaller subset for debugging
    if debug:
        result = DatasetDict({
            "test": result["test"].select(range(5)),
        })
    
    # Apply filter if provided
    if data_filter_fn:
        result = data_filter_fn(result)

    return result

def get_tokenizer(model_name_or_path: str) -> Any:
    """Get tokenizer for the specified model.
    
    Args:
        model_name_or_path (str): Name or path of the model.
        
    Returns:
        Any: The loaded tokenizer with pad_token set to eos_token.
    """
    token = os.environ.get("HF_ACCESS_TOKEN", "")
    if token=="":
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, token=token,  use_fast=True, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token 

    return tokenizer

def get_predictions_cpu(prompts: List[str], model_path: str, tokenizer: Any) -> List[str]:
    """Generate predictions for a list of prompts using a model on CPU.

    Args:
        prompts (List[str]): List of input prompts.
        model_path (str): Path to the model.
        tokenizer (Any): The tokenizer to use.

    Returns:
        List[str]: List of generated responses.
    """

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    batch_size = 64  # Smaller batch size due to potentially larger inputs with chat templates
    num_samples = len(prompts)
    predictions = []
    tokenizer.padding_side = "left"  # Ensure padding is on the left for causal models
    
    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch_prompts = prompts[start_idx:end_idx]
        
        # Convert prompts to messages format
        batch_messages = [[{"role": "user", "content": prompt}] for prompt in batch_prompts]
        
        # Apply chat template to each message
        formatted_texts = [
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False  # Not using thinking content as specified
            )
            for messages in batch_messages
        ]
        
        # Tokenize formatted texts
        model_inputs = tokenizer(formatted_texts, return_tensors="pt", padding=True, truncation=True)
        
        # Generate responses
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=32768
            )
        
        # Process each item in the batch
        all_generated_parts = []
        for i, output_ids in enumerate(generated_ids):
            # Extract only the generated part (excluding the prompt)
            prompt_length = model_inputs["input_ids"][i].size(0)
            generated_part = output_ids[prompt_length:].tolist()
            all_generated_parts.append(generated_part)
            
        # Use batch_decode for faster processing
        batch_predictions = tokenizer.batch_decode(all_generated_parts, skip_special_tokens=True)
        predictions.extend(batch_predictions)
        
        # Free up memory
        del model_inputs, generated_ids, all_generated_parts
        torch.cuda.empty_cache()

    return predictions

def get_predictions_multi_gpu(
    prompts: List[str], 
    model_path: str, 
    tokenizer: Any, 
    quantization_config: Optional[Any] = None
) -> List[str]:
    """Generate predictions for a list of prompts across multiple GPUs.

    Args:
        prompts (List[str]): List of input prompts.
        model_path (str): Path to the model.
        tokenizer (Any): The tokenizer to use.
        quantization_config (Optional[Any], optional): Quantization configuration. Defaults to None.

    Returns:
        List[str]: List of generated responses.
    """
    
    accelerator = Accelerator()

    if quantization_config:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map={"": accelerator.process_index},
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,    
            device_map={"": accelerator.process_index},
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

    with accelerator.split_between_processes(prompts) as prompts_batch:
        outputs=[]
        for prompt in tqdm(prompts_batch, desc=f"GPU {accelerator.process_index} generating", position=accelerator.process_index):
            message = [{"role": "user", "content": prompt}]
            formatted_text = [tokenizer.apply_chat_template(message,tokenize=False,add_generation_prompt=True,enable_thinking=False)]
            model.inputs = tokenizer(formatted_text, return_tensors="pt", padding=True, truncation=True).to("cuda")
            with torch.no_grad():
                generated_ids = model.generate(
                    **model.inputs,
                    max_new_tokens=32768
                )
            # Extract only the generated part (excluding the prompt)
            generated_part = generated_ids[0][model.inputs["input_ids"][0].size(0):].tolist()
            output = tokenizer.decode(generated_part, skip_special_tokens=True)
            outputs.append(output)

    predictions=gather_object(outputs)
    
    return predictions


def get_predictions_vllm(
    questions: List[str], 
    baseModelPath: str, 
    tensor_parallelism: bool = False
) -> List[str]:
    """Generate predictions using VLLM for a list of questions.

    Args:
        questions (List[str]): List of questions to answer.
        baseModelPath (str): Path to the base model.
        tensor_parallelism (bool, optional): Whether to use tensor parallelism. Defaults to False.

    Returns:
        List[str]: List of generated answer texts.
    """
    model, tokenizer = load_model(baseModelPath, gpu_id=None, tensor_parallelism=tensor_parallelism)
    
    # Build input texts by applying chat template where available
    all_input_texts = []
    all_output_texts = []
    for i in range(len(questions)):
        question = questions[i]
        
        message = [
        {'role': 'user', 'content': question}
        ]
        if tokenizer.chat_template is not None:
            input_text = tokenizer.apply_chat_template(message, return_tensors="pt", add_generation_prompt=True, tokenize=False)
        else:
            input_text = question
        all_input_texts.append(input_text)
    
    outputs = generate_outputs(all_input_texts, model, max_new_tokens=2048, temperature=0, use_tqdm=True)
    
    for output in outputs:
        generated_text = tokenizer.decode(output.outputs[0].token_ids, skip_special_tokens=True)
        all_output_texts.append(generated_text)
    
    destroy_model_parallel()
    destroy_distributed_environment()
    del model
    
    with contextlib.suppress(AssertionError):
        torch.distributed.destroy_process_group()
    gc.collect()
    torch.cuda.empty_cache()
    ray.shutdown()

    return all_output_texts

def evaluate_model_custom(
    model_path: str, 
    tokenizer: Any, 
    user_dataset: DatasetDict, 
    cfg: DictConfig, 
    eval_func: Callable[[List[str], List[str], List[str], str], float],
    trained: str = "trained"
) -> float:
    """
    Evaluate a model using custom evaluation code on the test set, save predictions to CSV, and return metric.

    Args:
        model_path (str): The path or name of model to evaluate.
        tokenizer (Any): The tokenizer to use.
        user_dataset (DatasetDict): The dataset to evaluate on.
        cfg (DictConfig): The configuration object.
        eval_func (Callable[[List[str], List[str], List[str], str], float]): The evaluation function that takes 
            (prompts, predictions, completions, system_prompt) as inputs and returns the output metric (float).
        trained (str, optional): The training status of the model. Defaults to "trained".

    Returns:
        float: The evaluation metric (e.g., accuracy).
    """

    prompts = user_dataset["prompt"]
    completions = user_dataset["completion"]

    if cfg.general.use_gpu:
        # Tensor parallelism does not work with quantized models
        predictions = get_predictions_vllm(prompts, model_path, tensor_parallelism=(trained == "base"))
    else:
        predictions = get_predictions_cpu(prompts, model_path, tokenizer)

    df = pd.DataFrame({
        "prompt": prompts,
        "predicted_response": predictions,
        "ground_truth": completions
    })

    # Save predictions alongside ground truth for inspection
    df.to_csv(os.path.join(cfg.general.output_path, f"{trained}_{os.path.basename(model_path)}_test_predictions.csv"), index=False)

    # Re-read from DataFrame to ensure consistent list types for the eval function
    prompts = df["prompt"].tolist()
    predictions = df["predicted_response"].tolist()
    completions = df["ground_truth"].tolist()
    result = eval_func(cfg, prompts, predictions, completions, system_prompt=cfg.evaluation.get("llm_eval_system_prompt",""))

    return result

def evaluate(cfg: DictConfig, prompts: List[str], predictions: List[str], completions: List[str], system_prompt: str = "") -> float:
    """Evaluate predictions against ground truth using LLM-based answer matching.

    Args:
        prompts (List[str]): List of input prompts/questions.
        predictions (List[str]): List of model-generated predictions.
        completions (List[str]): List of ground truth answers.
        system_prompt (str, optional): Custom system prompt for the LLM evaluator. Defaults to "".

    Returns:
        float: Accuracy score as a ratio of correct answers to total questions.
    """   
    prompts = prompts
    gt_answers = completions

    llm = ChatCompletionModel(cfg)
   
    from tqdm import tqdm
    total = 0
    correct = 0

    outputs = predictions

    for i in tqdm(range(len(prompts))):

        question = prompts[i]
        gt_answer = gt_answers[i]
        total += 1
        output = outputs[i]

        import time

        if system_prompt=="":
            system_prompt = """Given a domain problem, the correct answer, and the student's answer, determine if the student's answer is correct. You do not need to solve the problem; simply compare the student's answer with the correct answer and return 'true' if they match and 'false' if they do not. The correct_answer and student_answer need not exactly match, even if they mean the same thing then return 'true'. Also if either the option or the answer match between the two, then return 'true'"""
        prompt = [
            {'role': 'system', 'content': system_prompt },
            {'role': 'user', 'content': f'Problem: {question}\n\nCorrect Answer: {gt_answer}\n\nStudent Answer: {output}'}
        ]
        try:
            output = asyncio.run(llm.invoke(
                LLM_EVALUATION_PROMPT,
                prompt_args={
                    "question": prompts[i] if i < len(prompts) else "",
                    "ground_truth": gt_answers[i] if i < len(gt_answers) else "",
                    "generated_response": predictions[i] if i < len(predictions) else ""
                },
                response_format=LLM_EVALUATION_PROMPT_ResponseClass,
                source="Evaluator"
            ))
        except:
            output = LLM_EVALUATION_PROMPT_ResponseClass(is_correct=False, reason="LLM evaluation failed")

        if output.is_correct:
            correct += 1
            
        time.sleep(1)

    return correct/total if total > 0 else 0.0
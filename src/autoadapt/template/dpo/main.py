# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from typing import Any
import sys, os
import logging
import torch
from peft import get_peft_model
from omegaconf import DictConfig
import evaluate
import numpy as np
from hydra.core.global_hydra import GlobalHydra
from hydra import compose, initialize
import asyncio
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from autoadapt.utils.template import (
    evaluate_model_custom,
    evaluate_model,
    load_user_data, 
    get_tokenizer, 
    get_peft_config, 
    get_model, 
    get_metrics, 
)
from trl import DPOConfig, DPOTrainer
from accelerate import PartialState

import contextlib
import gc

import traceback

import autoadapt.utils.template as utils_template

def run(cfg: DictConfig, **kwargs: Any):
    # config logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Get tokenizer
    tokenizer = get_tokenizer(cfg.dpo_train.model_name_or_path)

    # Load dataset
    user_dataset = load_user_data(
        dataset_name=cfg.data.dataset_name_or_path,
        test_dataset=cfg.data.test_dataset_name_or_path if hasattr(cfg.data, 'test_dataset_name_or_path') else None,
        prompt_column=cfg.data.input_column,
        completion_column=cfg.data.response_column,
        rejected_column=cfg.data.rejected_column,
        test_ratio=cfg.data.test_ratio,
        validation_ratio=cfg.data.validation_ratio,
        seed=cfg.data.seed,
        debug=cfg.general.debug,
        data_filter_fn=kwargs.get("data_filter_fn", None),
        dataset_format=cfg.data.dataset_format,
        train_split=cfg.data.dataset_train_split,
        validation_split=cfg.data.dataset_eval_split,
        test_split=cfg.data.dataset_test_split,
        cfg=cfg
    )
    if cfg.general.use_gpu:
        device_string = PartialState().process_index
        quantization_config, model = get_model(cfg, device_string=device_string)
    else:
        quantization_config, model = get_model(cfg, device_string=None)

    peft_config = get_peft_config(cfg)
        
    if peft_config:
        model = get_peft_model(model, peft_config)

    # Metrics
    metrics_dict = get_metrics(cfg)

    if cfg.hpo_runtime:
        try:
            hpo_metric = evaluate.load(cfg.hpo.hpo_metric)
        except Exception as e:
            hpo_metric = evaluate.load("bleu")

    def preprocess_logits_for_metrics(logits, labels):
        return torch.argmax(logits, dim=-1)

    def compute_metrics(eval_pred):
        tokenizer.padding_side = "right"
        predictions = eval_pred.predictions        
        labels = eval_pred.label_ids
        labels = np.where(labels == -100, tokenizer.pad_token_id, labels)
        predictions = np.where(predictions == -100, tokenizer.pad_token_id, predictions)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_preds = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        if cfg.hpo_runtime:
            # Only compute HPO metric
            results = hpo_metric.compute(predictions=decoded_preds, references=decoded_labels)
            return results
        else:
            # Compute normal metrics
            results = {}
            for name, metric_obj in metrics_dict.items():
                results[name] = metric_obj.compute(predictions=decoded_preds, references=decoded_labels)
            return results

    # Training args
    training_args = DPOConfig(
        #Output Path
        output_dir=cfg.general.output_path,
        # Logging
        logging_dir=cfg.general.logs_path,
        logging_steps=cfg.dpo_train.logging_steps,
        # Batch Sizes
        per_device_train_batch_size=cfg.dpo_train.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        # Gradient Accumulation
        gradient_accumulation_steps=cfg.dpo_train.gradient_accumulation_steps,
        # Gradient Checkpointing
        gradient_checkpointing=True,
        # Model Checkpointing
        save_strategy="steps",
        save_steps=100,
        # Evaluation
        eval_strategy=cfg.data.eval_strategy if not getattr(cfg, "hpo_runtime", False) else "steps",
        eval_steps=cfg.dpo_train.eval_steps,
        eval_accumulation_steps=1,
        # SFT Parameters
        learning_rate=cfg.dpo_train.learning_rate,
        num_train_epochs=cfg.dpo_train.num_train_epochs,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=True,
        report_to="none",
        gradient_checkpointing_kwargs={'use_reentrant':False}, # Avoids the reentrant error in PEFT,
        dataloader_pin_memory=False,  # Keep the dataset in memory for faster access
        remove_unused_columns=False,
        optim="paged_adamw_32bit",
        beta=cfg.dpo_train.beta,
    )
    
    # Trainer
    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=user_dataset["train"],
        eval_dataset=user_dataset["validation"],
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        processing_class=tokenizer,
    )

    use_lora = hasattr(cfg, "lora") and hasattr(cfg.lora, "lora") and bool(cfg.lora.lora)
    use_prefix = hasattr(cfg, "prefix_tuning") and hasattr(cfg.prefix_tuning, "prefix_tuning") and bool(cfg.prefix_tuning.prefix_tuning)

    if not getattr(cfg, "hpo_runtime", False):
        # Dictionary to store results
        result = {}
        
        # Evaluate base model before training
        if hasattr(cfg.evaluation, 'base_llm_comparison') and cfg.evaluation.base_llm_comparison:
            print("Evaluating base model...")
            base_model_accuracy = evaluate_model(cfg.dpo_train.model_name_or_path, tokenizer, user_dataset["test"], cfg, trained="base")
            print("Base Model Accuracy: ", base_model_accuracy)
            result["base_model_accuracy"] = base_model_accuracy

        # Train the model
        trainer.train()
        model = trainer.model

        if use_lora or use_prefix:
            model = model.merge_and_unload()

        tokenizer = trainer.tokenizer
        trained_model_dir = os.path.join(cfg.general.output_path, f"trained-{os.path.basename(cfg.dpo_train.model_name_or_path)}-epochs={cfg.dpo_train.num_train_epochs}")
        model.save_pretrained(trained_model_dir)
        tokenizer.save_pretrained(trained_model_dir)

        print("Evaluating trained model...")
        trained_model_accuracy = evaluate_model(trained_model_dir, tokenizer, user_dataset["test"], cfg, trained="trained")

        print("Trained Model Accuracy: ", trained_model_accuracy)

        result["trained_model_accuracy"] = trained_model_accuracy

        # Write result files so the UI can display them
        with open(os.path.join(cfg.general.output_path, "trained_model_path.txt"), "w") as f:
            f.write(trained_model_dir)
        with open(os.path.join(cfg.general.output_path, "trained_model_accuracy.txt"), "w") as f:
            f.write(str(trained_model_accuracy))

    else:
        if cfg.evaluation.metrics[0]=="trained_model_accuracy":
            result = {}

            # Train the model
            trainer.train()
            model = trainer.model

            if use_lora or use_prefix:
                model = model.merge_and_unload()

            tokenizer = trainer.tokenizer
            trained_model_dir = os.path.join(cfg.general.output_path, f"trained-{os.path.basename(cfg.dpo_train.model_name_or_path)}-epochs={cfg.dpo_train.num_train_epochs}")
            model.save_pretrained(trained_model_dir)
            tokenizer.save_pretrained(trained_model_dir)

            del model
            
            with contextlib.suppress(AssertionError):
                torch.distributed.destroy_process_group()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print("Evaluating trained model for hpo...")
            if cfg.evaluation.get("eval_func") is None or cfg.evaluation.eval_func=="":
                trained_model_accuracy = evaluate_model(trained_model_dir, tokenizer, user_dataset["validation"], cfg, trained="trained")
            else:
                eval_func_callable = getattr(utils_template, cfg.evaluation.eval_func)
                trained_model_accuracy = evaluate_model_custom(trained_model_dir, tokenizer, user_dataset["validation"], cfg, eval_func_callable, trained="trained")
            print("Trained Model Accuracy in HPO: ", trained_model_accuracy)

            result["trained_model_accuracy"] = trained_model_accuracy
        else:
            trainer.train()
            model = trainer.model
            model.eval()

            # Tokenization function for HPO evaluation
            def tokenize(example):
                input_text = example[cfg.data.input_column]
                target_text = example[cfg.data.response_column]
                inputs = tokenizer(input_text, truncation=True, padding="max_length", max_length=512)
                targets = tokenizer(target_text, truncation=True, padding="max_length", max_length=512)
                inputs["labels"] = targets["input_ids"]
                return inputs

            tokenized_dataset = user_dataset["validation"].map(tokenize, batched=True)
            tokenized_dataset = tokenized_dataset.remove_columns([cfg.data.input_column, cfg.data.response_column])
            if torch.cuda.is_available():
                tokenized_dataset.set_format("torch", device="cuda", columns=["input_ids","attention_mask","labels"])
            else:
                tokenized_dataset.set_format("torch", device="cpu", columns=["input_ids","attention_mask","labels"])

            result = trainer.evaluate(eval_dataset=tokenized_dataset)

        if 'model' in locals():
            del model
        
        with contextlib.suppress(AssertionError):
            torch.distributed.destroy_process_group()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result

if __name__ == "__main__":
    
    # Initialize the config
    GlobalHydra.instance().clear()
    initialize(version_base=None, config_path="./conf")
    
    cfg = compose(config_name="config")

    # Run the main function
    result = run(cfg)
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from typing import Any
import sys
import os
import logging
import contextlib
import gc

import torch
import numpy as np
import evaluate
from omegaconf import DictConfig
from hydra.core.global_hydra import GlobalHydra
from hydra import compose, initialize
from peft import get_peft_model
from trl import SFTConfig, SFTTrainer
from accelerate import PartialState

import autoadapt.utils.template as utils_template
from autoadapt.utils.template import (
    load_user_data,
    get_tokenizer,
    get_peft_config,
    get_model,
    get_metrics,
    evaluate_model,
    evaluate_model_v2,
    evaluate_model_custom,
)


def run(cfg: DictConfig, **kwargs: Any) -> dict[str, Any]:
    """Run SFT training and evaluation pipeline.

    Loads data, configures the model with optional PEFT adapters, trains via
    ``SFTTrainer``, and evaluates the resulting model.  When ``cfg.hpo_runtime``
    is set, the function performs hyperparameter-optimisation–aware evaluation
    instead of the standard test-set evaluation.

    Args:
        cfg: Hydra configuration object containing data, model, training,
            and evaluation settings.
        **kwargs: Optional overrides.  Supports ``data_filter_fn`` to filter
            the loaded dataset before training.

    Returns:
        A dictionary of evaluation results keyed by metric name.
    """
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    tokenizer = get_tokenizer(cfg.sft_train.model_name_or_path)

    user_dataset = load_user_data(
        dataset_name=cfg.data.dataset_name_or_path,
        test_dataset=cfg.data.test_dataset_name_or_path if hasattr(cfg.data, 'test_dataset_name_or_path') else None,
        prompt_column=cfg.data.input_column,
        completion_column=cfg.data.response_column,
        test_ratio=cfg.data.test_ratio,
        validation_ratio=cfg.data.validation_ratio,
        seed=cfg.data.seed,
        debug=cfg.general.debug,
        data_filter_fn=kwargs.get("data_filter_fn", None),
        dataset_format=cfg.data.dataset_format,
        train_split=cfg.data.dataset_train_split,
        validation_split=cfg.data.dataset_eval_split,
        test_split=cfg.data.dataset_test_split,
        cfg=cfg,
    )

    if cfg.general.use_gpu:
        device_string = PartialState().process_index
        quantization_config, model = get_model(cfg, device_string=device_string)
    else:
        quantization_config, model = get_model(cfg, device_string=None)

    peft_config = get_peft_config(cfg)
    if peft_config:
        model = get_peft_model(model, peft_config)

    metrics_dict = get_metrics(cfg)

    if cfg.hpo_runtime:
        try:
            hpo_metric = evaluate.load(cfg.hpo.hpo_metric)
        except Exception:
            hpo_metric = evaluate.load("bleu")

    def preprocess_logits_for_metrics(
        logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        return torch.argmax(logits, dim=-1)

    def compute_metrics(eval_pred) -> dict[str, Any]:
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
            return hpo_metric.compute(predictions=decoded_preds, references=decoded_labels)

        results: dict[str, Any] = {}
        for name, metric_obj in metrics_dict.items():
            results[name] = metric_obj.compute(predictions=decoded_preds, references=decoded_labels)
        return results

    training_args = SFTConfig(
        output_dir=cfg.general.output_path,
        logging_dir=cfg.general.logs_path,
        logging_steps=cfg.sft_train.logging_steps,
        per_device_train_batch_size=cfg.sft_train.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.sft_train.gradient_accumulation_steps,
        gradient_checkpointing=True,
        save_strategy="steps",
        save_steps=100,
        eval_strategy=cfg.data.eval_strategy if not getattr(cfg, "hpo_runtime", False) else "steps",
        eval_steps=cfg.sft_train.eval_steps,
        eval_accumulation_steps=1,
        learning_rate=cfg.sft_train.learning_rate,
        num_train_epochs=cfg.sft_train.num_train_epochs,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=True,
        report_to="none",
        completion_only_loss=cfg.general.task_description == "Question Answering",
        gradient_checkpointing_kwargs={"use_reentrant": False},  # avoids reentrant error in PEFT
        dataloader_pin_memory=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=user_dataset["train"],
        eval_dataset=user_dataset["validation"],
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    )

    
    use_lora = hasattr(cfg, "lora") and hasattr(cfg.lora, "lora") and bool(cfg.lora.lora)
    use_prefix = hasattr(cfg, "prefix_tuning") and hasattr(cfg.prefix_tuning, "prefix_tuning") and bool(cfg.prefix_tuning.prefix_tuning)

    if not getattr(cfg, "hpo_runtime", False):
        result: dict[str, Any] = {}

        if hasattr(cfg.evaluation, 'base_llm_comparison') and cfg.evaluation.base_llm_comparison:
            print("Evaluating base model...")
            base_model_accuracy = evaluate_model(cfg.sft_train.model_name_or_path, tokenizer, user_dataset["test"], cfg, trained="base")
            print("Base Model Accuracy: ", base_model_accuracy)
            result["base_model_accuracy"] = base_model_accuracy

        trainer.train()
        model = trainer.model

        if use_lora or use_prefix:
          model = model.merge_and_unload()

        tokenizer = trainer.processing_class
        trained_model_dir = os.path.join(cfg.general.output_path, f"trained-{os.path.basename(cfg.sft_train.model_name_or_path)}-epochs={cfg.sft_train.num_train_epochs}")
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
        if cfg.evaluation.metrics[0] == "trained_model_accuracy":
            result: dict[str, Any] = {}

            trainer.train()
            model = trainer.model
            if use_lora or use_prefix:
                model = model.merge_and_unload()
            tokenizer = trainer.processing_class
            trained_model_dir = os.path.join(cfg.general.output_path, f"trained-{os.path.basename(cfg.sft_train.model_name_or_path)}-epochs={cfg.sft_train.num_train_epochs}")
            model.save_pretrained(trained_model_dir)
            tokenizer.save_pretrained(trained_model_dir)

            del model
            
            with contextlib.suppress(AssertionError):
                torch.distributed.destroy_process_group()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print("Evaluating trained model for HPO...")
            if cfg.evaluation.get("eval_func") is None or cfg.evaluation.eval_func == "":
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

            def tokenize(example: dict[str, str]) -> dict[str, Any]:
                input_text = example[cfg.data.input_column]
                target_text = example[cfg.data.response_column]
                inputs = tokenizer(input_text, truncation=True, padding="max_length", max_length=512)
                targets = tokenizer(target_text, truncation=True, padding="max_length", max_length=512)
                inputs["labels"] = targets["input_ids"]
                return inputs

            tokenized_dataset = user_dataset["validation"].map(tokenize, batched=True)
            tokenized_dataset = tokenized_dataset.remove_columns(
                [cfg.data.input_column, cfg.data.response_column]
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenized_dataset.set_format(
                "torch", device=device, columns=["input_ids", "attention_mask", "labels"]
            )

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
    GlobalHydra.instance().clear()
    initialize(version_base=None, config_path="./conf")
    cfg = compose(config_name="config")
    result = run(cfg)
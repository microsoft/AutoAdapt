# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from collections import defaultdict
from typing import Any, Dict
from unittest.mock import Base
import optuna
from omegaconf import DictConfig, ListConfig
from optuna.distributions import (
    FloatDistribution,
    CategoricalDistribution,
    IntDistribution,
    BaseDistribution,
)


def extract_search_space(
    cfg: DictConfig, parent_key: str = "", sep: str = ".", default_config: dict = {}
) -> Dict[str, BaseDistribution]:
    """
    Extracts the search space from the given configuration dictionary.
    Args:
        cfg (DictConfig): The configuration dictionary to extract from.
    Returns:
        Dict[str, Any]: A flat dictionary with dot-separated keys and their corresponding values.
    """
    flat_result = {}

    for k, v in cfg.items():
        full_key = f"{parent_key}{sep}{k}" if parent_key else k

        if isinstance(v, DictConfig) and "type" in v:
            default_val = default_config.get(k, None)

            param_type = v["type"]
            if param_type == "float":
                if default_val is not None:
                    if v["low"] > default_val:
                        v["low"] = float(default_val)
                    elif v["high"] < default_val:
                        v["high"] = float(default_val)
                flat_result[full_key] = FloatDistribution(
                    low=v["low"],
                    high=v["high"],
                )
            elif param_type == "int":
                if default_val is not None:
                    if v["low"] > default_val:
                        v["low"] = int(default_val)
                    elif v["high"] < default_val:
                        v["high"] = int(default_val)
                flat_result[full_key] = IntDistribution(
                    low=v["low"],
                    high=v["high"],
                )
            elif param_type == "categorical":
                if default_val is not None:
                    if default_val not in v["choices"]:
                        v["choices"].append(default_val)
                flat_result[full_key] = CategoricalDistribution(v["choices"])
            else:
                raise ValueError(f"Unsupported parameter type: {param_type}")
        elif isinstance(v, DictConfig):  # nested dict
            flat_result.update(extract_search_space(v, full_key, sep, default_config=default_config))

    return flat_result


def suggest_from_cfg(cfg: DictConfig, trial: optuna.Trial, parent_key="") -> DictConfig:
    """
    Recursively suggest hyperparameters from a given configuration dictionary.
    Args:
        cfg (DictConfig): The configuration dictionary to suggest from.
        trial (optuna.Trial): The Optuna trial object.
        parent_key (str): The parent key for nested configurations.
    Returns:
        DictConfig: The updated configuration dictionary with suggested values.
    """
    for key, value in cfg.items():
        full_key = f"{parent_key}.{key}" if parent_key else key

        if isinstance(value, DictConfig) and "type" in value:
            param_type = value["type"]

            if param_type == "float":
                suggested = trial.suggest_float(
                    name=full_key,
                    low=value.low,
                    high=value.high,
                    log=value.get("log", False)
                )
            elif param_type == "int":
                suggested = trial.suggest_int(
                    name=full_key,
                    low=value.low,
                    high=value.high,
                    log=value.get("log", False)
                )
            elif param_type == "categorical":
                suggested = trial.suggest_categorical(
                    name=full_key,
                    choices=value.choices
                )
            else:
                raise ValueError(f"Unsupported type '{param_type}' at key '{full_key}'")

            # Set the resolved value
            cfg[key] = suggested

        elif isinstance(value, DictConfig):
            # Recurse into nested dictionaries
            suggest_from_cfg(value, trial, parent_key=full_key)

        elif isinstance(value, ListConfig):
            # Optionally handle lists if needed
            # continue  # Skipping list processing for now
            if full_key=="evaluation.metrics":
                continue
            else:
                suggested = trial.suggest_categorical(
                    name=full_key,
                    choices=value
                )
                cfg[key] = suggested

    return cfg


def nest_flat_dict(flat_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Converts a flat dictionary with dot-separated keys into a nested dictionary.

    This is useful when you want to convert something like:
        {
            'sft_train.per_device_train_batch_size': 16,
            'sft_train.learning_rate': 0.0005,
        }

    Into a nested structure like:
        {
            'sft_train': {
                'per_device_train_batch_size': 16,
                'learning_rate': 0.0005,
            }
        }

    This nested dictionary can then be passed to OmegaConf.create()
    to obtain a DictConfig with hierarchical key access.

    Args:
        flat_dict (Dict[str, Any]): Flat dictionary with dot-separated keys

    Returns:
        Dict[str, Any]: Nested dictionary
    """
    nested = {}
    for key, value in flat_dict.items():
        parts = key.split(".")  # Split key into hierarchy
        d = nested
        for p in parts[:-1]:
            if p not in d:
                d[p] = {}  # Create sub-dictionary if not present
            d = d[p]  # Dive one level deeper
        d[parts[-1]] = value  # Set the final value at the deepest level
    return nested

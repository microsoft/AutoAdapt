# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from typing import Dict, List
from itertools import combinations
import yaml

from autoadapt.adapt.adapt_step import AdaptStep

def load_code_mapping(file_path: str) -> Dict[str, str]:
    """
    Load the code mapping from a YAML file.
    Args:
        file_path (str): The path to the YAML file.
    Returns:
        Dict[str, str]: A dictionary mapping normalized keys to code files.
    """
    
    # Load the YAML file
    with open(file_path) as f:
        data = yaml.safe_load(f)

    # Create a mapping of normalized keys to code files
    config_map = {}
    
    # Iterate through the code mapping entries
    for entry in data['code_mapping']:
        parts = entry['id'].split(',')
        head = parts[0]
        tail = sorted(parts[1:]) # Sort the tail parts to ensure consistent ordering
        norm_key = ','.join([head] + tail)
        config_map[norm_key] = entry['code_base']
    return config_map


def get_fallback_keys(key_str) -> List[str]:
    """
    Generate all possible fallback keys from the given key string.
    The first part of the key string is treated as a head,
    and the rest are treated as tails.
    
    Args:
        key_str (str): The key string to generate fallbacks from.
    Returns:
        List[str]: A list of all possible fallback keys.
    """
    parts = key_str.split(',')
    head = parts[0]
    tail = sorted(parts[1:])

    fallbacks = []
    for i in range(len(tail), -1, -1):
        for combo in combinations(tail, i):
            fallback_key = ','.join([head] + list(combo))
            fallbacks.append(fallback_key)
    return fallbacks


def mapping_code_template(code_mapping_config: Dict, step: AdaptStep) -> str:
    """Mapping code template for the step."""

    # generate the key for the code mapping
    key = ",".join([step.name] + sorted(list(step.step_config.keys())))

    for fallback_key in get_fallback_keys(key):
        if fallback_key in code_mapping_config:
            return code_mapping_config[fallback_key]
    return ""  # Or raise error



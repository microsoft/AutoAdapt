# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os, sys
from typing import Any
from omegaconf import DictConfig
from hydra import initialize, compose
from hydra.core.global_hydra import GlobalHydra

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    build_or_load_index,
    evaluate_rag,
)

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

def run(cfg: DictConfig, **kwargs: Any):
    
    coll = build_or_load_index(cfg)
    base_model_path = cfg.rag_params.model_name_or_path

    eval_score = evaluate_rag(
        coll=coll, 
        cfg=cfg, 
        base_model_path=base_model_path, 
        data_filter_fn=kwargs.get("data_filter_fn", None),
    )
    
    print(f"Average Accuracy: {eval_score:.3f}")

    result = {
        "average_accuracy": eval_score,
    }

    return result

if __name__ == "__main__":
    GlobalHydra.instance().clear()
    initialize(version_base=None, config_path="./conf")  # reuse conf folder
    cfg = compose(config_name="config")
    run(cfg)

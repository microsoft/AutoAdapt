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


def _write_status(output_path: str, filename: str, content: str) -> None:
    """Write a progress/status file so the backend can report stage progress."""
    os.makedirs(output_path, exist_ok=True)
    with open(os.path.join(output_path, filename), "w") as f:
        f.write(content)


def run(cfg: DictConfig, **kwargs: Any):
    output_path = str(cfg.general.output_path)

    # ── Stage 1: Build / load ChromaDB index ──────────────────────────────────
    _write_status(output_path, "rag_index_status.txt", "In Process")
    print("=== Stage 1: Building ChromaDB index ===")
    coll = build_or_load_index(cfg)
    chroma_db_path = str(cfg.rag_data.chroma_db_path)
    _write_status(output_path, "rag_index_status.txt", "Success")
    _write_status(output_path, "rag_index_path.txt", chroma_db_path)
    print(f"=== ChromaDB index ready at: {chroma_db_path} ===")

    # ── Stage 2: Evaluate RAG pipeline ────────────────────────────────────────
    base_model_path = cfg.rag_params.model_name_or_path
    _write_status(output_path, "rag_eval_status.txt", "In Process")
    print("=== Stage 2: Evaluating RAG pipeline ===")
    eval_score = evaluate_rag(
        coll=coll,
        cfg=cfg,
        base_model_path=base_model_path,
        data_filter_fn=kwargs.get("data_filter_fn", None),
    )
    _write_status(output_path, "rag_eval_status.txt", "Success")
    _write_status(output_path, "rag_eval_score.txt", f"{eval_score:.3f}")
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

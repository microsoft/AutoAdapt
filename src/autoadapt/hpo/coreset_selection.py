# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import math
from omegaconf import DictConfig
from datasets import DatasetDict

import os
import sys
curdir = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(curdir,"../../../src/"))
from deepcore.methods.submodular_emb import SubmodularEmb
import gc
import torch

class CoresetSelector:
    """
    A class to select a coreset from a dataset.
    """

    def __init__(self, cfg: DictConfig):
        """
        Initialize the CoresetSelector.

        Args:
            cfg: The configuration for the coreset selection.
        """
        self.cfg = cfg

    def select(self, dataset: DatasetDict):
        """
        Select a coreset from the dataset.

        Args:
            dataset: The dataset to select the coreset from.

        Returns:
            A coreset of the dataset.
        """
        raise NotImplementedError("Coreset selection not implemented.")

class EmbeddingCoresetSelector(CoresetSelector):
    """
    A class to select a coreset from a dataset.
    """

    def __init__(self, cfg: DictConfig):
        """
        Initialize the CoresetSelector.

        Args:
            cfg: The configuration for the coreset selection.
        """
        self.cfg = cfg
        self.seed = 42
        self.train_subset = None
        self.val_subset = None

    def select(self, dataset: DatasetDict):
        """
        Select a coreset from the dataset.

        Args:
            dataset: The dataset to select the coreset from.

        Returns:
            A coreset of the dataset.
        """

        if "train" in dataset:
            if self.train_subset is None:
                dst_train = dataset["train"]
                train_coreset_method = SubmodularEmb(dst_train, self.cfg, model_name='intfloat/e5-large-v2', fraction=self.cfg.hpo.coreset_train_ratio, random_seed=self.seed)
                self.train_subset = train_coreset_method.select()
                del train_coreset_method
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                # return self.train_subset
                pass

        if "validation" in dataset:
            if self.val_subset is None:
                dst_val = dataset["validation"]
                val_coreset_method = SubmodularEmb(dst_val, self.cfg, model_name='intfloat/e5-large-v2', fraction=self.cfg.hpo.coreset_val_ratio, random_seed=self.seed)
                self.val_subset = val_coreset_method.select()
                del val_coreset_method
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                # return self.val_subset
                pass

        # Select the subset from each split
        data_dict = {}
        if "train" in dataset:
            data_dict["train"] = dataset["train"].select(self.train_subset["indices"])
        if "validation" in dataset:
            data_dict["validation"] = dataset["validation"].select(self.val_subset["indices"])
        if "test" in data_dict:
            data_dict["test"] = dataset["test"]
        coreset_dataset = DatasetDict(data_dict)

        return coreset_dataset
    

class RandomCoresetSelector(CoresetSelector):
    """
    A class to select a random coreset from a dataset.
    """

    def __init__(self, cfg: DictConfig):
        """
        Initialize the RandomCoresetSelector.

        Args:
            cfg: The configuration for the coreset selection.
        """
        super().__init__(cfg)
        self.coreset_dataset = None

    def select(self, dataset: DatasetDict):
        """
        Select a random coreset from the dataset.
        Args:
            dataset: The dataset to select the coreset from.
        Returns:
            A random coreset of the dataset.
        """
        if self.coreset_dataset is None:
            # Select a random subset of the dataset
            # get the original dataset size for each split
            corset_sizes = {
                "train": math.ceil(
                    len(dataset["train"]) * self.cfg.hpo.coreset_train_ratio
                ),
                "validation": math.ceil(
                    len(dataset["validation"]) * self.cfg.hpo.coreset_val_ratio
                ),
                # "test": len(dataset["test"]),  # keep the test set size as is
            }

            # Get a random subset from each split
            self.coreset_dataset = DatasetDict(
                {
                    split: dataset[split].shuffle(seed=42).select(range(size))
                    for split, size in corset_sizes.items()
                    if split in dataset
                }
            )
        else:
            pass

        return self.coreset_dataset

if __name__ == "__main__":

    import hydra
    import sys
    import os
    from datasets import load_dataset
    curdir = os.path.dirname(os.path.realpath(__file__))
    sys.path.append(os.path.join(curdir,"../../../src/"))

    @hydra.main(config_path="../../../app/orca/conf", config_name="config_local")
    def main(cfg: DictConfig):
        dataset_path = cfg.data.dataset_name_or_path
        dataset = load_dataset(dataset_path)

        sample_sizes = {
            "train": 128,
            "validation": 128,
            # "test": len(dataset["test"]),  # keep the test set size as is
        }
        sampled_dataset = DatasetDict(
            {
                split: dataset[split].shuffle(seed=42).select(range(size))
                for split, size in sample_sizes.items()
                if split in dataset
            }
        )
        coreset_selector = EmbeddingCoresetSelector(cfg)
        coreset_dataset = coreset_selector.select(sampled_dataset)
        print("coreset_dataset: ", coreset_dataset)

    main()


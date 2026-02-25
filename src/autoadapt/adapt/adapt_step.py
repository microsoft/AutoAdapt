# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from omegaconf import DictConfig
from pydantic import BaseModel
from typing import Any

import logging



logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class AdaptStep(BaseModel):
    """Pipeline class is the class for representing the entire pipeline of domain adaptation training."""

    class Config:
        arbitrary_types_allowed = True

    name: str = ""
    """The name of the step."""

    description: str = ""
    """The description of the step."""

    step_config: DictConfig = None
    """The configuration of the step."""

    step_hparam_config: DictConfig = None
    """The hyperparameter range configuration of the step."""

    skip_hpo: bool = False
    """Whether to skip HPO for this step (e.g., for direct_parameter nodes with fixed values)."""

    def __init__(
        self,
        name: str,
        description: str = "",
        step_config: DictConfig = None,
        step_hparam_config: DictConfig = None,
        skip_hpo: bool = False,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.description = description
        self.step_config = step_config
        self.step_hparam_config = step_hparam_config
        self.skip_hpo = skip_hpo

    def __str__(self):
        # Generate a formatted string representation
        return f"Step: {self.name} ({self.type})\n"

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from math import pi
from pathlib import Path
from typing import List

from pydantic import BaseModel
from sympy import Union

from autoadapt.adapt.adapt_step import AdaptStep


class Pipeline(BaseModel):
    """Pipeline class is the class for representing the entire pipeline of domain adaptation training."""

    steps: List[AdaptStep] = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def add_step(self, step: AdaptStep):
        """Add a step to the pipeline."""
        self.steps.append(step)

    def execute(self):
        for step in self.steps:
            step.execute()

    def __str__(self):
        # Format the steps section
        pipeline_str = "\n# Pipeline:\n"
        pipeline_str += "\n".join(
            f"  - Step-{i + 1}: {step.name}" for i, step in enumerate(self.steps)
        )
        return pipeline_str

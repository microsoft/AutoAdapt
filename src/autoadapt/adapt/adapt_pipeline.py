# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from math import pi
from pathlib import Path
from typing import List
from venv import logger

from pydantic import BaseModel
from sympy import Union

from autoadapt.adapt.adapt_step import AdaptStep


class AdaptPipeline(BaseModel):
    """Pipeline class is the class for representing the entire pipeline of domain adaptation training."""

    steps: List[AdaptStep] = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def add_step(self, step: AdaptStep):
        """Add a step to the pipeline."""
        self.steps.append(step)

    def execute(self):
        """Execute the pipeline by running each step in order."""
        
        logger.info("Executing AdaptPipeline...")

        for step in self.steps:
            step.execute()
            
    def get_steps(self) -> List[AdaptStep]:
        """Get the steps in the pipeline."""
        return self.steps

    def __str__(self):
        # Format the steps section
        pipeline_str = "\n# Pipeline:\n"
        pipeline_str += "\n".join(
            f"  - Step-{i + 1}: {step.name}" for i, step in enumerate(self.steps)
        )
        return pipeline_str

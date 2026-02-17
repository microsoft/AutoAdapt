# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


def get_display_text(text: str) -> str:
    """
    Get the display text for the given text.
    Args:
        text: the text to display
    Returns:
        the display text
    """
    display_text_mapping = {
        "sft": "Supervised Fine-Tuning",
        "rlhf": "Reinforcement Learning from Human Feedback",
        "hpo": "Hyperparameter Optimization",
        "execution": "Execution",
        "evaluation": "Evaluation",
        "planning": "Planning",
        "inference": "Inference",
    }
    return display_text_mapping.get(text, text)

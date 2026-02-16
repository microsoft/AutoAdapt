# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import inspect
from typing import Any
from rich.console import Console
from rich.markdown import Markdown


console = Console()

def cli_message(message: Any, source: str = "", type="text", **kwargs):
    """
    Post a message to the chat.
    Args:
        message (str): The content of the message (Text Element content).
        source (str): The source of the message. Default is "".
        type (str): The type of the message. Default is "text".
        **kwargs: Additional keyword arguments.
        
    Returns:
        None
    """
    if not source:
        try:
            caller = inspect.stack()[1].frame.f_locals.get("self", None)
            source = caller.__class__.__name__ if caller else "Unknown"
        except Exception as e:
            pass

    if type == "markdown":
        markdown = Markdown(message)
        console.print(markdown)
    elif type == "agent":
        markdown = Markdown(f"[{source}] {message}")
        console.print(markdown, style="red bold")
    elif type == "node":
        console.print(
            f"[{source}] Resolving configuration for node: {message.name}", style="bold"
        )
    else:
        console.print(f"[{source}] {message}", style="bold")

    pass

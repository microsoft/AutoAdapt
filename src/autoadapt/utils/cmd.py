# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


# all the utilities for command line interface
from omegaconf import DictConfig
from rich.console import Console
from rich.table import Table
from pyfiglet import Figlet

from autoadapt.adapt.adapt_step import AdaptStep
from autoadapt.adapt.adapt_pipeline import AdaptPipeline


def print_autoadapt_header():
    """Print the welcome message to the console"""
    console = Console()
    console.print(welcome_message(), style="bold")
    print_logo("AutoAdapt")


def print_logo(text: str):

    console = Console()
    # Pick your font
    fig = Figlet(font="ansi_shadow")  # or 'slant', 'big', 'block', etc.

    # Define color list (looped if word is longer)
    colors = [
        "red",
        "green",
        "yellow",
        "blue",
        "red",
        "cyan",
        "red",
        "magenta",
        "yellow",
    ]

    # Render each character separately
    letter_art = [fig.renderText(char).splitlines() for char in text]

    # Determine max number of lines per letter
    max_lines = max(len(lines) for lines in letter_art)

    # Normalize height (pad short letters with empty lines)
    for i, lines in enumerate(letter_art):
        while len(lines) < max_lines:
            lines.append(" " * len(lines[0]))

    # Print line-by-line with per-letter color
    for line_idx in range(max_lines):
        line = ""
        for i, lines in enumerate(letter_art):
            color = colors[i % len(colors)]
            line += f"[{color}]{lines[line_idx]}[/]"
        console.print(line)


def welcome_message() -> str:
    """Prepare the header for the command line interface"""
    header = """
******************************************************************************* 
*                           Welcome to AutoAdapt                              *
*                                                                             *
*  AutoAdapt is a powerful tool designed to simplify the domain adaptation    *
*  of your LLM model. It automatically identifies the training pipeline and   *
*  makes decisions at various levels, such as determining the necessity of a  *
*  data augmentation step and selecting appropriate training hyperparameters. *
*                                                                             *                                        
******************************************************************************* 
"""
    return header


def print_pipeline(console: Console, pipeline: AdaptPipeline):
    """Print the pipeline in a table format"""
    console = Console()
    table = Table()

    # Add columns
    table.add_column("ID", justify="center", style="cyan", no_wrap=True)
    table.add_column("Name", style="green")
    table.add_column("Type", style="magenta")
    table.add_column("Description", style="yellow")

    # Add rows dynamically from the list of steps
    for step in pipeline.steps:
        table.add_row(str(step.id), step.name, step.type, step.description)

    console.print(table)


def print_eval_results_as_table(console: Console, results: dict):
    """Print a dictionary as a table"""
    table = Table()

    # Add columns
    table.add_column("Metric", style="cyan", justify="left")
    table.add_column("Value", style="magenta", justify="right")

    # Add rows from the dictionary
    for key, value in results.items():
        table.add_row(key, f"{value:.3f}")

    # Print the table
    console.print(table)


def print_step_config(console: Console, step: AdaptStep):
    """Print the step configuration in a table format"""
    table = Table(title="")
    step_config: DictConfig = step.step_config

    table.add_column("Key", style="bold cyan", justify="left")
    table.add_column("Value", style="bold yellow", justify="left")

    def add_rows_to_table(d, parent):
        for key, value in d.items():
            full_key = f"{parent}.{key}" if parent else str(key)
            if isinstance(value, DictConfig) or isinstance(value, dict):
                add_rows_to_table(value, full_key)
            else:
                if "general" not in full_key:  # exclude general config
                    table.add_row(full_key, str(value))

    add_rows_to_table(step_config, "")
    console.print(table)


def print_console_title(console: Console, message: str, line_length: int = 80):
    """Print a title in the console"""
    padding = (line_length - len(message)) // 2
    console.print("=" * line_length)
    console.print(f"{' ' * padding}{message}{' ' * padding}", style="bold green")
    console.print("=" * line_length)

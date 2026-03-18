# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import argparse
import logging
import os
from omegaconf import OmegaConf
from rich.console import Console
from rich.logging import RichHandler
import subprocess
from pathlib import Path

from autoadapt.adapt.autoadapt_executor import AutoAdaptExecutor
from autoadapt.utils.cmd import (
    print_autoadapt_header,
    print_logo,
    welcome_message,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def main():

    print_autoadapt_header()
    
    console = Console()
    print_logo("AutoAdapt")
    console.print(f"[bold cyan]{welcome_message()}[/bold cyan]")

    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        handlers=[RichHandler(console=console)],
    )

    logger = logging.getLogger("rich")

    parser = argparse.ArgumentParser(prog="autoadapt", description="AutoAdapt CLI tool")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")


    # `run` command
    run_parser = subparsers.add_parser("run", help="Run the training pipeline")
    run_parser = subparsers.add_parser("dashboard", help="Run the training pipeline using dashboard")
    run_parser.add_argument("--config", type=str, help="Path to the configuration file")

    # `help` command
    help_parser = subparsers.add_parser("help", help="Show help for commands")
    help_parser.add_argument(
        "command", type=str, nargs="?", help="Command to show help for (optional)"
    )

    # Parse the arguments
    args = parser.parse_args()

    if args.command == "run":

        # Initialize the coordinator
        config_path = args.config if args.config else "config.yaml"
        cfg = OmegaConf.load(config_path)
        executor = AutoAdaptExecutor(cfg=cfg, require_approval=False)
        executor.run()

    elif args.command == "dashboard":  # Run the dashboard

        base_dir = Path(__file__).parent
        aaa = os.path.join(base_dir, "dashboard")
        print(f"Dashboard path: {aaa}")
        os.environ["STREAMLIT_HOME"] = os.path.join(base_dir, "dashboard")

        home_path = Path(__file__).parent / "dashboard" / "Home.py"
        subprocess.run(["streamlit", "run", str(home_path)])

    elif args.command == "help":
        if args.command:
            # Show help for the specific command
            subcommand_parser = subparsers.choices.get(args.command)
            if subcommand_parser:
                subcommand_parser.print_help()
            else:
                print(f"No such command: {args.command}")
        else:
            # Show general help
            parser.print_help()
    else:
        # Show general help
        parser.print_help()

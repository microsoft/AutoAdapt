# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from __future__ import annotations

import asyncio
import hydra
import logging
from omegaconf import DictConfig
from rich.console import Console

from autoadapt.adapt.autoadapt_executor import AutoAdaptExecutor
from autoadapt.frontend.cli_message import cli_message
from autoadapt.utils.cmd import print_autoadapt_header
from autoadapt.utils.misc import get_logger


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@hydra.main(config_path="./conf", config_name="config", version_base=None)
def run(cfg: DictConfig):

    print_autoadapt_header()

    # config logging
    logger = get_logger(cfg)

    # initialize the coordinator
    executor: AutoAdaptExecutor = AutoAdaptExecutor(
        cfg=cfg, ui_event_handler=cli_message
    )

    logger.info("=== Starting planning ===")

    console = Console()
    console.print("=== Starting planning ===", style="bold")

    asyncio.run(executor.plan(force_run=True))

    # print(executor.token_usage_report())

if __name__ == "__main__":
    run()

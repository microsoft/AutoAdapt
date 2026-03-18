# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from __future__ import annotations

import asyncio
import os
from autogen_core import EVENT_LOGGER_NAME
import hydra
import logging
from omegaconf import DictConfig

from autoadapt.adapt.autoadapt_executor import AutoAdaptExecutor
from autoadapt.frontend.cli_message import cli_message
from autoadapt.utils import ui
from autoadapt.utils.cmd import print_logo, print_autoadapt_header
from autoadapt.utils.log import LogHandler


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@hydra.main(config_path="./conf", config_name="config", version_base=None)
def run(cfg: DictConfig):

    print_autoadapt_header()

    # config logging
    logger = logging.getLogger(EVENT_LOGGER_NAME)
    # logger = logging.getLogger()
    os.makedirs(cfg.general.logs_path, exist_ok=True)
    log_handler = LogHandler(filename=os.path.join(cfg.general.logs_path, "log.jsonl"))
    logger.handlers = [log_handler]

    # initialize the coordinator
    executor: AutoAdaptExecutor = AutoAdaptExecutor(
        cfg=cfg, ui_event_handler=cli_message, require_approval=False
    )

    logger.info("Run AutoAdapt")
    asyncio.run(executor.run(force_run=True))

    print(executor.token_usage_report())

if __name__ == "__main__":
    run()

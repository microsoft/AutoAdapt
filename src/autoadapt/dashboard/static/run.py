# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from __future__ import annotations

import asyncio
import os
from pathlib import Path
from autogen_core import EVENT_LOGGER_NAME
import logging
from omegaconf import DictConfig, OmegaConf

from autoadapt.adapt.autoadapt_executor import AutoAdaptExecutor
from autoadapt.frontend.cli_message import cli_message
from autoadapt.utils.log import LogHandler

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def run():
    
    # load the configuration file
    cfg: DictConfig = OmegaConf.load(os.path.join(Path.cwd(), "conf/config.yaml"))
    
    # config logging
    logger = logging.getLogger(EVENT_LOGGER_NAME)
    os.makedirs(cfg.general.logs_path, exist_ok=True)
    log_handler = LogHandler(filename=os.path.join(cfg.general.logs_path, "log.jsonl"))
    logger.handlers = [log_handler]

    # initialize the coordinator
    executor: AutoAdaptExecutor = AutoAdaptExecutor(
        cfg=cfg, ui_event_handler=cli_message, require_approval=False
    )

    logger.info("Run AutoAdapt")
    asyncio.run(executor.run())

    logger.info(executor.token_usage_report())

if __name__ == "__main__":
    run()

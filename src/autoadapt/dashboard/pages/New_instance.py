# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import asyncio
import os
from pathlib import Path
import shutil
import streamlit as st
from omegaconf import DictConfig, OmegaConf
from hydra.core.global_hydra import GlobalHydra
from hydra import compose, initialize
import subprocess

import sys
import os
dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(dir_path, "../../../"))

from autoadapt.dashboard.utils import show_config_preparation
from autoadapt.adapt.autoadapt_executor import AutoAdaptExecutor
from autoadapt.frontend.streamlit_message import post_streamlit_message
from autoadapt.utils.misc import get_status, write_status

st.set_page_config(page_title="New Instance", page_icon="🆕", layout="wide")

# Title and description
st.subheader("Start a New Instance")
st.sidebar.header("New Instance")
show_config_preparation()

# Load the configuration file
config_path = os.path.join(Path.cwd(), "conf/config.yaml")
cfg = OmegaConf.load(config_path)

@st.cache_data
def load_config():
    # Path to the configuration file
    config_path = os.path.join(Path.cwd(), "conf/config.yaml")

    # Load and display the configuration file content
    if os.path.exists(config_path):

        st.info("✅ Configuration file 'config.yaml' has been automatically detected.")

        with open(config_path, "r") as file:
            config_content = file.read()

        with st.expander("🔧 View Configuration (config.yaml)", expanded=False):
            st.code(config_content, language="yaml")
    else:
        st.error(f"Configuration file not found at {config_path}")


# Define the function to start AutoAdapt
@st.cache_data
def execute_pipeline():

    # copy the run.py file to the workspace
    workspace_path = cfg.general.workspace_path
    os.makedirs(workspace_path, exist_ok=True)

    # get current file path
    template_run_path = os.path.join(os.path.dirname(__file__), "../static/run.py")
    run_script_path = os.path.join(cfg.general.workspace_path, "run.py")

    if os.path.exists(template_run_path):
        shutil.copyfile(template_run_path, run_script_path)

    # run the AutoAdapt process in another process
    st.markdown("ℹ️ **AutoAdapt is now running in the background.**")
    st.markdown("🔍 You can monitor progress and view logs using the link below:")
    st.page_link("pages/View_status.py", label="📊 View Status")

    # Run the AutoAdapt script in the background
    command = f"nohup python {run_script_path} &"
    subprocess.Popen(command, shell=True)


# Start button
st.text("Click the button below to start AutoAdapt with the loaded configuration.")
if st.button("🚀 Start AutoAdapt"):
    # Load the configuration
    load_config()

    st.markdown(
        f"""
    The AutoAdapt process is ready to begin with the following task configuration:

    ##### 📘 Task Details
    - **Dataset**: `{cfg.data.dataset_name_or_path}`
    - **Task Description**: {cfg.data.user_task}
    """
    )

    st.info("🎯 All set! Kicking off AutoAdapt now — sit back and relax.")

    st.markdown("---")

    status_file = os.path.join(cfg.general.workspace_path, "status.txt")
    status = get_status(status_file)

    if status == "In Process":
        st.markdown(
            "⚠️ **AutoAdapt is already running. Please wait for the current instance to finish before starting a new one.**"
        )
        st.markdown("🔍 You can monitor progress and view logs using the link below:")
        st.page_link("pages/View_status.py", label="📊 View Status")
    elif status == "Success":
        st.markdown(
            "⚠️ **AutoAdapt has completed successfully. Please back up and delete the current workspace before launching a new instance.**"
        )
    else:

        # run planning
        executor: AutoAdaptExecutor = AutoAdaptExecutor(
            cfg=cfg, ui_event_handler=post_streamlit_message
        )
        asyncio.run(executor.plan())

        # Execute the pipeline
        execute_pipeline()

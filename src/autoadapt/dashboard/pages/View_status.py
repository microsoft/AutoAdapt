# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import os
from pathlib import Path
import shutil
import subprocess
import time
from omegaconf import OmegaConf
from sqlalchemy import true
import streamlit as st
from hydra.core.global_hydra import GlobalHydra
from hydra import compose, initialize

import sys
import os
dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(dir_path, "../../../"))

from autoadapt.adapt.autoadapt_executor import AutoAdaptExecutor
from autoadapt.utils.misc import kill_process_by_name
from autoadapt.utils.ui import get_display_text

st.set_page_config(page_title="View Execution Status", page_icon="📂", layout="wide")

# Title and description
st.subheader("📂 View Execution Status")
st.sidebar.header("View Execution Status")

st.markdown("""
This page provides an overview of the execution status of the AutoAdapt pipeline.
- **Planning**: The planning phase of the pipeline.
- **HPO**: Hyperparameter optimization phase.
- **Execution**: The execution phase of the pipeline.
- **Evaluation**: The evaluation phase of the pipeline.
""")


# Load the configuration file
base_dir = Path.cwd()
config_path = os.path.join(base_dir, "conf/config.yaml")
cfg = OmegaConf.load(config_path)

import streamlit as st
import pandas as pd
import os
import subprocess

# Mock function: Replace this with actual pipeline.get_steps()
def get_pipeline_steps():
    return ["sft"]  # Example placeholder

def read_status(path):
    return open(path).read().strip() if os.path.exists(path) else "Not Started"

def write_status(path, status):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(status)

def get_status_icon(status):
    
    # dict for icon
    status_dict = {
        "In Process": "⏳",
        "Success": "✅",
        "Failed": "❌",
        "Not Started": "🕒",
    }
    return status_dict.get(status, "")


def get_status_data(steps):
    """
    Get the status of each step and phase in the pipeline.
    Args:
        steps (list): List of pipeline steps.
    Returns:
        pd.DataFrame: DataFrame containing the status of each step and phase.
    """
    
    # Initialize an empty list to store the data    
    data = []
    
    # planning step
    workspace_path = cfg.general.workspace_path
    plan_status = read_status(os.path.join(workspace_path, "plan", "status.txt"))
    plan_status_with_icon = f"{get_status_icon(plan_status)} {plan_status}"

    data.append({"Step": "Planning", "Phase": "n/a", "Status_raw": plan_status, "Status": plan_status_with_icon, "LogFile": "", "Action": "Action"})

    for step in steps:
        for phase in ["hpo", "execution"]:
            status_path = os.path.join(workspace_path, step, phase, "status.txt")
            status = read_status(status_path)
            button_key = f"{step}_{phase}"
            button_label = f"▶️ Run {phase}"
            
            status_with_icon = f"{get_status_icon(status)} {status}"
            
            log_path = os.path.join(workspace_path, step, phase, "log.txt")
            data.append({
                "Step": get_display_text(step),
                "Phase": get_display_text(phase),
                "Status": status_with_icon,
                "Status_raw": status,
                "LogFile": log_path,
                "Action": button_label,
            })
    
    return data

def generate_log_content(step: str, phase: str, log_path: str):
    name = f"{step}_{phase}" if phase != "n/a" else step
    with st.expander(f"{name} Log", expanded=True):
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                content = f.read()
            st.code(content, language="text")

            # Show refresh button right after the code block
            if st.button("🔄 Refresh Log", key=f"{name}_button"):
                st.rerun()
        else:
            st.warning(f"File not found: `{log_path}`")


def show_plan_status():

    executor = AutoAdaptExecutor(cfg=cfg)
    pipeline = executor.load_pipeline_if_exists()

    st.markdown(f"##### Planning Results")
    for idx, step in enumerate(pipeline.steps):
        step_name = step.name
        display_step_name = get_display_text(step_name)
        hparam_config = step.step_hparam_config
        st.markdown(f"###### Step-{idx + 1}: {display_step_name}")

        if hparam_config:
            # Show the hyperparameter configuration
            st.markdown("**Hyperparameter Configuration**:")
            with st.expander(f"{display_step_name} Configuration", expanded=True):
                st.code(OmegaConf.to_yaml(hparam_config), language="yaml")


def delete_workspace():
    # Path to the workspace directory
    workspace_path = os.path.join(Path.cwd(), "workspace")

    # Remove the workspace directory if it exists
    if os.path.exists(workspace_path):
        shutil.rmtree(workspace_path)
        st.success("Workspace has been removed successfully.")
    else:
        st.warning("No existing workspace found.")

    # kill the run.py processes
    kill_process_by_name("run.py")

steps = get_pipeline_steps()
status_data = get_status_data(steps)
status_df = pd.DataFrame(status_data)

# Render status table
st.markdown("#### Overall status of AutoAdapt pipeline")


st.table(status_df.drop(columns=["Action", "LogFile", "Status_raw"]))

if st.button("🗑️ Delete workspace"):
    # delete the workspace
    delete_workspace()

# Details
st.markdown("---")
st.markdown("#### Detailed status of AutoAdapt pipeline")

# show the plan status
show_plan_status()
for row in status_data:
    step, phase, status, log_path = row["Step"], row["Phase"], row["Status_raw"], row["LogFile"]

    step = get_display_text(step)
    phase = get_display_text(phase)
    if status == "Not Started" or step == "Planning":
        continue

    if phase == "n/a":
        st.markdown(f"##### {step}")
    else:
        st.markdown(f"##### {step} - {phase}")
    st.markdown(f"**Status**: {status}")
    st.markdown(f"**Log File**:")
    generate_log_content(step, phase, log_path)

    st.markdown("<hr style='border:0.5px solid #ddd;'>", unsafe_allow_html=True)


# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import os
from pathlib import Path
import streamlit as st

# Get project root assuming you're in app/pw
dashboard_root = Path(__file__).resolve().parents[0]  # Adjust based on file depth

def show_header():
    """
    Display the header for the Streamlit app.
    """

    # Title and description
    st.markdown("""
    Welcome to **AutoAdapt**, an end-to-end automation tool for domain adaptation tasks.

    AutoAdapt intelligently recommends model configurations and hyperparameters based on your constraints, preferences, and domain-specific data. Whether you're fine-tuning LLMs or exploring optimal adaptation strategies, AutoAdapt streamlines the process for efficient and reliable results.
    """)

    # Horizontal divider
    st.markdown("---")

    # Instructions for users
    st.subheader("🚀 Get Started")
    st.markdown("""
    Choose one of the following options to proceed:
    - **Create New Instance**: Set up a new domain adaptation task with your specific parameters.
    - **View Existing Instances**: Browse and manage your previously created instances.
    """)


def show_config_preparation():
    """
    Display the steps of preparing your data and config.
    """

    # Title and description

    st.markdown("""
    Before starting a new instance, please ensure you have prepared your data and configuration files. Follow these steps:
    1. **Prepare Your Data**: Ensure your data is in the correct format and location as specified in the configuration file.
    2. **Prepare Your Configuration File**: Prepare a configuration file to specify your data, task, environment and so on.
    """)

    st.text("You can refer to the following configuration file for guidance:")

    with open(os.path.join(dashboard_root, "static/config_template.yaml"), "r") as file:
        config_content = file.read()

    with st.expander("🔧 View Configuration Template (config.yaml)", expanded=False):
        st.code(config_content, language="yaml")

    # Horizontal divider
    st.markdown("---")



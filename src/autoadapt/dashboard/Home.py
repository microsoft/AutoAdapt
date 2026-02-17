# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import streamlit as st

# This is a workaround to avoid the following error:
# Examining the path of torch.classes raised: Tried to instantiate class '__path__._path', but it does not exist
import torch

import sys
import os
dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(dir_path, "../../"))

from autoadapt.dashboard.utils import show_header

torch.classes.__path__ = []

# Set page configuration
st.set_page_config(page_title="AutoAdapt", layout="centered")
st.title("AutoAdapt (Demo Version)")
show_header()

# Buttons for navigation
col1, col2 = st.columns(2)

with col1:
    if st.button("🆕 New instance"):
        st.switch_page("pages/New_instance.py")  # Ensure this path is correct
with col2:
    if st.button("📂 View status"):
        st.switch_page("pages/View_status.py")  # Ensure this path is correct

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import inspect
import time
from typing import Any
import streamlit as st

def post_streamlit_message(message: Any, source: str = "", type="text", **kwargs) -> None:
    """
    Post a message to the chat.
    Args:
        message (Any): The content of the message (Text Element content).
        source (str): The source of the message. Default is "".
        type (str): The type of the message. Default is "text".

    Returns:
        message (cl.Message): The message object.
    """

    # automatically detect the source of message
    if not source:
        try:
            caller = inspect.stack()[1].frame.f_locals.get("self", None)
            source = caller.__class__.__name__ if caller else "Unknown"
        except Exception as e:
            pass


    if type == "best_config":
        st.info("🔧 Best Configuration Generated")
        with st.expander("🔧 Best Configuration", expanded=True):
            st.code(message, language="yaml")
        return

    if type == "node":
        node = message
        st.markdown("---")
        st.markdown(f"#### Resolving configuration for node: `{node.name}`")
        with st.expander("📄 Node Information", expanded=True):
            st.markdown(f"**🧩 Node Type:** `{node.type}`")
            st.markdown(f"**📝 Description:** {node.description}")

            if node.children:
                st.markdown("**📦 Options:**")
                st.code(node.children, language="python")

            if node.constraints:
                st.markdown("**📐 Constraints:**")
                st.json(node.constraints)
        return

    if type == "agent":
        icon = "👤"  # you could also use 🧑, 👨, 👩, 🧑‍💻 etc.
        with st.expander(f"{icon} **{source}**", expanded=True):
            st.markdown(message, unsafe_allow_html=True)
        return

    if type == "text":
        st.text(message)
    elif type == "markdown":
        st.markdown(message)
    elif type == "code":
        st.code(message)
    elif type == "info":
        st.info(message)
    elif type == "warning":
        st.warning(message)
    elif type == "error":
        st.error(message)
    elif type == "success":
        st.success(message)
    elif type == "json":
        st.json(message)
    elif type == "table":
        st.table(message)
    elif type == "dataframe":
        st.dataframe(message)
    elif type == "metric":
        st.metric(label=kwargs.get("label", ""), value=kwargs.get("value", ""), delta=kwargs.get("delta", ""))
    elif type == "image":
        st.image(message, caption=kwargs.get("caption", ""), use_column_width=kwargs.get("use_column_width", True))
    elif type == "audio":
        st.audio(message, format=kwargs.get("format", "audio/wav"), start_time=kwargs.get("start_time", 0))
    elif type == "video":
        st.video(message, format=kwargs.get("format", "video/mp4"), start_time=kwargs.get("start_time", 0))
    elif type == "plot":
        st.pyplot(message, clear_figure=kwargs.get("clear_figure", True))
    elif type == "plotly":
        st.plotly_chart(
            message, use_container_width=kwargs.get("use_container_width", True)
        )

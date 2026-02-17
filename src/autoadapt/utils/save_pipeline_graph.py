# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


# filename: autoadapt_selected_pipeline_graph.py
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple, Optional, Union
import os

try:
    # sudo apt-get install graphviz
    # pip install graphviz
    import graphviz 
except ImportError:
    graphviz = None
import json

PlanLike = Any  # AdaptPipeline or dict-like with similar fields


def _to_dict(obj: Any) -> Any:
    """Convert SimpleNamespace/objects with __dict__ into dicts recursively."""
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_dict(v) for v in obj)
    if hasattr(obj, "__dict__"):
        return {k: _to_dict(v) for k, v in vars(obj).items()}
    return obj


def _sanitize_id(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in s)


def _human_title(key: str) -> str:
    mapping = {
        "adapt": "adapt",
        "rag": "rag",
        "dpo": "dpo",
        "sft": "sft",
        "peft": "peft",
        "rag_params": "rag_params",
        "dpo_train": "dpo_train",
        "sft_train": "sft_train",
        "lora": "lora",
        "prefix_tuning": "prefix_tuning",
    }
    return mapping.get(key, key)


def _human_desc(key: str) -> str:
    mapping = {
        "adapt": "Adaptation strategy to be adopted for the given user task.",
        "rag": "RAG: Enhances generation via retrieval.",
        "dpo": "Direct Preference Optimization (DPO).",
        "sft": "Fine-tuned model-based adaptation.",
        "peft": "Parameter Efficient Tuning (PEFT) methods.",
        "rag_params": "RAG configuration settings.",
        "dpo_train": "DPO training configuration.",
        "sft_train": "Supervised Fine-Tuning (SFT).",
        "lora": "Low-Rank Adaptation (LoRA)",
        "prefix_tuning": "Prefix Tuning with virtual tokens.",
    }
    return mapping.get(key, key)


def _is_executable_step(step_name: str) -> bool:
    """Steps (rag/dpo/sft) are executable; parameter nodes are not."""
    return step_name in {"rag", "dpo", "sft"}


def _selected_peft_methods(step_cfg: Dict[str, Any], step_hparams: Dict[str, Any]) -> List[str]:
    """
    Detect selected PEFT methods under a step. We consider 'lora'/'prefix_tuning' blocks
    in either step_config or step_hparam_config as present/selected for the diagram.
    """
    selected = []
    for method in ["lora", "prefix_tuning"]:
        if method in step_cfg or method in step_hparams:
            selected.append(method)
    return selected


def _format_node_label(title: str,
                       select_text: Optional[str],
                       desc: Optional[str],
                       executable: bool = False,
                       param: bool = False,
                       parameter_val: Dict = {}) -> str:
    """
    Build a Graphviz-friendly multiline label.
    """
    parts = [title]
    if select_text:
        parts.append(f"({select_text})")
    if desc:
        parts.append(desc)
    if executable:
        parts.append("[executable]")
    if param:
        parts.append("(parameter)")
        if len(parameter_val)>0:
            parts.append(parameter_val)
    return "\n".join(parts)


def _render_graph(nodes: List[Tuple[str, Dict[str, Any]]],
                  edges: List[Tuple[str, str]],
                  out_file: str = "autoadapt_selected_pipeline",
                  fmt: str = "png") -> str:
    """
    Render with graphviz if available; otherwise write a DOT file for external rendering.
    Returns the path to the produced file or DOT file.
    """
    dot_path = out_file + ".dot"

    # Create DOT text
    from io import StringIO
    buf = StringIO()
    buf.write('digraph G {\n')
    if fmt=="svg":
        buf.write('  graph [rankdir=TB, nodesep=0.45, ranksep=0.55, dpi=70];\n')
    else:
        buf.write('  graph [rankdir=TB, nodesep=0.45, ranksep=0.55, dpi=180];\n')
    buf.write('  node [shape=box, style="rounded,filled", color="#333333", fontname="Segoe UI", fontsize=11];\n')
    buf.write('  edge [color="#333333", arrowsize=0.7];\n')

    for node_id, attrs in nodes:
        label = attrs["label"].replace('"', '\\"')
        fill = attrs.get("fillcolor", "#e6e6e6")
        penwidth = attrs.get("penwidth", 1)
        buf.write(f'  "{node_id}" [label="{label}", fillcolor="{fill}", penwidth={penwidth}];\n')

    for u, v in edges:
        buf.write(f'  "{u}" -> "{v}";\n')

    buf.write('}\n')

    with open(dot_path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())

    if graphviz is None:
        print(f"[INFO] graphviz Python package not found. DOT written to: {dot_path}")
        print(f"[TIP] If you have Graphviz CLI installed, render with:")
        print(f'      dot -T{fmt} "{dot_path}" -o "{out_file}.{fmt}"')
        return dot_path

    # Try Python graphviz render
    try:
        g = graphviz.Source(buf.getvalue())
        out = g.render(filename=out_file, format=fmt, cleanup=True)
        return out
    except Exception as e:
        print(f"[WARN] graphviz render failed: {e}")
        print(f"[FALLBACK] Use CLI:\n  dot -T{fmt} \"{dot_path}\" -o \"{out_file}.{fmt}\"")
        return dot_path


def graph_from_autoadapt_plan(plan: PlanLike,
                              out_file: str = "autoadapt_selected_pipeline",
                              fmt: str = "png") -> str:
    """
    Build a diagram for the *selected* pipeline from an AdaptPipeline-like object.

    Expected structure:
      plan.steps: list of step objects, each having:
        - name: str (e.g., 'sft')
        - description: str
        - step_config: dict
        - step_hparam_config: dict
    Only the steps present in plan.steps are treated as *selected*.
    """
    plan_dict = _to_dict(plan)
    steps = plan_dict.get("steps", [])

    nodes: List[Tuple[str, Dict[str, Any]]] = []
    edges: List[Tuple[str, str]] = []

    # Root "adapt"
    root_id = _sanitize_id("adapt")
    root_label = _format_node_label("adapt", "select:any", _human_desc("adapt"))
    nodes.append((root_id, {"label": root_label, "fillcolor": "#d3d3d3", "penwidth": 1.6}))

    # For each selected step (e.g., 'sft')
    for step in steps:
        step_name: str = step.get("name", "step")
        step_desc: str = step.get("description", _human_desc(step_name))
        step_cfg: Dict[str, Any] = step.get("step_config", {}) or {}
        step_hparams: Dict[str, Any] = step.get("step_hparam_config", {}) or {}

        step_id = _sanitize_id(step_name)
        step_label = _format_node_label(
            _human_title(step_name),
            "select:any",
            step_desc,
            executable=_is_executable_step(step_name),
            param=False
        )
        nodes.append((step_id, {"label": step_label, "fillcolor": "#e3e3e3", "penwidth": 1.6}))
        edges.append((root_id, step_id))

        # Parameter groups directly under the step_hparam_config (e.g., 'sft_train', 'dpo_train', 'rag_params')
        for param_group_key in step_hparams.keys():
            pg_id = _sanitize_id(f"{step_name}_{param_group_key}")
            pg_label = _format_node_label(
                _human_title(param_group_key),
                None,
                _human_desc(param_group_key),
                executable=False,
                param=True,
                parameter_val=json.dumps(step_hparams[param_group_key], indent=4)
            )
            nodes.append((pg_id, {"label": pg_label, "fillcolor": "#f2f2f2"}))
            edges.append((step_id, pg_id))

        # Optional PEFT grouping if methods like lora/prefix_tuning are present
        peft_methods = _selected_peft_methods(step_cfg, step_hparams)
        if peft_methods:
            peft_id = _sanitize_id(f"{step_name}_peft")
            peft_label = _format_node_label("peft", "select:1", _human_desc("peft"))
            nodes.append((peft_id, {"label": peft_label, "fillcolor": "#efefef"}))
            edges.append((step_id, peft_id))

            for m in peft_methods:
                m_id = _sanitize_id(f"{step_name}_{m}")
                m_label = _format_node_label(_human_title(m), None, _human_desc(m), param=True, parameter_val=json.dumps(step_hparams[m], indent=4))

                # Thicken border to indicate this method is included/selected in the config
                nodes.append((m_id, {"label": m_label, "fillcolor": "#f9f9f9", "penwidth": 1.6}))
                edges.append((peft_id, m_id))

    # Render
    return _render_graph(nodes, edges, out_file=out_file, fmt=fmt)


if __name__ == "__main__":
    # === Example usage with your SFT-selected config ===
    import pickle
    with open("./pipeline.pkl", 'rb') as f:
        plan = pickle.load(f)

    out_path = graph_from_autoadapt_plan(plan, out_file="autoadapt_selected_pipeline", fmt="svg")
    print(f"Diagram written to: {out_path}")

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import json
import os
from omegaconf import DictConfig


# Get the absolute path to acg.json relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ACG_PATH = os.path.join(BASE_DIR, "../config/ACG.json")

class AdaptConfigNode:

    def __init__(
        self,
        name,
        node_type,
        description,
        children=None,
        parameters=None,
        constraints=None,
        executable=False,
    ):
        self.name = name
        self.type = node_type

        self.description = description
        self.children = children if children is not None else []
        self.parameters = parameters if parameters is not None else {}
        self.constraints = constraints
        self.executable = executable

        # List of children that being determined during execution
        self.runtime_children = []


class AdaptConfigGraph:
    def __init__(self, config: DictConfig = None):
        """Initialize the graph from a JSON file."""
        self.graph = {}
        if config and config.general.get("adapt_config_graph_path", "")!="" and os.path.exists(config.general.get("adapt_config_graph_path")):
            self.load_json(config.general.get("adapt_config_graph_path"))
        else:
            self.load_json(ACG_PATH)

    def load_json(self, json_file):
        """Loads the JSON configuration and builds an adjacency list representation."""
        with open(json_file, 'r') as f:
            data = json.load(f)

        # load the root node
        self.root = data.get("root", None)

        # load the graph
        for node in data["nodes"]:

            node = AdaptConfigNode(
                name=node["name"],
                node_type=node["type"],
                description=node["description"],
                children=node.get("children", []),
                parameters=node.get("parameters", None),
                constraints=node.get(
                    "constraints", {}
                ),  # Load constraints (min_choices, required_children)
                executable=node.get("executable", False),  # Load executable flag,
            )

            # Add the node to the graph
            self.graph[node.name] = node

        # Check if the root node is present in the graph
        if self.root not in self.graph:
            print(f"Node '{self.root}' not found in graph.")
            raise ValueError(f"Root node '{self.root}' not found in graph.")

    def get_root(self) -> str:
        """Returns the root node of the graph."""
        return self.root

    def get_node(self, node_name) -> AdaptConfigNode:
        """Returns the node with the given name."""
        return self.graph.get(node_name, None)

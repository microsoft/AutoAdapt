# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import asyncio
import os
import pickle
from omegaconf import DictConfig
from regex import P
from streamlit import status

from autoadapt.adapt.base_executor import Executor
from autoadapt.adapt.pipeline import Pipeline
from autoadapt.adapt.extract_dataset_stats import DatasetStats
from autoadapt.adapt.pipeline_executor import PipelineExecutor
from autoadapt.hpo.hpo_executor import HpoExecutor
from autoadapt.utils.save_pipeline_graph import graph_from_autoadapt_plan

import logging
import time
from datetime import timedelta

from autoadapt.plan.multiagent_debate_planner import MultiAgentDebatePlanner
from autoadapt.utils.llm import ChatCompletionModel
from autoadapt.utils.misc import get_status, write_status, generate_insights, write_insights
from autoadapt.utils.token_usage import TokenUsageCallback
from autoadapt.evaluate.evaluator import Evaluator

logger = logging.getLogger(__name__)


class AutoAdaptExecutor(Executor):

    def __init__(self, cfg: DictConfig, require_approval: bool = True, **kwargs):

        super().__init__(cfg, **kwargs)
        self.require_approval = require_approval

        # init the model callback
        self.token_usage_callback = TokenUsageCallback()

        # init the model client
        self.model_client = ChatCompletionModel(
            self.cfg, token_usage_callback=self.token_usage_callback
        )

        self.planner = MultiAgentDebatePlanner(
            config=self.cfg,
            model_client=self.model_client,
            **kwargs,
        )
        self.shared_memory = self.planner.shared_memory

        # init object to compute dataset statistics
        self.dataset_stats_extractor = DatasetStats(self.cfg, self.model_client)

        # init the pipeline executor
        self.pipeline_executor = PipelineExecutor(self.cfg, self.model_client, **kwargs)

        # init the hpo executor
        self.hpo_executor = HpoExecutor(self.cfg, model_client=self.model_client, shared_memory=self.shared_memory, **kwargs)

        self.execution_start_time = time.time()


    def load_pipeline_if_exists(self):
        """
        Load the pipeline from the cache if it exists.
        Returns:
            the pipeline if it exists, None otherwise
        """

        pipeline = None
        pipeline_path = os.path.join(self.planner.get_plan_path(), "pipeline.pkl")

        # load pipeline from pickle file if it exists
        if os.path.exists(pipeline_path):
            with open(pipeline_path, "rb") as f:
                pipeline = pickle.load(f)
            logger.info(f"Pipeline loaded from: {pipeline_path}")

        return pipeline


    def parse_pipeline_graph(self, pipeline_data):
        """
        Parse the pipeline.pkl data and convert it to a serializable format
        
        Args:
            pipeline_data: The loaded pickle data
            
        Returns:
            dict: Serializable graph data with nodes and edges
        """
        try:
            graph_data = {
                'nodes': [],
                'edges': []
            }
            
            # Handle different types of pipeline data structures
            if hasattr(pipeline_data, 'nodes'):
                # NetworkX graph or similar
                for node in pipeline_data.nodes():
                    node_info = {
                        'id': str(node),
                        'name': str(node),
                        'type': type(node).__name__
                    }
                    
                    # Get node attributes if available
                    if hasattr(pipeline_data, 'nodes') and callable(getattr(pipeline_data.nodes, 'get', None)):
                        node_attrs = pipeline_data.nodes.get(node, {})
                        if isinstance(node_attrs, dict):
                            node_info.update(node_attrs)
                    
                    graph_data['nodes'].append(node_info)
                
                if hasattr(pipeline_data, 'edges'):
                    for edge in pipeline_data.edges():
                        edge_info = {
                            'source': str(edge[0]),
                            'target': str(edge[1])
                        }
                        graph_data['edges'].append(edge_info)
            
            elif isinstance(pipeline_data, dict):
                # Dictionary-based pipeline structure
                if 'nodes' in pipeline_data:
                    for node in pipeline_data['nodes']:
                        if isinstance(node, dict):
                            graph_data['nodes'].append(node)
                        else:
                            graph_data['nodes'].append({
                                'id': str(node),
                                'name': str(node),
                                'type': type(node).__name__
                            })
                
                if 'edges' in pipeline_data:
                    graph_data['edges'] = pipeline_data['edges']
            
            elif isinstance(pipeline_data, list):
                # List of nodes
                for idx, node in enumerate(pipeline_data):
                    node_info = {
                        'id': f'node_{idx}',
                        'name': str(node),
                        'type': type(node).__name__
                    }
                    graph_data['nodes'].append(node_info)
                    
                    # Create sequential edges
                    if idx > 0:
                        graph_data['edges'].append({
                            'source': f'node_{idx-1}',
                            'target': f'node_{idx}'
                        })
            
            else:
                # Generic object - try to extract information
                graph_data['nodes'].append({
                    'id': 'pipeline',
                    'name': 'Pipeline',
                    'type': type(pipeline_data).__name__,
                    'data': str(pipeline_data)[:200]  # Limit string length
                })
            
            return graph_data
            
        except Exception as e:
            print(f"Error parsing pipeline graph: {e}")
            return {
                'nodes': [{
                    'id': 'error',
                    'name': 'Error parsing pipeline',
                    'type': 'error',
                    'error': str(e)
                }],
                'edges': []
            }

    async def plan(self, force_run=False) -> Pipeline:
        """
        Run the planning phase of AutoAdapt.

        Params:
            force_run (bool): Whether to force run the pipeline even if it exists.
        Returns:
            the pipeline: the generated pipeline if successful, None otherwise
        """

        # generate the pipeline if not exist
        plan_path = self.planner.get_plan_path()
        os.makedirs(plan_path, exist_ok=True)

        # check if the pipeline exists
        pipeline = self.load_pipeline_if_exists()
        if pipeline and not force_run:
            self.ui_event_handler(
                "✅**Planning is complete. Proceeding with the next steps using the existing pipeline.**",
                type="markdown",
            )
            return pipeline

        # write the status to the file
        status_file = os.path.join(plan_path, "status.txt")
        with open(status_file, "w") as f:
            f.write("In Process")

        # generate the pipeline
        pipeline_path = os.path.join(plan_path, "pipeline.pkl")
        self.ui_event_handler(
            "### Phase: Plan Generation\nThe domain adaptation pipeline is being generated using our pre-configured adaptation graph to ensure an executable and coherent pipeline.",
            source="Planner",
            type="markdown",
        )

        try:
            # generate the pipeline
            pipeline = await self.planner.generate_pipeline()

            self.ui_event_handler(
                "### Plan Generated.\nPipeline: {pipeline}",
                type="markdown",
            )
        except Exception as e:
            # import pdb;pdb.set_trace()
            logger.error(f"Error generating pipeline: {e}")
            # write the status to the file
            with open(status_file, "w") as f:
                f.write("Failed")
            raise e
            return None

        # write the status to the file
        with open(status_file, "w") as f:
            f.write("Success")

        # store pipeline to pickle file
        with open(pipeline_path, "wb") as f:
            pickle.dump(pipeline, f)
        logger.info(f"Pipeline saved to: {pipeline_path}")

        out_graph_filepath = os.path.join(plan_path, "autoadapt_selected_pipeline")
        graph_from_autoadapt_plan(pipeline, out_file=out_graph_filepath, fmt="svg")

        return pipeline

    async def run(self, force_run=False, run_single_step=False):
        """
        Run the AutoAdapt including planning, hyperparameter optimization, execution and evaluation.
        Args:
            force_run (bool): Whether to force run the pipeline even if it exists.
        Returns:
            None
        """

        status_file = os.path.join(self.cfg.general.workspace_path, "status.txt")
        status = get_status(status_file)
        if status == "In Process" and not force_run:
            logger.info("AutoAdapt is already running.")
            return

        # write the status to the file
        write_status(status_file, "In Process")

        # extract user dataset statistics
        self.dataset_statistics_summary = await self.dataset_stats_extractor.compute_dataset_statistics()
        self.planner.shared_memory.set("dataset_statistics", self.dataset_statistics_summary)

        # generate the pipeline if not exist
        pipeline = await self.plan()

        evaluator = Evaluator(self.cfg)
        for step in pipeline.get_steps():
            logger.info(f"Executing step: {step.name}")

            # hyperparameter optimization
            if step.skip_hpo:
                logger.info(f"Step {step.name} uses direct parameters, skipping HPO.")
                self.ui_event_handler(f"Step {step.name} uses direct parameters — skipping HPO.", type="info")
            else:
                status = self.hpo_executor.get_execution_status(step)
                logger.info(f"Step {step.name} HPO status: {status}")
                if status == "Failed" or status == "Not started" or force_run:
                    self.hpo_executor.run_step(step)
                    status = self.hpo_executor.get_execution_status(step)
                    if status == "Failed":
                        logger.error(f"Step {step.name} HPO failed.")
                        write_status(status_file, "Failed")
                    else:
                        pipeline_path = os.path.join(self.planner.get_plan_path(), "pipeline.pkl")
                        # load pipeline from pickle file if it exists
                        if os.path.exists(pipeline_path):
                            with open(pipeline_path, "rb") as f:
                                pipeline_data = pickle.load(f)
                            logger.info(f"Pipeline loaded from: {pipeline_path}")
                        step_insights = await generate_insights(self.shared_memory, self.model_client, step.name, pipeline_data)

                    if run_single_step or status == "Failed":
                        return

            # Wait for user approval before proceeding to execution (UI mode only)
            if not step.skip_hpo and self.require_approval:
                approval_dir = os.path.join(self.cfg.general.workspace_path, step.name)
                os.makedirs(approval_dir, exist_ok=True)
                approval_needed_file = os.path.join(approval_dir, "approval_needed.txt")
                approved_file = os.path.join(approval_dir, "approved.txt")
                with open(approval_needed_file, "w") as f:
                    f.write("True")
                self.ui_event_handler("Waiting for user approval to proceed with finetuning...", type="info")
                logger.info(f"Waiting for user approval at {approved_file}")
                while not os.path.exists(approved_file):
                    await asyncio.sleep(2)
                logger.info(f"User approval received for step {step.name}")
                self.ui_event_handler("Finetuning approved — proceeding with execution.", type="info")

            # execute the step
            status = self.pipeline_executor.get_execution_status(step)
            logger.info(f"Step {step.name} execution status: {status}")
            if status == "Failed" or status == "Not started" or force_run:
                await self.pipeline_executor.run_step(step)
                status = self.pipeline_executor.get_execution_status(step)
                if status == "Failed":
                    logger.error(f"Step {step.name} execution failed.")
                    write_status(status_file, "Failed")

                if run_single_step or status == "Failed":
                    return

            # evaluate the step
            # if self.cfg.evaluation.enable:
            #     logger.info(f"Step {step.name} evaluation enabled")
            #     evaluator.evaluate(step)

        # write insights to the file
        insights_file = os.path.join(self.cfg.general.workspace_path, "insights.json")
        insights_report = self.shared_memory.get("insights_report", {})
        insights_report.update({
            "token_usage": "\n\n" + self.token_usage_report()
        })
        time_taken = time.time() - self.execution_start_time
        human_readable_time = self.seconds_to_readable_time(int(time_taken))
        insights_report.update({
            "execution_time": "\n\n" + f"Execution Time: {human_readable_time}"
        })
        final_parameters = self.shared_memory.get("final_parameters").params
        print("Insights: ", insights_report)
        print(f"Writing insights to {insights_file}")
        write_insights(insights_file, insights_report, final_parameters)
        # write the status to the file
        write_status(status_file, "Success")
        return 

    def token_usage_report(self):
        """
        Get the token usage.
        Returns:
            the token usage
        """
        return self.token_usage_callback.token_usage_report()

    def seconds_to_readable_time(self, seconds:int):
        """
        Get the time of execution in human readable form
        Returns:
            the human readable time
        """
        return str(timedelta(seconds=seconds))

    def get_model_client(self):
        """
        Get the model client.
        Returns:
            the model client
        """
        return self.model_client

    def is_plan_completed(self):
        """
        Check if the plan is complete.
        Returns:
            True if the plan is complete, False otherwise
        """
        # Check if the pipeline is generated
        pipeline_path = self.get_pipeline_path()
        if os.path.exists(pipeline_path):
            return True

        return False

    def get_pipeline_path(self):
        """
        Get the pipeline path.
        Returns:
            the pipeline path
        """
        # Get the pipeline path
        pipeline_path = os.path.join(
            self.get_instance_path(), self.instance_id, "pipeline.pkl"
        )
        return pipeline_path

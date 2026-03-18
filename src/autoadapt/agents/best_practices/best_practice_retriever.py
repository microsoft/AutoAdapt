# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import os
import pandas as pd
import numpy as np
import json
from fuzzywuzzy import process
import re

import os
import sys
curdir = os.path.dirname(os.path.realpath(__file__))
datadir = os.path.join(curdir, '../../../../app/data/')
sys.path.append(curdir)

from datasets_retriever import RetrieverFactory
import Levenshtein
import subprocess

from typing import List, Dict, Tuple, Any

TOP_K = 3

class BestPracticesRetriever():

    def __init__(self, datadir, top_k=TOP_K, indexer_path_hf="", indexer_path_pwc=""):
        self.offline_top_k = top_k

        curdir = os.path.dirname(os.path.abspath(__file__))

        if not os.path.exists(os.path.join(datadir,"vectordb_hf_math")):
            subprocess.run(f'python {curdir}/create_datasets_indexer.py --data_filepath="{datadir}/datasets_with_eval_bestpractices_all_math_1000_train.json" --save_path="{datadir}/vectordb_hf_math" --datasetsource="hf"', shell=True)
        if not os.path.exists(os.path.join(datadir,"vectordb_github_math_medical_general")):
            subprocess.run(f'python {curdir}/create_datasets_indexer.py --data_filepath="{datadir}/github_models_card_base_llms_family_general_domain.json" --save_path="{datadir}/vectordb_github_math_medical_general" --datasetsource="github"', shell=True)
        if not os.path.exists(os.path.join(datadir,"vectordb_github_datasets_math_medical")):
            subprocess.run(f'python {curdir}/create_datasets_indexer.py --data_filepath="{datadir}/datasets_database_math_medical_github.json" --save_path="{datadir}/vectordb_github_datasets_math_medical" --datasetsource="github_data"', shell=True)
        if not os.path.exists(os.path.join(datadir,"vectordb_pwc_math")):
            subprocess.run(f'python {curdir}/create_datasets_indexer.py --data_filepath="{datadir}/pwc_eval_results_list_with_description_onlyLLM.json" --save_path="{datadir}/vectordb_pwc_math" --datasetsource="pwc"', shell=True)

        self.model_database_path = os.path.join(datadir, "models_database_medical+math.json") 

        self.indexer_path_hf = f"{datadir}/vectordb_hf_math/AutoAdapt_hf"
        self.offline_doc_retriever_hf = RetrieverFactory.create_retriever("offline", 'AutoAdapt_hf', indexer_path=self.indexer_path_hf)

        self.indexer_path_pwc = f"{datadir}/vectordb_pwc_math/AutoAdapt_pwc"
        self.offline_doc_retriever_pwc = RetrieverFactory.create_retriever("offline", 'AutoAdapt_pwc', indexer_path=self.indexer_path_pwc)

        self.indexer_path_github_models = f"{datadir}/vectordb_github_math_medical/AutoAdapt_github"
        self.offline_doc_retriever_github_models = RetrieverFactory.create_retriever("offline", 'AutoAdapt_github_models', indexer_path=self.indexer_path_github_models)

        self.indexer_path_github_data = f"{datadir}/vectordb_github_datasets_math_medical/AutoAdapt_github_data"
        self.offline_doc_retriever_github_data = RetrieverFactory.create_retriever("offline", 'AutoAdapt_github_data', indexer_path=self.indexer_path_github_data)

    def get_aggregate_metrics_for_dataset_models(self, results: List) -> pd.DataFrame:
        """
        Method to aggregate metrics
        Args:
            results (List): The list of results from database
        Returns: pd.DataFrame
            ranks of the models as a pandas df object
        """

        num_methodologies = len(results)
        metric_to_id = {}
        for r in results:
            for metric, val in r["metrics"].items():
                if metric not in metric_to_id:
                    metric_to_id[metric] = len(metric_to_id)
        results_dict = {f"rank_{metric}": [] for metric in metric_to_id.keys()}
        results_dict["methodology"] = []
        for r in results:
            methodology = r["methodology"]
            results_dict["methodology"].append(methodology)
            for metric in metric_to_id.keys():
                results_dict[f"rank_{metric}"].append(0) # TODO: should this be num_methodologies?
        results_rank_df = pd.DataFrame(results_dict)
        for metric in metric_to_id.keys():
            methods = []
            metric_vals = []
            for r in results:
                methodology = r["methodology"]
                if metric in r["metrics"]:
                    methods.append(methodology)
                    metric_vals.append(r["metrics"][metric])
            sorted_method_indices = np.argsort(metric_vals)[::-1] # TODO: for now descending order as all metrics are accuracy; need to keep dynamic
            for rank, index in enumerate(sorted_method_indices):
                cur_method = methods[index]
                df_row_index = (results_rank_df['methodology']==cur_method).tolist().index(True) #TODO: quadratic complexity
                results_rank_df.loc[df_row_index, f'rank_{metric}'] = rank
        results_rank_df['aggregate_rank'] = results_rank_df[[f'rank_{metric}' for metric in metric_to_id.keys()]].mean(axis=1)
        return results_rank_df[['methodology', 'aggregate_rank']]

    def get_aggregate_metrics_for_topk_dataset_models(self, ranked_results_list: List) -> pd.DataFrame:
        """
        Aggregate the metrics for top k models across similar datasets
        Args:
            ranked_results_list (List): list of the results ranked for every model across datasets
        Returns: pd.DataFrame
            df containing the aggregated ranks
        """
        agg_results_dict = {
            "methodology": [],
            "ranks": []
        }
        try:
            methods_dict = {}
            for result_df in ranked_results_list:
                for row_idx in range(result_df.shape[0]):
                    method = result_df['methodology'][row_idx]
                    rank = result_df.loc[row_idx, 'aggregate_rank']
                    if method not in methods_dict:
                        methods_dict[method] = []
                    methods_dict[method].append(rank)
            for method in methods_dict.keys():
                agg_results_dict['methodology'].append(method)
                try:
                    agg_results_dict['ranks'].append(np.mean(methods_dict[method]))
                except ValueError as e:
                    if isinstance(methods_dict[method], list):
                        min_mean = 1e12
                        for _list in methods_dict[method]:
                            mean_val = np.mean(_list)
                            if min_mean<mean_val:
                                min_mean = mean_val
                        agg_results_dict['ranks'].append(min_mean)
                    else:
                        agg_results_dict['ranks'].append(len(methods_dict))
                except Exception as e:
                    agg_results_dict['ranks'].append(len(methods_dict))

            agg_results_df = pd.DataFrame(agg_results_dict)
        except Exception as e:
            import traceback
            traceback.print_exc()
            # return empty
            import pdb;pdb.set_trace()
            agg_results_dict = {
                "methodology": [],
                "ranks": []
            }
            agg_results_df = pd.DataFrame(agg_results_dict)
        return agg_results_df

    def retrieve_similar_dataset_docs_bestpractices(self, query: str) -> Dict[str, Any]:
        """
        Utility to get similar datasets from query
        Args:
            query (str): User query of the task
        Returns: Dict[str, Any]
            List of similar top k datasets
        """

        offline_docs = self.offline_doc_retriever_github_data.retrieve(
            query,
            self.offline_top_k,
            filter=None,
        )

        final_results = {
            "topk_retrieved_datasets": offline_docs,
            "references": [doc.metadata["repo_url"] for doc in offline_docs]
        }
        return final_results

    def retrieve_similar_models_docs_bestpractices(self, query: str) -> Dict[str, Any]:
        """
        Utility to get similar model cards from query
        Args:
            query (str): User query of the task
        Returns: Dict[str, Any]
            List of similar top k model cards
        """

        offline_docs = self.offline_doc_retriever_github_models.retrieve(
            query,
            self.offline_top_k,
            filter=None,
        )


        if not offline_docs:
            offline_docs = []

        final_results = {
            "topk_retrieved_model_cards": offline_docs,
            "references": [doc.metadata["url"] for doc in offline_docs if doc and doc.metadata and "url" in doc.metadata]
        }
        return final_results

    def retrieve_similar_dataset_docs_leaderboard(self, query: str, models_topk: int = 5) -> Dict[str, Any]:
        """
        Utility to get similar model cards from query
        Args:
            query (str): User query of the task
        Returns: Dict[str, Any]
            List of similar top k dataset cards
        """

        offline_docs = self.offline_doc_retriever_pwc.retrieve(
            query,
            self.offline_top_k,
            filter=None,
        )
        ranked_results_list = []
        for offline_doc in offline_docs:
            ranked_results_df = self.get_aggregate_metrics_for_dataset_models(offline_doc.metadata["results"])
            ranked_results_list.append(ranked_results_df)
        aggregate_models_df = self.get_aggregate_metrics_for_topk_dataset_models(ranked_results_list)
        methods = aggregate_models_df["methodology"].tolist()
        ranks = aggregate_models_df["ranks"].tolist()
        sorted_indices = np.argsort(ranks)
        topk_models = []
        for idx in sorted_indices[:models_topk]:
            topk_models.append(methods[idx])
        topk_ranks = []
        for idx in sorted_indices[:models_topk]:
            topk_ranks.append(ranks[idx])

        final_result = {
            "topk_models": topk_models,
            "ranks": topk_ranks,
            "references": [doc.metadata["url"] for doc in offline_docs],
            "topk_retrieved_datasets": offline_docs,
        }
        return final_result

    def retrieve_similar_dataset_docs(self, query: str) -> Dict[str, Any]:
        """
        Wrapper function to get similar model/data cards from query
        Args:
            query (str): User query of the task
        Returns: Dict[str, Any]
            List of similar top k dataset/model cards
        """

        lb_docs = self.retrieve_similar_dataset_docs_leaderboard(query)
        bp_docs = self.retrieve_similar_dataset_docs_bestpractices(query)
        model_docs = self.retrieve_similar_models_docs_bestpractices(query)

        final_result = {
            "lb_docs": lb_docs,
            "bp_docs": bp_docs,
            "model_docs": model_docs
        }
        return final_result

    def find_closest_matching_string(self, query_model: str, data: List) -> str:
        """
        Utility function to find the closest matching string in a list from query
        Args:
            query_model (str): The model string to match from list
            data (List): The list of models to compare among
        Returns: str
            The best matching model
        """
        # Common model family names to prioritize in matching
        # TODO: update in config
        model_families = [
            'gpt', 'llama', 'palm', 'claude', 'gemini', 'mistral',
            'falcon', 'bert', 't5', 'roberta', 'bloom', 'phi',
            'vicuna', 'qwen', 'mixtral', 'command', 'bard'
        ]

        # Normalize query model name
        query_model = query_model.lower()

        # Extract the model family of the query (if any)
        query_family = None
        for family in model_families:
            if family in query_model:
                query_family = family
                break

        # If we couldn't identify a known model family, fall back to Levenshtein
        if not query_family:
            return min((item for item in data if 'base_model' in item),
                    key=lambda x: Levenshtein.distance(query_model,
                                                        x['base_model'].lower().split("/")[-1]
                                                        if "/" in x['base_model']
                                                        else x['base_model'].lower()),
                    default=None)

        # Process candidate models
        best_match = None
        best_score = -1

        for item in data:
            if 'base_model' not in item:
                continue

            try:
                # Normalize base model name
                base_model = item['base_model'].lower()
                if "/" in base_model:
                    base_model = base_model.split("/")[1]

                # Start with a score of 0
                score = 0

                # Big boost if they share the same model family
                if query_family in base_model:
                    score += 100

                    # Additional points for matching version numbers
                    import re
                    query_numbers = re.findall(r'\d+\.?\d*', query_model)
                    base_numbers = re.findall(r'\d+\.?\d*', base_model)

                    for qn in query_numbers:
                        for bn in base_numbers:
                            if qn == bn:
                                score += 25

                    # Small bonus for other matching characters
                    common_chars = len(set(query_model) & set(base_model))
                    score += common_chars

                    # Penalty for length difference to prefer closer matches
                    length_diff = abs(len(query_model) - len(base_model))
                    score -= length_diff * 0.5

                    if score > best_score:
                        best_score = score
                        best_match = item

            except Exception:
                continue

        # If we found a match within the same family, return it
        if best_match:
            return best_match

        # Otherwise, fall back to Levenshtein distance
        return min((item for item in data if 'base_model' in item),
                key=lambda x: Levenshtein.distance(query_model,
                                                    x['base_model'].lower().split("/")[-1]
                                                    if "/" in x['base_model']
                                                    else x['base_model'].lower()),
                default=None)

    def find_closest_match(self, model: str, data: List) -> str:
        """
        Utility function to find the closest matching string in a list from query
        Args:
            query_model (str): The model string to match from list
            data (List): The list of models to compare among
        Returns: str
            The best matching model
        """

        base_models = []
        for item in data:
            base_models.append(item['base_model'])
        closest_match, score = process.extractOne(model, base_models)
        if closest_match:
            for item in data:
                if item['base_model'] == closest_match:
                    return item
        return None

    def retrieve_models_configs_from_best_practice_database(self, user_query: str) -> Dict[str, Any]:
        """
        Function to get the model configs from best practices
        Args:
            user_query (str): User task
        Returns: Dict[str, Any]
            The best practices
        """

        retrieved_datasets_result = self.retrieve_similar_dataset_docs(user_query)
        models = []
        models_to_consider = retrieved_datasets_result['lb_docs']['topk_models']
        best_practices = list(retrieved_datasets_result['bp_docs']['topk_retrieved_datasets'])
        models_card_best_practices = list(retrieved_datasets_result['model_docs']['topk_retrieved_model_cards'])

        with open(self.model_database_path, 'r') as file:
            data = json.load(file)

        closest_matching_models = []
        for model in models_to_consider:
            closest_match = self.find_closest_matching_string(model, data)
            if closest_match:
                closest_matching_models.append(closest_match)
            else:
                print(f"No close match found for '{model}'")

        best_practices_from_db_list = [bp.metadata["dataset_best_practices"] for bp in best_practices]
        references = []
        for _, model_data_card in retrieved_datasets_result.items():
            if "references" in model_data_card:
                references.extend(model_data_card["references"])
        best_practice_result = {
            "best_practice": best_practices_from_db_list,
            "model_card_best_practice": models_card_best_practices,
            "selected_models": closest_matching_models,
            "references": references
        }

        return best_practice_result

    def retrieve_models_configs_from_best_practice_database_v2(self, user_query: str) -> Dict[str, Any]:
        """
        Function to get the model configs from best practices
        Args:
            user_query (str): User task
        Returns: Dict[str, Any]
            The best practices
        """

        model_docs = self.retrieve_similar_models_docs_bestpractices(user_query)

        with open(self.model_database_path, 'r') as file:
            data = json.load(file)

        references = []
        if "references" in model_docs:
            references.extend(model_docs["references"])
        models_card_best_practices = model_docs["topk_retrieved_model_cards"]
        best_practice_result = {
            "model_card_best_practice": models_card_best_practices,
            "references": references
        }

        return best_practice_result


if __name__=="__main__":

    user_query = "I want to train an LLM with a math dataset consisting of 100K data points" 

    best_practices_retriever = BestPracticesRetriever(top_k=3)
    best_practices_retrieved = best_practices_retriever.retrieve_models_configs_from_best_practice_database(user_query)

    print(best_practices_retrieved)

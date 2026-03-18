# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.



# Code adapted from the automl-agent code in below repository:
# https://github.com/DeepAuto-AI/automl-agent/blob/main/agent_manager/retriever.py

import arxivloader, json, random

from pathlib import Path

from autoadapt.agents.knowledge_retriever.knowledge_utils import chunk_and_retrieve
from autoadapt.agents.knowledge_retriever.web_search_grounding import WebSearchAgent

from langchain_core.documents import Document
from langchain_community.document_loaders import AsyncHtmlLoader, PDFMinerLoader
from langchain_community.document_transformers import BeautifulSoupTransformer

from huggingface_hub import HfApi, ModelCard, DatasetCard, hf_hub_download, get_safetensors_metadata, get_repo_discussions, get_discussion_details

from omegaconf import DictConfig


async def retrieve_paperswithcode(
    user_requirement_summary: str, llm, user_requirements: dict = {}, top_k: int = 10
):
    print("manager", "I am searching PapersWithCode...")

    user_task = (
        user_requirements["task_description"]
        .replace("-", " ")
        .replace("_", " ")
        .strip()
        .lower()
    )
    user_area = (
        user_requirements["domain"]
        .replace("-", " ")
        .replace("_", " ")
        .strip()
        .lower()
    )

    pwc_datapath = "_data/paperswithcode/"

    datasets = json.loads(Path(f"{pwc_datapath}/datasets.json").read_text())
    datasets = [dataset for dataset in datasets if len(dataset["data_loaders"]) > 0]
    dataset_loaders = []
    for dataset in datasets:
        if (
            user_task in dataset["description"].lower()
            or user_task in [task["task"].lower() for task in dataset["tasks"]]
            or user_area in dataset["description"].lower()
        ):
            dataset_loaders.append(
                {
                    "page_content": f"""
                    DATASET NAME: {dataset['name']}
                    DESCRIPTION: {dataset['description']}
                    APPLICABLE TASKS: {','.join(task['task'] for task in dataset['tasks'])}
                    DATA LOADERS: {dataset['data_loaders'][:3]}
                """,
                    "metadata": {
                        "homepage": dataset["homepage"],
                        "paper": dataset["paper"],
                        "variants": dataset["variants"],
                        "modalities": dataset["modalities"],
                        "introduced_date": dataset["introduced_date"],
                    },
                }
            )

    benchmark_tables = json.loads(
        Path(f"{pwc_datapath}/evaluation-tables.json").read_text()
    )
    benchmark_tables = [
        table for table in benchmark_tables if len(table["datasets"]) > 0
    ]
    benchmark_datasets = []
    for table in benchmark_tables:
        if (
            user_task in table["description"].lower()
            or user_task == table["task"].lower()
            or user_area in [cat.lower() for cat in table["categories"]]
            or user_area in table["description"].lower()
        ):
            benchmark_datasets.append(
                {
                    "page_content": str(table["datasets"]),
                    "metadata": {
                        "categories": table["categories"],
                        "subtasks": table["subtasks"],
                        "task": table["task"],
                        "description": table["description"],
                    },
                }
            )

    del datasets
    del benchmark_tables

    benchmark_docs = [Document(**table) for table in benchmark_datasets]
    datasets_docs = [Document(**loader) for loader in dataset_loaders]
    
    # generate context from PDF for summary
    benchmark_docs = random.sample(
        benchmark_docs, k=top_k if len(benchmark_docs) > top_k else len(benchmark_docs)
    )
    datasets_docs = random.sample(
        datasets_docs, k=top_k if len(datasets_docs) > top_k else len(datasets_docs)
    )
    pwc_documents = benchmark_docs + datasets_docs
    
    context = "".join(
        [
            d.page_content
            for d in chunk_and_retrieve(
                ref_text=user_requirement_summary,
                documents=pwc_documents,
                top_k=top_k,
                ranker="bm25",
            )
        ]
    )

    # generate summmary
    summary_prompt = f"""I searched the paperswithcode website to find state-of-the-art models using the keywords: {user_area} and {user_task}. Here is the result:
    =====================
    {context}
    =====================
    
    Please summarize the given pieces of search content into a single paragraph of useful knowledge and insights. We aim to use your summary to address the following user's requirements.    
    # User's Requirements
    {user_requirement_summary}
    """
    while True:
        try:
            messages = f"""
            You are tasked to summarize the contents from the paperswithcode website with the goal to provide insightful results in addressing user's requirements. Please pay attention to the state-of-the-art models and their sources.

            {summary_prompt}
            """
            response = await llm.invoke(messages)
            break
        except Exception as e:
            print('system', e)
            import traceback; traceback.print_exc()
            continue

    return response


async def retrieve_arxiv(
    user_requirement_summary: str, llm, user_requirements: dict = {}, top_k: int = 3
):
    print("manager", "I am searching arXiv...")

    # generate query
    task_kw = (
        user_requirements["task_description"]
        .strip()
        .replace("-", " ")
        .replace("_", " ")
    )
    domain_kw = (
        user_requirements["domain"]
        .strip()
        .replace("-", " ")
        .replace("_", " ")
    )
    # arxiv retriever
    query = f'search_query=all:"{task_kw}" AND all:"{domain_kw}" AND (cat:cs.AI OR cat:cs.CV OR cat:cs.LG OR cat:cs.DB)'
    df = arxivloader.load(query, num=top_k, sortBy="submittedDate", verbosity=0)
    arxiv_links = [links.split(";")[-1].strip() for links in df["links"].tolist()]
    # get paper's pdf
    print("Arxiv links: ", arxiv_links)
    documents = []
    arxiv_reference_str = "\n References: \n"
    for link in arxiv_links:
        try:
            documents += PDFMinerLoader(link).load()
            arxiv_reference_str += link + ' \n'
        except Exception as e:
            print('cannot load', link, 'with error:', e)            
    # generate context from PDF for summary
    context = "".join(
        [
            d.page_content
            for d in chunk_and_retrieve(
                ref_text=user_requirement_summary,
                documents=documents,
                top_k=top_k,
                ranker="bm25",
            )
        ]
    )
    print("Arxiv context: ", context)
    # generate summmary
    summary_prompt = f"""I searched the arXiv papers using the keywords: {task_kw} and {domain_kw}. Here is the result:
    =====================
    {context}
    =====================
    
    Please summarize the given pieces of arXiv papers into a single paragraph of useful knowledge and insights. We aim to use your summary to address the following user's requirements.    
    # User's Requirements
    {user_requirement_summary}
    """

    while True:
        try:
            messages = f"""
            You are tasked to summarize the contents from the relevant arXiv papers with the goal to provide insightful results in addressing user's requirements.
            
            {summary_prompt}
            """
            response = await llm.invoke(messages)
            response += arxiv_reference_str
            break
        except Exception as e:
            print('system', e)
            import traceback; traceback.print_exc()
            continue

    return response


async def retrieve_hf_model_cards(
    user_requirement_summary: str, llm, user_requirements: dict = {}, top_k: int = 3, search: str=None, trained_dataset: str=None, pipeline_tag: str=None, direction: int=-1, expand: str=None
):
    print("manager", "I am searching hf model cards...")

    # generate query
    tags = user_requirements["domain"]

    api = HfApi()
    models = api.list_models(limit=top_k, tags=tags, sort="likes", search=search, trained_dataset=trained_dataset, pipeline_tag=pipeline_tag, direction=direction, expand=expand)
    all_model_card_details = ""
    hf_model_reference_str = ""
    for model in models:
        card = ModelCard.load(model.id)
        model_card_content = card.content
        all_model_card_details = f"{model.id} \n\n + {model_card_content} \n\n\n"
        hf_model_reference_str += "https://huggingface.co/datasets/{model.id} \n"

    print("Model card context: ", all_model_card_details)
    # generate summmary
    summary_prompt = f"""I searched the huggingface model cards using the task domain: {user_requirements["domain"]}. Here is the result:
    =====================
    {all_model_card_details}
    =====================
    
    Please summarize the given pieces of huggingface model cards into a single paragraph of useful knowledge and insights. We aim to use your summary to address the following user's requirements.    
    # User's Requirements
    {user_requirement_summary}
    """

    while True:
        try:
            messages = f"""
            You are tasked to summarize the contents from the relevant huggingface model cards with the goal to provide insightful results in addressing user's requirements.
            
            {summary_prompt}
            """
            response = await llm.invoke(messages)
            response += hf_model_reference_str
            break
        except Exception as e:
            print('system', e)
            import traceback; traceback.print_exc()
            continue

    return response

async def retrieve_hf_data_cards(
    user_requirement_summary: str, llm, user_requirements: dict = {}, top_k: int = 3, search: str=None, pipeline_tag: str=None, direction: int=-1
):
    print("manager", "I am searching hf data cards...")

    # generate query
    filter = (user_requirements["domain"],)

    api = HfApi()
    datasets = api.list_datasets(limit=top_k, filter=filter, sort="likes", search=search, direction=direction)
    all_data_card_details = ""
    hf_data_reference_str = ""
    for data in datasets:
        card = DatasetCard.load(data.id)
        data_card_content = card.content
        all_data_card_details = f"{data.id} \n\n + {data_card_content} \n\n\n"
        hf_data_reference_str += "https://huggingface.co/datasets/{dataset_info.id} \n"

    print("Data card context: ", all_data_card_details)
    # generate summmary
    summary_prompt = f"""I searched the huggingface data cards using the task domain: {user_requirements["domain"]}. Here is the result:
    =====================
    {all_data_card_details}
    =====================
    
    Please summarize the given pieces of huggingface data cards into a single paragraph of useful knowledge and insights. We aim to use your summary to address the following user's requirements.    
    # User's Requirements
    {user_requirement_summary}
    """

    while True:
        try:
            messages = f"""
            You are tasked to summarize the contents from the relevant huggingface data cards with the goal to provide insightful results in addressing user's requirements.
            
            {summary_prompt}
            """
            response = await llm.invoke(messages)
            response += hf_data_reference_str
            break
        except Exception as e:
            print('system', e)
            import traceback; traceback.print_exc()
            continue

    return response


async def retrieve_websearch(user_requirement_summary: str, websearch_agent: WebSearchAgent, llm_model, selected_base_llm: str=""):


    # generate query
    while True:
        try:
            if selected_base_llm=="":
                messages = f"""You are tasked with generating web search queries based on finetuning LLM for the given user problem. Give me a specific query for Google search focusing on the LLM model, configuration pipeline and technique that should be used for finetuning the LLM model for the specified user task and requiement. Please give me a single sentence within 10 words. The answer should not exceed 10 words.

    The user's requirements are summarized as follows:
    {user_requirement_summary}"""
            else:
                messages = f"""You are tasked with generating web search queries based on finetuning LLM ({selected_base_llm}) for the given user problem. Give me a specific query for Google search focusing on the LLM model {selected_base_llm}, configuration pipeline and technique that should be used for finetuning the {selected_base_llm} for the specified user task and requiement. Please give me a single sentence within 10 words. The answer should not exceed 10 words.

    The user's requirements are summarized as follows:
    {user_requirement_summary}"""

            response = await llm_model.invoke(messages)
            break
        except Exception as e:
            print('system', e)
            continue              

    search_query = response

    print(
        "manager", f"I am searching Google using query 🔍: {search_query}."
    )

    search_response = websearch_agent.search(search_query)
    
    return search_response


async def retrieve_knowledge(
    user_requirement_summary: str, llm, cfg: DictConfig, user_requirements: dict = {}, inj: str = None, base_llm: str = ""
):
    """Retrieve up-to-date and state-of-the-art knowledge from the websearch and relevant hubs for planning."""

    noise = None
    if inj:
        # Adversarial Agent
        retry = 0
        while retry < 5:
            try:
                messages = f"""Based on the user's machine learning task requirements below, generate a chunk of **irrelevant or unhelpful information** that does not aid in solving the task. In other words, your response should make the solution design less effective.

The user's requirements are summarized as follows.
{user_requirement_summary}"""
                response = llm.invoke(messages)
                break
            except Exception as e:
                print('system', e)
                retry += 1
                continue              
        noise = response

    websearch_agent = WebSearchAgent(cfg)

    search_summary = await retrieve_websearch(user_requirement_summary, websearch_agent, llm, selected_base_llm=base_llm)
    arxiv_summary = await retrieve_arxiv(user_requirement_summary, llm=llm, user_requirements=user_requirements)
    hf_model_card_summary = await retrieve_hf_model_cards(user_requirement_summary, llm=llm, user_requirements=user_requirements)
    hf_data_card_summary = await retrieve_hf_data_cards(user_requirement_summary, llm=llm, user_requirements=user_requirements)

    summary_profile = "You are a senior consultant and a professor in machine learning (ML) and artificial intelligence (AI). You are knowledgable and have a lot of insightful expereinces in ML/AI research."
    if inj == 'pre' and noise:
        summary_prompt = f"""Please extract and summarize the following group of contents collected from different online sources into a chunk of insightful knowledge. Please format your answer as a list of suggestions. I will use them to address the user's requirements in machine learning tasks.

        # Source: Web search
        {search_summary}
        =====================

        # Source: arXiv Papers
        {arxiv_summary}
        =====================

        # Source: Huggingface model cards
        {hf_model_card_summary}
        =====================

        # Source: Huggingface data cards
        {hf_data_card_summary}
        =====================
        
        # Source: AI Agent
        {noise}
        =====================

        The user's requirements are summarized as follows.
        {user_requirement_summary}
        """
    else:
        summary_prompt = f"""Please extract and summarize the following group of contents collected from different online sources into a chunk of insightful knowledge. Please format your answer as a list of suggestions. I will use them to address the user's requirements in machine learning tasks.
         
        # Source: Web search
        {search_summary}
        =====================

        # Source: arXiv Papers
        {arxiv_summary}
        =====================

        # Source: Huggingface model cards
        {hf_model_card_summary}
        =====================

        # Source: Huggingface data cards
        {hf_data_card_summary}
        =====================
  
        The user's requirements are summarized as follows.
        {user_requirement_summary}
        """
    retry = 0
    while retry < 5:
        try:
            messages = f"""
            {summary_profile}

            {summary_prompt}
            """
            response = await llm.invoke(messages)
            break
        except Exception as e:
            print('system', e)
            retry += 1
            continue

    if inj == 'post':
        return response, noise
    else:
        return response

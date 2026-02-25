# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import re
import time
import uuid
from typing import Callable, Iterator, List

import chromadb
import pandas as pd
from tqdm import tqdm

from autoadapt.utils.template import (
    evaluate_with_llm,
    get_predictions_vllm,
    load_test_data,
)

from autoadapt.utils.llm import ChatCompletionModel

from openai import AzureOpenAI, OpenAI, RateLimitError
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

def _get_embedding_client(cfg):
    """Return a native OpenAI / AzureOpenAI client suitable for embeddings."""
    if cfg.llm.api_type == "openai":
        return OpenAI(api_key=cfg.llm.api_key)
    else:
        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(managed_identity_client_id=cfg.llm.managed_identity),
            "https://cognitiveservices.azure.com/.default",
        )
        return AzureOpenAI(
            azure_endpoint=cfg.llm.embedding_api_base,
            api_version=cfg.llm.embedding_api_version,
            azure_ad_token_provider=token_provider,
        )

def chunk(text: str, size: int, overlap: int) -> Iterator[str]:
    """Yield fixed-size word chunks with a given overlap.

    Args:
        text: Original text to split into chunks.
        size: Chunk length in number of words.
        overlap: Number of overlapping words between consecutive chunks.

    Yields:
        Consecutive text chunks as strings.
    """
    words = text.split()
    for i in range(0, len(words), size - overlap):
        yield " ".join(words[i : i + size])


def embed(texts: List[str], cfg) -> List[List[float]]:
    """Return OpenAI embeddings for a batch of text strings.

    Args:
        texts: List of text strings to embed.
        cfg: Configuration object with ``rag_params.embedding_model``.

    Returns:
        List of embedding vectors, one per input text.
    """
    
    client = _get_embedding_client(cfg)
    model = cfg.rag_params.embedding_model
    batch_size = 100

    all_embeddings: List[List[float]] = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches"):
        batch = texts[i : i + batch_size]
        retries, backoff = 5, 2
        while True:
            try:
                res = client.embeddings.create(model=model, input=batch)
                all_embeddings.extend([d.embedding for d in res.data])
                break
            except RateLimitError as e:
                if retries == 0:
                    raise
                msg = str(e)
                wait_match = re.search(r"(\d+)\s*seconds", msg)
                if wait_match:
                    sleep_time = int(wait_match.group(1))
                    print(f"\nRate limited – waiting {sleep_time} s")
                    time.sleep(sleep_time)
                else:
                    print(f"\nRate limited – waiting {backoff} s")
                    time.sleep(backoff)
                    backoff *= 2
                retries -= 1

    return all_embeddings


def build_or_load_index(cfg) -> chromadb.Collection:
    """Create or load a persistent Chroma collection with embedded documents.

    Args:
        cfg: Configuration object with ``rag_data.chroma_db_path``,
            ``rag_data.collection_name``, ``rag_data.documents_path``,
            and ``rag_data.documents_column``.

    Returns:
        The Chroma collection object.
    """
    db_path = cfg.rag_data.chroma_db_path
    client = chromadb.PersistentClient(path=db_path)
    coll_name = cfg.rag_data.collection_name
    if coll_name in [c.name for c in client.list_collections()]:
        print("Loading existing Chroma collection")
        return client.get_collection(coll_name)
    print("Building Chroma collection")
    coll = client.create_collection(coll_name)
    df = pd.read_csv(cfg.rag_data.documents_path)
    doc_col = cfg.rag_data.documents_column
    ids, docs = [], []
    for row in df.itertuples():
        ids.append(str(uuid.uuid4()))
        docs.append(getattr(row, doc_col))
    coll.add(ids=ids, documents=docs, embeddings=embed(docs, cfg))
    return coll


def retrieve_to_prompt(
    queries: List[str],
    coll: chromadb.Collection,
    cfg,
    baseModelPath: str,
) -> List[str]:
    """Retrieve context documents and wrap them in the final prompt template.

    Args:
        queries: List of user queries.
        coll: Chroma collection used for retrieval.
        cfg: Configuration object with ``rag_params.retriever_top_k``
            and ``rag_params.embedding_model``.
        baseModelPath: Path to the base model (unused, kept for API
            compatibility).

    Returns:
        List of augmented prompt strings, one per query.
    """
    prompts: List[str] = []
    for query in tqdm(queries):
        if cfg.rag_params.retriever_top_k > 0:
            emb = embed([query], cfg)[0]
            search = coll.query(
                query_embeddings=[emb],
                n_results=cfg.rag_params.retriever_top_k,
            )
            context = "\n".join(search["documents"][0])
            prompt = "\nQuestion: " + query + "You may refer to the following question and answer pairs given as context to answer the question:" + context + "Note that the contexts may vary significantly from the original question."
            prompts.append(prompt)
        else:
            prompt = "\nQuestion: " + query
            prompts.append(prompt)
    return prompts


def evaluate_rag(
    coll: chromadb.Collection,
    cfg,
    base_model_path: str,
    data_filter_fn: Callable | None,
) -> float:
    """Run end-to-end RAG evaluation on the test set.

    Loads test data, retrieves relevant context for each prompt, generates
    predictions with a vLLM model, and scores them against ground truth
    using an LLM-based evaluator.

    Args:
        coll: Chroma collection to retrieve context from.
        cfg: Configuration object specifying test data paths, RAG
            parameters, and evaluation settings.
        base_model_path: Path to the base model used for generation.
        data_filter_fn: Optional callable to filter test data entries.

    Returns:
        Test accuracy as a float.
    """
    test_dataset_dict = load_test_data(
        test_dataset=cfg.rag_data.test_dataset,
        prompt_column=cfg.rag_data.test_input_column,
        completion_column=cfg.rag_data.test_output_column,
        data_filter_fn=data_filter_fn,
        debug=cfg.general.debug,
        dataset_format=cfg.rag_data.test_dataset_format,
    )

    prompts = [entry["prompt"] for entry in test_dataset_dict["test"]]
    ground_truth = [entry["completion"] for entry in test_dataset_dict["test"]]
    augmented_prompts = retrieve_to_prompt(prompts, coll, cfg, base_model_path)
    predictions = get_predictions_vllm(augmented_prompts, base_model_path)

    test_accuracy = evaluate_with_llm(cfg=cfg, prompts=prompts, predictions=predictions, ground_truth=ground_truth)

    return test_accuracy
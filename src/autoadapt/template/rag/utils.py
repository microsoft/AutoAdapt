# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import os
import re
import time
import uuid
from typing import Callable, Iterator, List

import chromadb
import dspy
from dspy.evaluate import SemanticF1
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


# ---------------------------------------------------------------------------
# DSPy MIPROv2 prompt optimization
# ---------------------------------------------------------------------------

def configure_dspy_lm(cfg):
    """Configure DSPy's language model from the Hydra config and return it."""
    if cfg.llm.api_type == "openai":
        lm = dspy.LM(
            f"openai/{cfg.llm.model}",
            api_key=cfg.llm.api_key,
        )
    else:  # azure
        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(
                managed_identity_client_id=cfg.llm.managed_identity
            ),
            "https://cognitiveservices.azure.com/.default",
        )
        lm = dspy.LM(
            f"azure/{cfg.llm.deployment_name}",
            api_base=cfg.llm.llm_api_base,
            api_version=cfg.llm.llm_api_version,
            azure_ad_token_provider=token_provider,
        )
    dspy.configure(lm=lm)
    return lm


class AutoAdaptRAG(dspy.Module):
    """DSPy RAG module backed by an existing ChromaDB collection."""

    def __init__(self, coll, cfg):
        super().__init__()
        self.coll = coll
        self.cfg = cfg
        self.respond = dspy.ChainOfThought("context, question -> response")

    def forward(self, question):
        if self.cfg.rag_params.retriever_top_k > 0:
            emb = embed([question], self.cfg)[0]
            results = self.coll.query(
                query_embeddings=[emb],
                n_results=self.cfg.rag_params.retriever_top_k,
            )
            context = "\n".join(results["documents"][0])
        else:
            context = ""
        return self.respond(context=context, question=question)


def _build_dspy_trainset(cfg, data_filter_fn=None):
    """Load the dataset and return a list of ``dspy.Example`` objects."""
    dataset_dict = load_test_data(
        test_dataset=cfg.rag_data.test_dataset,
        prompt_column=cfg.rag_data.test_input_column,
        completion_column=cfg.rag_data.test_output_column,
        data_filter_fn=data_filter_fn,
        debug=cfg.general.debug,
        dataset_format=cfg.rag_data.test_dataset_format,
    )
    examples = []
    for entry in dataset_dict["test"]:
        ex = dspy.Example(
            question=str(entry["prompt"]),
            response=str(entry["completion"]),
        ).with_inputs("question")
        examples.append(ex)
    return examples


def optimize_rag_prompt(coll, cfg, data_filter_fn=None):
    """Run MIPROv2 prompt optimisation on the RAG module.

    Returns the optimised ``AutoAdaptRAG`` DSPy module.
    """
    import random as _rand

    # 1. Configure DSPy LM from the shared config
    configure_dspy_lm(cfg)

    # 2. Prepare training examples
    all_examples = _build_dspy_trainset(cfg, data_filter_fn)
    _rand.Random(42).shuffle(all_examples)
    train_size = min(30, len(all_examples))
    trainset = all_examples[:train_size]
    print(f"  Training set size: {len(trainset)}")

    # 3. Metric – SemanticF1 uses the configured DSPy LM
    metric = SemanticF1(decompositional=True)

    # 4. Instantiate the RAG module
    rag_module = AutoAdaptRAG(coll, cfg)

    # 5. MIPROv2 optimisation (DSPy defaults)
    optimizer = dspy.MIPROv2(metric=metric, auto="light", num_threads=4)
    optimized_rag = optimizer.compile(
        rag_module,
        trainset=trainset,
        max_bootstrapped_demos=2,
        max_labeled_demos=2,
    )

    # 6. Persist the optimised programme
    save_path = os.path.join(str(cfg.general.output_path), "optimized_rag.json")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    optimized_rag.save(save_path)
    print(f"  Optimized RAG programme saved to {save_path}")

    # 7. Display the optimised prompt and few-shot examples
    display_optimized_prompt(optimized_rag, output_path=str(cfg.general.output_path))

    return optimized_rag


def display_optimized_prompt(optimized_module, output_path=None):
    """Print the final optimised instruction and few-shot demonstrations.

    If *output_path* is provided the formatted text is also written to
    ``rag_optimized_prompt.txt`` inside that directory so the UI backend
    can serve it.
    """
    lines: List[str] = []
    lines.append("=" * 80)
    lines.append("OPTIMIZED PROMPT DETAILS")
    lines.append("=" * 80)

    for name, predictor in optimized_module.named_predictors():
        lines.append(f"\n--- Predictor: {name} ---")

        # Optimised instruction
        if hasattr(predictor, "signature") and hasattr(
            predictor.signature, "instructions"
        ):
            lines.append(f"\n  Optimized Instruction:\n    {predictor.signature.instructions}")

        # Few-shot demonstrations
        if hasattr(predictor, "demos") and predictor.demos:
            lines.append(f"\n  Few-Shot Examples ({len(predictor.demos)}):")
            for i, demo in enumerate(predictor.demos, 1):
                lines.append(f"\n    Example {i}:")
                for key, value in demo.items():
                    val_str = str(value)
                    if len(val_str) > 500:
                        val_str = val_str[:500] + " ..."
                    lines.append(f"      {key}: {val_str}")
        else:
            lines.append("\n  No few-shot examples included.")

    lines.append("\n" + "=" * 80)

    text = "\n".join(lines)
    print("\n" + text + "\n")

    if output_path:
        os.makedirs(output_path, exist_ok=True)
        with open(os.path.join(output_path, "rag_optimized_prompt.txt"), "w") as f:
            f.write(text)


def evaluate_rag_optimized(optimized_module, cfg, data_filter_fn=None):
    """Evaluate the optimised RAG pipeline using the local vLLM model.

    Returns the accuracy score (float).
    """
    base_model_path = cfg.rag_params.model_name_or_path

    dataset_dict = load_test_data(
        test_dataset=cfg.rag_data.test_dataset,
        prompt_column=cfg.rag_data.test_input_column,
        completion_column=cfg.rag_data.test_output_column,
        data_filter_fn=data_filter_fn,
        debug=cfg.general.debug,
        dataset_format=cfg.rag_data.test_dataset_format,
    )

    prompts = [entry["prompt"] for entry in dataset_dict["test"]]
    ground_truth = [entry["completion"] for entry in dataset_dict["test"]]

    # ── Extract optimized instruction & few-shot demos from DSPy module ──
    instruction = ""
    demos_text = ""
    for _name, predictor in optimized_module.named_predictors():
        if hasattr(predictor, "signature") and hasattr(
            predictor.signature, "instructions"
        ):
            instruction = predictor.signature.instructions
        if hasattr(predictor, "demos") and predictor.demos:
            demo_parts: List[str] = []
            for i, demo in enumerate(predictor.demos, 1):
                demo_lines = [f"Example {i}:"]
                for key, value in demo.items():
                    demo_lines.append(f"  {key}: {value}")
                demo_parts.append("\n".join(demo_lines))
            demos_text = "\n\n".join(demo_parts)
        break  # single predictor expected

    # ── Build augmented prompts with retrieval + optimized prompt parts ──
    augmented_prompts: List[str] = []
    for query in tqdm(prompts, desc="Building optimized prompts"):
        if cfg.rag_params.retriever_top_k > 0:
            emb = embed([query], cfg)[0]
            results = optimized_module.coll.query(
                query_embeddings=[emb],
                n_results=cfg.rag_params.retriever_top_k,
            )
            context = "\n".join(results["documents"][0])
        else:
            context = ""

        parts: List[str] = []
        if instruction:
            parts.append(instruction)
        if demos_text:
            parts.append("Here are some examples:\n" + demos_text)
        if context:
            parts.append(
                "You may refer to the following context to answer the question:\n"
                + context
                + "\nNote that the contexts may vary significantly from the original question."
            )
        parts.append("Question: " + query)
        augmented_prompts.append("\n\n".join(parts))

    # ── Generate predictions with the local model via vLLM ──
    predictions = get_predictions_vllm(augmented_prompts, base_model_path)

    # ── Score with the existing LLM-as-judge evaluator ──
    test_accuracy = evaluate_with_llm(
        cfg=cfg,
        prompts=prompts,
        predictions=predictions,
        ground_truth=ground_truth,
    )
    return test_accuracy
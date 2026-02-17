# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from __future__ import annotations

import os
import re
import json
import time
import uuid
import contextlib
import gc
from typing import List, Dict, Any, Tuple

import pandas as pd
import chromadb
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from tqdm import tqdm
import torch
import ray
import pynvml
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    destroy_distributed_environment,
)
from vllm.lora.request import LoRARequest
from torch.nn.parallel import DataParallel, DistributedDataParallel

def chunk(text: str, size: int, overlap: int) -> List[str]:
    """
    Yield fixed-size word chunks with a given overlap.

    Args:
        text (str): Original text.
        size (int): Chunk length in words.
        overlap (int): Overlap between two consecutive chunks.

    Returns:
        List[str]: Consecutive text chunks.
    """
    words = text.split()
    for i in range(0, len(words), size - overlap):
        yield " ".join(words[i : i + size])

def extract_score_from_evaluation(evaluation_text: str) -> int | None:
    """
    Extract a 1-5 integer score from a GPT evaluation response.

    Args:
        evaluation_text (str): Evaluation response text.

    Returns:
        int | None: Extracted score or None if not found.
    """
    pattern = r"(?:Assigned\s+Score:?\s*|Score:?\s*|Rating:?\s*)(\d+)"
    match = re.search(pattern, evaluation_text, re.IGNORECASE)
    if match:
        score = int(match.group(1))
        if 1 <= score <= 5:
            return score
    return None

def load_test_prompts(cfg) -> List[str]:
    """
    Read the test CSV and return the list of prompt strings.

    Args:
        cfg: Configuration object with test dataset info.

    Returns:
        List[str]: List of prompt strings.
    """
    df = pd.read_csv(cfg.rag_data.test_dataset)
    input_col = cfg.rag_data.test_input_column
    if input_col not in df.columns:
        raise ValueError(f"Input column '{input_col}' not found in test dataset.")
    return df[input_col].dropna().tolist()

def embed(texts: List[str], cfg) -> List[List[float]]:
    """
    Return OpenAI embeddings for a batch of text strings.

    Args:
        texts (List[str]): List of text strings.
        cfg: Configuration object with embedding model info.

    Returns:
        List[List[float]]: List of embedding vectors.
    """
    from openai import AzureOpenAI, RateLimitError
    token_provider = get_managed_identity_token_provider()
    client = AzureOpenAI(
        api_version="2025-01-01-preview",
        azure_endpoint="https://aiops-llm-eus.openai.azure.com/",
        azure_ad_token_provider=token_provider
    )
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
                wait_match = re.search(r'(\d+)\s*seconds', msg)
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
    """
    Create or load a persistent Chroma collection with embedded docs.

    Args:
        cfg: Configuration object with Chroma DB info.

    Returns:
        chromadb.Collection: Chroma collection object.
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
    """
    Retrieve context docs and wrap them in the final prompt template.

    Args:
        queries (List[str]): List of queries.
        coll (chromadb.Collection): Chroma collection.
        cfg: Configuration object.
        baseModelPath (str): Path to base model.

    Returns:
        List[str]: List of prompts.
    """
    prompts = []
    for query in tqdm(queries):
        if cfg.rag_params.retriever_top_k > 0:
            emb = embed([query], cfg)[0]
            search = coll.query(
                query_embeddings=[emb],
                n_results=cfg.rag_params.retriever_top_k,
            )
            context = "\n".join(search["documents"][0])
            prompt = "Please reason step by step to answer the following question, and put your final answer within \\boxed{}" + "\nQuestion: " + query + "You may refer to the following question and answer pairs given as context to answer the question:" +  context + "Follow a similar step-wise procedure to arrive at the answer. Note that the contexts may vary significantly from the original question."
            prompts.append(prompt)
        else:
            prompt = "Please reason step by step, and put your final answer within \\boxed{}" + "\nQuestion: " + query
            prompts.append(prompt)
    return prompts

def get_llm_config(model_name: str) -> Tuple[str, str]:
    """
    Return (endpoint, model_name) tuple for a logical model alias.

    Args:
        model_name (str): Logical model alias.

    Returns:
        Tuple[str, str]: (endpoint, model_name)
    """
    if model_name == 'gpt4o':
        return "https://aiops-llm-eus.openai.azure.com/", "gpt-4o"

def get_managed_identity_token_provider():
    """
    Return a token provider for Azure Managed-Identity auth.

    Returns:
        Callable: Token provider function.
    """
    credential = DefaultAzureCredential(
        managed_identity_client_id="insert managed identity here if using Azure OpenAI with Managed Identity authentication"
    )
    token_provider = get_bearer_token_provider(
        credential, "https://cognitiveservices.azure.com/.default"
    )
    return token_provider

def get_llm_output(endpoint: str, model_name: str, messages: List[Dict[str, Any]]) -> str:
    """
    Robust wrapper around AzureOpenAI chat completion with retries.

    Args:
        endpoint (str): Azure endpoint.
        model_name (str): Model name.
        messages (List[Dict[str, Any]]): List of chat messages.

    Returns:
        str: LLM output string.
    """
    from openai import AzureOpenAI
    token_provider = get_managed_identity_token_provider()
    client = AzureOpenAI(
        api_version="2025-01-01-preview",
        azure_endpoint=endpoint,
        azure_ad_token_provider=token_provider
    )
    retry = 20
    response = None
    while retry > 0:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0,
            )
            break
        except Exception as e:
            if "InvalidRequestError" in str(type(e)) or "invalid_request_error" in str(e).lower():
                print(f"Invalid Request Error: {e}")
                print("Token length exceeded. Query skipped.")
                return None
            elif "RateLimitError" in str(type(e)) or "rate_limit" in str(e).lower():
                if "Please retry after " in str(e):
                    try:
                        extracted_sleep_time = int(str(e).split('after ')[-1].split()[0])
                        print(f"\nWaiting for {extracted_sleep_time} seconds due to rate limit")
                        time.sleep(extracted_sleep_time)
                    except (ValueError, IndexError):
                        print(f"Rate limit error: {e}. Waiting for 10 seconds.")
                        time.sleep(10)
                else:
                    print(f"Rate limit error: {e}. Waiting for 10 seconds.")
                    time.sleep(10)
            elif "ServiceUnavailableError" in str(type(e)) or "service_unavailable" in str(e).lower():
                print(f"Service Unavailable: {e}. Waiting for 5 seconds.")
                time.sleep(5)
            elif "Timeout" in str(type(e)) or "timeout" in str(e).lower():
                print(f"Request timed out: {e}")
                retry -= 1
            elif "AuthenticationError" in str(type(e)) or "authentication" in str(e).lower():
                print(f"OpenAI API returned an Authentication Error: {e}")
                retry -= 1
            elif "APIConnectionError" in str(type(e)) or "connection" in str(e).lower():
                print(f"Failed to connect to OpenAI API: {e}")
                retry -= 1
            else:
                print(f"API Error: {e}")
                retry -= 1
                time.sleep(2)
    if response and hasattr(response, 'choices') and len(response.choices) > 0:
        return response.choices[0].message.content
    else:
        print("Failed to get a valid response after multiple retries")
        return "no"

def get_answer_matching_prompt(problem: str, correct_answer: str, student_answer: str) -> List[Dict[str, str]]:
    """
    Return chat-prompt that checks if student answer matches the key.

    Args:
        problem (str): The problem statement.
        correct_answer (str): The correct answer.
        student_answer (str): The student's answer.

    Returns:
        List[Dict[str, str]]: Chat prompt for answer matching.
    """
    return [
        {'role': 'system', 'content': """Given a math problem, the correct answer, and the student's answer, determine if the student's answer is correct. You do not need to solve the problem; simply compare the student's answer with the correct answer and return 'yes' if they match and 'no' if they do not. The correct_answer and student_answer need not exactly match, even if they mean the same thing then return 'yes'. Also if either the option or the answer match between the two, then return 'yes'""" },
        {'role': 'user', 'content': f'Problem: {problem}\n\nCorrect Answer: {correct_answer}\n\nStudent Answer: {student_answer}'}
    ]

def get_RCA_eval_prompt(context: str, gt_answer: str, generated_text: str) -> List[Dict[str, str]]:
    """
    Return prompt for RCA evaluation (1-5 scoring task).

    Args:
        context (str): Context string.
        gt_answer (str): Reference answer.
        generated_text (str): Generated answer.

    Returns:
        List[Dict[str, str]]: Chat prompt for RCA evaluation.
    """
    return [
        {
            "role": "system",
            "content": """## Task Description
        - You are an LLM response evaluator and scorer that assesses how well a generated string matches a reference string.
        - The reference string you will be provided with are from a on call software engineer responsible for maintaining a cloud data center.
        - You will also be provided with a context string that the on call software engineer used to write the response string to help with scoring.  
        - You should assign a score from 1 to 5 based on how comprehensively the generated string covers the information in the reference string.
        - Use the following scoring criteria:
        5: The generated string perfectly captures all the key information in the reference string, including details and nuances.
        4: The generated string covers most of the information in the reference string accurately but may miss some minor details.
        3: The generated string partially covers the information in the reference string but lacks depth or accuracy in some areas.
        2: The generated string contains only a few relevant points from the reference string and misses significant details.
        1: The generated string is largely unrelated to the reference string or contains mostly incorrect information.
        You should also provide a brief explanation or justification for your score.
    """,
        },
        {
            "role": "user",
            "content": f"""Reference String:
    The history of artificial intelligence dates back to ancient civilizations such as Greece and China, with notable advancements in the 20th century leading to modern AI technologies.

    Generated String:
    Artificial intelligence has evolved significantly over time, especially in the 20th century, thanks to advancements in technology."""
        },
        {
            "role": "system",
            "content" : """Assigned Score: 4
    Justification: The generated string accurately covers the evolution of AI and mentions key advancements in the 20th century, but it lacks specific references to ancient civilizations like Greece and China.
    """},
        { "role": "user",
        "content": f"""Context:\n{context}\n\nReference String:\n{gt_answer}\n\nGenerated String:\n{generated_text}"""        
        }
    ]

def get_answer_extraction_prompt(solution: str) -> List[Dict[str, str]]:
    """
    Return prompt that extracts the boxed/final answer from a solution.

    Args:
        solution (str): Solution text.

    Returns:
        List[Dict[str, str]]: Chat prompt for answer extraction.
    """
    return [
        {'role': 'system', 'content': 'Extract the final answer from the given solution'},
        {'role': 'user', 'content': f"""
        You are an answer extraction system. Your task is to process a dataset of science and mathematics problems and extract final answers. Follow these precise instructions:

        1. Iterate through each entry in the dataset.

        2. For each entry:
            a. Search for a final numerical value, equation, or multiple choice option.
            b. If a "Text Solution" section exists, prioritize finding the answer there.
            c. Ignore any URLs or video links.
            d. If sentences such as "statement i is correct/incorrect" are present then count this as an answer. return: statement i is correct/incorrect.
            e. If multiple answers are present then return all answers.
            f. For math answers, return final expression if answer is not explicilty mentioned.

        3. Output format:
            - If a final answer is found:
            Return "Answer: answer"
            - If no clear final answer is present:
            Return "No Answer"

        4. Formatting rules:
            - Preserve exact notation and units of extracted answers.
            - Do not include explanations or workings.

        5. Edge cases:
            - For incomplete or cut-off entries, still attempt to extract an answer if possible.
            - If an entry only contains hints without a clear final answer, return "No Answer".

        6. Example usage:

            - Example 1:
            text =  Text Solution:
                    Let the velocities at the ends A and B be v_1 and  v_2
                    Using, equation of continuity 6v_1 = 10v_2
                    ⇒v_1 = 53v_2
                    Now, using Bernoullis equation:
                    P_1 + 12ρv_1^2 = P_2 + 12ρv_2^2
                    P_1 - P_2 = 12ρ (169v_2^2 )
                    0.05ρ g =  12ρ (169v_2^2 )
                    Hence, v_2 = 0.75  m/s =75  cm/s
                    Hence, the total flow rate = Av = 75 ×10^-1 cm^3/s = 7.5 cc/s

            Answer = 7.5cc/s

        - Example 2:
            text = Hint:
                - Determine the value of one main scale division (MSD) by taking the reciprocal of the number of divisions per cm on the main scale.
                - Calculate the value of one vernier scale division (VSD) by dividing the value of (n-1) main scale divisions by n, since n VSD coincide with (n-1) MSD.
                - The least count (LC) of the vernier calipers can be found by subtracting the value of one MSD from one VSD.
                Video Solution:
                https://www.youtube.com/embed/NTrY16gq84w

            Answer = No Answer

        Execute this process systematically for each entry, focusing solely on answer extraction.
        text = {solution}
        """.strip()},
    ]

def get_gpu_utilization() -> Dict[str, float] | str:
    """
    Return dict with per-GPU memory utilisation (0-1) or an error string.

    Returns:
        Dict[str, float] | str: GPU utilization info or error string.
    """
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        utilization_info = {}
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization_info[f'GPU_{i}'] = (mem_info.used / mem_info.total)
        pynvml.nvmlShutdown()
        return utilization_info
    except pynvml.NVMLError as e:
        return f"Error: {str(e)}"

def load_model(
    model_name: str,
    gpu_id: int | None = None,
    generationEngine: str = "VLLM",
    lora_checkpoint_path: str = "",
    tensor_parallelism: bool = False,
):
    """
    Load a HF or VLLM model (optionally with LoRA) and its tokenizer.

    Args:
        model_name (str): Model name or path.
        gpu_id (int | None): GPU id.
        generationEngine (str): Generation engine ("VLLM" or "HF").
        lora_checkpoint_path (str): LoRA checkpoint path.
        tensor_parallelism (bool): Whether to use tensor parallelism.

    Returns:
        Tuple[Any, Any]: Model and tokenizer.
    """
    if generationEngine == "VLLM":
        utilization_info = get_gpu_utilization()
        print("GPU Utilization: ", utilization_info)
        num_gpus = len(utilization_info.keys())
        max_utilization = max(list(utilization_info.values()))
        gpu_memory_available = 1 - max_utilization
        gpu_memory_utilization = gpu_memory_available - 0.1
        print(f"Loading VLLM model with GPU memory utilization: ", gpu_memory_utilization)
        if tensor_parallelism:
            if lora_checkpoint_path == '':
                llm = LLM(model=model_name, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True, tensor_parallel_size=num_gpus, seed=42, max_model_len=2048)
            else:
                llm = LLM(model=model_name, enable_lora=True, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True, tensor_parallel_size=num_gpus, max_lora_rank=64, seed=42, max_model_len=2048)
        else:
            if lora_checkpoint_path == '':
                llm = LLM(model=model_name, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True, pipeline_parallel_size=1, seed=42, max_model_len=2048)
            else:
                llm = LLM(model=model_name, enable_lora=True, gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True, pipeline_parallel_size=1, max_lora_rank=64, seed=42, max_model_len=2048)
        return llm, llm.get_tokenizer()
    elif generationEngine == "HF":
        if lora_checkpoint_path == '':
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
        elif lora_checkpoint_path != '':
            model = AutoModelForCausalLM.from_pretrained(lora_checkpoint_path, torch_dtype=torch.bfloat16, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return model, tokenizer

def generate_outputs(
    inputs: List[str] | Dict[str, Any],
    model,
    max_new_tokens: int = 512,
    temperature: float = 1.5,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    generationEngine: str = "VLLM",
    lora_checkpoint_path: str = "",
    use_tqdm: bool = False,
    n: int = 1,
):
    """
    Generic text generation wrapper for both HF and VLLM back-ends.

    Args:
        inputs (List[str] | Dict[str, Any]): Input prompts or tokenized inputs.
        model: Model object.
        max_new_tokens (int): Max tokens to generate.
        temperature (float): Sampling temperature.
        top_k (int): Top-k sampling.
        top_p (float): Top-p sampling.
        repetition_penalty (float): Repetition penalty.
        generationEngine (str): Generation engine ("HF" or "VLLM").
        lora_checkpoint_path (str): LoRA checkpoint path.
        use_tqdm (bool): Show progress bar.
        n (int): Number of sequences to generate.

    Returns:
        Any: Generated outputs.
    """
    if generationEngine == 'HF':
        if isinstance(model, DataParallel) or isinstance(model, DistributedDataParallel):
            model = model.module
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            output_scores=True,
            return_dict_in_generate=True
        )
        return outputs
    elif generationEngine == 'VLLM':
        sampling_params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, detokenize=False, top_k=50, seed=42)
        if lora_checkpoint_path == '':
            outputs = model.generate(inputs, sampling_params, use_tqdm=use_tqdm)
        else:
            outputs = model.generate(inputs, sampling_params, lora_request=LoRARequest('lora_request', 1, lora_checkpoint_path), use_tqdm=use_tqdm)
        return outputs

def get_predictions_vllm(questions: List[str], baseModelPath: str) -> List[str]:
    """
    Generate answers for a list of questions using the specified model.

    Args:
        questions (List[str]): List of questions.
        baseModelPath (str): Path to base model.

    Returns:
        List[str]: List of generated answer texts.
    """
    generationEngine = "VLLM"
    loraCheckpointPath = ""
    tensor_parallelism = False
    model, tokenizer = load_model(baseModelPath, None, generationEngine=generationEngine, lora_checkpoint_path=loraCheckpointPath, tensor_parallelism=tensor_parallelism)
    all_input_texts = []
    all_output_texts = []
    for i in range(len(questions)):
        question = questions[i]
        message = [{'role': 'user', 'content': question}]
        input_text = tokenizer.apply_chat_template(message, return_tensors="pt", add_generation_prompt=True, tokenize=False)
        all_input_texts.append(input_text)
    outputs = generate_outputs(all_input_texts, model, max_new_tokens=2048, temperature=0, generationEngine=generationEngine, lora_checkpoint_path=loraCheckpointPath, use_tqdm=True)
    for output in outputs:
        generated_text = tokenizer.decode(output.outputs[0].token_ids, skip_special_tokens=True)
        all_output_texts.append(generated_text)
    destroy_model_parallel()
    destroy_distributed_environment()
    del model
    with contextlib.suppress(AssertionError):
        torch.distributed.destroy_process_group()
    gc.collect()
    torch.cuda.empty_cache()
    ray.shutdown()
    return all_output_texts
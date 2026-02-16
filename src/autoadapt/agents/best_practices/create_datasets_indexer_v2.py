# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import json
from chromadb_retriever import ChromaDBRetriever, Document
import numpy as np
import os
from omegaconf import DictConfig

from openai_embeddings import BaseEmbeddingModel
from typing import List
import hydra

import logging
logger = logging.getLogger(__name__)


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for the given texts.
    Args:
        texts: List of texts to generate embeddings for.

    Returns: List of embeddings.
    """
    global embedding_model

    embeddings = []
    for text in texts:
        embedding = embedding_model.generate_embeddings([text])[0]
        embeddings.append(embedding)
    return embeddings


def create_indexer_from_documents(cfg: DictConfig, documents, save_path, collection_name):
    """
    Create indexes from the documents.
    """

    logger.info("Creating indexes...")

    global embedding_model
    embedding_model = BaseEmbeddingModel(cfg)

    os.makedirs(save_path, exist_ok=True)
    db_path = os.path.join(save_path, "chroma_db")
    cdb = ChromaDBRetriever(generate_embeddings, collection_name=collection_name, db_path=db_path, cache_file=f"embedding_cache_{collection_name}.json")

    # load all the doc files
    if len(documents)>0:
        saved_db_path = cdb.add_documents(documents)
        logger.info(
            f"Successfully added {len(documents)} documents and saved db in {save_path}."
        )
    else:
        logger.info("No valid documents found.")
        saved_db_path = ""

    # debug code
    query = "We require a model which has been trained to answer grade school level math questions. The model should maintain an accuracy of over 90%. Please ensure that the total number of model parameters does not exceed 10 billion. Futhuremore, the model should be deployed on a GPU and process at least 200 words per minute."
    docs = cdb.retrieve(query)
    print(docs)

    return saved_db_path

@hydra.main(config_path="./embeddings_conf", config_name="embeddings_config")
def main(cfg: DictConfig):
    # TODO: add in cli
    curdir = os.path.dirname(os.path.realpath(__file__))

    data_file_path = os.path.join(curdir, "models_data_database/models_database_math_medical_github.json") 
    save_path = "./models_data_database/chromadb_github_math_medical"
    datasetsource = "github"

    collection_name = f"best_practice_{datasetsource}"

    print(f'Creating indexes from {data_file_path}')

    os.makedirs(save_path, exist_ok=True)
    format = 'json'


    with open(data_file_path, 'r') as f:
        data = json.load(f)
        documents = []
        for doc in data:
            if datasetsource=="pwc":
                document = Document(page_content=doc["description"], metadata=doc)
            elif datasetsource=="hf":
                document = Document(page_content=doc["task_description"], metadata=doc)
            elif datasetsource=="github":
                if doc["model_card_description"]=="" or doc["model_card_description"] is None:
                    continue
                document = Document(page_content=doc["model_card_description"], metadata=doc)
            elif datasetsource=="github_data":
                if doc["task_description"]=="" or doc["task_description"] is None:
                    continue
                if doc["dataset_best_practices"]=="":
                    continue
                document = Document(page_content=doc["task_description"], metadata=doc)
            documents.append(document)

    db_filepath = create_indexer_from_documents(cfg, documents, save_path, collection_name)
    print(f"Saved db file to {db_filepath}")


if __name__=="__main__":

    main()



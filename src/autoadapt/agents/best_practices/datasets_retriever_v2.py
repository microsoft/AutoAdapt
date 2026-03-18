# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from abc import ABC, abstractmethod
import functools
from omegaconf import DictConfig

from openai_embeddings import BaseEmbeddingModel
from chromadb_retriever import ChromaDBRetriever

from colorama import Fore, Style, init
from typing import List
import hydra
from openai_embeddings import BaseEmbeddingModel

INDEXER_PATH = "./chromadb/AutoAdapt"

def print_with_color(text: str, color: str = "", end: str = "\n") -> None:
    """
    Print text with specified color using ANSI escape codes from Colorama library.

    :param text: The text to print.
    :param color: The color of the text (options: red, green, yellow, blue, magenta, cyan, white, black).
    """
    color_mapping = {
        "red": Fore.RED,
        "green": Fore.GREEN,
        "yellow": Fore.YELLOW,
        "blue": Fore.BLUE,
        "magenta": Fore.MAGENTA,
        "cyan": Fore.CYAN,
        "white": Fore.WHITE,
        "black": Fore.BLACK,
    }

    selected_color = color_mapping.get(color.lower(), "")
    colored_text = selected_color + text + Style.RESET_ALL

    print(colored_text, end=end)

@hydra.main(config_path="./embeddings_conf", config_name="embeddings_config")
def get_openai_embedding(cfg: DictConfig):
    """
    Get the openai embeddings.
    :return: The aopenai embeddings.
    """

    embedding_model = BaseLanguageModel(cfg)
    return embedding_model

class RetrieverFactory:
    """
    Factory class to create retrievers.
    """

    @staticmethod
    def create_retriever(retriever_type: str, *args, **kwargs):
        """
        Create a retriever based on the given type.
        :param retriever_type: The type of retriever to create.
        :return: The created retriever.
        """
        if retriever_type == "offline":
            return OfflineDocRetriever(*args, **kwargs)
        else:
            raise ValueError("Invalid retriever type: {}".format(retriever_type))


class Retriever(ABC):
    """
    Class to retrieve documents.
    """

    def __init__(self) -> None:
        """
        Create a new Retriever.
        """

        self.indexer = self.get_indexer()

        pass

    @abstractmethod
    def get_indexer(self):
        """
        Get the indexer.
        :return: The indexer.
        """
        pass

    def retrieve(self, query: str, top_k: int):
        """
        Retrieve the document from the given query.
        :param query: The query to retrieve the document from.
        :param top_k: The number of documents to retrieve.
        :filter: The filter to apply to the retrieved documents.
        :return: The document from the given query.
        """
        if not self.indexer:
            return None

        return self.indexer.retrieve(query, top_k=top_k)




class OfflineDocRetriever(Retriever):
    """
    Class to create offline retrievers.
    """

    def __init__(self, collection_name: str, db_path: str, cfg: DictConfig) -> None:
        """
        Create a new OfflineDocRetriever.
        :appname: The name of the application.
        """
        self.collection_name = collection_name
        self.db_path = db_path
        self.indexer = ChromaDBRetriever(OfflineDocRetriever.generate_embeddings, collection_name=collection_name, db_path=db_path, cache_file=f"embedding_cache_{collection_name}.json")
        OfflineDocRetriever.embedding_model = BaseEmbeddingModel(cfg)

    @staticmethod
    def generate_embeddings(texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for the given texts.
        Args:
            texts: List of texts to generate embeddings for.

        Returns: List of embeddings.
        """
        embedding_model = OfflineDocRetriever.embedding_model

        embeddings = []
        for text in texts:
            embedding = embedding_model.generate_embeddings([text])[0]
            embeddings.append(embedding)
        return embeddings

    def get_indexer(self, path: str):
        """
        Load the retriever.
        :param path: The path to load the retriever from.
        :return: The loaded retriever.
        """

        if path:
            print_with_color(
                "Loading offline indexer from {path}...".format(path=path), "cyan"
            )
        else:
            return None

        cdb = ChromaDBRetriever(OfflineDocRetriever.generate_embeddings, collection_name=self.collection_name, db_path=self.db_path, cache_file=f"embedding_cache_{self.collection_name}.json")
        return cdb


@hydra.main(config_path="./embeddings_conf", config_name="embeddings_config")
def main(cfg: DictConfig):
    import os

    query = "We require a model which has been trained to answer grade school level math questions. The model should maintain an accuracy of over 90%. Please ensure that the total number of model parameters does not exceed 10 billion. Futhuremore, the model should be deployed on a GPU and process at least 200 words per minute."

    curdir = os.path.dirname(os.path.realpath(__file__))

    data_file_path = os.path.join(curdir, "models_data_database/models_database_math_medical_github.json") 
    save_path = "./models_data_database/chromadb_github_math_medical"
    datasetsource = "github"

    collection_name = f"best_practice_{datasetsource}"

    offline_top_k = 1
    collection_name = f"best_practice_{datasetsource}"
    db_path = os.path.join(save_path,"chroma_db")
    offline_doc_retriever = RetrieverFactory.create_retriever("offline", collection_name, db_path, cfg)
    offline_docs = offline_doc_retriever.retrieve(
        query,
        offline_top_k
    )
    print(offline_docs)
        
if __name__=="__main__":

    main()
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from abc import ABC, abstractmethod
import functools

from langchain_community.vectorstores import FAISS

from colorama import Fore, Style, init

from typing import Dict, List, Any

INDEXER_PATH = "./vectordb/AutoAdapt"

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

@functools.lru_cache(maxsize=5)
def get_hugginface_embedding(
    model_name: str = "intfloat/e5-large-v2"
) -> object:
    """
    Get the Hugging Face embeddings.
    :param model_name: The name of the model.
    :return: The Hugging Face embeddings.
    """
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name)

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
        elif retriever_type == "experience":
            return ExperienceRetriever(*args, **kwargs)
        elif retriever_type == "online":
            return OnlineDocRetriever(*args, **kwargs)
        elif retriever_type == "demonstration":
            return DemonstrationRetriever(*args, **kwargs)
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

    def retrieve(self, query: str, top_k: int, filter=None) -> object:
        """
        Retrieve the document from the given query.
        :param query: The query to retrieve the document from.
        :param top_k: The number of documents to retrieve.
        :filter: The filter to apply to the retrieved documents.
        :return: The document from the given query.
        """
        if not self.indexer:
            return None

        return self.indexer.similarity_search(query, top_k, filter=filter)


class OfflineDocRetriever(Retriever):
    """
    Class to create offline retrievers.
    """

    def __init__(self, app_name: str, indexer_path: str = "") -> None:
        """
        Create a new OfflineDocRetriever.
        :appname: The name of the application.
        """
        self.app_name = app_name
        if indexer_path=="":
            indexer_path = INDEXER_PATH
        self.indexer = self.get_indexer(indexer_path)

    def get_offline_indexer_path(self):
        """
        Get the path to the offline indexer.
        :return: The path to the offline indexer.
        """
        offline_records = get_offline_learner_indexer_config()
        for key in offline_records:
            if key.lower() in self.app_name.lower():
                return offline_records[key]

        return None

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

        try:
            db = FAISS.load_local(
                path, get_hugginface_embedding(), allow_dangerous_deserialization=True
            )
            return db
        except:
            return None


class ExperienceRetriever(Retriever):
    """
    Class to create experience retrievers.
    """

    def __init__(self, db_path) -> None:
        """
        Create a new ExperienceRetriever.
        :param db_path: The path to the database.
        """
        self.indexer = self.get_indexer(db_path)

    def get_indexer(self, db_path: str) -> object:
        """
        Create an experience indexer.
        :param db_path: The path to the database.
        """

        try:
            db = FAISS.load_local(
                db_path,
                get_hugginface_embedding(),
                allow_dangerous_deserialization=True,
            )
            return db
        except:
            return None


class OnlineDocRetriever(Retriever):
    """
    Class to create online retrievers.
    """

    def __init__(self, query: str, top_k: int) -> None:
        """
        Create a new OfflineDocRetriever.
        :query: The query to create an indexer for.
        :top_k: The number of documents to retrieve.
        """
        self.query = query
        self.indexer = self.get_indexer(top_k)

    def get_indexer(self, top_k: int):
        """
        Create an online search indexer.
        :param top_k: The number of documents to retrieve.
        :return: The created indexer.
        """

        bing_retriever = web_search.BingSearchWeb()
        result_list = bing_retriever.search(self.query, top_k=top_k)
        documents = bing_retriever.create_documents(result_list)
        if len(documents) == 0:
            return None
        indexer = bing_retriever.create_indexer(documents)
        print_with_color(
            "Online indexer created successfully for {num} searched results.".format(
                num=len(documents)
            ),
            "cyan",
        )
        return indexer


class DemonstrationRetriever(Retriever):
    """
    Class to create demonstration retrievers.
    """

    def __init__(self, db_path) -> None:
        """
        Create a new DemonstrationRetriever.
        :db_path: The path to the database.
        """
        self.indexer = self.get_indexer(db_path)

    def get_indexer(self, db_path: str):
        """
        Create a demonstration indexer.
        :db_path: The path to the database.
        """

        try:
            db = FAISS.load_local(
                db_path,
                get_hugginface_embedding(),
                allow_dangerous_deserialization=True,
            )
            return db
        except:
            import traceback
            traceback.print_exc()
            return None
        
if __name__=="__main__":

    query = "This dataset is designed to enhance the mathematical abilities of language models, focusing on grade school math word problems."
    offline_top_k = 1
    offline_doc_retriever = RetrieverFactory.create_retriever("offline", 'AutoAdapt')
    offline_docs = offline_doc_retriever.retrieve(
        query,
        offline_top_k,
        filter=None,
    )
    print(offline_docs)
    print([d.page_content for d in offline_docs])
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

# from ufo.utils import get_hugginface_embedding
# from . import xml_loader
from colorama import Fore, Style, init
from langchain_community.vectorstores.faiss import FAISS
import os
import json
import functools
from langchain_core.documents import Document

from typing import Dict, Any

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

def load_json_file(file_path: str) -> Dict:
    """
    Load a JSON file.
    :param file_path: The path to the file to load.
    :return: The loaded JSON data.
    """

    with open(file_path, "r") as file:
        data = json.load(file)
    return data


def save_json_file(file_path: str, data: Dict) -> None:
    """
    Save a JSON file.
    :param file_path: The path to the file to save.
    """

    with open(file_path, "w") as file:
        json.dump(data, file, indent=4)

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

    # TODO: Hack to make it work in subprocess
    print(colored_text, end=end)
    # print(text)

@functools.lru_cache(maxsize=5)
def get_hugginface_embedding(
    # model_name: str = "sentence-transformers/all-mpnet-base-v2",
    model_name: str = "intfloat/e5-large-v2",
) -> object:
    """
    Get the Hugging Face embeddings.
    :param model_name: The name of the model.
    :return: The Hugging Face embeddings.
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    
    return HuggingFaceEmbeddings(model_name=model_name)

def create_indexer(app: str, docs: str, format: str, incremental: bool, save_path: str) -> str:
    """
    Create an indexer for the given application.
    :param app: The name of the application to create an indexer for.
    :param docs: The help documents dir for the application.
    :param format: The format of the help documents.
    :param incremental: Whether to enable incremental updates.
    :param save_path: The path to save the indexer to.
    :return: The created indexer.
    """

    if os.path.exists("./learner/records.json"):
        records = load_json_file("./learner/records.json")
    else:
        records = {}

    print_with_color("Loading documents from {docs}...".format(docs=docs), "cyan")

    with open(docs, 'r') as f:
        data = json.load(f)
        documents = []
        for doc in data:
            document = Document(page_content=doc["task_description"], metadata=doc)
            documents.append(document)


    print_with_color(
        "Creating indexer for {num} documents for {app}...".format(
            num=len(documents), app=app
        ),
        "yellow",
    )

    if format == "json":
        embeddings = get_hugginface_embedding()
    else:
        raise ValueError("Invalid format: " + format)

    db = FAISS.from_documents(documents, embeddings)

    if incremental:
        if app in records:
            print_with_color("Merging with previous indexer...", "yellow")
            prev_db = FAISS.load_local(
                records[app], embeddings, allow_dangerous_deserialization=True
            )
            db.merge_from(prev_db)

    db_file_path = os.path.join(save_path, app)
    db_file_path = os.path.abspath(db_file_path)
    db.save_local(db_file_path)

    records[app] = db_file_path

    curdir = os.path.dirname(os.path.realpath(__file__))
    learner_dir = os.path.join(curdir, "learner")

    if not os.path.exists(learner_dir):
        os.makedirs(learner_dir)
    else:
        pass

    learner_filepath = os.path.join(curdir, "learner", "records.json")
    save_json_file(learner_filepath, records)

    print_with_color(
        "Indexer for {app} created successfully. Save in {path}.".format(
            app=app, path=db_file_path
        ),
        "green",
    )

    return db_file_path

def create_indexer_from_documents(app: str, docs: str, format: str, incremental: bool, save_path: str) -> str:
    """
    Create an indexer for the given application.
    :param app: The name of the application to create an indexer for.
    :param docs: The list of documents to index for the application.
    :param format: The format of the help documents.
    :param incremental: Whether to enable incremental updates.
    :param save_path: The path to save the indexer to.
    :return: The created indexer.
    """

    curdir = os.path.dirname(os.path.realpath(__file__))
    learner_filepath = os.path.join(curdir, "./learner/records.json")
    if os.path.exists(learner_filepath):
        records = load_json_file(learner_filepath)
    else:
        records = {}

    print_with_color("Loading documents from {docs}...".format(docs=docs), "cyan")

    documents = docs


    print_with_color(
        "Creating indexer for {num} documents for {app}...".format(
            num=len(documents), app=app
        ),
        "yellow",
    )

    if format == "json":
        embeddings = get_hugginface_embedding()
    else:
        raise ValueError("Invalid format: " + format)

    db = FAISS.from_documents(documents, embeddings)

    if incremental:
        if app in records:
            print_with_color("Merging with previous indexer...", "yellow")
            prev_db = FAISS.load_local(
                records[app], embeddings, allow_dangerous_deserialization=True
            )
            db.merge_from(prev_db)

    db_file_path = os.path.join(save_path, app)
    db_file_path = os.path.abspath(db_file_path)
    db.save_local(db_file_path)

    records[app] = db_file_path

    curdir = os.path.dirname(os.path.realpath(__file__))
    learner_dir = os.path.join(curdir, "learner")

    if not os.path.exists(learner_dir):
        os.makedirs(learner_dir)
    else:
        pass

    learner_filepath = os.path.join(curdir, "learner", "records.json")
    save_json_file(learner_filepath, records)

    print_with_color(
        "Indexer for {app} created successfully. Save in {path}.".format(
            app=app, path=db_file_path
        ),
        "green",
    )

    return db_file_path

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file_path", type=str, required=True, help="Path to the dataset JSON file")
    args = parser.parse_args()

    data_file_path = args.data_file_path
    save_path = "./vectordb"
    format = 'json'
    create_indexer('AutoAdapt', data_file_path, format, False, save_path)

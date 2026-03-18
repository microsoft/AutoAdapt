# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from datasets_indexer import create_indexer_from_documents
import json
from langchain_core.documents import Document
import numpy as np
import os

if __name__=="__main__":

    import argparse
    parser = argparse.ArgumentParser(description ='Arguments for creating indexes.')
    parser.add_argument('--data_filepath', type = str,
                        help ='The filepath of the data inside models_data_database')
    parser.add_argument('--save_path', type = str,
                        help ='The path to save the indexes in')
    parser.add_argument('--datasetsource', type = str, default=1,
                        help ='The name of the data source')
    args = parser.parse_args()

    # TODO: add in cli
    curdir = os.path.dirname(os.path.realpath(__file__))

    data_file_path = args.data_filepath
    save_path = args.save_path
    datasetsource = args.datasetsource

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
                if "model_card_description" not in doc or doc["model_card_description"]=="" or doc["model_card_description"] is None:
                    continue
                document = Document(page_content=doc["model_card_description"], metadata=doc)
            elif datasetsource=="github_data":
                if doc["task_description"]=="" or doc["task_description"] is None:
                    continue
                if doc["dataset_best_practices"]=="":
                    continue
                document = Document(page_content=doc["task_description"], metadata=doc)
            documents.append(document)

    db_filepath = create_indexer_from_documents(f'AutoAdapt_{datasetsource}', documents, format, False, save_path)
    print(f"Saved db file to {db_filepath}")



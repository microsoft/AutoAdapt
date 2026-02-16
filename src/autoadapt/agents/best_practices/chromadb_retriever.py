# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


import os
import glob
import json
import chromadb
import hashlib
import numpy as np
from typing import List, Tuple, Dict
from pathlib import Path
import tqdm
from chromadb.config import Settings

class Document:
    def __init__(self, page_content: str, metadata: str):
        self.page_content = page_content
        self.metadata = metadata
        
    
class ChromaDBRetriever:
    def __init__(self, generate_embeddings, collection_name="workflow_store", db_path="./chroma_db", cache_file="embedding_cache.json"):
        """
        Initializes a ChromaDB retriever with persistent embedding caching.

        Args:
            generate_embeddings (callable): Function that takes a list of texts and returns embeddings.
            collection_name (str): Name of the ChromaDB collection.
            db_path (str): Path to store ChromaDB data.
            cache_file (str): Path to store cached embeddings.
        """
        self.generate_embeddings = generate_embeddings

        # HACK to fix https://stackoverflow.com/questions/53226642/sqlite3-database-is-locked-in-azure
        import tempfile
        self.chroma_path = Path(tempfile.gettempdir()) / db_path
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))

        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.cache_file = cache_file
        self.embedding_cache: Dict[str, List[float]] = self._load_cache()

    def _load_cache(self) -> Dict[str, List[float]]:
        """Loads the cached embeddings from disk if available."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️ Error loading cache: {e}")
                return {}
        return {}

    def _save_cache(self):
        """Saves the cached embeddings to disk."""
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.embedding_cache, f)
        except Exception as e:
            print(f"⚠️ Error saving cache: {e}")

    def _get_text_hash(self, text: str) -> str:
        """Generate a hash for the text content to use as a unique identifier."""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def get_embedding(self, text: str) -> List[float]:
        """Returns the cached embedding if available; otherwise, generates and caches it."""
        text_hash = self._get_text_hash(text)
        if text_hash in self.embedding_cache:
            return self.embedding_cache[text_hash]

        
        embedding = self.generate_embeddings([text])[0]  # Generate embedding
        self.embedding_cache[text_hash] = embedding  # Cache the embedding
        self._save_cache()  # Persist the updated cache
        return embedding

    def add_documents(self, documents: List[Document], max_embedding_tokens=1000):
        """
        Adds a list of documents to the ChromaDB collection along with their file names.

        Args:
            documents (list of Document): List of text documents.
            
        """
        
        embeddings = []
        ids = []
        for idx, doc in tqdm.tqdm(enumerate(documents)):
            emb = self.get_embedding(doc.page_content)
            id = self._get_text_hash(doc.page_content)
            embeddings.append(emb)
            ids.append(id)
        # TODO: need to fix error: ValueError: Expected metadata value to be a str, int, float or bool, got list in add.
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=[{"page_content": doc.page_content} for doc in documents]
        )

        return self.chroma_path

    def retrieve(self, query: str, top_k=5) -> List[Tuple[str, str, float]]:
        """
        Retrieves the top-k most similar documents to the query along with their file names.

        Args:
            query (str): Query text.
            top_k (int): Number of nearest neighbors to return.

        Returns:
            List of documents
        """
        query_embedding = self.get_embedding(query)  # Use cached embedding if available

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        return results

    def delete_all(self):
        """Deletes all stored embeddings in the collection."""
        self.collection.delete(where={})  # Delete all entries
        self.embedding_cache.clear()  # Clear in-memory cache
        self._save_cache()  # Clear the persistent cache file
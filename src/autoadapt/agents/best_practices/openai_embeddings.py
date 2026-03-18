# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


from typing import List
from omegaconf import DictConfig
from openai import AzureOpenAI
from azure.identity import (
    get_bearer_token_provider,
    ManagedIdentityCredential,
)


def get_aoai_embedding_client(cfg: DictConfig) -> AzureOpenAI:
    """
    get the azure openai client
    Args:
        cfg: the config

    Returns: the azure openai client
    """
    client_id = cfg.llm.managed_identity
    end_point = cfg.llm.embedding_api_base
    _default_azure_ad_token_provider = get_bearer_token_provider(
        ManagedIdentityCredential(client_id=client_id),
        "https://cognitiveservices.azure.com/.default",
    )

    client = AzureOpenAI(
        # model=cfg.embedding.model,
        azure_deployment=cfg.embedding.deployment_name,
        api_version = cfg.llm.embedding_api_version,
        azure_endpoint = end_point,
        azure_ad_token_provider=_default_azure_ad_token_provider,
        
    )
    return client


class BaseEmbeddingModel:
    """
    Base class for the language model.
    """

    def __init__(self, cfg: DictConfig, client: AzureOpenAI = None):
        """
        Args:
            cfg: the config
            client: the azure openai client
        """
        self.cfg = cfg
        self.client = get_aoai_embedding_client(cfg) if not client else client

    def get_client(self) -> AzureOpenAI:
        """
        Get the azure openai client
        Returns: the azure openai client
        """
        return self.client

    def generate_embeddings(
        self,
        input: List[str],
    ) -> List[List[float]]:
        """
        Generate the embeddings for the input text.
        Args:
            input: the input text
            

        Returns: the response
        """
        response = self.client.embeddings.create(input=input, model="").data

        response = [embedding.embedding for embedding in response]
        return response
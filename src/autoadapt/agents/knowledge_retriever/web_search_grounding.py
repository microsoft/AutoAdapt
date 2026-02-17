# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.


"""
Simple Hello World script for Azure AI Foundry Agent with Bing Search
"""
from serpapi import GoogleSearch
from omegaconf import DictConfig

class WebSearchAgent():

    def __init__(self, cfg: DictConfig):

        self.api_key = cfg.serpapi.api_key

    def search(self, query: str) -> str:
        """
        searches for the query and returns aggregated response
        """
        print(f"Searching: {query}\n")
        params = {
            "engine": "google",
            "q": query,
            "api_key": self.api_key,
        }

        search = GoogleSearch(params)
        results = search.get_dict()
        organic_results = results.get("organic_results", [])

        agent_response = ""
        
        # Build response from organic results
        for result in organic_results:
            title = result.get("title", "")
            snippet = result.get("snippet", "")
            if snippet:
                agent_response += f"{title}: {snippet}\n\n"
        
        print(f"Google Search Response:\n{agent_response}\n")

        # Show citations (similar format to Bing)
        if organic_results:
            print(f"Sources ({len(organic_results)}):")
            agent_response += f"\n References ({len(organic_results)}): \n"
            for i, result in enumerate(organic_results, 1):
                url = result.get("link", "")
                if url:
                    print(f"  [{i}] {url}")
                    agent_response += f"   [{i}] {url} \n"

        return agent_response

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.



import re
from typing import Dict
from omegaconf import DictConfig

from autoadapt.memory.shared_memory import SharedMemory
from autoadapt.utils.llm import ChatCompletionModel


USER_CRITICIZE_PROMPT = """
You are a strict reviewer for AI training proposals. A user has provided their preferences:
{user_preferences}

Below are proposals from other agents:
{proposals}

Your job is to:
- Identify where each proposal violates user preferences (if any)
- Recommend the most aligned proposal (if any)

Output a structured review in markdown with per-agent critique.

Note that the user preferences describe the global training pipeline and may not be directly relevant to the current proposal. \
If you determine that the preferences do not apply to this specific node, you may state that no critique is needed.
"""
class UserPreferenceAgent:
    def __init__(self, cfg: DictConfig, model_client: ChatCompletionModel, shared_memory: SharedMemory = None):
        self.cfg = cfg
        self._model_client = model_client
        self.shared_memory = shared_memory
        
        # load the user preference
        user_preference_file = cfg.data.user_preference_file
        if user_preference_file is not None:
            with open(user_preference_file, 'r') as f:
                content = f.read()
                
                # remove markdown comments
                cleaned_content = re.sub(r'<!--.*?-->', '', content, flags=re.DOTALL)
                self.user_preferences = cleaned_content
        
    def get_agent_name(self) -> str:
        return self.__class__.__name__
    
    async def critique(self, proposals: Dict[str, str]) -> str:
        
        if self.user_preferences is None:
            return "No user preferences provided."
        
        prompt = USER_CRITICIZE_PROMPT.format(
            user_preferences=self.user_preferences,
            proposals=proposals,
        )
        result = await self._model_client.invoke(prompt)
        return result
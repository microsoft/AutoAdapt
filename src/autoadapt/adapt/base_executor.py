# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.




from typing import Callable, Optional
from omegaconf import DictConfig

def dummy_ui_event_handler(message: str, **kwargs) -> None:
    """Dummy UI event handler that does nothing."""
    pass

class Executor:

    def __init__(self, cfg: DictConfig, instance_id: Optional[str] = None, ui_event_handler: Optional[Callable] = None):

        self.cfg = cfg
        
        if ui_event_handler is None:
            self.ui_event_handler = dummy_ui_event_handler
        else:
            self.ui_event_handler = ui_event_handler
            
        self.instance_id = instance_id
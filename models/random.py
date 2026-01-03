from .base import ColdItemStartModel

import torch.nn as nn
import torch


class Random(ColdItemStartModel):
    def __init__(self, 
                model_name="random",
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(Random, self).__init__(model_name, dataset_config, model_config, **kwargs)
    
    def _build(self):
        self.placeholder = nn.Linear(1, 1)

    def forward(self, warm_item_emb, side_info):
        test = torch.tensor(0.0, device=warm_item_emb.device)
        return self.placeholder(test)

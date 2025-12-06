from .base import BaseModel, BaseComponent, MLP
from utils.activation import get_activation_module
import torch.nn as nn
import torch
import math


class MDCAVE(BaseModel):
    
    def __init__(
        self, 
        model_name="mdcvae",
        dataset_config=None,
        model_config=None
    ):
        super(MDCAVE, self).__init__(model_name, dataset_config, model_config)
        
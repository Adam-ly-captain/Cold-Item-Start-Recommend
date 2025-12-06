from .base import BaseModel, BaseComponent, MLP
from utils.activation import get_activation_module
import torch.nn as nn
import torch
import math


class GANDiscriminator(BaseModel):
    def __init__(
        self, 
        model_name="gan",
        dataset_config=None,
        **kwargs
    ):
        super(GANDiscriminator, self).__init__(model_name, dataset_config, kwargs)
        
        self.feature_dim = dataset_config.get("feature_dim", 784)
        self.latent_dim = self.model_config.get("latent_dim", 10)
        self.mlp = MLP(
            act_class=self.get_act_class(),
            input_dim=self.feature_dim, 
            hidden_dim=self.model_config.get("d_dim", [256, 128, 1]),
            dropout=self.model_config.get("dropout", 0.0),
            use_bn=False
        )
        # For WGAN-GP the discriminator (critic) should output unconstrained real values
        # so we use identity here rather than a sigmoid.
        self.output_act = nn.Identity()
        
    def forward(self, x):
        x = self.mlp(x)
        x = self.output_act(x)
        
        return x
    

class GANGenerator(BaseModel):
    def __init__(
        self, 
        model_name="gan",
        dataset_config=None,
        **kwargs
    ):
        super(GANGenerator, self).__init__(model_name, dataset_config, kwargs)
        
        self.feature_dim = dataset_config.get("feature_dim", 784)
        self.latent_dim = self.model_config.get("latent_dim", 10)
        self.mlp = MLP(
            act_class=self.get_act_class(),
            input_dim=self.latent_dim, 
            hidden_dim=self.model_config.get("g_dim", [128, 256, self.feature_dim]),
            dropout=self.model_config.get("dropout", 0.0),
            use_bn=False
        )
        # Generator should produce image pixels in [0,1] if dataset is normalized to [0,1]
        self.output_act = get_activation_module("sigmoid")
        
    def forward(self, x):
        x = self.mlp(x)
        x = self.output_act(x)
        return x
    

class CGANDiscriminator(BaseModel):
    def __init__(
        self, 
        model_name="cgan",
        dataset_config=None,
        **kwargs
    ):
        super(GANDiscriminator, self).__init__(model_name, dataset_config, kwargs)
        
    def forward(self, x, c):
        pass
    

class CGANGenerator(BaseModel):
    def __init__(
        self, 
        model_name="cgan",
        dataset_config=None,
        **kwargs
    ):
        super(GANGenerator, self).__init__(model_name, dataset_config, kwargs)
        
    def forward(self, x, c):
        pass
    

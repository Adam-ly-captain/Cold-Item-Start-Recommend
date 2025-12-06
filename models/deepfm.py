from .base import BaseComponent, BaseModel, MLP
import torch


class FactorizationMachine(BaseComponent):

    def __init__(self, reduce_sum=True):
        super().__init__()
        self.reduce_sum = reduce_sum

    def forward(self, x):
        """
        :param x: Float tensor of size ``(batch_size, num_fields, embed_dim)``
        """
        square_of_sum = torch.sum(x, dim=1) ** 2
        sum_of_square = torch.sum(x ** 2, dim=1)
        ix = square_of_sum - sum_of_square
        if self.reduce_sum:
            ix = torch.sum(ix, dim=1, keepdim=True)
        return 0.5 * ix


class DeepFactorizationMachineModel(torch.nn.Module):
    
    def __init__(
        self, 
        model_name="mdcvae",
        dataset_config=None,
        **kwargs
    ):
        super(DeepFactorizationMachineModel, self).__init__(model_name, dataset_config, kwargs)

    # def __init__(self, description, embed_dim, mlp_dims, dropout, item_id_name='item_id'):
        # super().__init__()
        # assert len(description) == 12, 'unillegal format of {}'.format(description)
        self.features = [name for name, _, type in description if type != 'label']
        assert item_id_name in self.features, 'unkown item id name'
        self.description = {name: (size, type) for name, size, type in description}
        self.item_id_name = item_id_name
        self.build(embed_dim, mlp_dims, dropout)
    
    def build(self, embed_dim, mlp_dims, dropout):
        self.emb_layer = torch.nn.ModuleDict()
        self.ctn_emb_layer = torch.nn.ParameterDict()
        self.ctn_linear_layer = torch.nn.ModuleDict()
        self.embed_output_dim = 0
        for name, (size, type) in self.description.items():
            if type == 'spr':
                self.emb_layer[name] = torch.nn.Embedding(size, embed_dim)
                self.embed_output_dim += embed_dim
            elif type == 'ctn':
                self.ctn_emb_layer[name] = torch.nn.Parameter(torch.zeros([1, embed_dim], requires_grad=True))
                self.ctn_linear_layer[name] = torch.nn.Linear(1, 1, bias=False)
                self.embed_output_dim += embed_dim
            elif type == 'seq':
                self.emb_layer[name] = torch.nn.Embedding(size, embed_dim)
                self.embed_output_dim += embed_dim
            elif type == 'label':
                pass
            else:
                raise ValueError('unkown feature type: {}'.format(type))
        self.fm = FactorizationMachine()
        self.mlp = MLP(self.embed_output_dim, mlp_dims, dropout)
        return

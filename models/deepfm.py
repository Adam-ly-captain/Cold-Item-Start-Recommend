from .base import MultiModalCTRModel, MLP, FactorizationMachine

import torch


class DeepFactorizationMachineModel(MultiModalCTRModel):
    
    def __init__(
        self, 
        model_name="deepfm",
        dataset_config=None,
        **kwargs
    ):
        super(DeepFactorizationMachineModel, self).__init__(model_name, dataset_config, kwargs)

        self.embed_dim = self.model_config.get("emb_dim", 16)
        self.mlp_dims = self.model_config.get("mlp_dims", [16, 16])
        self.dropout = self.model_config.get("dropout", 0.2)
        self.build(self.embed_dim, self.mlp_dims, self.dropout)
    
    def build(self, embed_dim, mlp_dims, dropout):
        self.emb_layer = torch.nn.ModuleDict()
        self.ctn_emb_layer = torch.nn.ParameterDict()
        self.ctn_linear_layer = torch.nn.ModuleDict()
        self.embed_output_dim = 0
        for name in self.feature_cols:
            size = self.feature_map[name]["dim"]
            type = self.feature_map[name]["type"]
            if type == 'sparse':
                self.emb_layer[name] = torch.nn.Embedding(size, embed_dim)
                self.embed_output_dim += embed_dim
            elif type == 'continuous':
                self.ctn_emb_layer[name] = torch.nn.Parameter(torch.zeros([1, embed_dim], requires_grad=True))
                self.ctn_linear_layer[name] = torch.nn.Linear(1, 1, bias=False)
                self.embed_output_dim += embed_dim
            elif type == 'seq':
                self.emb_layer[name] = torch.nn.Embedding(size, embed_dim)
                self.embed_output_dim += embed_dim
            elif type == 'dense':
                self.ctn_emb_layer[name] = torch.nn.Parameter(torch.zeros([size, embed_dim], requires_grad=True))
                self.embed_output_dim += embed_dim
            elif type == 'label':
                pass
            else:
                raise ValueError('unknown feature type: {}'.format(type))
        self.fm = FactorizationMachine()
        self.mlp = MLP(input_dim=self.embed_output_dim, hidden_dim=mlp_dims, dropout=dropout)
        return
    
    def init(self):
        for param in self.parameters():
            torch.nn.init.uniform_(param, -0.01, 0.01)

    def only_optimize_itemid(self):
        for name, param in self.named_parameters():
            if self.item_id_name not in name:
                param.requires_grad_(False)
            else:
                param.requires_grad_(True)
        return
    
    def optimize_all(self):
        for name, param in self.named_parameters():
            param.requires_grad_(True)
        return

    def forward(self, x_dict):
        item_id_emb = self.emb_layer[self.item_id_name](x_dict[self.item_id_name])
        loss = self.forward_with_item_id_emb(item_id_emb, x_dict)
        return loss

    def forward_with_item_id_emb(self, item_id_emb, x_dict):
        if item_id_emb.dim() == 2:
            item_id_emb = item_id_emb.unsqueeze(1)
        linears = []
        embs = []
        for name, (_, type) in self.description.items():
            if name == self.item_id_name or type == 'label':
                continue
            x = x_dict[name]
            if type == 'sparse':
                embs.append(self.emb_layer[name](x))
            elif type == 'continuous':
                embs.append((self.ctn_emb_layer[name] * x).unsqueeze(1))
                linears.append(self.ctn_linear_layer[name](x))
            elif type == 'seq':
                embs.append(self.emb_layer[name](x).sum(dim=1, keepdims=True))
            else:
                raise ValueError('unkwon feature: {}'.format(name))
        emb = torch.concat([item_id_emb] + embs, dim=1)
        linear_part = torch.concat(linears, dim=1).sum(dim=1, keepdims=True)
        res = (linear_part + self.fm(emb) + self.mlp(emb.view(-1, self.embed_output_dim))).squeeze(dim=1)
        return torch.sigmoid(res)

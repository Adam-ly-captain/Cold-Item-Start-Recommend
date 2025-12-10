from .base import BaseComponent, ColdItemStartModel
import torch
import torch.nn as nn


class TanHBlock(BaseComponent):
    def __init__(self, dim_in, dim_out):
        super(TanHBlock, self).__init__()
        self.layer = nn.Linear(dim_in, dim_out)
        self.bn = nn.BatchNorm1d(
                num_features=dim_out,
                momentum=0.01,
                eps=0.001
                )

    
    def forward(self, x):
        out = self.layer(x)
        out = self.bn(out)
        out = torch.tanh(out)
        return out


# from https://github.com/layer6ai-labs/DropoutNet/blob/master/torch/main.py
class DropoutNet(ColdItemStartModel):
    """
    main model class implementing DropoutNet
    also stores states for fast candidate generation
    latent_rank_in: rank of preference model input
    user_content_rank: rank of user content input
    item_content_rank: rank of item content input
    model_select: array of number of hidden unit,
        i.e. [200,100] indicate two hidden layer with 200 units followed by 100 units
    rank_out: rank of latent model output
    """

    def __init__(self, 
                 model_name="dropoutnet",
                 dataset_config=None,
                 model_config=None, 
                 **kwargs):
        super(DropoutNet, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.rank_in = self.model_config.get("backbone_emb_dim", 64)
        self.phi_u_dim = 0  # not user content feature, only user ID embedding
        self.phi_v_dim = self.side_info_dim  # item side information
        self.model_select = self.model_config.get("hidden_dims")
        self.rank_out = self.model_config.get("backbone_emb_dim")

        # inputs
        self.phase = None
        self.target = None
        self.eval_trainR = None
        self.U_pref_tf = None
        self.V_pref_tf = None
        self.rand_target_ui = None

        # outputs in the model
        self.updates = None

        # predictor
        self.tf_topk_vals = None
        self.tf_topk_inds = None
        self.preds_random = None
        self.tf_latent_topk_cold = None
        self.tf_latent_topk_warm = None
        self.eval_preds_warm = None
        self.eval_preds_cold = None
        
        u_dim = self.rank_in + self.phi_u_dim if self.phi_u_dim > 0 else self.rank_in
        v_dim = self.rank_in + self.phi_v_dim if self.phi_v_dim > 0 else self.rank_in

        # print ('\tu_concat rank=%s' % str(u_dim))
        # print ('\tv_concat rank=%s' % str(v_dim))
        
        u_dims = [u_dim] + self.model_select
        v_dims = [v_dim] + self.model_select
        self.u_layers = nn.ModuleList(TanHBlock(u_dims[i], u_dims[i + 1]) for i in range(len(u_dims) - 1))
        self.v_layers = nn.ModuleList(TanHBlock(v_dims[i], v_dims[i + 1]) for i in range(len(v_dims) - 1))
        
        self.u_emb = nn.Linear(u_dims[-1], self.rank_out)
        self.v_emb = nn.Linear(v_dims[-1], self.rank_out)

    def encode(self, Vin, Vcontent):
        
        # if self.phi_u_dim>0:
        #     u_concat = torch.cat((Uin, Ucontent), 1)
        # else:
        #     u_concat = Uin

        if self.phi_v_dim > 0:
            v_concat = torch.cat((Vin, Vcontent), 1)
        else:
            v_concat = Vin
            
        # u_out = u_concat
        # for layer in self.u_layers:
        #     u_out = layer(u_out)
        # U_embedding = self.u_emb(u_out)
        
        v_out = v_concat
        for layer in self.v_layers:
            v_out = layer(v_out)
        V_embedding = self.v_emb(v_out)
        # return U_embedding, V_embedding
        return V_embedding
        
    def forward(self, Vin, Vcontent):
        V_embedding = self.encode(Vin, Vcontent)
        return V_embedding
    
    def rating(self, Uin, Vin, Ucontent, Vcontent):
        U_embedding, V_embedding = self.encode(Uin, Vin, Ucontent, Vcontent)
        
        preds = U_embedding * V_embedding
        preds = torch.sum(preds, 1)
        return preds, U_embedding, V_embedding

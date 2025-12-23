from .base import ColdItemStartModel
from utils.criterion import kl_divergence_gaussian_v2, mse_cold_items

import torch
import torch.nn as nn


class CVAE(ColdItemStartModel):
    def __init__(self, 
                model_name="cvae",
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(CVAE, self).__init__(model_name, dataset_config, model_config, **kwargs)
        
        # self.emb_dim = self.model_config.get("emb_dim", 16)
        self.latent_dim = self.model_config.get("latent_dim", 16)  # also as dim of `z`

    def _build(self):
        # self.warmup_emb_layer = nn.ModuleDict()
        # for feature_col in self.feature_cols:
        #     size = self.feature_map[feature_col]["dim"]
        #     type = self.feature_map[feature_col]["type"]
        #     if type == 'sparse' or type == 'seq':
        #         self.side_info_dim += self.emb_dim
        #         self.warmup_emb_layer["warmup_{}".format(feature_col)] = nn.Embedding(size, self.emb_dim)
        #     elif type == 'continuous':
        #         self.side_info_dim += 1
        #     elif type == 'dense':
        #         self.side_info_dim += size
        #     else:
        #         raise ValueError('illegal feature tpye for warm: {}'.format(feature_col))
        self.emb_dim = self.all_items_emb.shape[1]
        self.mean_encoder_q = nn.Linear(self.emb_dim + self.side_info_dim, self.latent_dim)
        self.log_v_encoder_q = nn.Linear(self.emb_dim + self.side_info_dim, self.latent_dim)
        self.mean_encoder_p = nn.Linear(self.side_info_dim, self.latent_dim)
        self.log_v_encoder_p = nn.Linear(self.side_info_dim, self.latent_dim)
        self.decoder = nn.Linear(self.side_info_dim + self.latent_dim, self.emb_dim)

    def init_all(self):
        for name, param in self.named_parameters():
            torch.nn.init.uniform_(param, -0.01, 0.01)

    def optimize_all(self):
        for name, param in self.named_parameters():
            param.requires_grad_(True)
        return

    def init_cvar(self):
        for name, param in self.named_parameters():
            if ('encoder') in name or ('decoder' in name):
                torch.nn.init.uniform_(param, -0.01, 0.01)

    def optimize_cvar(self):
        for name, param in self.named_parameters():
            if ('encoder' in name) or ('decoder' in name) or ('warmup' in name):
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)
        return

    def warm_item_id(self, warm_item_emb, side_info):
        # get embedding of item features
        # item_embs = []
        # start_dim = 0
        # for feature_col in self.feature_cols: 
        #     type = self.feature_map[feature_col]["type"]
        #     name = "warmup_{}".format(feature_col)
        #     dim = self.feature_map[feature_col]["dim"]
        #     x = side_info[:, start_dim: start_dim + dim]
        #     if type == 'sparse':
        #         emb = self.warmup_emb_layer[name](x).squeeze()
        #     elif type == 'continuous':
        #         emb = x
        #     elif type == 'seq':
        #         emb = self.warmup_emb_layer[name](x) \
        #                 .sum(dim=1, keepdim=True).squeeze()  # sum pool
        #     elif type == 'dense':
        #         emb = x
        #     else:
        #         raise ValueError('illegal feature type for warm: {}'.format(feature_col))
        #     item_embs.append(emb)
        #     start_dim += dim
        # sideinfo_emb = torch.concat(item_embs, dim=1)
        side_info_emb = side_info
        
        mean_p = self.mean_encoder_p(side_info_emb)  # prior p(z|c)
        log_v_p = self.log_v_encoder_p(side_info_emb)
        if self.training:
            # encoder
            mean = self.mean_encoder_q(torch.concat([warm_item_emb, side_info_emb], 1))  # q(z|x,c)
            log_v = self.log_v_encoder_q(torch.concat([warm_item_emb, side_info_emb], 1))
            # gaussian sampling
            z = mean + 1e-4 * torch.exp(log_v * 0.5) * torch.randn(mean.size()).to(self.device)

            # decoder
            pred = self.decoder(torch.concat([z, side_info_emb], 1))

            # loss terms
            reg_term = kl_divergence_gaussian_v2(mean, log_v, mean_p, log_v_p)
            recon_term = mse_cold_items(pred, warm_item_emb)
            return pred, reg_term, recon_term
        else:
            # Use prior p(z|c) for inference
            # z = mean_p + 1e-4 * torch.exp(log_v_p * 0.5) * torch.randn(mean_p.size()).to(self.device)
            z = mean_p  # use mean for inference
            pred = self.decoder(torch.concat([z, side_info_emb], 1))
            return pred        


    def forward(self, warm_item_emb, side_info):
        if self.training:
            warm_id_emb, reg_term, recon_term = self.warm_item_id(warm_item_emb, side_info)
            return warm_id_emb, reg_term, recon_term
        else:
            warm_id_emb = self.warm_item_id(warm_item_emb, side_info)
            return warm_id_emb

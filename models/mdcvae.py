from .base import ColdItemStartModel, MLP
from utils.criterion import sim_info_nce, info_nce, kl_divergence_gaussian_v2, mse_cold_items, wasserstein, euclidean_distance

import torch.nn as nn
import torch
import math


# multi-modal dual CVAE
class MDCVAE(ColdItemStartModel):
    """
    1. attention representation as part of item content
    2. attribute
    3. rl
    4. training strategy
    5. content data argument instead of dropout
    6. user emb * pos item emb - user emb * generated pos item emb
    """
    def __init__(
        self, 
        model_name="mdcvae",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super(MDCVAE, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.emb_dim   = self.model_config.get("emb_dim", 128)
        self.num_users = self.dataset_config.get("all_num_users")
        self.num_items = self.dataset_config.get("all_num_items")
        self.req_latent_dim = self.model_config.get("req_latent_dim", 128)
        self.content_latent_dim = self.model_config.get("content_latent_dim", 128)
        self.embedding_drop_prob = self.model_config.get("embedding_drop_prob", 0.3)
        self.argument_num_samples = self.model_config.get("argument_num_samples", 5)
        self.sim_weight = self.model_config.get("sim_weight", 0.5)
        self.tau = self.model_config.get("tau", 0.1)
        
    def _build(self):
        # self.backbone_emb_dim = self.all_items_emb.shape[1]
        
        # self.rep_q_linear = nn.Linear(in_features=self.backbone_emb_dim, out_features=self.req_latent_dim)
        # self.rep_k_linear = nn.Linear(in_features=self.backbone_emb_dim, out_features=self.req_latent_dim)
        # self.rep_v_linear = nn.Linear(in_features=self.backbone_emb_dim, out_features=self.req_latent_dim)
        
        self.user_embedding = nn.Embedding(self.num_users, self.emb_dim)
        self.item_embedding = nn.Embedding(self.num_items, self.emb_dim)
        
        self.content_linear = nn.Linear(in_features=self.side_info_dim, out_features=self.content_latent_dim)
        self.content_act = nn.LeakyReLU()
        self.content_linear_output = nn.Linear(in_features=self.content_latent_dim, out_features=self.emb_dim)
    
    def content_mapper(self, contents):
        return self.content_linear_output(self.content_act(self.content_linear(contents)))
    
    def item_embedding_argument(self, item_embedding, num_samples=1):
        # randomly mask some dimensions
        if not self.training:
            return item_embedding
        drop_prob = self.embedding_drop_prob
        argument_emb_list = [item_embedding]
        for _ in range(num_samples - 1):
            mask = (torch.rand(item_embedding.shape).to(item_embedding.device) > drop_prob).float()
            argument_emb_list.append(item_embedding * mask)
        return torch.concat(argument_emb_list, dim=0)
    
    def cf_loss(self, users, pos_items, neg_items):
        user_embedding = self.user_embedding(users)
        pos_items_embedding = self.item_embedding(pos_items)
        neg_items_embedding = self.item_embedding(neg_items)
        
        pos_items_embedding_argument = self.item_embedding_argument(pos_items_embedding, num_samples=self.argument_num_samples)
        neg_items_embedding_argument = self.item_embedding_argument(neg_items_embedding, num_samples=self.argument_num_samples)

        pos_items_content = self.all_feature[pos_items]
        neg_items_content = self.all_feature[neg_items]
        
        pos_items_content_rep = self.content_mapper(pos_items_content)
        neg_items_content_rep = self.content_mapper(neg_items_content)
        
        # contrastive loss
        sim_cl_loss = sim_info_nce(user_emb=user_embedding, pos_items_emb=pos_items_embedding, neg_items_emb=neg_items_embedding, temperature=self.tau)
        
        # self-supervised
        pos_items_content_rep = pos_items_content_rep.repeat(self.argument_num_samples, 1)
        neg_items_content_rep = neg_items_content_rep.repeat(self.argument_num_samples, 1, 1)
        self_pos_cl_loss = info_nce(view1=pos_items_embedding_argument, view2=pos_items_content_rep, temperature=self.tau)
        self_neg_cl_loss = info_nce(view1=neg_items_embedding_argument, view2=neg_items_content_rep, temperature=self.tau)
        
        total_loss = self.sim_weight * sim_cl_loss + (1 - self.sim_weight) * (self_pos_cl_loss + self_neg_cl_loss)
        return total_loss, sim_cl_loss, self_pos_cl_loss, self_neg_cl_loss
        
    def loss(self, users, pos_items, neg_items):
        return self.cf_loss(users, pos_items, neg_items)
        
    def get_user_item_embedding(self):
        item_embedding_result = self.item_embedding.weight.detach().clone()
        item_embedding_result[self.cold_items] = self.content_mapper(self.all_feature[self.cold_items])
        return self.user_embedding.weight, item_embedding_result
    
    def get_user_cold_item_embedding(self):
        cold_item_embedding = self.content_mapper(self.all_feature[self.cold_items])
        return self.user_embedding.weight, cold_item_embedding
    
    def get_user_warm_item_embedding(self):
        warm_item_embedding = self.item_embedding.weight[self.eval_warm_items].detach().clone()
        return self.user_embedding.weight, warm_item_embedding
        
    def forward(self):
        pass


class MDCVAEv2(ColdItemStartModel):
    def __init__(
            self, 
            model_name="mdcvae",
            dataset_config=None,
            model_config=None,
            **kwargs
        ):
        super(MDCVAEv2, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.content_latent_dim = self.model_config.get("content_latent_dim", 128)
        self.weight_reparameters_logvar = float(self.model_config.get("weight_reparameters_logvar", 1e-4))
        self.kl_loss_weight = float(self.model_config.get("kl_loss_weight", 0.1))
        self.ss_loss_weight = float(self.model_config.get("ss_loss_weight", 0.5))
        
    def _build(self):
        self.backbone_emb_dim = self.all_items_emb.shape[1]
        
        self.prior_mean_encoder = MLP(input_dim=self.side_info_dim, hidden_dim=128, act_class=nn.LeakyReLU)
        self.prior_logvar_encoder = MLP(input_dim=self.side_info_dim, hidden_dim=128, act_class=nn.LeakyReLU)
        self.posterior_mean_encoder = MLP(input_dim=self.side_info_dim + self.backbone_emb_dim, hidden_dim=128, act_class=nn.LeakyReLU)
        self.posterior_logvar_encoder = MLP(input_dim=self.side_info_dim + self.backbone_emb_dim, hidden_dim=128, act_class=nn.LeakyReLU)
        # self.prior_mean_encoder   = nn.Linear(in_features=self.side_info_dim, out_features=self.content_latent_dim)
        # self.prior_logvar_encoder = nn.Linear(in_features=self.side_info_dim, out_features=self.content_latent_dim)
        # self.posterior_mean_encoder   = nn.Linear(in_features=self.side_info_dim + self.backbone_emb_dim, out_features=self.content_latent_dim)
        # self.posterior_logvar_encoder = nn.Linear(in_features=self.side_info_dim + self.backbone_emb_dim, out_features=self.content_latent_dim)
        self.decoder = nn.Linear(in_features=self.content_latent_dim + self.side_info_dim, out_features=self.backbone_emb_dim)

    
    def loss(self, users, pos_items, neg_items):
        warm_items_content = self.all_feature[pos_items]
        neg_warm_items_content = self.all_feature[neg_items]
        user_embedding = self.all_users_emb[users]
        warm_items_embedding = self.all_items_emb[pos_items]
        neg_items_embedding = self.all_items_emb[neg_items]
        
        z_prior_mu = self.prior_mean_encoder(warm_items_content)
        z_prior_logvar = self.prior_logvar_encoder(warm_items_content)
        
        z_post_mu = self.posterior_mean_encoder(torch.concat([warm_items_content, warm_items_embedding], dim=-1))
        z_post_logvar = self.posterior_logvar_encoder(torch.concat([warm_items_content, warm_items_embedding], dim=-1))

        kl_loss = wasserstein(z_post_mu, z_post_logvar, z_prior_mu, z_prior_logvar)
        
        # reparameters trick
        z = z_post_mu + self.weight_reparameters_logvar * torch.exp(0.5 * z_post_logvar) * torch.randn(z_post_mu.size()).to(self.device)
        
        # decode to embedding
        pred_warm_items_embedding = self.decoder(torch.concat([z, warm_items_content], dim=-1))
        rec_loss = euclidean_distance(pred_warm_items_embedding, warm_items_embedding)
        
        true_warm_scores = torch.matmul(user_embedding, warm_items_embedding.T)
        gen_warm_scores = torch.matmul(user_embedding, pred_warm_items_embedding.T)
        
        # scores similarity
        ss_loss = mse_cold_items(gen_warm_scores, true_warm_scores)
        
        total_loss = rec_loss + self.kl_loss_weight * kl_loss + self.ss_loss_weight * ss_loss
        return total_loss, rec_loss, kl_loss, ss_loss
    
    def recon_cold_item_embedding(self):
        cold_items_feature = self.all_feature[self.cold_items]
        z_mu = self.prior_mean_encoder(cold_items_feature)
        z = z_mu
        cold_items_embedding = self.decoder(torch.concat([z, cold_items_feature], dim=-1))
        return cold_items_embedding
        
    def get_user_item_embedding(self):
        item_embedding_result = self.all_items_emb.detach().clone()
        recon_embedding = self.recon_cold_item_embedding()
        
        item_embedding_result[self.cold_items] = recon_embedding
        return self.all_users_emb, item_embedding_result
    
    def get_user_cold_item_embedding(self):
        cold_item_embedding = self.recon_cold_item_embedding()
        return self.all_users_emb, cold_item_embedding
        
    def forward(self, users, pos_items, neg_items):
        return self.loss(users, pos_items, neg_items)

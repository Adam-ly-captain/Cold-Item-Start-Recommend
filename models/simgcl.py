from .base import CollaborativeFilteringModel
from utils.criterion import l2_reg_norm, info_nce

import torch
import torch.nn as nn
import torch.nn.functional as F


# from https://github.com/Coder-Yu/SELFRec/blob/main/model/graph/SimGCL.py
class SimGCL(CollaborativeFilteringModel):
    def __init__(self, 
                model_name="simgcl",
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(SimGCL, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.eps = self.model_config.get('eps', 0.1)
        self.emb_size = self.model_config.get('latent_dim_rec', 64)
        self.n_layers = self.model_config.get('n_layers', 3)
        self.num_users = self.dataset_config.get('all_num_users')
        self.num_items = self.dataset_config.get('all_num_items')
        self.user_embedding = nn.Embedding(self.num_users, self.emb_size)
        self.item_embedding = nn.Embedding(self.num_items, self.emb_size)
        self.eps = float(self.model_config['eps'])
        self.n_layers = int(self.model_config['n_layers'])
        self.temp = float(self.model_config['tau'])
        self.pool = self.model_config.get('pool', 'mean')   # "[concat, mean, sum, final]"
        self.decay = float(self.model_config['decay'])
        self.cl_rate = float(self.model_config['cl_rate'])
        self.reg = float(self.model_config['l2_lambda'])
        # self.embedding_dict = self._init_model()
        # self.sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(self.norm_adj).cuda()
        
    def set_graph(self, dataset):
        self.sparse_norm_adj, self.norm_adj = dataset.getSparseGraph()

    # def _init_model(self):
    #     initializer = nn.init.xavier_uniform_
    #     embedding_dict = nn.ParameterDict({
    #         'user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.emb_size))),
    #         'item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.emb_size))),
    #     })
    #     return embedding_dict

    def compute(self, perturbed=False):
        ego_embeddings = torch.cat([self.user_embedding.weight, self.item_embedding.weight], 0)
        embs = []  # skip the initial embedding according to the official description

        all_embeddings = []
        for k in range(self.n_layers):
            ego_embeddings = torch.sparse.mm(self.sparse_norm_adj, ego_embeddings)
            if perturbed:
                random_noise = torch.rand_like(ego_embeddings).cuda()
                ego_embeddings += torch.sign(ego_embeddings) * F.normalize(random_noise, dim=-1) * self.eps
            all_embeddings.append(ego_embeddings)
            embs.append(ego_embeddings)
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1)
        user_all_embeddings, item_all_embeddings = torch.split(all_embeddings, [self.num_users, self.num_items])

        embs = torch.stack(embs, dim=1)
        user_all_embeddings_all_layer, item_all_embeddings_all_layer = torch.split(embs, [self.num_users, self.num_items])

        return user_all_embeddings, item_all_embeddings, \
                user_all_embeddings_all_layer, item_all_embeddings_all_layer
     
    def pooling(self, embeddings):
        # [-1, n_hops, channel]
        if self.pool == 'mean':
            return embeddings.mean(dim=1)
        elif self.pool == 'sum':
            return embeddings.sum(dim=1)
        elif self.pool == 'concat':
            return embeddings.view(embeddings.shape[0], -1)
        else:  # final
            return embeddings[:, -1, :]
     
    def create_bpr_loss(self, user_gcn_emb, pos_gcn_embs, neg_gcn_embs):
        # user_gcn_emb: [batch_size, n_hops+1, channel] = torch.Size([1024, 4, 64])
        # pos_gcn_embs: [batch_size, n_hops+1, channel] = torch.Size([1024, 4, 64])
        # neg_gcn_embs: [batch_size, K, n_hops+1, channel]  = torch.Size([1024, 1, 4, 64]) 这里变成4维了，和其他两个tensor维度对不上了

        batch_size = user_gcn_emb.shape[0]

        u_e = self.pooling(user_gcn_emb) # u_e.shape = torch.Size([1024, 256])
        pos_e = self.pooling(pos_gcn_embs)
        neg_e = self.pooling(neg_gcn_embs.view(-1, neg_gcn_embs.shape[2], neg_gcn_embs.shape[3])).view(batch_size, 1, -1)
        # 这里把 neg_gcn_embs([2048, 1, 4, 64]) view成为([2048, 4, 64])，再 pooling ，再恢复为([2048, 1, 256])

        pos_scores = torch.sum(torch.mul(u_e, pos_e), axis=1) # pos_scores.shape = torch.Size([1024])
        neg_scores = torch.sum(torch.mul(u_e.unsqueeze(dim=1), neg_e), axis=-1)  # [batch_size, K]

        mf_loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores.unsqueeze(dim=1)).sum(dim=1))
        # mf_loss = torch.mean(torch.log(1 + torch.exp(neg_scores - pos_scores.unsqueeze(dim=1)).sum(dim=1)))
        # cul regularizer
        regularize = (torch.norm(user_gcn_emb[:, 0, :]) ** 2
                        + torch.norm(pos_gcn_embs[:, 0, :]) ** 2
                        + torch.norm(neg_gcn_embs[:, :, 0, :]) ** 2) / 2  # take hop=0
        emb_loss = self.decay * regularize / batch_size

        return mf_loss + emb_loss, mf_loss, emb_loss
    
    def cal_cl_loss(self, idx):
        u_idx = torch.unique(torch.Tensor(idx[0]).type(torch.long)).cuda()
        i_idx = torch.unique(torch.Tensor(idx[1]).type(torch.long)).cuda()
        user_view_1, item_view_1 = self.forward(perturbed=True)
        user_view_2, item_view_2 = self.forward(perturbed=True)
        user_cl_loss = info_nce(user_view_1[u_idx], user_view_2[u_idx], self.temp)
        item_cl_loss = info_nce(item_view_1[i_idx], item_view_2[i_idx], self.temp)
        return user_cl_loss + item_cl_loss 
     
    def negative_sampling(self, user_gcn_emb, item_gcn_emb, user, neg_candidates, pos_item):
        """ user : uid
            neg_candidates : neg_item_id
            pos_item : pos_item_id
        """
        batch_size = len(user)
        s_e, p_e = user_gcn_emb[user], item_gcn_emb[pos_item]  # [batch_size, n_hops+1, channel]
        if self.pool != 'concat':
            s_e = self.pooling(s_e).unsqueeze(dim=1)

        """positive mixing"""
        seed = torch.rand(batch_size, 1, p_e.shape[1], 1).to(p_e.device)  # (0, 1)
        n_e = item_gcn_emb[neg_candidates]  # [batch_size, n_negs, n_hops, channel]
        n_e_ = seed * p_e.unsqueeze(dim=1) + (1 - seed) * n_e  # mixing 往里面插入一个维度
        # n_e.shape = torch.Size([1024, 64, 4, 64])
        # p_e.shape = torch.Size([1024, 4, 64])
        # seed.shape = torch.Size([1024, 1, 4, 1])

        """hop mixing"""
        scores = (s_e.unsqueeze(dim=1) * n_e_).sum(dim=-1)  # [batch_size, n_negs, n_hops+1]
        indices = torch.max(scores, dim=1)[1].detach()
        neg_items_emb_ = n_e_.permute([0, 2, 1, 3])  # [batch_size, n_hops+1, n_negs, channel]
        # [batch_size, n_hops+1, channel]
        return neg_items_emb_[[[i] for i in range(batch_size)],
                              range(neg_items_emb_.shape[1]), indices, :]
     
    def bpr_loss(self, user_idx, pos_idx, neg_idx):
        rec_user_emb, rec_item_emb, _, _ = self.compute()

        # Use original SimGCL implementation (no MixGCF)
        user_emb = rec_user_emb[user_idx]
        pos_item_emb = rec_item_emb[pos_idx]
        neg_item_emb = rec_item_emb[neg_idx]

        # Simple BPR loss
        pos_scores = torch.sum(user_emb * pos_item_emb, dim=1)
        neg_scores = torch.sum(user_emb * neg_item_emb, dim=1)
        mf_loss = torch.mean(F.softplus(neg_scores - pos_scores))

        # Regularization on initial embeddings (layer 0)
        reg_loss = (1/2) * (self.user_embedding.weight[user_idx].norm(2).pow(2) +
                            self.item_embedding.weight[pos_idx].norm(2).pow(2) +
                            self.item_embedding.weight[neg_idx].norm(2).pow(2)) / len(user_idx)
        reg_loss = self.decay * reg_loss

        rec_loss = mf_loss + reg_loss

        # Contrastive learning loss
        cl_loss = self.cl_rate * self.cal_cl_loss([user_idx, pos_idx])

        batch_loss = rec_loss + cl_loss

        return batch_loss, rec_loss, cl_loss

    def get_user_and_item_embedding(self):
        return self.forward()
    
    def forward(self, perturbed=False):
        user_all_embeddings, item_all_embeddings, _, _ = self.compute(perturbed=perturbed)
        return user_all_embeddings, item_all_embeddings

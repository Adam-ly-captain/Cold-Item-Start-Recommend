from .base import ColdItemStartModel

import torch
import torch.nn as nn
import torch.nn.functional as F


##########################################################################
# from https://github.com/weiyinwei/CLCRec/blob/main/model_CLCRec.py
class CLCRec(ColdItemStartModel):
    def __init__(self, 
                model_name="clcrec",
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(CLCRec, self).__init__(model_name, dataset_config, model_config, **kwargs)

    # def __init__(self, num_user, num_item, num_warm_item, edge_index, reg_weight, dim_E, v_feat, a_feat, t_feat, temp_value, num_neg, lr_lambda, is_word, num_sample=0.5):
    #     super(CLCRec, self).__init__()
        self.num_user = self.dataset_config.get('all_num_users')
        self.num_item = self.dataset_config.get('all_num_items')
        self.num_neg = self.dataset_config.get('neg_k', 1)
        self.lr_lambda = self.model_config.get('lr_lambda')
        self.reg_weight = self.model_config.get('reg_weight')
        self.temp_value = self.model_config.get('temp_value')
        self.num_sample = self.model_config.get('num_sample', 0.5)
        self.dim_E = self.model_config.get('dim_E')

        # if v_feat is not None:
        #     self.v_feat = F.normalize(v_feat, dim=1)
        #     self.dim_feat += self.v_feat.size(1)
        # else:
        #     self.v_feat = None
        
        # if a_feat is not None:
        #     self.a_feat = F.normalize(a_feat, dim=1)
        #     self.dim_feat += self.a_feat.size(1)
        # else:
        #     self.a_feat = None

        # if t_feat is not None:
        #     if is_word:
        #         self.t_feat = nn.Parameter(nn.init.xavier_normal_(torch.rand((torch.max(t_feat[1]).item()+1, 128))))
        #         self.word_tensor = t_feat
        #     else:
        #         self.t_feat = F.normalize(t_feat, dim=1)
        #     self.dim_feat += self.t_feat.size(1)
        # else:
        #     self.t_feat = None
        

    def build(self):
        # self.id_embedding = nn.Parameter(nn.init.xavier_normal_(torch.rand((self.num_user + self.num_item, self.dim_E))))
        self.user_embedding = nn.Parameter(nn.init.xavier_normal_(torch.rand((self.num_user, self.dim_E))))
        self.item_embedding = nn.Parameter(nn.init.xavier_normal_(torch.rand((self.num_item, self.dim_E))))
        
        self.MLP = nn.Linear(self.dim_E, self.dim_E)

        self.encoder_layer1 = nn.Linear(self.dim_feat, 256)
        self.encoder_layer2 = nn.Linear(256, self.dim_E)
        
        self.att_weight_1 = nn.Parameter(nn.init.kaiming_normal_(torch.rand((self.dim_E, self.dim_E))))
        self.att_weight_2 = nn.Parameter(nn.init.kaiming_normal_(torch.rand((self.dim_E, self.dim_E))))
        self.bias = nn.Parameter(nn.init.kaiming_normal_(torch.rand((self.dim_E, 1))))
        self.att_sum_layer = nn.Linear(self.dim_E, self.dim_E)

        self.item_embedding_result = nn.Parameter(nn.init.xavier_normal_(torch.rand((self.num_item, self.dim_E))), requires_grad=False)
        # self.result = nn.init.xavier_normal_(torch.rand((self.num_user + self.num_item, self.dim_E))).to(self.device)

    
    def init_cold_items_feature(self, dataset):
        self.all_items_feature = self.convert_items_side_info_to_embedding(self.all_feature).to(self.device)
        self.cold_items = dataset.cold_item_list
        self.warm_items = dataset.train_item_list
        self.eval_warm_items = dataset.warm_item_list
        self.dim_feat = self.side_info_dim

        self.build()
        

    def encoder(self, mask=None):
        # feature = torch.tensor([]).cuda()
        
        # if self.v_feat is not None:
        #     feature = torch.cat((feature, self.v_feat), dim=1)
        
        # if self.a_feat is not None:
        #     feature = torch.cat((feature, self.a_feat), dim=1)
        
        # if self.t_feat is not None:
        #     if self.is_word:
        #         t_feat = F.normalize(torch.tensor(scatter_('mean', self.t_feat[self.word_tensor[1]], self.word_tensor[0]))).cuda()
        #         feature = torch.cat((feature, t_feat), dim=1)
        #     else:
        #         feature = torch.cat((feature, self.t_feat), dim=1)

        feature = F.leaky_relu(self.encoder_layer1(self.all_items_feature))
        feature = self.encoder_layer2(feature)
        return feature


    def loss_contrastive(self, tensor_anchor, tensor_all, temp_value):      
        all_score = torch.exp(torch.sum(tensor_anchor * tensor_all, dim=1) / temp_value)
        all_score = all_score.view(-1, 1 + self.num_neg)
        pos_score = all_score[:, 0]
        all_score = torch.sum(all_score, dim=1)
        self.mat = (1-pos_score/all_score).mean()
        contrastive_loss = (-torch.log(pos_score / all_score)).mean()
        return contrastive_loss


    def forward(self, user_tensor, item_tensor):
        user_tensor = user_tensor.unsqueeze(1).repeat(1, 1+self.num_neg)
        pos_item_tensor = item_tensor[:, 0].unsqueeze(1)
        pos_item_tensor = pos_item_tensor.repeat(1, 1+self.num_neg).view(-1, 1).squeeze()

        user_tensor = user_tensor.view(-1, 1).squeeze()
        item_tensor = item_tensor.view(-1, 1).squeeze()


        feature = self.encoder()
        # item_tensor is item ID (0~num_item), feature is also indexed by item ID
        all_item_feat = feature[item_tensor]

        user_embedding = self.user_embedding[user_tensor]
        pos_item_embedding = self.item_embedding[pos_item_tensor]
        all_item_embedding = self.item_embedding[item_tensor]

        head_feat = F.normalize(all_item_feat, dim=1)
        head_embed = F.normalize(pos_item_embedding, dim=1)

        all_item_input = all_item_embedding.clone()
        rand_index = torch.randint(all_item_embedding.size(0), (int(all_item_embedding.size(0) * self.num_sample), )).to(self.device)
        all_item_input[rand_index] = all_item_feat[rand_index].clone()

        self.contrastive_loss_1 = self.loss_contrastive(head_embed, head_feat, self.temp_value)
        self.contrastive_loss_2 = self.loss_contrastive(user_embedding, all_item_input, self.temp_value)

        reg_loss = ((torch.sqrt((user_embedding ** 2).sum(1))).mean()+(torch.sqrt((all_item_embedding ** 2).sum(1))).mean()) / 2

        # Construct result: [users, warm_items, cold_items]
        # warm_items use ID embeddings, cold_items use feature-based embeddings
        # warm_items_id_emb = self.item_embedding[self.warm_items]
        # cold_items_feat_emb = feature[self.cold_items]
        # self.result = torch.cat((self.user_embedding, warm_items_id_emb, cold_items_feat_emb), dim=0)
        self.item_embedding_result[self.warm_items] = self.item_embedding[self.warm_items].detach().clone()
        self.item_embedding_result[self.cold_items] = feature[self.cold_items].detach().clone()
        
        return self.contrastive_loss_1 * self.lr_lambda + (self.contrastive_loss_2) * (1 - self.lr_lambda), reg_loss
    
    
    def get_user_item_embedding(self):
        feature = self.encoder()
        self.item_embedding_result[self.warm_items] = self.item_embedding[self.warm_items].detach().clone()
        self.item_embedding_result[self.cold_items] = feature[self.cold_items].detach().clone()
        return self.user_embedding, self.item_embedding_result


    def get_user_cold_item_embedding(self):
        feature = self.encoder()
        self.item_embedding_result[self.cold_items] = feature[self.cold_items].detach().clone()
        return self.user_embedding, self.item_embedding_result[self.cold_items]


    def get_user_warm_item_embedding(self):
        self.item_embedding_result[self.warm_items] = self.item_embedding[self.warm_items].detach().clone()
        return self.user_embedding, self.item_embedding_result[self.eval_warm_items]


    def loss(self, user_tensor, item_tensor):
        contrastive_loss, reg_loss = self.forward(user_tensor, item_tensor)
        reg_loss = self.reg_weight * reg_loss
        return reg_loss + contrastive_loss, self.contrastive_loss_2 + reg_loss, reg_loss
    
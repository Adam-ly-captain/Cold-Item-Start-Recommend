from .base import ColdItemStartModel

import torch
import torch.nn as nn
from torch.nn import Parameter
import torch.nn.functional as F


class CCFCRec(ColdItemStartModel):
    def __init__(self, 
                model_name="ccfcrec",
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(CCFCRec, self).__init__(model_name, dataset_config, model_config, **kwargs)
        
        self.tau = self.model_config.get("tau", 0.1)
        self.lambda1 = self.model_config.get("lambda1", 0.5)
        self.attr_present_dim = self.model_config.get("attr_present_dim", 128)
        self.num_user = self.dataset_config.get('all_num_users')
        self.num_item = self.dataset_config.get('all_num_items')
        
        # 参数初始化
        # self.__init_param__()

    # def __init_param__(self):
    #     nn.init.xavier_normal_(self.attr_W1)
    #     nn.init.xavier_normal_(self.attr_W2)
    #     nn.init.xavier_normal_(self.image_projection)
    #     # 生成层初始化
    #     # user, item嵌入层的初始化, 没有预训练的情况下就初始化
    #     if self.args.pretrain is False:
    #         nn.init.xavier_normal_(self.user_embedding)
    #         nn.init.xavier_normal_(self.item_embedding)
    #     nn.init.xavier_normal_(self.gen_layer1.weight)
    #     nn.init.xavier_normal_(self.gen_layer2.weight)
    
    def _build(self):
        self.attr_matrix = nn.Linear(self.side_info_dim, self.attr_present_dim, bias=False)
        # self.attr_matrix = nn.Parameter(torch.FloatTensor(self.all_items_feature.size(1), self.attr_present_dim))
        # 定义属性attribute注意力层
        self.attr_W1 = nn.Parameter(torch.FloatTensor(self.attr_present_dim, self.attr_present_dim))
        self.attr_b1 = nn.Parameter(torch.FloatTensor(self.attr_present_dim))
        # 控制整个模型的激活函数
        self.h = nn.LeakyReLU()
        # self.h = nn.ReLU()
        self.attr_W2 = nn.Parameter(torch.FloatTensor(self.attr_present_dim, 1))
        self.softmax = nn.Softmax(dim=0)
        # 图像的映射矩阵
        # self.image_projection = nn.Parameter(torch.FloatTensor(4096, args.implicit_dim))
        self.sigmoid = nn.Sigmoid()
        # user和item的嵌入层，可用预训练的进行初始化
        # if args.pretrain is True:
        #     if args.pretrain_update is True:
        #         self.user_embedding = nn.Parameter(torch.load('user_emb.pt'), requires_grad=True)
        #         self.item_embedding = nn.Parameter(torch.load('item_emb.pt'), requires_grad=True)
        #     else:
        #         self.user_embedding = nn.Parameter(torch.load('user_emb.pt'), requires_grad=False)
        #         self.item_embedding = nn.Parameter(torch.load('item_emb.pt'), requires_grad=False)
        # else:
            # self.user_embedding = nn.Parameter(torch.FloatTensor(self.num_user, self.model_config.get("implicit_dim")))
            # self.item_embedding = nn.Parameter(torch.FloatTensor(self.num_item, self.model_config.get("implicit_dim")))
        self.user_embedding = nn.Parameter(nn.init.xavier_normal_(torch.rand((self.num_user, self.model_config.get("implicit_dim")))))
        self.item_embedding = nn.Parameter(nn.init.xavier_normal_(torch.rand((self.num_item, self.model_config.get("implicit_dim")))))
        # 定义生成层，将(q_v_a, u)的信息，共同生成 q_v_c， 生成包含协同信息的item嵌入
        self.gen_layer1 = nn.Linear(self.attr_present_dim, self.model_config.get("cat_implicit_dim"))
        self.gen_layer2 = nn.Linear(self.attr_present_dim, self.attr_present_dim)

    def get_user_item_embedding(self):
        return self.user_embedding, self.item_embedding
    
    def get_user_cold_item_embedding(self):
        cold_items_emb = self.forward(self.cold_items)
        return self.user_embedding, cold_items_emb
    
    def get_user_warm_item_embedding(self):
        warm_items_emb = self.item_embedding[self.eval_warm_items]
        return self.user_embedding, warm_items_emb

    def forward(self, pos_items):
        # generate cold item embedding
        item_content = self.all_feature[pos_items]
        z_v = self.attr_matrix(item_content)
        # attr_tmp1 = self.h(torch.matmul(attr_present, self.attr_W1.T) + self.attr_b1)
        # attr_attention_b = self.softmax(torch.matmul(attr_tmp1, self.attr_W2))
        # z_v = torch.matmul(attr_attention_b, attr_present).squeeze()  # z_v是属性经过注意力加权融合后的向量
        # p_v = torch.matmul(image_feature, self.image_projection)  # item的图像嵌入向量
        # q_v_a = torch.cat((z_v, p_v), dim=1)
        q_v_c = self.gen_layer2(self.h(self.gen_layer1(z_v)))
        return q_v_c
    
    def loss(self, users, pos_items, pos_items_list, neg_items, neg_users, self_neg_items):
        q_v_c = self.forward(pos_items)
        q_v_c_unsqueeze = q_v_c.unsqueeze(dim=1)
        # 计算对比损失
        positive_item_emb = self.item_embedding[pos_items_list]
        pos_contrast_mul = torch.sum(torch.mul(q_v_c_unsqueeze, positive_item_emb), dim=2) / (
                self.tau * torch.norm(q_v_c_unsqueeze, dim=2) * torch.norm(positive_item_emb, dim=2))
        pos_contrast_exp = torch.exp(pos_contrast_mul)  # shape = 1024*10
        # 计算负例
        neg_item_emb = self.item_embedding[neg_items]
        q_v_c_un2squeeze = q_v_c_unsqueeze.unsqueeze(dim=1)
        neg_contrast_mul = torch.sum(torch.mul(q_v_c_un2squeeze, neg_item_emb), dim=3) / (
                self.tau * torch.norm(q_v_c_un2squeeze, dim=3) * torch.norm(neg_item_emb, dim=3))
        neg_contrast_exp = torch.exp(neg_contrast_mul)
        neg_contrast_sum = torch.sum(neg_contrast_exp, dim=2)  # shape = [1024, 10]
        contrast_val = -torch.log(pos_contrast_exp / (pos_contrast_exp + neg_contrast_sum))  # shape = [1024*10]
        contrast_examples_num = contrast_val.shape[0] * contrast_val.shape[1]
        contrast_sum = torch.sum(torch.sum(contrast_val, dim=1), dim=0) / contrast_val.shape[1]  # 同一个batch求mean
        # self contrast
        self_neg_item_emb = self.item_embedding[self_neg_items]
        self_neg_contrast_mul = torch.sum(torch.mul(q_v_c_unsqueeze, self_neg_item_emb), dim=2)/(
            self.tau * torch.norm(q_v_c_unsqueeze, dim=2) * torch.norm(self_neg_item_emb, dim=2))
        self_neg_contrast_sum = torch.sum(torch.exp(self_neg_contrast_mul), dim=1)
        item_emb = self.item_embedding[pos_items]
        self_pos_contrast_mul = torch.sum(torch.mul(q_v_c, item_emb), dim=1) / (
                self.tau * torch.norm(q_v_c, dim=1) * torch.norm(item_emb, dim=1))
        self_pos_contrast_exp = torch.exp(self_pos_contrast_mul)  # shape = 1024*1
        self_contrast_val = -torch.log(self_pos_contrast_exp/(self_pos_contrast_exp+self_neg_contrast_sum))
        self_contrast_sum = torch.sum(self_contrast_val)
        # L_rank z_v & u
        user_emb = self.user_embedding[users]
        item_emb = self.item_embedding[pos_items]
        neg_user_emb = self.user_embedding[neg_users]
        logsigmoid = torch.nn.LogSigmoid()
        y_uv = torch.mul(item_emb, user_emb).sum(dim=1)
        y_kv = torch.mul(item_emb, neg_user_emb).sum(dim=1)
        y_ukv = -logsigmoid(y_uv - y_kv).sum()
        # L_rank q_v & u
        y_uv2 = torch.mul(q_v_c, user_emb).sum(dim=1)
        y_kv2 = torch.mul(q_v_c, neg_user_emb).sum(dim=1)
        y_ukv2 = -logsigmoid(y_uv2 - y_kv2).sum()
        
        contrast_loss = self.lambda1 * (contrast_sum + self_contrast_sum)
        bpr_loss = (1 - self.lambda1) * (y_ukv + y_ukv2)
        total_loss = contrast_loss + bpr_loss

        return total_loss, contrast_loss, bpr_loss
        
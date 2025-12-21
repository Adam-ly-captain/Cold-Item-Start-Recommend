from .base import CollaborativeFilteringModel
from utils.criterion import bpr_criterion, l2_reg_norm

import torch.nn as nn


class BPRMF(CollaborativeFilteringModel):
    def __init__(self, 
                model_name="bprmf",
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(BPRMF, self).__init__(model_name, dataset_config, model_config, **kwargs)
    # def __init__(self, n_user, n_item, args):
        # super(BPRMF, self).__init__()
        self.cold_item_ids = None
        self.warm_item_ids = None
        self.reg = float(self.model_config.get("reg_rate", 1e-3))
        self.n_user = self.dataset_config.get('all_num_users')
        self.n_item = self.dataset_config.get('all_num_items')
        self.embedding_size = self.model_config.get("latent_dim_rec")
        self.user_embedding = nn.Embedding(self.n_user, self.embedding_size)
        self.item_embedding = nn.Embedding(self.n_item, self.embedding_size)
        #self.content_maper = content_mapping(300, 150, 200)
        #self.user_weight = deepcopy(self.user_embedding.weight)
        #self.item_weight = deepcopy(self.item_embedding.weight)
        # self.apply(utils.xavier_normal_initialization)


    def get_user_embedding(self, users):
        r""" Get a batch of user embedding tensor according to input user's id.

        Args:
            user (torch.LongTensor): The input tensor that contains user's id, shape: [batch_size, ]

        Returns:
            torch.FloatTensor: The embedding tensor of a batch of user, shape: [batch_size, embedding_size]
        """
        return self.user_embedding(users)

    def get_item_embedding(self, items):
        r""" Get a batch of item embedding tensor according to input item's id.

        Args:
            item (torch.LongTensor): The input tensor that contains item's id, shape: [batch_size, ]

        Returns:
            torch.FloatTensor: The embedding tensor of a batch of item, shape: [batch_size, embedding_size]
        """
        return self.item_embedding(items)
    
    def get_user_item_embedding(self):
        return self.user_embedding.weight, self.item_embedding.weight

    def forward(self, users, items):
        user_e = self.get_user_embedding(users)
        item_e = self.get_item_embedding(items)
        return user_e, item_e

    def bpr_loss(self, users, pos_items, neg_items):
        user_e, pos_e = self.forward(users, pos_items)
        neg_e = self.get_item_embedding(neg_items)
        
        bpr_loss = bpr_criterion(user_e, pos_e, neg_e)
        reg_loss = l2_reg_norm(self.reg, user_e, pos_e, neg_e)
        return bpr_loss, reg_loss

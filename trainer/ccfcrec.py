from .base import SelfContrastWarnColdEndToEndTrainer
import torch


class CCFCRecTrainer(SelfContrastWarnColdEndToEndTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(CCFCRecTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
    def get_pretrained_users_and_items_embedding(self):    
        # get all users embedding and items embedding to fully rank
        all_user_emb, all_items_emb = self.rec_model.get_user_item_embedding()
        return all_user_emb, all_items_emb
    
    def get_pretrained_users_and_cold_items_embedding(self):    
        # get all users embedding and items embedding to fully rank
        all_user_emb, cold_items_emb = self.rec_model.get_user_cold_item_embedding()
        return all_user_emb, cold_items_emb
    
    def get_pretrained_users_and_warm_items_embedding(self):
        """
        return: all_users_emb, all_warm_items_emb
        """
        all_user_emb, warm_items_emb = self.rec_model.get_user_warm_item_embedding()
        return all_user_emb, warm_items_emb

    def loss(self, users, pos_items, pos_items_list, neg_items, neg_users, self_neg_items):
        total_loss, contrast_loss, bpr_loss = self.rec_model.loss(users, pos_items, pos_items_list, neg_items, neg_users, self_neg_items)
        return {
            'loss': total_loss,
            'contrast_loss': contrast_loss,
            'bpr_loss': bpr_loss
        }

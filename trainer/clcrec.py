from .base import WarmColdEndToEndTrainer
import torch


class CLCRecTrainer(WarmColdEndToEndTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(CLCRecTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.rec_model.init_cold_items_feature(train_loader.dataset)
        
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


    def loss(self, users, pos_items, neg_items):
        if len(neg_items.shape) == 1:
            neg_items = neg_items.unsqueeze(1)
        item_tensor = torch.cat([pos_items.unsqueeze(1), neg_items], dim=1).to(self.device)
        loss, model_loss, reg_loss = self.rec_model.loss(users, item_tensor)
        return {
            'loss': loss,
            'model_loss': model_loss,
            'reg_loss': reg_loss
        }

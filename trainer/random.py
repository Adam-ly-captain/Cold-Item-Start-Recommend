from .base import WarmColdEndToEndBackboneForColdItemStartTrainer

import torch


class RandomEndToEndTrainer(WarmColdEndToEndBackboneForColdItemStartTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(RandomEndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
    def optimizer_zero_grad(self):
        pass

    def loss_backward(self, batch):
        self.epoch_loss['loss'] = 0.0
    
    def optimizer_step(self):
        pass
    
    def get_pretrained_users_and_items_embedding(self):
        all_item_emb = self.all_items_emb.clone()
        _, rec_cold_items_emb = self.get_pretrained_users_and_cold_items_embedding()  # to update cold items embedding
        all_item_emb[self.cold_item_list] = rec_cold_items_emb
        return self.all_users_emb, all_item_emb
        
    def get_pretrained_users_and_warm_items_embedding(self):
        # get warm item embedding
        warm_item_emb = self.all_items_emb[self.warm_item_list]
        return self.all_users_emb, warm_item_emb
    
    def get_pretrained_users_and_cold_items_embedding(self):    
        # get all cold items embedding
        cold_items_emb = self.all_items_emb[self.cold_item_list]
        return self.all_users_emb, cold_items_emb

    def loss(self, warm_item_emb, side_info):
        return self.cold_rec_model(warm_item_emb, side_info)

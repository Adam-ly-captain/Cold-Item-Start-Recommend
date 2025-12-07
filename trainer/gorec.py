from .base import ColdItemStartTrainer


class GoRecTrainer(ColdItemStartTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GoRecTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
    def get_pretrained_users_and_cold_items_embedding(self):
        all_users_emb = self.train_loader.dataset.all_user_embedding
        all_items_emb = self.train_loader.dataset.all_item_embedding
        return all_users_emb, all_items_emb
        
    def loss(self, warm_items, side_info):
        neg_items = neg_items.reshape(-1)
        loss, reg_loss = self.cold_rec_model(warm_items, side_info)
        reg_loss = reg_loss * self.l2_lambda
        loss = loss + reg_loss
        
        return loss

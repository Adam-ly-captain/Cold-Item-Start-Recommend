from .base import CollaborativeFilteringTrainer


class LightGCNTrainer(CollaborativeFilteringTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(LightGCNTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.l2_lambda = self.model_config.get("l2_lambda", 0.0001)
        self.cf_model.set_graph(self.train_loader.dataset)
        
    def get_pretrained_users_and_items_embedding(self):
        users_emb, items_emb = self.cf_model.get_user_and_item_embedding()
        return users_emb, items_emb
        
    def loss(self, users, pos_items, neg_items):
        neg_items = neg_items.reshape(-1)
        loss, reg_loss = self.cf_model.bpr_loss(users, pos_items, neg_items)
        reg_loss = reg_loss * self.l2_lambda
        loss = loss + reg_loss
        
        return loss

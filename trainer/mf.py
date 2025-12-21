from .base import CollaborativeFilteringTrainer


class BPRMFTrainer(CollaborativeFilteringTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(BPRMFTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
    def get_pretrained_users_and_items_embedding(self):
        users_emb, items_emb = self.cf_model.get_user_item_embedding()
        return users_emb, items_emb
        
    def loss(self, users, pos_items, neg_items):
        neg_items = neg_items.reshape(-1)  # flatten
        bpr_loss, reg_loss = self.cf_model.bpr_loss(users, pos_items, neg_items)
        
        return {
            "loss": bpr_loss + reg_loss,
            "bpr_loss": bpr_loss,
            "reg_loss": reg_loss
        }

from .base import CollaborativeFilteringTrainer


class SimGCLTrainer(CollaborativeFilteringTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(SimGCLTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.l2_lambda = self.model_config.get("l2_lambda", 0.0001)
        self.cf_model.set_graph(self.train_loader.dataset)
        
    def get_pretrained_users_and_items_embedding(self):
        users_emb, items_emb = self.cf_model()
        return users_emb, items_emb
        
    def loss(self, users, pos_items, neg_items):
        neg_items = neg_items.reshape(-1)
        loss, rec_loss, cl_loss = self.cf_model.bpr_loss(users, pos_items, neg_items)
        
        return {
            "loss": loss,
            "rec_loss": rec_loss,
            # "reg_loss": reg_loss,
            "cl_loss": cl_loss
        }

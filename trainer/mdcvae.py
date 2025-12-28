from .base import WarmColdEndToEndTrainer, WarmColdEndToEndBackboneTrainer


class MDCVAETrainer(WarmColdEndToEndTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(MDCVAETrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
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
        total_loss, sim_cl_loss, self_pos_cl_loss, self_neg_cl_loss = self.rec_model.loss(users, pos_items, neg_items)
        return {
            'loss': total_loss,
            'sim_cl_loss': sim_cl_loss,
            'self_pos_cl_loss': self_pos_cl_loss,
            'self_neg_cl_loss': self_neg_cl_loss
        }


class MDCVAEv2EndToEndTrainer(WarmColdEndToEndBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(MDCVAEv2EndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
    
    def get_pretrained_users_and_items_embedding(self):
        """
        Get user and all item embeddings for evaluation
        Returns:
            user_emb: [num_users, emb_dim]
            item_emb: [num_items, emb_dim]
        """
        return self.cold_rec_model.get_user_item_embedding()
    
    def get_pretrained_users_and_warm_items_embedding(self):
        return self.all_users_emb, self.all_items_emb[self.warm_item_list]
    
    def get_pretrained_users_and_cold_items_embedding(self):
        """
        Get user and cold item embeddings for evaluation
        Returns:
            user_emb: [num_users, emb_dim]
            cold_item_emb: [num_cold_items, emb_dim]
        """
        return self.cold_rec_model.get_user_cold_item_embedding()
    
    def loss(self, users, pos_items, neg_items):
        """
        Compute training loss
        Args:
            users: [batch_size] - user IDs
            pos_items: [batch_size] - positive item IDs
            neg_items: [batch_size, num_neg] or [batch_size] - negative item IDs
        Returns:
            dict with loss components
        """
        if len(neg_items.shape) == 1:
            neg_items = neg_items.unsqueeze(1)
        loss, rec_loss, kl_loss, ss_loss = self.cold_rec_model(users, pos_items, neg_items)

        return {
            'loss': loss,
            'rec_loss': rec_loss,
            'kl_loss': kl_loss,
            'ss_loss': ss_loss
        }

from .base import WarmColdEndToEndBackboneTrainer, WarmColdEndToEndBackboneForColdItemStartTrainer


class ResDDIMEndToEndTrainer(WarmColdEndToEndBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ResDDIMEndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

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
        loss_dict = self.cold_rec_model.loss(users, pos_items, neg_items)

        return loss_dict


class RedisualRefinerEndToEndTrainer(WarmColdEndToEndBackboneForColdItemStartTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(RedisualRefinerEndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

        # 是否每个 epoch 重新生成 diffusion embedding（避免过拟合）
        self.refresh_embedding_per_epoch = self.model_config.get("refresh_embedding_per_epoch", False)
        # 可选：早停的 epoch 数（如果效果开始下降）
        self.early_stop_patience = self.model_config.get("early_stop_patience", 5)
        self._best_metric = None
        self._patience_counter = 0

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

    def on_epoch_start(self, epoch):
        """每个 epoch 开始时的钩子函数"""
        super().on_epoch_start(epoch) if hasattr(super(), 'on_epoch_start') else None

        # 可选：每 N 个 epoch 刷新一次 diffusion embedding
        if self.refresh_embedding_per_epoch and epoch > 0:
            self.log(f"Refreshing diffusion embeddings at epoch {epoch}")
            self.cold_rec_model.reset_ddim_embedding()

    def train_epoch(self, batch):
        cold_items, side_info = batch
        side_info = self.cold_rec_model.convert_items_side_info_to_embedding(side_info)
        cold_items, side_info = cold_items.to(self.device), side_info.to(self.device)
        rec_loss = self.loss(cold_items, side_info)
        return rec_loss

    def loss(self, cold_items, side_info):
        loss_dict = self.cold_rec_model.loss(cold_items, side_info)
        return loss_dict

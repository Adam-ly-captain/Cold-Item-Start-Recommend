from .base import ColdItemStartBackboneBPRTrainer, WarmColdEndToEndBackboneTrainer
import torch


class ALDITrainer(ColdItemStartBackboneBPRTrainer):
    """
    Trainer for ALDI model
    ALDI uses CF backbone embeddings as teacher to train student networks
    """
    
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ALDITrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        # Get item frequency if using TWS (Tanh Weighted Sampling)
        self.use_tws = self.model_config.get('tws', False)
        if self.use_tws:
            self._build_item_frequency()
    
    def _build_item_frequency(self):
        """
        Build item frequency dictionary for TWS
        Frequency is normalized by total interactions
        """
        from collections import Counter
        
        # Count item frequencies from training data
        item_counter = Counter()
        train_user_pos = self.train_loader.dataset.train_user_pos
        
        for user_id in train_user_pos:
            items = train_user_pos[user_id]
            item_counter.update(items)
        
        # Normalize frequencies
        total_interactions = sum(item_counter.values())
        self.item_freq = {}
        for item_id, count in item_counter.items():
            self.item_freq[item_id] = count / total_interactions
        
        # For items not in training set, assign minimum frequency
        min_freq = min(self.item_freq.values()) if self.item_freq else 0.0
        self.default_freq = min_freq
        
        self.log(f"Built item frequency distribution: {len(self.item_freq)} items, "
                f"min_freq={min_freq:.6f}, max_freq={max(self.item_freq.values()):.6f}", mode='train')
    
    def get_item_frequency(self, item_ids):
        """
        Get frequency for given item IDs
        Args:
            item_ids: tensor of shape [batch_size] or list
        Returns:
            frequencies: tensor of shape [batch_size]
        """
        if not self.use_tws:
            return None
        
        if isinstance(item_ids, torch.Tensor):
            item_ids = item_ids.cpu().numpy()
        
        freqs = [self.item_freq.get(int(item_id), self.default_freq) for item_id in item_ids]
        return torch.tensor(freqs, dtype=torch.float32, device=self.device)
    
    def get_pretrained_users_and_cold_items_embedding(self):
        """
        Get user and cold item embeddings for evaluation
        Returns:
            user_emb: [num_users, emb_dim]
            cold_item_emb: [num_cold_items, emb_dim]
        """
        # Get backbone embeddings
        backbone_user_emb = self.all_users_emb
        
        # Generate cold item embeddings using trained student network
        user_emb, cold_item_emb = self.cold_rec_model.get_user_cold_item_embedding(backbone_user_emb)
        
        return user_emb, cold_item_emb
    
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
        # Handle negative items shape
        if len(neg_items.shape) == 1:
            neg_items = neg_items.unsqueeze(1)
        
        batch_size = users.shape[0]
        
        # Get backbone embeddings for users
        user_emb = self.all_users_emb[users]  # [batch, emb_dim]
        
        # Get backbone embeddings for items (teacher)
        pos_true_item_emb = self.all_items_emb[pos_items]  # [batch, emb_dim]
        
        # For negative items, we only use the first negative sample
        # to match the original ALDI implementation (pos vs neg pair)
        neg_items_first = neg_items[:, 0]  # [batch]
        neg_true_item_emb = self.all_items_emb[neg_items_first]  # [batch, emb_dim]
        
        # Concatenate pos and neg items: [2*batch, emb_dim]
        true_item_emb = torch.cat([pos_true_item_emb, neg_true_item_emb], dim=0)
        
        # Get content features for items
        pos_item_content = self.train_loader.dataset.get_items_feature_tensor(pos_items.cpu().numpy())  # [batch, content_dim]
        pos_item_content = self.cold_rec_model.convert_items_side_info_to_embedding(pos_item_content)
        neg_item_content = self.train_loader.dataset.get_items_feature_tensor(neg_items_first.cpu().numpy())  # [batch, content_dim]
        neg_item_content = self.cold_rec_model.convert_items_side_info_to_embedding(neg_item_content)
        
        # Concatenate: [2*batch, content_dim]
        item_content = torch.cat([pos_item_content, neg_item_content], dim=0).to(self.device)
        
        # Get item frequencies if using TWS
        if self.use_tws:
            pos_freq = self.get_item_frequency(pos_items)
            neg_freq = self.get_item_frequency(neg_items_first)
            item_freq = torch.cat([pos_freq, neg_freq], dim=0)  # [2*batch]
        else:
            item_freq = None
        
        # Forward pass
        loss_dict = self.cold_rec_model(
            user_emb=user_emb,
            item_content=item_content,
            true_item_emb=true_item_emb,
            item_freq=item_freq
        )
        
        return loss_dict


class ALDIEndToEndTrainer(WarmColdEndToEndBackboneTrainer, ALDITrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ALDIEndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
    
    def get_pretrained_users_and_items_embedding(self):
        """
        Get user and all item embeddings for evaluation
        Returns:
            user_emb: [num_users, emb_dim]
            item_emb: [num_items, emb_dim]
        """
        # Get backbone embeddings
        backbone_user_emb = self.all_users_emb
        backbone_item_emb = self.all_items_emb
        
        # Get mapped user embeddings and hybrid item embeddings
        user_emb, item_emb = self.cold_rec_model.get_user_item_embedding(
            backbone_user_emb, 
            backbone_item_emb
        )
        
        return user_emb, item_emb
    
    def get_pretrained_users_and_warm_items_embedding(self):
        """
        Get user and warm item embeddings for evaluation
        Returns:
            user_emb: [num_users, emb_dim]
            warm_item_emb: [num_warm_items, emb_dim]
        """
        # Get backbone embeddings
        backbone_user_emb = self.all_users_emb
        backbone_item_emb = self.all_items_emb
        
        # Get mapped user embeddings and warm item embeddings
        # user_emb, warm_item_emb = self.cold_rec_model.get_user_warm_item_embedding(
        #     backbone_user_emb,
        #     backbone_item_emb
        # )
        
        return backbone_user_emb, self.all_items_emb[self.warm_item_list]
    
    def get_pretrained_users_and_cold_items_embedding(self):
        """
        Get user and cold item embeddings for evaluation
        Returns:
            user_emb: [num_users, emb_dim]
            cold_item_emb: [num_cold_items, emb_dim]
        """
        # Get backbone embeddings
        backbone_user_emb = self.all_users_emb
        
        # Generate cold item embeddings using trained student network
        user_emb, cold_item_emb = self.cold_rec_model.get_user_cold_item_embedding(backbone_user_emb)
        
        return user_emb, cold_item_emb
    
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
        # Handle negative items shape
        if len(neg_items.shape) == 1:
            neg_items = neg_items.unsqueeze(1)
        
        batch_size = users.shape[0]
        
        # Get backbone embeddings for users
        user_emb = self.all_users_emb[users]  # [batch, emb_dim]
        
        # Get backbone embeddings for items (teacher)
        pos_true_item_emb = self.all_items_emb[pos_items]  # [batch, emb_dim]
        
        # For negative items, we only use the first negative sample
        # to match the original ALDI implementation (pos vs neg pair)
        neg_items_first = neg_items[:, 0]  # [batch]
        neg_true_item_emb = self.all_items_emb[neg_items_first]  # [batch, emb_dim]
        
        # Concatenate pos and neg items: [2*batch, emb_dim]
        true_item_emb = torch.cat([pos_true_item_emb, neg_true_item_emb], dim=0)
        
        # Get content features for items
        pos_item_content = self.train_loader.dataset.get_items_feature_tensor(pos_items.cpu().numpy())  # [batch, content_dim]
        pos_item_content = self.cold_rec_model.convert_items_side_info_to_embedding(pos_item_content)
        neg_item_content = self.train_loader.dataset.get_items_feature_tensor(neg_items_first.cpu().numpy())  # [batch, content_dim]
        neg_item_content = self.cold_rec_model.convert_items_side_info_to_embedding(neg_item_content)
        
        # Concatenate: [2*batch, content_dim]
        item_content = torch.cat([pos_item_content, neg_item_content], dim=0).to(self.device)
        
        # Get item frequencies if using TWS
        if self.use_tws:
            pos_freq = self.get_item_frequency(pos_items)
            neg_freq = self.get_item_frequency(neg_items_first)
            item_freq = torch.cat([pos_freq, neg_freq], dim=0)  # [2*batch]
        else:
            item_freq = None
        
        # Forward pass
        loss_dict = self.cold_rec_model(
            user_emb=user_emb,
            item_content=item_content,
            true_item_emb=true_item_emb,
            item_freq=item_freq
        )
        
        return loss_dict

from .base import ColdItemStartModel

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBatchFCTanh(nn.Module):
    """
    Dense layer with batch normalization and tanh activation
    """
    def __init__(self, in_features, out_features, do_norm=False):
        super(DenseBatchFCTanh, self).__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.do_norm = do_norm
        if do_norm:
            self.bn = nn.BatchNorm1d(out_features, momentum=0.01, eps=0.001)
    
    def forward(self, x):
        out = self.fc(x)
        if self.do_norm:
            out = self.bn(out)
        return torch.tanh(out)


class ALDI(ColdItemStartModel):
    """
    ALDI: Adversarial Learning for Knowledge Distillation in Cold-start Recommendation
    
    PyTorch implementation converted from TensorFlow version
    Uses CF backbone embeddings as teacher to train student networks
    """
    
    def __init__(self, 
                 model_name="aldi",
                 dataset_config=None,
                 model_config=None, 
                 **kwargs):
        super(ALDI, self).__init__(model_name, dataset_config, model_config, **kwargs)
        
        # Model hyperparameters
        self.emb_dim = self.model_config.get('backbone_emb_dim', 64)
        self.content_dim = self.side_info_dim
        self.transformed_layers = self.model_config.get('hidden_dims', [200, 64])
        
        # Loss weights
        self.alpha = self.model_config.get('alpha', 1.0)  # supervised loss weight
        self.beta = self.model_config.get('beta', 1.0)    # ranking distillation weight
        self.gamma = self.model_config.get('gamma', 1.0)  # embedding distillation weight
        
        # Frequency weighting parameters (TWS - Tanh Weighted Sampling)
        self.tws = self.model_config.get('tws', False)
        self.freq_coef_a = self.model_config.get('freq_coef_a', 1.0)
        self.freq_coef_M = self.model_config.get('freq_coef_M', 1.0)
        
        self.build()
    
    def build(self):
        """
        Build student networks:
        - f_I: Item content encoder (transforms content features to embedding space)
        - f_U: User embedding mapper (maps teacher user embeddings)
        """
        # Item content encoder layers
        self.item_layers = nn.ModuleList()
        in_dim = self.content_dim
        for i, hidden_dim in enumerate(self.transformed_layers[:-1]):
            self.item_layers.append(DenseBatchFCTanh(in_dim, hidden_dim, do_norm=True))
            in_dim = hidden_dim
        # Final layer without batch norm
        self.item_output = nn.Linear(in_dim, self.transformed_layers[-1])
        
        # User embedding mapper layers
        self.user_layers = nn.ModuleList()
        in_dim = self.emb_dim
        for i, hidden_dim in enumerate(self.transformed_layers[:-1]):
            self.user_layers.append(DenseBatchFCTanh(in_dim, hidden_dim, do_norm=True))
            in_dim = hidden_dim
        # Final layer
        self.user_output = nn.Linear(in_dim, self.transformed_layers[-1])
        
        # Initialize weights
        # self._init_weights()
    
    # def _init_weights(self):
    #     """Initialize weights with truncated normal distribution"""
    #     for m in self.modules():
    #         if isinstance(m, nn.Linear):
    #             nn.init.trunc_normal_(m.weight, std=0.01)
    #             if m.bias is not None:
    #                 nn.init.zeros_(m.bias)
    
    def encode_item(self, item_content):
        """
        Encode item content features to embedding space
        Args:
            item_content: [batch_size, content_dim]
        Returns:
            gen_item_emb: [batch_size, emb_dim]
        """
        x = item_content
        for layer in self.item_layers:
            x = layer(x)
        gen_item_emb = self.item_output(x)
        return gen_item_emb
    
    def map_user(self, true_user_emb):
        """
        Map teacher user embeddings to student space
        Args:
            true_user_emb: [batch_size, emb_dim] - from backbone CF model
        Returns:
            map_user_emb: [batch_size, emb_dim]
        """
        x = true_user_emb
        for layer in self.user_layers:
            x = layer(x)
        map_user_emb = self.user_output(x)
        return map_user_emb
    
    def compute_frequency_weight(self, item_freq):
        """
        Compute frequency-based sample weights using tanh
        Args:
            item_freq: [batch_size] - item frequency
        Returns:
            item_weight: [batch_size]
        """
        if self.tws:
            weight = torch.tanh(self.freq_coef_a * item_freq)
            weight = torch.clamp(weight, 0, torch.tanh(torch.tensor(self.freq_coef_M)))
            return weight
        else:
            return torch.ones_like(item_freq)
    
    def forward(self, user_emb, item_content, true_item_emb, item_freq=None):
        """
        Forward pass for training
        Args:
            user_emb: [batch_size, emb_dim] - teacher user embeddings from backbone
            item_content: [2*batch_size, content_dim] - content features [pos, neg]
            true_item_emb: [2*batch_size, emb_dim] - teacher item embeddings [pos, neg]
            item_freq: [2*batch_size] - item frequency (optional)
        Returns:
            Dictionary with losses
        """
        batch_size = user_emb.shape[0]
        
        # Generate item embeddings from content
        gen_item_emb = self.encode_item(item_content)  # [2*batch, emb_dim]
        
        # Map user embeddings
        map_user_emb = self.map_user(user_emb)  # [batch, emb_dim]
        
        # Split positive and negative items
        pos_gen_item_emb = gen_item_emb[:batch_size]  # [batch, emb_dim]
        neg_gen_item_emb = gen_item_emb[batch_size:]  # [batch, emb_dim]
        
        pos_true_item_emb = true_item_emb[:batch_size]  # [batch, emb_dim]
        neg_true_item_emb = true_item_emb[batch_size:]  # [batch, emb_dim]
        
        # Compute frequency weights
        if item_freq is not None:
            item_weight = self.compute_frequency_weight(item_freq)
            pos_weight = item_weight[:batch_size]
            neg_weight = item_weight[batch_size:]
        else:
            pos_weight = torch.ones(batch_size, device=self.device)
            neg_weight = torch.ones(batch_size, device=self.device)
        
        # ========== Loss 1: Supervised BPR Loss ==========
        # Student ranking: map_user_emb × gen_item_emb
        student_pos_logit = torch.sum(map_user_emb * pos_gen_item_emb, dim=1)  # [batch]
        student_neg_logit = torch.sum(map_user_emb * neg_gen_item_emb, dim=1)  # [batch]
        student_rank_distance = student_pos_logit - student_neg_logit  # [batch]
        
        # BPR loss with sigmoid
        supervised_loss = F.binary_cross_entropy_with_logits(
            student_rank_distance, 
            torch.ones_like(student_rank_distance)
        )
        
        # ========== Loss 2: Ranking Distillation Loss ==========
        # Teacher ranking: true_user_emb × true_item_emb
        teacher_pos_logit = torch.sum(user_emb * pos_true_item_emb, dim=1)  # [batch]
        teacher_neg_logit = torch.sum(user_emb * neg_true_item_emb, dim=1)  # [batch]
        teacher_rank_distance = teacher_pos_logit - teacher_neg_logit  # [batch]
        
        # Distill ranking difference with frequency weighting
        rank_diff = torch.abs(student_rank_distance - teacher_rank_distance)  # [batch]
        if self.tws:
            # Weight by both pos and neg items
            combined_weight = (pos_weight + neg_weight) / 2.0
            rank_distill_loss = torch.mean(combined_weight * rank_diff)
        else:
            rank_distill_loss = torch.mean(rank_diff)
        
        # ========== Loss 3: Embedding Distillation Loss ==========
        # Distill embeddings directly
        pos_emb_diff = F.mse_loss(pos_gen_item_emb, pos_true_item_emb, reduction='none').sum(dim=1)  # [batch]
        neg_emb_diff = F.mse_loss(neg_gen_item_emb, neg_true_item_emb, reduction='none').sum(dim=1)  # [batch]
        
        if self.tws:
            emb_distill_loss = torch.mean(pos_weight * pos_emb_diff + neg_weight * neg_emb_diff)
        else:
            emb_distill_loss = torch.mean(pos_emb_diff + neg_emb_diff)
        
        # ========== Total Loss ==========
        total_loss = (self.alpha * supervised_loss + 
                     self.beta * rank_distill_loss + 
                     self.gamma * emb_distill_loss)
        
        return {
            'loss': total_loss,
            'supervised_loss': supervised_loss,
            'rank_distill_loss': rank_distill_loss,
            'emb_distill_loss': emb_distill_loss
        }
    
    def predict_cold_item_embedding(self, item_content):
        """
        Generate embeddings for cold items during inference
        Args:
            item_content: [num_items, content_dim]
        Returns:
            item_emb: [num_items, emb_dim]
        """
        self.eval()
        with torch.no_grad():
            item_emb = self.encode_item(item_content)
        return item_emb
    
    def init_cold_items_feature(self, dataset):
        """Initialize cold items features from dataset"""
        self.all_items_feature = dataset.get_all_items_feature_tensor().to(self.device)
        self.cold_items = dataset.cold_item_list
        self.warm_items = dataset.train_item_list
        self.eval_warm_items = dataset.warm_item_list
    
    def get_user_item_embedding(self, backbone_user_emb, backbone_item_emb):
        """
        Get all user and item embeddings for ranking
        For warm items: use backbone embeddings
        For cold items: generate from content using trained encoder
        
        Args:
            backbone_user_emb: [num_users, emb_dim] - from CF backbone
            backbone_item_emb: [num_items, emb_dim] - from CF backbone
        Returns:
            user_emb: [num_users, emb_dim]
            item_emb: [num_items, emb_dim]
        """
        self.eval()
        with torch.no_grad():
            # Map user embeddings through student network
            mapped_user_emb = self.map_user(backbone_user_emb)
            
            # For items: warm uses backbone, cold uses content encoder
            item_emb = backbone_item_emb.clone()
            
            # Generate cold item embeddings from content
            cold_item_content = self.all_items_feature[self.cold_items]
            cold_item_emb = self.encode_item(cold_item_content)
            item_emb[self.cold_items] = cold_item_emb
            
        return mapped_user_emb, item_emb
    
    def get_user_cold_item_embedding(self, backbone_user_emb):
        """
        Get user embeddings and cold item embeddings only
        
        Args:
            backbone_user_emb: [num_users, emb_dim]
        Returns:
            user_emb: [num_users, emb_dim]
            cold_item_emb: [num_cold_items, emb_dim]
        """
        self.eval()
        with torch.no_grad():
            mapped_user_emb = self.map_user(backbone_user_emb)
            
            # Generate cold item embeddings
            cold_item_content = self.all_items_feature[self.cold_items]
            cold_item_emb = self.encode_item(cold_item_content)
            
        return mapped_user_emb, cold_item_emb
    
    def get_user_warm_item_embedding(self, backbone_user_emb, backbone_item_emb):
        """
        Get user embeddings and warm item embeddings
        
        Args:
            backbone_user_emb: [num_users, emb_dim]
            backbone_item_emb: [num_items, emb_dim]
        Returns:
            user_emb: [num_users, emb_dim]
            warm_item_emb: [num_warm_items, emb_dim]
        """
        self.eval()
        with torch.no_grad():
            mapped_user_emb = self.map_user(backbone_user_emb)
            
            # Warm items use backbone embeddings directly
            warm_item_emb = backbone_item_emb[self.eval_warm_items]
            
        return mapped_user_emb, warm_item_emb

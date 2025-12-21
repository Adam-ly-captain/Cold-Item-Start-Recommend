from .base import ColdItemStartModel
from utils.criterion import bpr_criterion, l2_reg_norm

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
            self.bn = nn.BatchNorm1d(out_features)
    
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
        self.alpha = float(self.model_config.get('alpha', 1.0))  # supervised loss weight
        self.beta  = float(self.model_config.get('beta', 1.0))    # ranking distillation weight
        self.gamma = float(self.model_config.get('gamma', 1.0))  # embedding distillation weight
        self.reg   = float(self.model_config.get('reg', 1e-4))      # L2 regularization weight
        
        # Frequency weighting parameters (TWS - Tanh Weighted Sampling)
        self.tws = self.model_config.get('tws', False)
        self.freq_coef_a = float(self.model_config.get('freq_coef_a', 1.0))
        self.freq_coef_M = float(self.model_config.get('freq_coef_M', 4.0))
        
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
        ALDI forward (faithful PyTorch reproduction of SIGIR'23 TF version)

        Args:
            user_emb:        [batch, emb_dim]        teacher user embedding
            item_content:    [2*batch, content_dim]  pos + neg item features
            true_item_emb:   [2*batch, emb_dim]      teacher item embedding
            item_freq:       [2*batch]               item frequency (optional)

        Returns:
            dict of losses
        """
        batch_size = user_emb.size(0)
        device = user_emb.device

        # ===============================
        # 1. Student networks f_I, f_U
        # ===============================
        gen_item_emb = self.encode_item(item_content)      # [2B, D]
        map_user_emb = self.map_user(user_emb)             # [B, D]

        # split pos / neg
        pos_gen_item_emb = gen_item_emb[:batch_size]       # [B, D]
        neg_gen_item_emb = gen_item_emb[batch_size:]       # [B, D]

        pos_true_item_emb = true_item_emb[:batch_size]     # [B, D]
        neg_true_item_emb = true_item_emb[batch_size:]     # [B, D]

        # # ===============================
        # # 2. Frequency weight (TWS)
        # # ===============================
        # if self.tws and item_freq is not None:
        #     # only POS item weight is used (same as TF)
        #     item_weight = torch.tanh(self.freq_coef_a * item_freq)
        #     item_weight = torch.clamp(item_weight, max=torch.tanh(
        #         torch.tensor(self.freq_coef_M, device=device)
        #     ))
        #     pos_weight = item_weight[:batch_size]           # [B]
        # else:
        #     pos_weight = torch.ones(batch_size, device=device)

        # # ===============================
        # # 3. Supervised BPR loss
        # # ===============================
        # student_pos_logit = torch.sum(map_user_emb * pos_gen_item_emb, dim=1)
        # student_neg_logit = torch.sum(map_user_emb * neg_gen_item_emb, dim=1)
        # student_rank_dist = student_pos_logit - student_neg_logit

        # supervised_loss = F.binary_cross_entropy_with_logits(
        #     student_rank_dist,
        #     torch.ones_like(student_rank_dist)
        # )

        # # ===============================
        # # 4. Ranking Distillation (soft BCE)
        # # ===============================
        # teacher_pos_logit = torch.sum(user_emb * pos_true_item_emb, dim=1)
        # teacher_neg_logit = torch.sum(user_emb * neg_true_item_emb, dim=1)
        # teacher_rank_dist = teacher_pos_logit - teacher_neg_logit

        # rank_distill_loss = F.binary_cross_entropy_with_logits(
        #     student_rank_dist,
        #     torch.sigmoid(teacher_rank_dist),
        #     reduction="none"
        # )

        # rank_distill_loss = torch.mean(pos_weight * rank_distill_loss)

        # # ===============================
        # # 5. Identification Distillation
        # # ===============================
        # # student
        # student_ii = torch.sum(pos_gen_item_emb * pos_gen_item_emb, dim=1)
        # student_ij = torch.mean(
        #     torch.matmul(pos_gen_item_emb, neg_gen_item_emb.T),
        #     dim=1
        # )
        # student_iden_dist = student_ii - student_ij

        # # teacher
        # teacher_ii = torch.sum(pos_true_item_emb * pos_true_item_emb, dim=1)
        # teacher_ij = torch.mean(
        #     torch.matmul(pos_true_item_emb, neg_true_item_emb.T),
        #     dim=1
        # )
        # teacher_iden_dist = teacher_ii - teacher_ij

        # iden_distill_loss = F.binary_cross_entropy_with_logits(
        #     student_iden_dist,
        #     torch.sigmoid(teacher_iden_dist),
        #     reduction="none"
        # )

        # iden_distill_loss = torch.mean(pos_weight * iden_distill_loss)

        # # ===============================
        # # 6. Logit-level L1 Distillation
        # # ===============================
        # emb_distill_loss = torch.mean(
        #     torch.abs(teacher_pos_logit - student_pos_logit) +
        #     torch.abs(teacher_neg_logit - student_neg_logit)
        # )
        
        # reg_loss = l2_regularization(model=self)
        
        basic_loss = bpr_criterion(map_user_emb, pos_gen_item_emb, neg_gen_item_emb)
        teacher_pos_score = torch.mul(user_emb, pos_true_item_emb).sum(dim=1)
        teacher_neg_score = torch.mul(user_emb, neg_true_item_emb).sum(dim=1)
        teacher_rank_distance = teacher_pos_score - teacher_neg_score
        student_pos_score = torch.mul(map_user_emb, pos_gen_item_emb).sum(dim=1)
        student_neg_score = torch.mul(map_user_emb, neg_gen_item_emb).sum(dim=1)
        student_rank_distance = student_pos_score - student_neg_score

        # Rating Distribution Aligning
        rating_dist_loss = self.gamma * torch.mean(torch.abs(teacher_pos_score - student_pos_score)+
                                                        torch.abs(teacher_neg_score - student_neg_score))
        # Ranking Aligning
        ranking_dist_loss = self.alpha * torch.mean(F.binary_cross_entropy_with_logits(student_rank_distance,
                                                                            torch.sigmoid(teacher_rank_distance)))
        # Identity Distribution Aligning
        student_ii_logit = (pos_gen_item_emb * pos_gen_item_emb).sum(dim=1)
        student_ij_logit = (pos_gen_item_emb.matmul(neg_gen_item_emb.t())).mean(dim=1)
        student_iden_distance = student_ii_logit - student_ij_logit

        teacher_ii_logit = (pos_true_item_emb * pos_true_item_emb).sum(dim=1)
        teacher_ij_logit = (pos_true_item_emb.matmul(neg_true_item_emb.t())).mean(dim=1)
        teacher_iden_distance = teacher_ii_logit - teacher_ij_logit
        iden_dist_loss = self.beta * torch.mean(F.binary_cross_entropy_with_logits(student_iden_distance,
                                                                        torch.sigmoid(teacher_iden_distance)))

        reg_loss = l2_reg_norm(self.reg, user_emb, pos_true_item_emb, neg_true_item_emb, map_user_emb,
                                    pos_gen_item_emb, neg_gen_item_emb)
        batch_loss = basic_loss + rating_dist_loss + ranking_dist_loss + iden_dist_loss + reg_loss

        # ===============================
        # 7. Total Loss
        # ===============================
        # total_loss = (
        #     supervised_loss
        #     + self.alpha * rank_distill_loss
        #     + self.beta  * iden_distill_loss
        #     + self.gamma * emb_distill_loss
        #     + self.reg * reg_loss
        # )

        return {
            "loss": batch_loss,
            "rank_distill_loss": ranking_dist_loss.detach(),
            "iden_distill_loss": iden_dist_loss.detach(),
            "emb_distill_loss": rating_dist_loss.detach(),
            "reg_loss": reg_loss.detach()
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
        self.all_items_feature = self.convert_items_side_info_to_embedding(self.all_feature).to(self.device)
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

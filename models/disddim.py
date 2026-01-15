from .base import ColdItemStartModel, MLP, BaseComponent, ColdItemStartPipelineModel
from utils.criterion import *

import torch.nn as nn
import torch
import math
import tqdm


def linear_beta_schedule(timesteps, start=0.0001, end=0.02):
    return torch.linspace(start, end, timesteps)


class SinusoidalPositionEmbeddings(BaseComponent):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        if len(time.shape) == 2:  # [2048, 5]
            embeddings = time[:, :, None] * embeddings[None, None, :]
        else:  # [2048]
            embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        # TODO: Double check the ordering here
        return embeddings


class TimeEmbedding(BaseComponent):
    def __init__(self, emb_dim, H):
        super().__init__()
        
        self.emb_dim = emb_dim
        self.position_encoder = SinusoidalPositionEmbeddings(dim=emb_dim)
        self.time_linear = nn.Linear(emb_dim, H)
        self.time_act = nn.ReLU()
    
    def forward(self, time):
        time_emb = self.position_encoder(time)
        time_emb = self.time_act(self.time_linear(time_emb))
        return time_emb
    

class TimeSelfAttention(BaseComponent):
    def __init__(self, emb_dim, H):
        super().__init__()
        
        self.emb_dim = emb_dim
        self.position_encoder = SinusoidalPositionEmbeddings(dim=emb_dim)
        self.q_linear = nn.Linear(emb_dim, H)
        self.k_linear = nn.Linear(emb_dim, H)
        self.v_linear = nn.Linear(emb_dim, H)
        self.time_act = nn.ReLU()
    
    def forward(self, time):
        time_emb = self.position_encoder(time)
        q = self.q_linear(time_emb)
        k = self.k_linear(time_emb)
        v = self.v_linear(time_emb)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.emb_dim)
        attn = torch.softmax(attn, dim=-1)
        time_emb = torch.matmul(attn, v)
        time_emb = self.time_act(time_emb)
        return time_emb


class UNetBlock(BaseComponent):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x, cond):
        h = torch.cat([x, cond], dim=-1)
        return x + self.net(h)


class UNet(BaseComponent):
    def __init__(
        self,
        emb_dim=128,
        dims=(64, 128, 256),
        time_emb_dim=128,
        side_dim=64,
    ):
        super().__init__()

        cond_dim = dims[-1]

        # input projection
        self.input_proj = nn.Linear(emb_dim, dims[0])

        # condition
        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)
        self.content_mlp = nn.Linear(side_dim, cond_dim)

        # down path
        self.downs = nn.ModuleList()
        for i in range(len(dims) - 1):
            self.downs.append(nn.Linear(dims[i], dims[i + 1]))
            self.downs.append(UNetBlock(dims[i + 1], cond_dim))

        # middle
        self.mid = UNetBlock(dims[-1], cond_dim)

        # up path
        self.ups = nn.ModuleList()
        for i in reversed(range(len(dims) - 1)):
            self.ups.append(nn.Linear(dims[i + 1], dims[i]))
            self.ups.append(UNetBlock(dims[i], cond_dim))

        # output projection
        self.output_proj = nn.Linear(dims[0], emb_dim)

    def forward(self, x, t, c):
        h = self.input_proj(x)

        cond = self.time_mlp(t) + self.content_mlp(c)

        residuals = []
        for layer in self.downs:
            h = layer(h, cond) if isinstance(layer, UNetBlock) else layer(h)
            if isinstance(layer, UNetBlock):
                residuals.append(h)

        h = self.mid(h, cond)

        for layer in self.ups:
            if isinstance(layer, nn.Linear):
                h_res = residuals.pop()
                h = h + h_res
                h = layer(h)
            else:
                h = layer(h, cond)

        return self.output_proj(h)
    
    
# FiLM Residual Block, damaged performance severely
class DiffusionFiLMBlock(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()

        self.norm = nn.BatchNorm1d(dim)

        # condition → (gamma, beta)
        self.film = nn.Sequential(
            nn.Linear(cond_dim, dim * 2),
        )

        # 主变换
        self.fc = nn.Sequential(
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # zero-init gamma for stability (very important in diffusion)
        nn.init.zeros_(self.film[0].weight)
        nn.init.zeros_(self.film[0].bias)

    def forward(self, x, cond):
        h = self.norm(x)

        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1 + gamma) + beta

        h = self.fc(h)
        return x + h


class DiffusionBlock(nn.Module):  # Residual Block
    def __init__(self, dim, cond_dim, block_hidden_dim=None):
        super().__init__()
        self.norm = nn.BatchNorm1d(dim)

        if block_hidden_dim is None:
            block_hidden_dim = dim * 1
        # not FiLM
        self.fc = nn.Sequential(
            nn.Linear(dim + cond_dim, block_hidden_dim),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(block_hidden_dim, dim),
        )

    def forward(self, x, cond):
        h = self.norm(x)
        h = torch.cat([h, cond], dim=-1)
        return x + self.fc(h)
    

class DiffusionBlockV2(nn.Module):  # Residual Block
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)  # better than BatchNorm

        self.h_proj = nn.Linear(dim, dim)
        self.cond_proj = nn.Linear(cond_dim, dim)
        # not FiLM
        self.fc = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.ReLU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x, cond):
        h = self.norm(x)
        # h = torch.cat([h, cond], dim=-1)
        h = self.h_proj(h) + self.cond_proj(cond)
        return x + self.fc(h)


class DiffusionMLP(BaseComponent):
    def __init__(
        self,
        emb_dim,                  # item embedding dim
        hidden_dim,               # hidden dim
        time_emb_dim,
        content_dim,
        dc_dim,
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None
    ):
        super().__init__()

        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)
        # self.time_attention = TimeSelfAttention(time_emb_dim, cond_dim)
        # self.dc_mlp = nn.Linear(dc_dim, cond_dim)
        # self.dc_scale = nn.Parameter(torch.tensor(0.1), requires_grad=True)
        self.z_mlp = nn.Linear(dc_dim, cond_dim)
        self.content_mlp = nn.Linear(content_dim, cond_dim)
        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            DiffusionBlock(hidden_dim, cond_dim, block_hidden_dim)
            # DiffusionBlockV2(hidden_dim, cond_dim)
            for _ in range(num_layers)
        ])
        # self.cond_gate = nn.Sequential(
        #     nn.Linear(cond_dim, 2),
        #     nn.Sigmoid()
        # )
        # self.self_attn = nn.MultiheadAttention(cond_dim, num_heads=4, batch_first=True)
        # self.z_decoder = nn.Linear(emb_dim + dc_dim, cond_dim)
        
                # 时间调制：控制 z 的影响力（早期去噪时 z 更重要）
        self.time_gate = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.Sigmoid()
        )
        
        # c 和 z 的双线性交互
        self.cz_bilinear = nn.Bilinear(cond_dim, cond_dim, cond_dim)
        
        # 最终条件融合
        self.cond_fusion = nn.Sequential(
            nn.Linear(cond_dim * 2, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU()
        )
        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c, z):
        # classifier-free guidance friendly
        if c is None:
            c = torch.zeros(x.size(0), self.content_mlp.in_features, device=x.device)

        t_emb = self.time_mlp(t)
        c_emb = self.content_mlp(c)
        z_emb = self.z_mlp(z)  # prior latent space
        
        # 1. 时间门控：控制 z 的影响力
        gate = self.time_gate(t_emb)  # [B, cond_dim], 值在 [0, 1]
        z_gated = z_emb * gate        # 时间步大时 z 影响更大
        
        # 2. c 和 z 的交互
        cz_interact = self.cz_bilinear(c_emb, z_gated)  # 双线性交互
        
        # 3. 融合所有条件
        cond = t_emb + cz_interact
        # cond = self.cond_fusion(cond)
        
        # z_recon = torch.concat([c_emb, z_emb], dim=-1)
        # prior = self.z_decoder(z_recon)
        # cond = t_emb + prior
        
        # dc_emb = self.dc_mlp(dc)
        # cond_weights = self.cond_gate(t_emb)
        
        # w_c  = cond_weights[:, 0:1]   # [B, 1]
        # w_dc = cond_weights[:, 1:2]

        # cond = t_emb + c_emb + dc_emb
        # cond = torch.cat([t_emb, c_emb], dim=-1)  # concatenate time and side info as condition
        # cond = t_emb * c_emb  # element-wise product as condition

        # cond = torch.concat([t_emb, c_emb, dc_emb], dim=-1)
        # fusion_cond = w_c * c_emb + w_dc * dc_emb  # time + side info jointly condition, best performance
        # cond = t_emb + fusion_cond
        
        # [B, 3, D]
        # cond = torch.stack([t_emb, c_emb, dc_emb], dim=1)
        # attn, _ = self.self_attn(cond, cond, cond)  # [B, 3, D]
        # attn = attn.mean(dim=1)  # or flatten
        # cond = torch.concat([t_emb + c_emb, attn], dim=-1)
        
        # cond = torch.cat([
        #     t_emb, c_emb, dc_emb,
        #     t_emb * c_emb,
        #     c_emb * dc_emb,
        #     dc_emb * t_emb
        # ], dim=-1)
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, cond)

        return self.output_proj(h)
    

class DiffusionMLPV2(BaseComponent):
    def __init__(
        self,
        emb_dim,                  # item embedding dim
        hidden_dim,               # hidden dim
        time_emb_dim,
        content_dim,
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None
    ):
        super().__init__()

        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)
        # self.time_mlp = TimeSelfAttention(time_emb_dim, cond_dim)
        self.content_mlp = nn.Linear(content_dim, cond_dim)

        self.input_proj = nn.Linear(emb_dim, cond_dim)

        self.blocks = nn.Sequential(
            nn.Linear(cond_dim + time_emb_dim + emb_dim, block_hidden_dim),
            nn.ReLU(),
            nn.Linear(block_hidden_dim, block_hidden_dim),
            nn.ReLU(),
            nn.Linear(block_hidden_dim, hidden_dim)
        )

        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c):
        # classifier-free guidance friendly
        if c is None:
            c = torch.zeros(x.size(0), self.content_mlp.in_features, device=x.device)

        t_emb = self.time_mlp(t)
        c_emb = self.content_mlp(c)
        h = self.input_proj(x)

        fusion = self.blocks(torch.concat([t_emb, c_emb, h], dim=-1))
        return self.output_proj(fusion)
    
    
class DiffusionMLPV3(BaseComponent):
    def __init__(
        self,
        emb_dim,
        hidden_dim,
        time_emb_dim,
        content_dim,
        dc_dim,
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None
    ):
        super().__init__()

        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)
        self.dc_mlp = nn.Linear(dc_dim, cond_dim)
        self.content_mlp = nn.Linear(content_dim, cond_dim)
        
        # 时间调制器
        self.time_modulator = nn.Linear(cond_dim, cond_dim * 2)
        
        # c 和 dc 的交互
        self.cond_fusion = nn.Sequential(
            nn.Linear(cond_dim * 2, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU()
        )
        
        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            DiffusionBlock(hidden_dim, cond_dim * 2, block_hidden_dim)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c, dc):
        if c is None:
            c = torch.zeros(x.size(0), self.content_mlp.in_features, device=x.device)
        if dc is None:
            dc = torch.zeros(x.size(0), self.dc_mlp.in_features, device=x.device)

        t_emb = self.time_mlp(t)
        c_emb = self.content_mlp(c)
        dc_emb = self.dc_mlp(dc)
        
        # 时间调制
        mod = self.time_modulator(t_emb)
        scale, shift = mod.chunk(2, dim=-1)
        c_mod = c_emb * (1 + scale) + shift
        dc_mod = dc_emb * (1 + scale) + shift
        
        # 条件融合
        fused = self.cond_fusion(torch.cat([c_mod, dc_mod], dim=-1))
        
        # 最终条件：时间 + 融合后的内容
        cond = torch.cat([t_emb, fused], dim=-1)
        
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, cond)

        return self.output_proj(h)
    

class DisDDIMDistanceConditionV1(ColdItemStartModel):
    def __init__(
        self, 
        model_name="DisDDIMDistanceCondition",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super(DisDDIMDistanceConditionV1, self).__init__(model_name, dataset_config, model_config, **kwargs)
    
        self.tau = float(self.model_config.get("tau", 0.5))
        self.latent_dim = self.model_config.get("dc_latent_dim", 128)
        self.l2_loss_weight  = float(self.model_config.get("dc_l2_loss_weight", 1e-5))
        self.mse_loss_weight = float(self.model_config.get("dc_mse_loss_weight", 1.0))
    
    def _build(self):
        self.emb_dim = self.all_items_emb.shape[-1]
        self.cond_encoder = nn.Sequential(
            nn.Linear(self.side_info_dim, self.latent_dim),
            nn.ReLU(),
            nn.Linear(self.latent_dim, self.emb_dim),
            nn.LayerNorm(self.emb_dim),
        )
        self.cond_proj = nn.Linear(self.side_info_dim, self.emb_dim)

    def loss(self, users, pos_items, neg_items):
        pos_items_feature = self.all_feature[pos_items].detach()
        pos_items_embedding = self.all_items_emb[pos_items].detach()
        neg_items_embedding = self.all_items_emb[neg_items].detach()

        pos_items_feature_mlp  = self.cond_encoder(pos_items_feature)
        pos_items_feature_proj = self.cond_proj(pos_items_feature)
        nce_loss = sim_info_nce(pos_items_feature_mlp, pos_items_embedding, neg_items_embedding, self.tau)
        mse_loss = mse_cold_items(pos_items_feature_proj, pos_items_feature_mlp) * self.mse_loss_weight
        l2_loss  = l2_regularization(self) * self.l2_loss_weight   
        return {
            "loss": nce_loss + mse_loss + l2_loss,
            "nce_loss": nce_loss,
            "mse_loss": mse_loss,
            "l2_loss": l2_loss
        }

    def get_user_item_embedding(self):
        return self.all_users_emb, self.all_items_emb
    
    def get_user_cold_item_embedding(self):
        return self.all_users_emb, self.all_items_emb[self.cold_items]

    def forward(self, cond):
        return self.cond_encoder(cond) + self.cond_proj(cond)
    

class DisDDIMDistanceConditionV2(ColdItemStartModel):
    def __init__(
        self, 
        model_name="DisDDIMDistanceCondition",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super(DisDDIMDistanceConditionV2, self).__init__(model_name, dataset_config, model_config, **kwargs)
    
        self.tau = float(self.model_config.get("tau", 0.5))
        self.latent_dim = self.model_config.get("dc_latent_dim", 1024)
        self.l2_loss_weight  = float(self.model_config.get("dc_l2_loss_weight", 1e-5))
        self.mse_loss_weight = float(self.model_config.get("dc_mse_loss_weight", 1.0))
    
    def _build(self):
        self.emb_dim = self.all_items_emb.shape[-1]
        # 残差增强：输出与输入同维度
        self.cond_encoder = nn.Sequential(
            nn.Linear(self.side_info_dim, self.side_info_dim * 2),
            nn.ReLU(),
            nn.Linear(self.side_info_dim * 2, self.side_info_dim),  # 输出维度改为 side_info_dim
        )
        # 对齐层：将增强后的 feature 映射到 embedding 空间做对比学习
        self.align_proj = nn.Linear(self.side_info_dim, self.emb_dim)

    def loss(self, users, pos_items, neg_items):
        pos_items_feature = self.all_feature[pos_items].detach()
        neg_items_feature = self.all_feature[neg_items].detach()
        pos_items_embedding = self.all_items_emb[pos_items].detach()
        neg_items_embedding = self.all_items_emb[neg_items].detach()

        # residual
        enhanced_feature = pos_items_feature + self.cond_encoder(pos_items_feature)
        # 对齐到 embedding 空间做对比学习
        aligned_feature = self.align_proj(enhanced_feature)
        
        nce_loss = sim_info_nce(aligned_feature, pos_items_embedding, neg_items_embedding, self.tau)
        l2_loss = l2_regularization(self) * self.l2_loss_weight
        
        return {
            "loss": nce_loss + l2_loss,
            "nce_loss": nce_loss,
            "l2_loss": l2_loss
        }

    def forward(self, cond):
        # 返回增强后的 feature（保持原始维度）
        return cond + self.cond_encoder(cond)


class DisDDIMDistanceCondition(ColdItemStartModel):
    def __init__(
        self, 
        model_name="DisDDIMDistanceCondition",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super(DisDDIMDistanceCondition, self).__init__(model_name, dataset_config, model_config, **kwargs)
    
        self.latent_dim = self.model_config.get("dc_latent_dim", 128)
        self.output_dim = self.model_config.get("dc_output_dim", 64)
        self.diff_loss_weight    = float(self.model_config.get("dc_diff_loss_weight", 1.0))
        self.pp_loss_weight      = float(self.model_config.get("dc_pp_loss_weight", 0.0))
        self.align_loss_weight   = float(self.model_config.get("dc_align_loss_weight", 0.0))
        self.triplet_loss_weight = float(self.model_config.get("dc_triplet_loss_weight", 0.0))
        self.bpr_loss_weight     = float(self.model_config.get("dc_bpr_loss_weight", 0.0))
        self.l2_loss_weight      = float(self.model_config.get("dc_l2_loss_weight", 1e-4))
    
    def _build(self):
        self.emb_dim = self.all_items_emb.shape[-1]
        # nonlinear project the condition to embedding space
        self.cond_encoder = nn.Sequential(
            nn.Linear(self.side_info_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),  # 用 LayerNorm 替代 BatchNorm
            nn.GELU(),                       # GELU 比 ReLU 更平滑
            nn.Linear(self.latent_dim, self.latent_dim),
            nn.GELU(),
            nn.Linear(self.latent_dim, self.output_dim)
        )

    def loss(self, users, pos_items, neg_items):
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        pos_items_feature = self.all_feature[pos_items]
        neg_items_feature = self.all_feature[neg_items].reshape(batch_size, -1)
        pos_items_embedding = self.all_items_emb[pos_items]
        neg_items_embedding = self.all_items_emb[neg_items].reshape(batch_size, -1)
        
        total_loss = 0
        loss_dict = dict()
        if self.diff_loss_weight > 0:
            encode_pos_feat = self.cond_encoder(pos_items_feature)
            encode_neg_feat = self.cond_encoder(neg_items_feature)
            feat_cos_sim = F.cosine_similarity(encode_pos_feat, encode_neg_feat, dim=1)
            feat_cos_dist = 1 - feat_cos_sim
            
            emb_cos_sim = F.cosine_similarity(pos_items_embedding, neg_items_embedding, dim=1)
            emb_cos_dist = 1 - emb_cos_sim
        
            diff_loss = mae_cold_items(feat_cos_dist, emb_cos_dist) * self.diff_loss_weight
            loss_dict["diff_loss"] = diff_loss
            total_loss += diff_loss

        if self.pp_loss_weight > 0:
            feat_pp_sim = F.cosine_similarity(encode_pos_feat.unsqueeze(0), encode_pos_feat.unsqueeze(1), dim=-1)  # [B, B]
            emb_pp_sim = F.cosine_similarity(pos_items_embedding.unsqueeze(0), pos_items_embedding.unsqueeze(1), dim=-1)
            pp_loss = F.l1_loss(feat_pp_sim, emb_pp_sim) * self.pp_loss_weight
            loss_dict["pp_loss"] = pp_loss
            total_loss += pp_loss

        if self.align_loss_weight > 0:
            align_loss = mse_cold_items(encode_pos_feat, pos_items_embedding) * self.align_loss_weight
            loss_dict["align_loss"] = align_loss
            total_loss += align_loss
        
        if self.triplet_loss_weight > 0:
            temperature = 0.1
            pos_sim = F.cosine_similarity(encode_pos_feat, pos_items_embedding, dim=1) / temperature
            neg_sim = F.cosine_similarity(encode_pos_feat, neg_items_embedding, dim=1) / temperature

            # Softmax对比：让pos_sim > neg_sim
            logits = torch.stack([pos_sim, neg_sim], dim=1)  # [B, 2]
            labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)  # 正样本在位置0
            triplet_loss = F.cross_entropy(logits, labels) * self.triplet_loss_weight
            loss_dict["triplet_loss"] = triplet_loss
            total_loss += triplet_loss
        
        if self.bpr_loss_weight > 0:
            # gen_pos_items_embedding = self.cond_encoder(pos_items_feature)
            # pos_mse_loss = mse_cold_items(gen_pos_items_embedding, pos_items_embedding)
            
            # gen_neg_items_embedding = self.cond_encoder(neg_items_feature)
            # neg_mse_loss = mse_cold_items(gen_neg_items_embedding, neg_items_embedding)
            
            # gen_neg_items_embedding = gen_neg_items_embedding.reshape(user_embedding.shape[0], -1)
            bpr_loss = bpr_criterion(user_embedding, encode_pos_feat, encode_neg_feat) * self.bpr_loss_weight

            loss_dict["bpr_loss"] = bpr_loss
            total_loss += bpr_loss
            
        if self.l2_loss_weight > 0:
            l2_loss = l2_regularization(self) * self.l2_loss_weight
            loss_dict["l2_loss"] = l2_loss
            total_loss += l2_loss
        
        loss_dict["loss"] = total_loss
        return loss_dict

    def forward(self, cond):
        # return torch.concat([cond, self.cond_encoder(cond)], dim=-1)
        return self.cond_encoder(cond)
    

class DisDDIMDistanceConditionV4(ColdItemStartModel):
    def __init__(
        self, 
        model_name="DisDDIMDistanceCondition",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super(DisDDIMDistanceConditionV4, self).__init__(model_name, dataset_config, model_config, **kwargs)
    
        self.latent_dim = self.model_config.get("dc_latent_dim", 128)
        self.l2_loss_weight  = float(self.model_config.get("dc_l2_loss_weight", 1e-4))
        self.mse_loss_weight = float(self.model_config.get("dc_mse_loss_weight", 1.0))
    
    def _build(self):
        self.emb_dim = self.all_items_emb.shape[-1]
        self.cond_encoder = nn.Sequential(
            nn.Linear(self.side_info_dim, self.latent_dim),
            nn.ReLU(),
            nn.Linear(self.latent_dim, self.latent_dim),  # 输出维度改为 side_info_dim
            nn.ReLU(),
            nn.Linear(self.latent_dim, self.emb_dim),  # 输出维度改为 side_info_dim
        )

    def loss(self, users, pos_items, neg_items):
        user_embedding = self.all_users_emb[users].detach()
        pos_items_feature = self.all_feature[pos_items].detach()
        neg_items_feature = self.all_feature[neg_items].detach()
        pos_items_embedding = self.all_items_emb[pos_items].detach()
        neg_items_embedding = self.all_items_emb[neg_items].detach()
        
        gen_pos_items_embedding = self.cond_encoder(pos_items_feature)
        pos_mse_loss = mse_cold_items(gen_pos_items_embedding, pos_items_embedding)
        
        gen_neg_items_embedding = self.cond_encoder(neg_items_feature)
        neg_mse_loss = mse_cold_items(gen_neg_items_embedding, neg_items_embedding)
        
        gen_neg_items_embedding = gen_neg_items_embedding.reshape(user_embedding.shape[0], -1)
        bpr_loss = bpr_criterion(user_embedding, gen_pos_items_embedding, gen_neg_items_embedding)
        l2_loss = l2_regularization(self) * self.l2_loss_weight
        return {
            "loss": pos_mse_loss + neg_mse_loss + bpr_loss + l2_loss,
            "pos_mse_loss": pos_mse_loss,
            "neg_mse_loss": neg_mse_loss,
            "bpr_loss": bpr_loss,
            "l2_loss": l2_loss
        }

    def forward(self, cond):
        # return torch.concat([cond, self.cond_encoder(cond)], dim=-1)
        return self.cond_encoder(cond)


class DisDDIMCVAE(ColdItemStartModel):
    def __init__(
        self, 
        model_name="LDMCVAE",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super().__init__(model_name, dataset_config, model_config, **kwargs)
        
        self.latent_dim     = self.model_config.get("cave_latent_dim", [64, 64])
        self.kl_loss_weight = float(self.model_config.get("cvae_kl_loss_weight", 1.0))
        self.std_weight     = float(self.model_config.get("cvae_std_weight", 1.0))

    def _build(self):
        self.emb_dim = self.all_items_emb.shape[1]
        
        # posterior net
        self.q_encoder = MLP(
            input_dim=self.emb_dim + self.side_info_dim,
            hidden_dim=self.latent_dim,
            output_dim=self.latent_dim[-1] * 2,  # mean and logvar
            act_class=nn.ReLU,
            use_bn=True
        )
        
        # prior net
        self.p_encoder = MLP(
            input_dim=self.side_info_dim,
            hidden_dim=self.latent_dim,
            output_dim=self.latent_dim[-1] * 2,  # mean and logvar
            act_class=nn.ReLU,
            use_bn=True
        )

        self.decoder = MLP(
            input_dim=self.latent_dim[-1] + self.side_info_dim,
            hidden_dim=self.latent_dim,
            output_dim=self.emb_dim,
            act_class=nn.ReLU,
            use_bn=True
        )
        
        return self

    def reparameterize(self, mu, logvar, std_weight=1.0):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std * std_weight

    def loss(self, x, side_info):
        h = self.q_encoder(torch.cat([x, side_info], dim=-1))
        q_mu, q_logvar = h.chunk(2, dim=-1)
        p_mu, p_logvar = self.p_encoder(side_info).chunk(2, dim=-1)
        z_q = self.reparameterize(q_mu, q_logvar)
        kl_loss = kl_divergence_gaussian_v2(q_mu, q_logvar, p_mu, p_logvar) * self.kl_loss_weight
        recon = self.decoder(torch.cat([z_q, side_info], dim=-1))
        recon_loss = mse_cold_items(recon, x)

        return {
            "loss": recon_loss + kl_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss
        }

    def latent_rep(self, side_info):
        h = self.p_encoder(side_info)
        p_mu, p_logvar = h.chunk(2, dim=-1)
        z_p = self.reparameterize(p_mu, p_logvar, std_weight=1e-2)
        return z_p

    def forward(self, side_info):
        h = self.p_encoder(side_info)
        p_mu, p_logvar = h.chunk(2, dim=-1)
        z_p = self.reparameterize(p_mu, p_logvar, std_weight=self.std_weight)
        recon = self.decoder(torch.cat([z_p, side_info], dim=-1))
        return recon, z_p


class DisDDIM(ColdItemStartPipelineModel):
    def __init__(
            self, 
            model_name="DisDDIM",
            dataset_config=None,
            model_config=None,
            **kwargs
        ):
        super(DisDDIM, self).__init__(model_name, dataset_config, model_config, **kwargs)
        
        self.T       = self.model_config.get("time_steps", 1000)
        self.S       = self.model_config.get("S", 25)
        self.w       = float(self.model_config.get("w", 0.0))
        self.eta     = float(self.model_config.get("eta", 0.0))
        self.beta    = float(self.model_config.get("beta", 0.02))
        self.neg_k   = self.model_config.get("neg_k", 128)
        self.lb_type = self.model_config.get("lb_type", 0)  # 0: eps pred, 1: x pred, 2: v pred
        self.dc_output_dim       = self.model_config.get("dc_output_dim", 64)
        self.mlp_latent_dim      = self.model_config.get("mlp_latent_dim", 128)
        self.time_emb_dim        = self.model_config.get("time_emb_dim", 32)
        self.cfg_drop_prob       = float(self.model_config.get("cfg_drop_prob", 0.1))
        self.num_mlp_layers      = self.model_config.get("num_mlp_layers", 3)
        self.cond_dim            = self.model_config.get("cond_dim", 64)
        self.block_hidden_dim    = self.model_config.get("block_hidden_dim", None)
        self.sample_batch_size   = self.model_config.get("sample_batch_size", 128)
        self.noise_loss_weight   = float(self.model_config.get("noise_loss_weight", 1.0))
        self.recon_loss_weight   = float(self.model_config.get("recon_loss_weight", 0.1))
        self.norm_loss_weight    = float(self.model_config.get("norm_loss_weight", 0.05))
        self.ss_loss_weight      = float(self.model_config.get("ss_loss_weight", 0.0))
        self.l2_reg_weight       = float(self.model_config.get("l2_reg_weight", 0.0))
        self.cf_tau              = float(self.model_config.get("cf_tau", 0.5))
        self.cf_nce_weight       = float(self.model_config.get("cf_nce_weight", 1.0))
        self.cf_bpr_weight       = float(self.model_config.get("cf_bpr_weight", 0.0))
        self.al_loss_weight_dict = self.model_config.get("al_loss", {})
        self.al_loss_weight      = float(self.al_loss_weight_dict.get("al_loss_weight", 0.0))
        self.rating_loss_weight  = float(self.al_loss_weight_dict.get("rating_loss_weight", 1.0))
        self.ranking_loss_weight = float(self.al_loss_weight_dict.get("ranking_loss_weight", 0.0))
        self.ida_loss_weight     = float(self.al_loss_weight_dict.get("ida_loss_weight", 0.0))
        self.uni_loss_weight     = float(self.model_config.get("uni_loss_weight", 0.0))

    def _build(self):
        self.backbone_emb_dim = self.all_items_emb.shape[1]
    
        # self.betas_square = linear_beta_schedule(timesteps=self.T)
        # self.alphas_square = 1.0 - self.betas_square
        # self.alphas_bar = torch.cumprod(torch.sqrt(self.alphas_square), axis=0)
        # self.betas_bar = torch.sqrt(1.0 - torch.pow(self.alphas_bar, exponent=2))
        # self.betas = torch.sqrt(self.betas_square)
        # self.posterior_variance = self.betas_square
        
        self.betas = linear_beta_schedule(timesteps=self.T, end=self.beta).to(self.device)
        self.alphas = (1.0 - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0).to(self.device)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0).to(self.device)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas).to(self.device)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod).to(self.device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod).to(self.device)
        self.recip_one_minus_alphas_cumprod = (1.0 / (1.0 - self.alphas_cumprod))
        self.sqrt_alphas = torch.sqrt(self.alphas)
        self.one_minus_alphas_cumprod = (1.0 - self.alphas_cumprod)
        # 防止除零,对posterior_variance进行数值稳定性处理
        self.posterior_variance = torch.clamp(
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod),
            min=1e-20
        ).to(self.device)
        
        # self.net = UNet(
        #     emb_dim=self.backbone_emb_dim,
        #     dims=[64, 128, 256],
        #     time_emb_dim=self.time_emb_dim,
        #     side_dim=self.side_info_dim,
        # )
        
        self.net = DiffusionMLP(
            emb_dim=self.backbone_emb_dim, 
            hidden_dim=self.mlp_latent_dim, 
            time_emb_dim=self.time_emb_dim, 
            content_dim=self.side_info_dim, 
            dc_dim=self.dc_output_dim,
            # content_dim=self.side_info_dim + self.backbone_emb_dim, 
            cond_dim=self.cond_dim, 
            num_layers=self.num_mlp_layers,
            block_hidden_dim=self.block_hidden_dim
        )
        
        # self.cond_encoder = DisDDIMDistanceCondition(
        #     model_config=self.model_config,
        #     dataset_config=self.dataset_config,
        #     **self.args
        # )
        # self.pipeline_models.append(self.cond_encoder)
        
        self.latent_encoder = DisDDIMCVAE(
            model_config=self.model_config,
            dataset_config=self.dataset_config,
            **self.args
        )
        self.pipeline_models.append(self.latent_encoder)
    
    def get_index_from_list(self, vals, time_step, x_shape):
        """
        Returns a specific index t of a passed list of values vals
        while considering the batch dimension.
        """
        batch_size = time_step.shape[0]
        out = vals.gather(-1, time_step)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(time_step.device)
    
    def denoise_x_step(self, x_t, t, t_next, item_content):
        x_0 = self.forward(x_t, t, item_content)
        if t_next[0].item() < 0:
            return x_0

        alpha_t = self.get_index_from_list(self.alphas_cumprod, t, x_t.shape)
        alpha_next = self.get_index_from_list(self.alphas_cumprod, t_next, x_t.shape)

        eps = (x_t - torch.sqrt(alpha_t) * x_0) / torch.sqrt(1 - alpha_t)

        x_next = (
            torch.sqrt(alpha_next) * x_0
            + torch.sqrt(1 - alpha_next) * eps
        )
        return x_next
    
    def denoise_v_step(self, x_t, t, t_next, item_content):
        # v prediction
        v = self.forward(x_t, t, item_content)

        # alpha_t
        alpha_t = self.get_index_from_list(self.alphas_cumprod, t, x_t.shape)
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

        # reconstruct x0 and eps
        x0_hat = sqrt_alpha_t * x_t - sqrt_one_minus_alpha_t * v
        eps_hat = sqrt_one_minus_alpha_t * x_t + sqrt_alpha_t * v

        # terminal
        if t_next[0].item() < 0:
            return x0_hat

        # alpha_{t_next}
        alpha_next = self.get_index_from_list(self.alphas_cumprod, t_next, x_t.shape)

        # DDIM update
        x_next = (
            torch.sqrt(alpha_next) * x0_hat
            + torch.sqrt(1 - alpha_next) * eps_hat
        )
        return x_next

    def denoise_eps_step(self, x_t, t, t_next, item_content):
        # eps prediction
        eps = self.forward(x_t, t, item_content)

        # x0 reconstruction
        alpha_t = self.get_index_from_list(self.alphas_cumprod, t, x_t.shape)
        x0_hat = (x_t - torch.sqrt(1 - alpha_t) * eps) / torch.sqrt(alpha_t)

        # terminal condition
        if t_next[0].item() < 0:
            return x0_hat

        # DDIM update
        alpha_next = self.get_index_from_list(self.alphas_cumprod, t_next, x_t.shape)

        x_next = (
            torch.sqrt(alpha_next) * x0_hat
            + torch.sqrt(1 - alpha_next) * eps
        )
        return x_next

    def recon_cold_item_embedding(self):
        # Generate cold item embeddings
        for batch_idx in tqdm.tqdm(range(math.ceil(len(self.cold_items) / self.sample_batch_size)), desc="Sampling cold item embeddings"):
            item_content = self.all_feature[self.cold_items[batch_idx * self.sample_batch_size : (batch_idx + 1) * self.sample_batch_size]].to(self.device)
            x = torch.randn(item_content.shape[0], self.backbone_emb_dim).to(self.device)
            timesteps = torch.linspace(self.T - 1, 0, steps=self.S).long()
            for i in range(len(timesteps) - 1):
                t_val = timesteps[i]
                t_next_val = timesteps[i + 1]
                t = torch.full((x.shape[0],), t_val, device=self.device, dtype=torch.long)
                t_next = torch.full((x.shape[0],), t_next_val, device=self.device, dtype=torch.long)
                if self.lb_type == 0:
                    x = self.denoise_eps_step(x, t, t_next, item_content)
                elif self.lb_type == 1:
                    x = self.denoise_x_step(x, t, t_next, item_content)
                elif self.lb_type == 2:
                    x = self.denoise_v_step(x, t, t_next, item_content)
            if batch_idx == 0:
                all_cold_item_embeddings = x
            else:
                all_cold_item_embeddings = torch.cat((all_cold_item_embeddings, x), dim=0)

        assert all_cold_item_embeddings.shape[0] == len(self.cold_items), "Sampled cold item embeddings size mismatch!"
        return all_cold_item_embeddings
    
    def loss_x(self, users, pos_items, neg_items):
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        x_0 = self.all_items_emb[pos_items]
        neg_x_0 = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]
        neg_item_content = self.all_feature[neg_items]

        noise = torch.randn_like(x_0).to(self.device)
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        # mean + variance, forward process
        x_t = sqrt_alphas_cumprod_t * x_0.to(self.device) + \
                    sqrt_one_minus_alphas_cumprod_t * noise

        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0  # φ
        x_0_pred = self.forward(x_t, t, item_content_cfg)
        
        #### loss calculation ####
        loss_dict = dict()
        
        # official loss
        total_loss = 0.0
        x_pred_loss = mse_cold_items(x_0_pred, x_0)
        loss_dict["x_pred_loss"] = x_pred_loss * self.noise_loss_weight
        total_loss += x_pred_loss

        # norm alignment loss, instead of l2 norm
        if self.norm_loss_weight > 0:
            x_0_norm = torch.norm(x_0, dim=1, keepdim=True)
            x_0_pred_norm = torch.norm(x_0_pred, dim=1, keepdim=True)
            norm_loss = nn.functional.mse_loss(x_0_pred_norm, x_0_norm) * self.norm_loss_weight
            loss_dict["norm_loss"] = norm_loss
            total_loss += norm_loss

        # score similarity
        if self.ss_loss_weight > 0:
            # true_pos_scores = torch.matmul(user_embedding, x_0.T)
            # gen_pos_scores  = torch.matmul(user_embedding, x_0_pred.T)
            # mean_true_scores = true_pos_scores.mean()
            # mean_gen_scores = gen_pos_scores.mean()
            # var_true_scores = true_pos_scores.var()
            # var_gen_scores = gen_pos_scores.var()
            # ss_var_loss  = mse_cold_items(var_true_scores, var_gen_scores) * self.ss_loss_weight
            # ss_mean_loss = mse_cold_items(mean_true_scores, mean_gen_scores) * self.ss_loss_weight
            # loss_dict["ss_loss"] = ss_var_loss + ss_mean_loss
            # total_loss += ss_var_loss + ss_mean_lossif self.ss_loss_weight > 0:
            
            # 正样本 score
            true_pos_scores = (user_embedding * x_0).sum(dim=-1)           # [batch]
            gen_pos_scores  = (user_embedding * x_0_pred).sum(dim=-1)      # [batch]
            
            # 负样本 score
            neg_x_0_flat = neg_x_0.view(neg_x_0.shape[0], -1)  # [batch, dim]
            true_neg_scores = (user_embedding * neg_x_0_flat).sum(dim=-1)  # [batch]
            
            # 排序保持：正样本 score 差距应该一致
            true_margin = true_pos_scores - true_neg_scores    # teacher 的排序差距
            gen_margin  = gen_pos_scores - true_neg_scores     # student 的排序差距
            
            # Margin Ranking Loss：保持相对排序
            ss_loss = F.mse_loss(gen_margin, true_margin) * self.ss_loss_weight
            loss_dict["ss_loss"] = ss_loss
            total_loss += ss_loss


        # # embedding l2 regularization
        # if self.l2_reg_weight > 0:
        #     l2_loss = l2_reg_norm(self.l2_reg_weight, x_0_pred)
        #     loss_dict["l2_loss"] = l2_loss
        #     total_loss += l2_loss
        
        # CF signal
        if self.cf_tau > 0 and self.cf_nce_weight > 0 and self.neg_k > 0:
            cf_nce_loss = sim_info_nce(user_embedding, x_0_pred, neg_x_0, self.cf_tau) * self.cf_nce_weight
            loss_dict["cf_nce_loss"] = cf_nce_loss
            total_loss += cf_nce_loss

        # if self.cf_bpr_weight > 0 and self.neg_k == 1:
        #     neg_x_0 = neg_x_0.reshape(neg_x_0.shape[0], -1)
        #     cf_bpr_loss = bpr_criterion(user_embedding, x_0_pred, neg_x_0) * self.cf_bpr_weight
        #     loss_dict["cf_bpr_loss"] = cf_bpr_loss
        #     total_loss += cf_bpr_loss
        
        # # alignment distillation loss, from ALDI
        # if self.al_loss_weight > 0 and self.neg_k == 1:
        #     noise = torch.randn_like(neg_x_0).to(self.device)
        #     neg_x_noise = sqrt_alphas_cumprod_t.to(self.device) * neg_x_0.to(self.device) + \
        #                 sqrt_one_minus_alphas_cumprod_t.to(self.device) * noise
        #     neg_noise_pred = self.forward(neg_x_noise, t, neg_item_content)
        #     neg_x_0_pred = (neg_x_noise - sqrt_one_minus_alphas_cumprod_t * neg_noise_pred) / (sqrt_alphas_cumprod_t + 1e-8)
        #     teacher_pos_score = torch.mul(user_embedding, x_0).sum(dim=1)
        #     teacher_neg_score = torch.mul(user_embedding, neg_x_0).sum(dim=1)
        #     teacher_rank_distance = teacher_pos_score - teacher_neg_score
        #     student_pos_score = torch.mul(user_embedding, x_0_pred).sum(dim=1)
        #     student_neg_score = torch.mul(user_embedding, neg_x_0_pred).sum(dim=1)
        #     student_rank_distance = student_pos_score - student_neg_score

        #     rating_dist_loss = self.rating_loss_weight * torch.mean(torch.abs(teacher_pos_score - student_pos_score) + \
        #                         torch.abs(teacher_neg_score - student_neg_score))
        #     ranking_dist_loss = self.ranking_loss_weight * torch.mean(F.binary_cross_entropy_with_logits(student_rank_distance,
        #                         torch.sigmoid(teacher_rank_distance)))
        #     student_ii_logit = (x_0_pred * x_0_pred).sum(dim=1)
        #     student_ij_logit = (x_0_pred.matmul(neg_x_0_pred.t())).mean(dim=1)
        #     student_iden_distance = student_ii_logit - student_ij_logit

        #     teacher_ii_logit = (x_0 * x_0).sum(dim=1)
        #     teacher_ij_logit = (x_0.matmul(neg_x_0.t())).mean(dim=1)
        #     teacher_iden_distance = teacher_ii_logit - teacher_ij_logit
        #     iden_dist_loss = self.ida_loss_weight * torch.mean(F.binary_cross_entropy_with_logits(student_iden_distance,
        #                         torch.sigmoid(teacher_iden_distance)))

        #     al_loss = (rating_dist_loss + ranking_dist_loss + iden_dist_loss) * self.al_loss_weight
        #     loss_dict["al_rating_dist_loss"] = rating_dist_loss
        #     loss_dict["al_ranking_dist_loss"] = ranking_dist_loss
        #     loss_dict["al_iden_dist_loss"] = iden_dist_loss
        #     loss_dict["al_loss"] = al_loss
        #     total_loss += al_loss
            
        # if self.uni_loss_weight > 0:
        #     uni_loss = uniformity(x_0_pred) * self.uni_loss_weight
        #     loss_dict["uni_loss"] = uni_loss
        #     total_loss += uni_loss

        loss_dict["loss"] = total_loss
        return loss_dict
    
    def loss_v(self, users, pos_items, neg_items):
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        x_0 = self.all_items_emb[pos_items]
        neg_x_0 = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]
        neg_item_content = self.all_feature[neg_items]

        noise = torch.randn_like(x_0).to(self.device)
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        # mean + variance, forward process
        x_t = sqrt_alphas_cumprod_t * x_0.to(self.device) + \
                    sqrt_one_minus_alphas_cumprod_t * noise

        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0  # φ
        v_t_pred = self.forward(x_t, t, item_content_cfg)
        v_t = sqrt_alphas_cumprod_t * noise - sqrt_one_minus_alphas_cumprod_t * x_0.to(self.device)
        x_0_pred = sqrt_alphas_cumprod_t * x_t - sqrt_one_minus_alphas_cumprod_t * v_t_pred
        eps_pred = sqrt_one_minus_alphas_cumprod_t * x_t + sqrt_alphas_cumprod_t * v_t_pred

        #### loss calculation ####
        loss_dict = dict()
        
        # official loss
        total_loss = 0.0
        v_pred_loss = mse_cold_items(v_t_pred, v_t)
        loss_dict["v_pred_loss"] = v_pred_loss * self.noise_loss_weight
        total_loss += v_pred_loss

        # prediction loss, improve inference quality directly
        if self.recon_loss_weight > 0:
            recon_loss = nn.functional.mse_loss(x_0_pred, x_0) * self.recon_loss_weight
            loss_dict["recon_loss"] = recon_loss
            total_loss += recon_loss
        
        if self.noise_loss_weight > 0:
            noise_loss = nn.functional.mse_loss(eps_pred, noise) * self.noise_loss_weight
            loss_dict["noise_loss"] = noise_loss
            total_loss += noise_loss

        # norm alignment loss, instead of l2 norm
        if self.norm_loss_weight > 0:
            x_0_norm = torch.norm(x_0, dim=1, keepdim=True)
            x_0_pred_norm = torch.norm(x_0_pred, dim=1, keepdim=True)
            norm_loss = nn.functional.mse_loss(x_0_pred_norm, x_0_norm) * self.norm_loss_weight
            loss_dict["norm_loss"] = norm_loss
            total_loss += norm_loss

        # # score similarity
        # if self.ss_loss_weight > 0:
        #     true_pos_scores = torch.matmul(user_embedding, x_0.T)
        #     gen_pos_scores  = torch.matmul(user_embedding, x_0_pred.T)
        #     ss_loss = mse_cold_items(gen_pos_scores, true_pos_scores) * self.ss_loss_weight
        #     loss_dict["ss_loss"] = ss_loss
        #     total_loss += ss_loss

        # # embedding l2 regularization
        # if self.l2_reg_weight > 0:
        #     l2_loss = l2_reg_norm(self.l2_reg_weight, x_0_pred)
        #     loss_dict["l2_loss"] = l2_loss
        #     total_loss += l2_loss
        
        # # CF signal
        # if self.cf_tau > 0 and self.cf_nce_weight > 0 and self.neg_k > 0:
        #     cf_nce_loss = sim_info_nce(user_embedding, x_0_pred, neg_x_0, self.cf_tau) * self.cf_nce_weight
        #     loss_dict["cf_nce_loss"] = cf_nce_loss
        #     total_loss += cf_nce_loss

        # if self.cf_bpr_weight > 0 and self.neg_k == 1:
        #     neg_x_0 = neg_x_0.reshape(neg_x_0.shape[0], -1)
        #     cf_bpr_loss = bpr_criterion(user_embedding, x_0_pred, neg_x_0) * self.cf_bpr_weight
        #     loss_dict["cf_bpr_loss"] = cf_bpr_loss
        #     total_loss += cf_bpr_loss
        
        # # alignment distillation loss, from ALDI
        # if self.al_loss_weight > 0 and self.neg_k == 1:
        #     noise = torch.randn_like(neg_x_0).to(self.device)
        #     neg_x_noise = sqrt_alphas_cumprod_t.to(self.device) * neg_x_0.to(self.device) + \
        #                 sqrt_one_minus_alphas_cumprod_t.to(self.device) * noise
        #     neg_noise_pred = self.forward(neg_x_noise, t, neg_item_content)
        #     neg_x_0_pred = (neg_x_noise - sqrt_one_minus_alphas_cumprod_t * neg_noise_pred) / (sqrt_alphas_cumprod_t + 1e-8)
        #     teacher_pos_score = torch.mul(user_embedding, x_0).sum(dim=1)
        #     teacher_neg_score = torch.mul(user_embedding, neg_x_0).sum(dim=1)
        #     teacher_rank_distance = teacher_pos_score - teacher_neg_score
        #     student_pos_score = torch.mul(user_embedding, x_0_pred).sum(dim=1)
        #     student_neg_score = torch.mul(user_embedding, neg_x_0_pred).sum(dim=1)
        #     student_rank_distance = student_pos_score - student_neg_score

        #     rating_dist_loss = self.rating_loss_weight * torch.mean(torch.abs(teacher_pos_score - student_pos_score) + \
        #                         torch.abs(teacher_neg_score - student_neg_score))
        #     ranking_dist_loss = self.ranking_loss_weight * torch.mean(F.binary_cross_entropy_with_logits(student_rank_distance,
        #                         torch.sigmoid(teacher_rank_distance)))
        #     student_ii_logit = (x_0_pred * x_0_pred).sum(dim=1)
        #     student_ij_logit = (x_0_pred.matmul(neg_x_0_pred.t())).mean(dim=1)
        #     student_iden_distance = student_ii_logit - student_ij_logit

        #     teacher_ii_logit = (x_0 * x_0).sum(dim=1)
        #     teacher_ij_logit = (x_0.matmul(neg_x_0.t())).mean(dim=1)
        #     teacher_iden_distance = teacher_ii_logit - teacher_ij_logit
        #     iden_dist_loss = self.ida_loss_weight * torch.mean(F.binary_cross_entropy_with_logits(student_iden_distance,
        #                         torch.sigmoid(teacher_iden_distance)))

        #     al_loss = (rating_dist_loss + ranking_dist_loss + iden_dist_loss) * self.al_loss_weight
        #     loss_dict["al_rating_dist_loss"] = rating_dist_loss
        #     loss_dict["al_ranking_dist_loss"] = ranking_dist_loss
        #     loss_dict["al_iden_dist_loss"] = iden_dist_loss
        #     loss_dict["al_loss"] = al_loss
        #     total_loss += al_loss
            
        # if self.uni_loss_weight > 0:
        #     uni_loss = uniformity(x_0_pred) * self.uni_loss_weight
        #     loss_dict["uni_loss"] = uni_loss
        #     total_loss += uni_loss

        loss_dict["loss"] = total_loss
        return loss_dict

    def loss_eps(self, users, pos_items, neg_items):
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        x_0 = self.all_items_emb[pos_items]
        neg_x_0 = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]
        neg_item_content = self.all_feature[neg_items]

        noise = torch.randn_like(x_0).to(self.device)
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        # mean + variance
        x_noise = sqrt_alphas_cumprod_t.to(self.device) * x_0.to(self.device) + \
                    sqrt_one_minus_alphas_cumprod_t.to(self.device) * noise

        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0  # φ
        noise_pred = self.forward(x_noise, t, item_content_cfg)

        #### loss calculation ####
        loss_dict = dict()
        
        # official loss
        total_loss = 0.0
        noise_loss = mse_cold_items(noise_pred, noise)
        # noise_loss = mae_cold_items(noise_pred, noise)
        loss_dict["noise_loss"] = noise_loss * self.noise_loss_weight
        total_loss += noise_loss

        # prediction loss, improve inference quality directly
        # 使用DDPM的x0预测公式: x0_pred = (x_t - sqrt(1-alpha_bar)*eps) / sqrt(alpha_bar)
        x_0_pred = (x_noise - sqrt_one_minus_alphas_cumprod_t * noise_pred) / (sqrt_alphas_cumprod_t + 1e-8)  # avoid div by zero
        if self.recon_loss_weight > 0:
            recon_loss = nn.functional.mse_loss(x_0_pred, x_0) * self.recon_loss_weight
            loss_dict["recon_loss"] = recon_loss
            total_loss += recon_loss

        # norm alignment loss, instead of l2 norm
        if self.norm_loss_weight > 0:
            x_0_norm = torch.norm(x_0, dim=1, keepdim=True)
            x_0_pred_norm = torch.norm(x_0_pred, dim=1, keepdim=True)
            norm_loss = nn.functional.mse_loss(x_0_pred_norm, x_0_norm) * self.norm_loss_weight
            loss_dict["norm_loss"] = norm_loss
            total_loss += norm_loss

        # score similarity
        if self.ss_loss_weight > 0:
            true_pos_scores = torch.matmul(user_embedding, x_0.T)
            gen_pos_scores  = torch.matmul(user_embedding, x_0_pred.T)
            ss_loss = mse_cold_items(gen_pos_scores, true_pos_scores) * self.ss_loss_weight
            loss_dict["ss_loss"] = ss_loss
            total_loss += ss_loss

        # embedding l2 regularization
        if self.l2_reg_weight > 0:
            # l2_loss = l2_reg_norm(self.l2_reg_weight, x_0_pred)
            l2_loss = l2_regularization(self) * self.l2_reg_weight
            loss_dict["l2_loss"] = l2_loss
            total_loss += l2_loss
        
        # CF signal
        if self.cf_tau > 0 and self.cf_nce_weight > 0 and self.neg_k > 0:
            # To avoid the weights of neg and pos samples are unequal, need to sample the same alpha
            # batch_size = sqrt_alphas_cumprod_t.shape[0]
            # neg_sqrt_alphas_cumprod_t = sqrt_alphas_cumprod_t.expand(batch_size, self.neg_k).unsqueeze(-1)
            # neg_sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod_t.expand(batch_size, self.neg_k).unsqueeze(-1)
            # neg_x_noise = neg_sqrt_alphas_cumprod_t.to(self.device) * neg_x_0.to(self.device) + \
            #             neg_sqrt_one_minus_alphas_cumprod_t.to(self.device) * noise.unsqueeze(1).expand(batch_size, self.neg_k, noise.shape[1])
            # neg_t = t.unsqueeze(1).expand(batch_size, self.neg_k)
            # neg_x_noise_flatten = neg_x_noise.view(-1, self.backbone_emb_dim)
            # neg_t_flatten = neg_t.reshape(-1)
            # neg_item_content_flatten = neg_item_content.view(-1, self.side_info_dim)
            # neg_noise_pred = self.forward(neg_x_noise_flatten, neg_t_flatten, neg_item_content_flatten)
            # neg_noise_pred_ = neg_noise_pred.view(batch_size, self.neg_k, -1)
            # neg_x_0_pred = (neg_x_noise - neg_sqrt_one_minus_alphas_cumprod_t * neg_noise_pred_) / (neg_sqrt_alphas_cumprod_t + 1e-8)
            # cf_nce_loss = sim_info_nce(user_embedding.detach(), x_0_pred, neg_x_0_pred, self.cf_tau) * self.cf_nce_weight
            cf_nce_loss = sim_info_nce(user_embedding, x_0_pred, neg_x_0, self.cf_tau) * self.cf_nce_weight
            loss_dict["cf_nce_loss"] = cf_nce_loss
            total_loss += cf_nce_loss

        if self.cf_bpr_weight > 0 and self.neg_k == 1:
            neg_x_0 = neg_x_0.reshape(neg_x_0.shape[0], -1)
            cf_bpr_loss = bpr_criterion(user_embedding, x_0_pred, neg_x_0) * self.cf_bpr_weight
            loss_dict["cf_bpr_loss"] = cf_bpr_loss
            total_loss += cf_bpr_loss
        
        # alignment distillation loss, from ALDI
        if self.al_loss_weight > 0 and self.neg_k == 1:
            # noise = torch.randn_like(neg_x_0).to(self.device)
            # neg_x_noise = sqrt_alphas_cumprod_t.to(self.device) * neg_x_0.to(self.device) + \
            #             sqrt_one_minus_alphas_cumprod_t.to(self.device) * noise
            # neg_noise_pred = self.forward(neg_x_noise, t, neg_item_content)
            # neg_x_0_pred = (neg_x_noise - sqrt_one_minus_alphas_cumprod_t * neg_noise_pred) / (sqrt_alphas_cumprod_t + 1e-8)
            neg_x_0_flatten = neg_x_0.view(neg_x_0.shape[0], -1)
            teacher_pos_score = torch.mul(user_embedding, x_0).sum(dim=1)
            teacher_neg_score = torch.mul(user_embedding, neg_x_0_flatten).sum(dim=1)
            teacher_rank_distance = teacher_pos_score - teacher_neg_score
            student_pos_score = torch.mul(user_embedding, x_0_pred).sum(dim=1)
            student_neg_score = torch.mul(user_embedding, neg_x_0_flatten).sum(dim=1)
            student_rank_distance = student_pos_score - student_neg_score

            rating_dist_loss = self.rating_loss_weight * torch.mean(torch.abs(teacher_pos_score - student_pos_score) + \
                                torch.abs(teacher_neg_score - student_neg_score))
            ranking_dist_loss = self.ranking_loss_weight * torch.mean(F.binary_cross_entropy_with_logits(student_rank_distance,
                                torch.sigmoid(teacher_rank_distance)))
            student_ii_logit = (x_0_pred * x_0_pred).sum(dim=1)
            student_ij_logit = (x_0_pred.matmul(neg_x_0_flatten.t())).mean(dim=1)
            student_iden_distance = student_ii_logit - student_ij_logit

            teacher_ii_logit = (x_0 * x_0).sum(dim=1)
            teacher_ij_logit = (x_0.matmul(neg_x_0_flatten.t())).mean(dim=1)
            teacher_iden_distance = teacher_ii_logit - teacher_ij_logit
            iden_dist_loss = self.ida_loss_weight * torch.mean(F.binary_cross_entropy_with_logits(student_iden_distance,
                                torch.sigmoid(teacher_iden_distance)))

            al_loss = (rating_dist_loss + ranking_dist_loss + iden_dist_loss) * self.al_loss_weight
            loss_dict["al_rating_dist_loss"] = rating_dist_loss
            loss_dict["al_ranking_dist_loss"] = ranking_dist_loss
            loss_dict["al_iden_dist_loss"] = iden_dist_loss
            loss_dict["al_loss"] = al_loss
            total_loss += al_loss
            
        if self.uni_loss_weight > 0:
            uni_loss = uniformity(x_0_pred) * self.uni_loss_weight
            loss_dict["uni_loss"] = uni_loss
            total_loss += uni_loss

        loss_dict["loss"] = total_loss
        return loss_dict
        
    def get_user_item_embedding(self):
        item_embedding_result = self.all_items_emb.detach().clone()
        recon_embedding = self.recon_cold_item_embedding()
        
        item_embedding_result[self.cold_items] = recon_embedding
        return self.all_users_emb, item_embedding_result
    
    def get_user_cold_item_embedding(self):
        cold_item_embedding = self.recon_cold_item_embedding()
        return self.all_users_emb, cold_item_embedding
    
    def loss(self, users, pos_items, neg_items):
        if self.lb_type == 0:
            return self.loss_eps(users=users, pos_items=pos_items, neg_items=neg_items)
        elif self.lb_type == 1:
            return self.loss_x(users=users, pos_items=pos_items, neg_items=neg_items)
        elif self.lb_type == 2:
            return self.loss_v(users=users, pos_items=pos_items, neg_items=neg_items)
        
    def forward(self, x, t, item_content):
        x = x.to(self.device)
        t = t.to(self.device)
        if item_content is not None:
            item_content = item_content.to(self.device)
            # item_content_enhanced = self.cond_encoder(item_content)
            item_content_enhanced = self.latent_encoder.latent_rep(item_content)
            return self.net(x, t, item_content, item_content_enhanced)
        else:
            return self.net(x, t, item_content)

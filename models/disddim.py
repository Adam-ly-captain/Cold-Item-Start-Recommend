from .base import ColdItemStartModel, MLP, BaseComponent, ColdItemStartPipelineModel
from utils.metrics import plot_single_item_embedding_trajectory
from utils.criterion import *

import numpy as np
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
        if len(x.shape) > 2:
            h = x.transpose(1, 2)      # [B, 256, 16]
            h = self.norm(h)           # BN over embedding dim
            h = h.transpose(1, 2)      # back to [B, 16, 256]
        else:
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
    
    
class DiTPriorBlock(nn.Module):
    def __init__(self, hidden_dim, latent_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        # 把 (p_mu, p_logvar) → gamma, beta
        self.prior_proj = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim * 2),
            nn.Tanh()   # ⚠️ 非常重要：约束 scale
        )

    def forward(self, h, p_mu, p_logvar):
        h_norm = self.norm(h)

        prior = torch.cat([p_mu, p_logvar], dim=-1)
        gamma, beta = self.prior_proj(prior).chunk(2, dim=-1)

        h_mod = h_norm * (1 + gamma) + beta
        return h + self.mlp(h_mod)


class CrossAttention(BaseComponent):
    def __init__(self, dim, num_heads=2, dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, t_emb, c_emb):
        """
        t_emb: (B, D)
        c_emb: (B, D) or (B, N, D)
        """
        B, D = t_emb.shape

        if c_emb.dim() == 2:
            c_emb = c_emb.unsqueeze(1)  # (B, 1, D)

        # Q: time, K/V: content
        q = self.to_q(t_emb).view(B, 1, self.num_heads, self.head_dim)
        k = self.to_k(c_emb).view(B, -1, self.num_heads, self.head_dim)
        v = self.to_v(c_emb).view(B, -1, self.num_heads, self.head_dim)

        # (B, H, 1, Dh)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        # attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)  # (B, H, 1, Dh)
        out = out.permute(0, 2, 1, 3).reshape(B, D)

        return self.out_proj(out)


class TimePyramidCondition(BaseComponent):
    """
    时间金字塔条件模块：根据去噪阶段动态调整 content condition 的粒度

    核心思想：
    - 高噪声阶段（t大）：使用粗粒度/全局语义信息
    - 低噪声阶段（t小）：使用细粒度/局部细节信息

    Args:
        content_dim: content 特征维度
        cond_dim: 输出条件维度
        num_levels: 金字塔层数（不同粒度的数量）
        T: 总时间步数
        mode: 'hard' 硬编码选择 | 'soft' 软加权 | 'gated' 门控动态学习
    """
    def __init__(
        self,
        content_dim: int,
        cond_dim: int,
        num_levels: int = 3,
        T: int = 1000,
        mode: str = 'soft'
    ):
        super().__init__()
        self.content_dim = content_dim
        self.cond_dim = cond_dim
        self.num_levels = num_levels
        self.T = T
        self.mode = mode

        # 多层级 content projection heads
        # Level 0: 最粗粒度（全局语义）
        # Level L-1: 最细粒度（局部细节）
        self.level_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(content_dim, cond_dim),
                # nn.BatchNorm1d(cond_dim),
                nn.ReLU() if i < num_levels - 1 else nn.Identity()  # 最后一层不加激活，保留细节
            )
            for i in range(num_levels)
        ])

        # 不同粒度的 "模糊" 程度（通过 dropout 或 pooling 模拟）
        self.level_dropout = nn.ModuleList([
            nn.Dropout(p=0.3 * (num_levels - 1 - i) / (num_levels - 1))  # level 0 dropout 最大
            for i in range(num_levels)
        ])

        if mode == 'gated':
            # 门控模式：用 t_emb 动态学习各层级权重
            self.time_to_gate = nn.Sequential(
                nn.Linear(cond_dim, num_levels),
                nn.Softmax(dim=-1)
            )
        elif mode == 'soft':
            # 软加权模式：基于 t 的位置计算软权重
            pass
        # hard 模式不需要额外参数

    def _select_level_hard(self, t: torch.Tensor) -> torch.Tensor:
        """硬编码：根据 t 直接选择某一层级"""
        # t ∈ [0, T-1], 映射到 level ∈ [0, L-1]
        # t 大 → level 小（粗粒度）
        # t 小 → level 大（细粒度）
        level = ((self.T - 1 - t.float()) / self.T * self.num_levels).long()
        level = torch.clamp(level, 0, self.num_levels - 1)
        return level

    def _compute_soft_weights(self, t: torch.Tensor) -> torch.Tensor:
        """软加权：计算各层级的连续权重"""
        # 归一化 t 到 [0, 1]，t=T-1 对应 0，t=0 对应 1
        t_normalized = (self.T - 1 - t.float()) / (self.T - 1)  # [B]

        # 计算每个 level 的中心位置
        level_centers = torch.linspace(0, 1, self.num_levels, device=t.device)  # [L]

        # 用高斯核计算软权重
        sigma = 1.0 / self.num_levels
        # t_normalized: [B], level_centers: [L] → distances: [B, L]
        distances = (t_normalized.unsqueeze(-1) - level_centers.unsqueeze(0)) ** 2
        weights = torch.exp(-distances / (2 * sigma ** 2))
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)  # 归一化

        return weights  # [B, L]

    def forward(self, t: torch.Tensor, c: torch.Tensor, t_emb: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            t: 时间步 [B] (long tensor, 0 ~ T-1)
            c: content 特征 [B, content_dim]
            t_emb: 时间嵌入 [B, cond_dim]，仅 gated 模式需要

        Returns:
            c_pyramid: 金字塔条件 [B, cond_dim]
        """
        batch_size = c.shape[0]
        device = c.device

        # 计算所有层级的表示
        level_outputs = []
        for i, (proj, drop) in enumerate(zip(self.level_projectors, self.level_dropout)):
            c_level = proj(c)
            c_level = drop(c_level)  # 粗粒度层 dropout 更多
            level_outputs.append(c_level)

        level_outputs = torch.stack(level_outputs, dim=1)  # [B, L, cond_dim]

        if self.mode == 'hard':
            # 硬选择
            levels = self._select_level_hard(t)  # [B]
            # 用 gather 选择对应层级
            levels_expanded = levels.view(batch_size, 1, 1).expand(-1, -1, self.cond_dim)
            c_pyramid = level_outputs.gather(1, levels_expanded).squeeze(1)  # [B, cond_dim]

        elif self.mode == 'soft':
            # 软加权
            weights = self._compute_soft_weights(t)  # [B, L]
            c_pyramid = (weights.unsqueeze(-1) * level_outputs).sum(dim=1)  # [B, cond_dim]

        elif self.mode == 'gated':
            # 门控动态学习
            assert t_emb is not None, "gated mode requires t_emb"
            gate_weights = self.time_to_gate(t_emb)  # [B, L]
            c_pyramid = (gate_weights.unsqueeze(-1) * level_outputs).sum(dim=1)  # [B, cond_dim]

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        return c_pyramid


class TimePyramidConditionV2(BaseComponent):
    """
    V2: 更轻量的实现，不使用多个 projection head，而是用单个 encoder + 时间调制

    思路：同一个 content embedding，通过时间步控制其 "清晰度"
    - t 大时：加更多噪声/dropout，信息更模糊
    - t 小时：保持原样，信息更清晰
    """
    def __init__(
        self,
        content_dim: int,
        cond_dim: int,
        T: int = 1000,
    ):
        super().__init__()
        self.content_dim = content_dim
        self.cond_dim = cond_dim
        self.T = T

        self.content_proj = nn.Linear(content_dim, cond_dim)

        # 时间调制：控制 scale 和 shift
        self.time_modulator = nn.Sequential(
            nn.Linear(cond_dim, cond_dim * 2),
            nn.Tanh()  # 约束范围
        )

        # 时间相关的 dropout rate 预测
        self.time_to_dropout = nn.Sequential(
            nn.Linear(cond_dim, 1),
            nn.Sigmoid()  # 输出 [0, 1] 的 dropout rate
        )

    def forward(self, t: torch.Tensor, c: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: 时间步 [B]
            c: content [B, content_dim]
            t_emb: 时间嵌入 [B, cond_dim]
        """
        c_emb = self.content_proj(c)  # [B, cond_dim]

        # 时间调制
        mod = self.time_modulator(t_emb)
        scale, shift = mod.chunk(2, dim=-1)
        c_modulated = c_emb * (1 + scale) + shift

        # 时间相关 dropout（训练时）
        if self.training:
            dropout_rate = self.time_to_dropout(t_emb).squeeze(-1)  # [B]
            # 根据 t 动态 dropout
            mask = torch.rand_like(c_modulated) > dropout_rate.unsqueeze(-1)
            c_modulated = c_modulated * mask / (1 - dropout_rate.unsqueeze(-1) + 1e-8)

        return c_modulated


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
        # self.mlp = nn.Sequential(
        #     nn.Linear(hidden_dim + cond_dim, block_hidden_dim),
        #     nn.ReLU(),
        #     nn.Linear(block_hidden_dim, hidden_dim)
        # )
        # self.cond_gate = nn.Sequential(
        #     nn.Linear(cond_dim, 2),
        #     nn.Sigmoid()
        # )
        # self.self_attn = nn.MultiheadAttention(cond_dim, num_heads=4, batch_first=True)
        # self.z_decoder = nn.Linear(emb_dim + dc_dim, cond_dim)
        
        # 时间调制：控制 z 的影响力（早期去噪时 z 更重要）
        # self.time_gate = nn.Sequential(
        #     nn.Linear(cond_dim, 1),
        #     nn.Sigmoid()
        # )
        # self.ct_encoder = nn.Linear(cond_dim * 2, cond_dim)
        
        # self.cross_attn = CrossAttention(dim=cond_dim)
        
        # c 和 z 的双线性交互
        # self.cz_bilinear = nn.Bilinear(cond_dim, cond_dim, cond_dim)
        
        # # 最终条件融合
        # self.cond_fusion = nn.Sequential(
        #     nn.Linear(cond_dim * 2, cond_dim),
        #     nn.LayerNorm(cond_dim),
        #     nn.GELU()
        # )
        # self.prior_block = DiTPriorBlock(hidden_dim=hidden_dim, latent_dim=dc_dim)
        # self.prior_eps_proj = nn.Sequential(
        #     nn.Linear(emb_dim + hidden_dim, hidden_dim),
        #     nn.GELU(),
        #     nn.Linear(hidden_dim, emb_dim)
        # )
        self.content_mlp_2 = nn.Linear(content_dim, cond_dim)
        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c, z=None, p_mu=None, p_logvar=None, cvae_emb=None):
        # classifier-free guidance friendly
        # print(z.std(), z.mean())
        if c is None:
            c = torch.zeros(x.size(0), self.content_mlp.in_features, device=x.device)

        t_emb = self.time_mlp(t)
        c_emb = self.content_mlp(c)
        cond = t_emb + c_emb
        # c_emb_2 = self.content_mlp_2(c)
        # ct_emb = self.ct_encoder(torch.concat([c_emb, t_emb], dim=-1))
        # gated = self.time_gate(t_emb)
        # cond = t_emb + gated * c_emb + (1 - gated) * ct_emb
        # cond = t_emb + c_emb + c_emb_2
        # cond = torch.cat([
        #     t_emb, c_emb,
        #     t_emb * c_emb,
        # ], dim=-1)
        # z_emb = self.z_mlp(cvae_emb)
        # if z is not None:
        #     z_emb = self.z_mlp(z)  # prior latent space
        # cond = torch.concat([t_emb, c_emb, self.cross_attn(t_emb, c_emb)], dim=-1)
        
        # 简单融合：直接拼接
        # item_content_enhanced = torch.cat([item_content, z], dim=-1)
        
        # 1. 时间门控：控制 z 的影响力
        # gate = self.time_gate(t_emb)  # [B, cond_dim], 值在 [0, 1]
        # z_gated = z_emb * gate        # 时间步大时 z 影响更大
        # cond = t_emb + c_emb + z_gated
        
        # cond = torch.concat([t_emb, c_emb, z_gated], dim=-1)
        # 2. c 和 z 的交互
        # cz_interact = self.cz_bilinear(c_emb, z_gated)  # 双线性交互
        
        # 3. 融合所有条件
        # cond = torch.concat([t_emb, cz_interact], dim=-1)
        # cond = self.cond_fusion(cond)
        
        # z_recon = torch.concat([c_emb, z_emb], dim=-1)
        # prior = self.z_decoder(z_recon)
        # cz_interact = self.cz_bilinear(c_emb, prior)  # 双线性交互
        # cond = t_emb + cz_interact
        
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
        # h_cz = self.input_proj(x)
        # for block in self.blocks:
        #     h_cz = block(h_cz, cond)
        #     if p_mu is not None and p_logvar is not None:
        #         h_cz = self.prior_block(h_cz, p_mu, p_logvar)

        # cond = torch.concat([t_emb, c_emb, z_gated], dim=-1)
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, cond)
        
        # h = self.mlp(torch.concat([h, cond], dim=-1))
            # if p_mu is not None and p_logvar is not None:
            #     h = self.prior_block(h, p_mu, p_logvar)
        
        # h = h + self.time_gate(t_emb) * z_emb
        
        # if p_mu is not None:
        #     print(f"p_mu mean: {p_mu.mean():.4f}, std: {p_mu.std():.4f}")  # 检查值是否合理
        #     print(f"gate mean: {gate.mean():.4f}")  # 时间门控值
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


class DiffusionMLPPyramid(BaseComponent):
    """
    带时间金字塔条件的 DiffusionMLP

    集成 TimePyramidCondition，根据去噪阶段动态调整 content 的粒度
    """
    def __init__(
        self,
        emb_dim,                  # item embedding dim
        hidden_dim,               # hidden dim
        time_emb_dim,
        content_dim,
        dc_dim=64,
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None,
        # pyramid 参数
        num_levels=3,
        T=1000,
        pyramid_mode='soft',      # 'hard', 'soft', 'gated'
    ):
        super().__init__()
        self.T = T

        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)

        # 使用金字塔条件替代简单的 content_mlp
        self.content_pyramid = TimePyramidCondition(
            content_dim=content_dim,
            cond_dim=cond_dim,
            num_levels=num_levels,
            T=T,
            mode=pyramid_mode
        )

        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            DiffusionBlock(hidden_dim, cond_dim, block_hidden_dim)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c, z=None, p_mu=None, p_logvar=None, cvae_emb=None):
        if c is None:
            c = torch.zeros(x.size(0), self.content_pyramid.content_dim, device=x.device)

        t_emb = self.time_mlp(t)

        # 金字塔条件：根据时间步选择不同粒度的 content 表示
        c_emb = self.content_pyramid(t, c, t_emb)

        cond = t_emb + c_emb

        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, cond)

        return self.output_proj(h)


class DiffusionMLPPyramidV2(BaseComponent):
    """
    V2: 每层 block 使用不同粒度的 content condition

    更激进的设计：浅层用粗粒度，深层用细粒度
    类似于 U-Net 的跳跃连接思想
    """
    def __init__(
        self,
        emb_dim,
        hidden_dim,
        time_emb_dim,
        content_dim,
        dc_dim=64,
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None,
        T=1000,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.T = T

        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)

        # 每层一个 content projector，从粗到细
        self.layer_content_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(content_dim, cond_dim),
                nn.BatchNorm1d(cond_dim),
                nn.GELU() if i < num_layers - 1 else nn.Identity(),
                nn.Dropout(p=0.1 * (num_layers - 1 - i) / max(num_layers - 1, 1))  # 浅层 dropout 大
            )
            for i in range(num_layers)
        ])

        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            DiffusionBlock(hidden_dim, cond_dim, block_hidden_dim)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c, z=None, p_mu=None, p_logvar=None, cvae_emb=None):
        if c is None:
            batch_size = x.size(0)
            c = torch.zeros(batch_size, self.layer_content_projs[0][0].in_features, device=x.device)

        t_emb = self.time_mlp(t)
        h = self.input_proj(x)

        for i, (block, c_proj) in enumerate(zip(self.blocks, self.layer_content_projs)):
            # 每层使用不同粒度的 content condition
            c_emb_i = c_proj(c)
            cond_i = t_emb + c_emb_i
            h = block(h, cond_i)

        return self.output_proj(h)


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
        self.kl_loss_weight = float(self.model_config.get("cvae_kl_loss_weight", 1e-3))
        self.std_weight     = float(self.model_config.get("cvae_std_weight", 1.0))

    def _build(self):
        self.emb_dim = self.all_items_emb.shape[1]
        
        # posterior net
        self.q_encoder = MLP(
            input_dim=self.emb_dim + self.side_info_dim,
            # input_dim=self.side_info_dim,
            hidden_dim=self.latent_dim,
            output_dim=self.latent_dim[-1] * 2,  # mean and logvar
            # output_dim=self.latent_dim[-1],  # AE
            act_class=nn.ReLU,
            use_bn=False
        )
        
        # prior net
        self.p_encoder = MLP(
            input_dim=self.side_info_dim,
            hidden_dim=self.latent_dim,
            output_dim=self.latent_dim[-1] * 2,  # mean and logvar
            act_class=nn.ReLU,
            use_bn=False
        )

        self.decoder = MLP(
            input_dim=self.latent_dim[-1] + self.side_info_dim,
            # input_dim=self.latent_dim[-1],
            hidden_dim=self.latent_dim,
            output_dim=self.emb_dim,
            act_class=nn.ReLU,
            use_bn=False
        )
        
        return self

    def reparameterize(self, mu, logvar, std_weight=1.0):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std * std_weight

    def loss(self, x, side_info):
        h = self.q_encoder(torch.cat([x, side_info], dim=-1))
        # h = self.q_encoder(side_info)
        q_mu, q_logvar = h.chunk(2, dim=-1)
        p_mu, p_logvar = self.p_encoder(side_info).chunk(2, dim=-1)
        z_q = self.reparameterize(q_mu, q_logvar)
        kl_loss = kl_divergence_gaussian_v2(q_mu, q_logvar, p_mu, p_logvar) * self.kl_loss_weight
        recon = self.decoder(torch.cat([z_q, side_info], dim=-1))
        # recon = self.decoder(h)
        recon_loss = mse_cold_items(recon, x)

        return {
            "loss": recon_loss + kl_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss
        }

    def latent_rep(self, side_info):
        h = self.p_encoder(side_info)
        # h = self.q_encoder(side_info)
        p_mu, p_logvar = h.chunk(2, dim=-1)
        z_p = self.reparameterize(p_mu, p_logvar, std_weight=1.0)
        return z_p, p_mu, p_logvar

    def forward(self, side_info):
        h = self.p_encoder(side_info)
        # h = self.q_encoder(side_info)
        p_mu, p_logvar = h.chunk(2, dim=-1)
        z_p = self.reparameterize(p_mu, p_logvar, std_weight=self.std_weight)
        recon = self.decoder(torch.cat([z_p, side_info], dim=-1))
        # recon = self.decoder(h)
        return recon


class SoftMoEContentEncoder(BaseComponent):
    def __init__(self, dim, hidden_dim, num_experts=4):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Linear(dim, hidden_dim) for _ in range(num_experts)
        ])
        self.router = nn.Sequential(
            nn.Linear(dim, num_experts),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        weights = self.router(x)   # [B, K]
        outputs = torch.stack(
            [e(x) for e in self.experts], dim=1
        )                           # [B, K, D]
        return (weights.unsqueeze(-1) * outputs).sum(dim=1)
    
    
class ContentZMoE(nn.Module):
    def __init__(self, content_dim, z_dim, hidden_dim, num_experts=4):
        super().__init__()

        # experts：大多数只看 content
        self.content_experts = nn.ModuleList([
            nn.Linear(content_dim, hidden_dim)
            for _ in range(num_experts - 1)
        ])

        # 只有 1 个 expert 看 z
        self.z_expert = nn.Linear(z_dim, hidden_dim)

        # router 只看 content（非常关键）
        self.router = nn.Sequential(
            nn.Linear(content_dim, num_experts),
            nn.Softmax(dim=-1)
        )

    def forward(self, content, z):
        weights = self.router(content)  # [B, K]

        outputs = []
        for e in self.content_experts:
            outputs.append(e(content))
        outputs.append(self.z_expert(z.detach()))  # z detach！

        outputs = torch.stack(outputs, dim=1)  # [B, K, D]
        return (weights.unsqueeze(-1) * outputs).sum(dim=1)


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
        self.S       = self.model_config.get("S", self.T // 4)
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
        self.cf_nce_weight       = float(self.model_config.get("cf_nce_weight", 0.0))
        self.cf_bpr_weight       = float(self.model_config.get("cf_bpr_weight", 0.0))
        self.al_loss_weight_dict = self.model_config.get("al_loss", {})
        self.al_loss_weight      = float(self.al_loss_weight_dict.get("al_loss_weight", 0.0))
        self.rating_loss_weight  = float(self.al_loss_weight_dict.get("rating_loss_weight", 1.0))
        self.ranking_loss_weight = float(self.al_loss_weight_dict.get("ranking_loss_weight", 0.0))
        self.ida_loss_weight     = float(self.al_loss_weight_dict.get("ida_loss_weight", 0.0))
        self.uni_loss_weight     = float(self.model_config.get("uni_loss_weight", 0.0))
        self.rank_loss_weight    = float(self.model_config.get("rank_loss_weight", 0.0))
        self.kl_loss_weight      = float(self.model_config.get("kl_loss_weight", 0.000))
        self.cos_loss_weight     = float(self.model_config.get("cos_loss_weight", 0.0))
        self.tra_loss_weight     = float(self.model_config.get("tra_loss_weight", 0))
        self.norm_mae_loss_weight= float(self.model_config.get("norm_mae_loss_weight", 0.0000))
        
        self.noise_scale = 2.5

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
        
        # self.net = DiffusionMLPPyramidV2(
        #     emb_dim=self.backbone_emb_dim, 
        #     hidden_dim=self.mlp_latent_dim, 
        #     time_emb_dim=self.time_emb_dim, 
        #     content_dim=self.side_info_dim, 
        #     dc_dim=self.dc_output_dim,
        #     # content_dim=self.side_info_dim + self.backbone_emb_dim, 
        #     cond_dim=self.cond_dim, 
        #     num_layers=self.num_mlp_layers,
        #     block_hidden_dim=self.block_hidden_dim,
        #     T=self.T
        # )
        
        
        # self.cond_encoder = DisDDIMDistanceCondition(
        #     model_config=self.model_config,
        #     dataset_config=self.dataset_config,
        #     **self.args
        # )
        # self.pipeline_models.append(self.cond_encoder)
        
        # self.latent_encoder = DisDDIMCVAE(
        #     model_config=self.model_config,
        #     dataset_config=self.dataset_config,
        #     **self.args
        # )
        # self.pipeline_models.append(self.latent_encoder)
        
        # self.moe = ContentZMoE(
        #     content_dim=self.side_info_dim,
        #     z_dim=self.backbone_emb_dim,
        #     hidden_dim=self.side_info_dim
        # )
    
    def get_index_from_list(self, vals, time_step, x_shape):
        """
        Returns a specific index t of a passed list of values vals
        while considering the batch dimension.
        """
        batch_size = time_step.shape[0]
        out = vals.gather(-1, time_step)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(time_step.device)

    def denoise_x_step(self, x_t, t, t_next, item_content, eta=0.0):
        x_0 = self.forward(x_t, t, item_content)
        if t_next[0].item() < 0:
            return x_0

        alpha_t = self.get_index_from_list(self.alphas_cumprod, t, x_t.shape)
        alpha_next = self.get_index_from_list(self.alphas_cumprod, t_next, x_t.shape)

        eps = (x_t - torch.sqrt(alpha_t) * x_0) / torch.sqrt(1 - alpha_t)

        # DDIM variance
        sigma_t = (
            eta
            * torch.sqrt((1 - alpha_t / alpha_next) * (1 - alpha_next) / (1 - alpha_t))
        )

        noise = torch.randn_like(x_t)

        x_next = (
            torch.sqrt(alpha_next) * x_0
            + torch.sqrt(1 - alpha_next - sigma_t ** 2) * eps
            + sigma_t * noise
        )
        return x_next
    
    # def denoise_x_step(self, x_t, t, t_next, item_content):
    #     x_0 = self.forward(x_t, t, item_content)
    #     if t_next[0].item() < 0:
    #         return x_0

    #     alpha_t = self.get_index_from_list(self.alphas_cumprod, t, x_t.shape)
    #     alpha_next = self.get_index_from_list(self.alphas_cumprod, t_next, x_t.shape)

    #     eps = (x_t - torch.sqrt(alpha_t) * x_0) / torch.sqrt(1 - alpha_t)

    #     x_next = (
    #         torch.sqrt(alpha_next) * x_0
    #         + torch.sqrt(1 - alpha_next) * eps
    #     )
    #     return x_next
    
    # def denoise_x_step(self, x_t, t, t_next, item_content):
    #     """
    #     DDIM-style denoising with CVAE prior
    #     """
    #     x_0_pred = self.forward(x_t, t, item_content)

    #     if t_next[0].item() < 0:
    #         return x_0_pred

    #     alpha_next = self.get_index_from_list(
    #         self.alphas_cumprod, t_next, x_t.shape
    #     )

    #     # fixed CVAE prior noise
    #     z_prior, _, _ = self.latent_encoder.latent_rep(item_content)

    #     x_next = (
    #         torch.sqrt(alpha_next) * x_0_pred
    #         + torch.sqrt(1 - alpha_next) * z_prior
    #     )
    #     return x_next
    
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
        target_item_id = self.cold_items[1]
        for batch_idx in tqdm.tqdm(range(math.ceil(len(self.cold_items) / self.sample_batch_size)), desc="Sampling cold item embeddings"):
            cold_items_ids = self.cold_items[batch_idx * self.sample_batch_size : (batch_idx + 1) * self.sample_batch_size]
            item_content = self.all_feature[cold_items_ids].to(self.device)
            x = torch.randn(item_content.shape[0], self.backbone_emb_dim).to(self.device)
            if target_item_id in cold_items_ids:
                idx = np.where(cold_items_ids == target_item_id)[0][0]
                embedding_list = [x[idx].cpu().tolist()]
                cold_item_id = cold_items_ids[0]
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
                if target_item_id in cold_items_ids:
                    embedding_list.append(x[idx].cpu().tolist())
            if batch_idx == 0:
                all_cold_item_embeddings = x
            else:
                all_cold_item_embeddings = torch.cat((all_cold_item_embeddings, x), dim=0)

        assert all_cold_item_embeddings.shape[0] == len(self.cold_items), "Sampled cold item embeddings size mismatch!"
        plot_single_item_embedding_trajectory(
            item_embedding_list=embedding_list, 
            gt_embedding=self.all_items_emb[cold_item_id].cpu(), 
            save_fig_name=f"recon_item_trajectory_{self.lb_type}", 
            dataset_name=self.args["dataset"], 
            model_name=self.args["model"]
        )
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
        # noise, _, _ = self.latent_encoder.latent_rep(item_content)  # stop from CVAE prior structure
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
        
        if self.kl_loss_weight > 0:
            alpha_t = self.get_index_from_list(self.alphas_cumprod, t, x_t.shape)
            eps = (x_t - torch.sqrt(alpha_t) * x_0_pred) / torch.sqrt(1 - alpha_t)
            kl_loss = mse_cold_items(eps, noise) * self.kl_loss_weight
            loss_dict["kl_loss"] = kl_loss
            total_loss += kl_loss
            
        if self.norm_mae_loss_weight > 0:
            x_0_norm = torch.norm(x_0, dim=1, keepdim=True, p=1)
            x_0_pred_norm = torch.norm(x_0_pred, dim=1, keepdim=True, p=1)
            norm_mae_loss = nn.functional.mse_loss(x_0_pred_norm, x_0_norm) * self.norm_mae_loss_weight
            loss_dict["norm_mae_loss"] = norm_mae_loss
            total_loss += norm_mae_loss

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
            # ss_loss = mse_cold_items(gen_pos_scores, true_pos_scores) * self.ss_loss_weight
            
            # 只计算对角线：每个 user 对其正样本 item 的分数
            true_pos_scores = F.cosine_similarity(user_embedding, x_0, dim=-1)
            gen_pos_scores  = F.cosine_similarity(user_embedding, x_0_pred, dim=-1)
            
            ss_loss = F.mse_loss(gen_pos_scores, true_pos_scores) * self.ss_loss_weight
                
            # mean_true_scores = true_pos_scores.mean()
            # mean_gen_scores = gen_pos_scores.mean()
            # var_true_scores = true_pos_scores.var()
            # var_gen_scores = gen_pos_scores.var()
            # ss_var_loss  = mse_cold_items(var_true_scores, var_gen_scores) * self.ss_loss_weight
            # ss_mean_loss = mse_cold_items(mean_true_scores, mean_gen_scores) * self.ss_loss_weight
            # loss_dict["ss_loss"] = ss_var_loss + ss_mean_loss
            # total_loss += ss_var_loss + ss_mean_lossif self.ss_loss_weight > 0:
            
            # # 正样本 score
            # true_pos_scores = (user_embedding * x_0).sum(dim=-1)           # [batch]
            # gen_pos_scores  = (user_embedding * x_0_pred).sum(dim=-1)      # [batch]
            
            # ss_loss = F.mse_loss(gen_pos_scores, true_pos_scores) * self.ss_loss_weight
            
            # 负样本 score
            # neg_x_0_flat = neg_x_0.view(neg_x_0.shape[0], -1)  # [batch, dim]
            # neg_x_0_flat = neg_x_0
            # neg_x_t = sqrt_alphas_cumprod_t.unsqueeze(-1) * neg_x_0_flat.to(self.device) + \
            #     sqrt_one_minus_alphas_cumprod_t.unsqueeze(-1) * torch.randn_like(neg_x_0).to(self.device)
            
            # # neg_item_content_flat = neg_item_content.view(neg_item_content.shape[0], -1)
            # neg_item_content_flat = neg_item_content
            # neg_x_0_pred = self.forward(neg_x_t, t.unsqueeze(-1), neg_item_content_flat)
            
            # true_neg_scores = user_embedding * neg_x_0_flat.T  # [batch]
            # gen_neg_scores = user_embedding * neg_x_0_pred
            
            
            
            # # 排序保持：正样本 score 差距应该一致
            # true_margin = true_pos_scores - true_neg_scores    # teacher 的排序差距
            # gen_margin  = gen_pos_scores - true_neg_scores     # student 的排序差距
            
            # # Margin Ranking Loss：保持相对排序
            # ss_loss = F.mse_loss(gen_margin, true_margin) * self.ss_loss_weight
            # ss_loss = F.margin_ranking_loss(
            #     gen_pos_scores,
            #     true_neg_scores,
            #     torch.ones_like(gen_pos_scores),
            #     margin=0.1
            # )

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
            # cf_nce_loss = sim_info_nce(user_embedding, x_0_pred, neg_x_0, self.cf_tau) * self.cf_nce_weight
            # neg_x_0_flat = neg_x_0.view(neg_x_0.shape[0], -1)
            neg_x_0_flat = neg_x_0
            neg_x_t = sqrt_alphas_cumprod_t.unsqueeze(-1) * neg_x_0_flat.to(self.device) + \
                sqrt_one_minus_alphas_cumprod_t.unsqueeze(-1) * torch.randn_like(neg_x_0).to(self.device)
            
            # neg_item_content_flat = neg_item_content.view(neg_item_content.shape[0], -1)
            neg_item_content_flat = neg_item_content
            neg_x_0_pred = self.forward(neg_x_t, t.unsqueeze(-1), neg_item_content_flat)
            cf_nce_loss = sim_info_nce(user_embedding, x_0_pred, neg_x_0_pred, self.cf_tau) * self.cf_nce_weight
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
        
        if self.rank_loss_weight > 0:
            neg_x_0_flat = neg_x_0.view(neg_x_0.shape[0], -1)
            true_pos = (user_embedding * x_0).sum(dim=-1)
            true_neg = (user_embedding * neg_x_0_flat).sum(dim=-1)

            # ranking direction label ∈ {0, 1}
            rank_label = (true_pos > true_neg).float().detach()

            gen_pos = (user_embedding * x_0_pred).sum(dim=-1)
            gen_neg = (user_embedding * neg_x_0_flat).sum(dim=-1)

            rank_logit = gen_pos - gen_neg
            
            rank_bce_loss = F.binary_cross_entropy_with_logits(
                rank_logit,
                rank_label
            )

            rank_bce_loss = rank_bce_loss * self.rank_loss_weight
            loss_dict["rank_bce_loss"] = rank_bce_loss
            total_loss += rank_bce_loss
            
        if self.cos_loss_weight > 0:
            cos_loss = F.cosine_embedding_loss(x_0_pred, x_0, torch.ones(x_0.shape[0], device=self.device))
            cos_loss = cos_loss * self.cos_loss_weight
            loss_dict["cos_loss"] = cos_loss
            total_loss += cos_loss
            
        if self.tra_loss_weight > 0:
            # 采样两个有间隔的时间步（间隔 = T / S，对应实际采样步长）
            step_gap = max(self.T // self.S, 10)  # 至少间隔10步，保证有差异
            t1 = torch.randint(step_gap, self.T, (batch_size,), device=self.device)
            t2 = t1 - step_gap  # 间隔 step_gap 步

            # 使用相同的噪声，确保轨迹在同一条路径上
            noise = torch.randn_like(x_0)

            # 两个时间步的噪声样本
            sqrt_alpha_t1 = self.get_index_from_list(self.sqrt_alphas_cumprod, t1, x_0.shape)
            sqrt_one_minus_t1 = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t1, x_0.shape)
            x_t1 = sqrt_alpha_t1 * x_0 + sqrt_one_minus_t1 * noise

            sqrt_alpha_t2 = self.get_index_from_list(self.sqrt_alphas_cumprod, t2, x_0.shape)
            sqrt_one_minus_t2 = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t2, x_0.shape)
            x_t2 = sqrt_alpha_t2 * x_0 + sqrt_one_minus_t2 * noise

            # 两个时间步的预测应该指向同一个目标 x_0
            x0_pred_t1 = self.forward(x_t1, t1, item_content)
            x0_pred_t2 = self.forward(x_t2, t2, item_content)

            # 轨迹一致性：不同时间步的 x0 预测应该都接近真实 x_0
            # 方案1：两个预测互相一致
            tra_loss = F.mse_loss(x0_pred_t1, x0_pred_t2) * self.tra_loss_weight

            # 方案2（可选）：两个预测都要接近 x_0，更强的约束
            # tra_loss = (F.mse_loss(x0_pred_t1, x_0) + F.mse_loss(x0_pred_t2, x_0)) * self.tra_loss_weight * 0.5
            loss_dict["tra_loss"] = tra_loss
            total_loss += tra_loss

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
            
            # z, p_mu, p_logvar = self.latent_encoder.latent_rep(item_content)
            # cvae_emb = self.latent_encoder.decoder(torch.concat([z, item_content], dim=-1))
            
            # z = self.latent_encoder.latent_rep(item_content)
            # item_content_enhanced = self.latent_encoder(item_content)
            # item_content_enhanced = self.moe(item_content, item_content_enhanced)
            # return self.net(x, t, item_content, z, p_mu, p_logvar)
            # return self.net(x, t, item_content, item_content_enhanced)
            # item_content_enhanced = self.moe(item_content, z)
            return self.net(x, t, item_content, None, None, None, None)
            # z0 = torch.zeros_like(z)
            # x_hat_1 = self.latent_encoder.decoder(torch.concat([item_content, z], dim=-1))
            # x_hat_2 = self.latent_encoder.decoder(torch.concat([item_content, z0], dim=-1))
            # print(torch.norm(x_hat_1 - x_hat_2))
            # out_1 = self.net(x, t, item_content)
            # out_2 = self.net(x, t, z, is_c=False)

            return self.net(x, t, item_content, z, p_mu, p_logvar, cvae_emb)
        else:
            return self.net(x, t, item_content)

from .base import ColdItemStartModel, MLP, BaseComponent
from utils.criterion import *

import torch.nn as nn
import torch
import torch.nn.functional as F
import math
import tqdm
from enum import IntEnum


class TrainingStage(IntEnum):
    """三阶段训练的阶段枚举"""
    DDIM_WARMUP = 1       # 阶段1: 冻结 Refiner，只训练 DDIM
    REFINER_TRAIN = 2     # 阶段2: 冻结 DDIM，只训练 Refiner
    JOINT_FINETUNE = 3    # 阶段3: 联合微调，全梯度回传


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
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None
    ):
        super().__init__()

        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)
        # self.time_attention = TimeSelfAttention(time_emb_dim, cond_dim)
        self.content_mlp = nn.Linear(content_dim, cond_dim)
        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            DiffusionBlock(hidden_dim, cond_dim, block_hidden_dim)
            # DiffusionBlockV2(hidden_dim, cond_dim)
            for _ in range(num_layers)
        ])

        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c):
        # classifier-free guidance friendly
        if c is None:
            c = torch.zeros(x.size(0), self.content_mlp.in_features, device=x.device)

        t_emb = self.time_mlp(t)
        c_emb = self.content_mlp(c)

        cond = t_emb + c_emb   # time + side info jointly condition, best performance
        # cond = torch.cat([t_emb, c_emb], dim=-1)  # concatenate time and side info as condition
        # cond = t_emb * c_emb  # element-wise product as condition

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


class GeometricRefiner(BaseComponent):
    """
    Geometric Refiner: 基于 Transformer Encoder 的几何精炼模块

    核心功能：
    1. 接收 DDIM 生成的 x_0 预测，通过 Transformer 进行几何精炼
    2. 生成 64x64 Attention 矩阵，用于 Structure Loss 计算
    3. 支持 Attention Matching，强制生成的注意力权重分布逼近真实向量的分布
    """
    def __init__(
        self,
        emb_dim,              # 输入 embedding 维度
        hidden_dim=256,       # Transformer 隐藏层维度
        num_heads=8,          # 多头注意力头数
        num_layers=2,         # Transformer 层数
        dropout=0.1,          # Dropout 率
        content_dim=64,       # Content (side info) 维度
    ):
        super().__init__()

        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # 将 embedding 分割成 64 个 token 进行处理
        # 假设 emb_dim 可以被 64 整除，否则需要 padding
        self.num_tokens = 64
        self.token_dim = emb_dim // self.num_tokens if emb_dim >= self.num_tokens else 1

        # 如果 emb_dim 不能被 64 整除，需要投影
        if emb_dim != self.num_tokens * self.token_dim:
            self.need_projection = True
            self.input_proj = nn.Linear(emb_dim, self.num_tokens * self.token_dim)
            self.output_proj = nn.Linear(self.num_tokens * self.token_dim, emb_dim)
        else:
            self.need_projection = False
            self.input_proj = nn.Identity()
            self.output_proj = nn.Identity()

        # Token embedding 提升维度
        self.token_embedding = nn.Linear(self.token_dim, hidden_dim)

        # Content condition 投影
        self.content_proj = nn.Linear(content_dim, hidden_dim)

        # 可学习的位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_tokens, hidden_dim) * 0.02)

        # Transformer Encoder 层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出投影回 token_dim
        self.output_token_proj = nn.Linear(hidden_dim, self.token_dim)

        # Layer Norm
        self.norm = nn.LayerNorm(hidden_dim)

        # 存储最后一层的 attention weights 用于 Attention Matching
        self.last_attention_weights = None

    def forward(self, x_0_pred, content=None, return_attention=False):
        """
        前向传播

        Args:
            x_0_pred: DDIM 预测的 x_0, shape [batch_size, emb_dim]
            content: Content/side info, shape [batch_size, content_dim]
            return_attention: 是否返回 attention 矩阵

        Returns:
            x_0_refined: 精炼后的 x_0, shape [batch_size, emb_dim]
            attention_matrix: (可选) 64x64 attention 矩阵
        """
        batch_size = x_0_pred.shape[0]

        # 投影并 reshape 为 tokens
        x = self.input_proj(x_0_pred)  # [B, num_tokens * token_dim]
        x = x.view(batch_size, self.num_tokens, self.token_dim)  # [B, 64, token_dim]

        # Token embedding
        x = self.token_embedding(x)  # [B, 64, hidden_dim]

        # 添加位置编码
        x = x + self.pos_embedding

        # 添加 content condition (作为全局 bias)
        if content is not None:
            content_emb = self.content_proj(content)  # [B, hidden_dim]
            x = x + content_emb.unsqueeze(1)  # broadcast to all tokens

        # Transformer Encoder
        x = self.transformer(x)  # [B, 64, hidden_dim]

        # 计算 attention 矩阵 (用于 Structure Loss)
        # 使用 normalized 的 token representations 计算 self-attention
        x_norm = self.norm(x)  # [B, 64, hidden_dim]
        attention_matrix = torch.bmm(x_norm, x_norm.transpose(1, 2))  # [B, 64, 64]
        attention_matrix = attention_matrix / math.sqrt(self.hidden_dim)
        attention_matrix = F.softmax(attention_matrix, dim=-1)

        self.last_attention_weights = attention_matrix

        # 输出投影
        x = self.output_token_proj(x)  # [B, 64, token_dim]
        x = x.view(batch_size, -1)  # [B, num_tokens * token_dim]
        x_refined = self.output_proj(x)  # [B, emb_dim]

        # Residual connection: 精炼是在原始预测基础上的修正
        x_refined = x_0_pred + x_refined

        if return_attention:
            return x_refined, attention_matrix
        return x_refined

    def compute_gram_matrix(self, x):
        """
        计算真实 embedding 的 Gram Matrix (自相关矩阵)

        Args:
            x: shape [batch_size, emb_dim]

        Returns:
            gram_matrix: shape [batch_size, 64, 64]
        """
        batch_size = x.shape[0]

        # 投影并 reshape 为 tokens
        x_proj = self.input_proj(x)  # [B, num_tokens * token_dim]
        x_tokens = x_proj.view(batch_size, self.num_tokens, self.token_dim)  # [B, 64, token_dim]

        # 对 tokens 进行 embedding
        x_emb = self.token_embedding(x_tokens)  # [B, 64, hidden_dim]
        x_emb = self.norm(x_emb)

        # 计算 Gram Matrix
        gram = torch.bmm(x_emb, x_emb.transpose(1, 2))  # [B, 64, 64]
        gram = gram / math.sqrt(self.hidden_dim)
        gram = F.softmax(gram, dim=-1)

        return gram


class StructureLoss(nn.Module):
    """
    Structure Loss: 生成的 Attention 矩阵与真实 Embedding 的 Gram Matrix 之间的 MSE
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred_attention, target_gram):
        """
        Args:
            pred_attention: Refiner 输出的 attention 矩阵, [B, 64, 64]
            target_gram: 真实 embedding 的 Gram 矩阵, [B, 64, 64]
        """
        return F.mse_loss(pred_attention, target_gram)


class AttentionMatchingLoss(nn.Module):
    """
    Attention Matching Loss: 强制 DDIM 生成过程中的注意力权重分布逼近真实向量的分布
    使用 KL 散度或 MSE
    """
    def __init__(self, loss_type='mse'):
        super().__init__()
        self.loss_type = loss_type

    def forward(self, pred_attention, target_attention):
        """
        Args:
            pred_attention: 预测的 attention 分布, [B, 64, 64]
            target_attention: 目标 attention 分布, [B, 64, 64]
        """
        if self.loss_type == 'kl':
            # KL 散度
            pred_log = torch.log(pred_attention + 1e-8)
            return F.kl_div(pred_log, target_attention, reduction='batchmean')
        else:
            # MSE
            return F.mse_loss(pred_attention, target_attention)


class GeoDDIM(ColdItemStartModel):
    def __init__(
            self,
            model_name="GeoDDIM",
            dataset_config=None,
            model_config=None,
            **kwargs
        ):
        super(GeoDDIM, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.T       = self.model_config.get("time_steps", 1000)
        self.S       = self.model_config.get("S", 25)
        self.w       = float(self.model_config.get("w", 0.0))
        self.eta     = float(self.model_config.get("eta", 0.0))
        self.beta    = float(self.model_config.get("beta", 0.02))
        self.neg_k   = self.model_config.get("neg_k", 128)
        self.lb_type = self.model_config.get("lb_type", 0)  # 0: eps pred, 1: x pred, 2: v pred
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

        # ========== 三阶段训练配置 ==========
        self.enable_refiner      = self.model_config.get("enable_refiner", True)
        self.training_stage      = TrainingStage(self.model_config.get("training_stage", 1))

        # Refiner 配置
        refiner_config = self.model_config.get("refiner", {})
        self.refiner_hidden_dim  = refiner_config.get("hidden_dim", 256)
        self.refiner_num_heads   = refiner_config.get("num_heads", 8)
        self.refiner_num_layers  = refiner_config.get("num_layers", 2)
        self.refiner_dropout     = float(refiner_config.get("dropout", 0.1))

        # 三阶段 Loss 权重
        self.structure_loss_weight    = float(self.model_config.get("structure_loss_weight", 1.0))
        self.refiner_recon_loss_weight = float(self.model_config.get("refiner_recon_loss_weight", 1.0))
        self.attn_match_loss_weight   = float(self.model_config.get("attn_match_loss_weight", 0.1))
        self.lambda_refiner           = float(self.model_config.get("lambda_refiner", 1.0))  # 阶段3平衡因子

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
            cond_dim=self.cond_dim,
            num_layers=self.num_mlp_layers,
            block_hidden_dim=self.block_hidden_dim
        )

        # ========== Geometric Refiner 构建 ==========
        if self.enable_refiner:
            self.refiner = GeometricRefiner(
                emb_dim=self.backbone_emb_dim,
                hidden_dim=self.refiner_hidden_dim,
                num_heads=self.refiner_num_heads,
                num_layers=self.refiner_num_layers,
                dropout=self.refiner_dropout,
                content_dim=self.side_info_dim,
            )
            self.structure_loss_fn = StructureLoss()
            self.attn_match_loss_fn = AttentionMatchingLoss(loss_type='mse')
        else:
            self.refiner = None

    def set_training_stage(self, stage: TrainingStage):
        """
        设置训练阶段并相应地冻结/解冻参数

        Args:
            stage: TrainingStage 枚举值
        """
        self.training_stage = stage

        if stage == TrainingStage.DDIM_WARMUP:
            # 阶段1: 冻结 Refiner，只训练 DDIM
            self._freeze_refiner()
            self._unfreeze_ddim()
        elif stage == TrainingStage.REFINER_TRAIN:
            # 阶段2: 冻结 DDIM，只训练 Refiner
            self._freeze_ddim()
            self._unfreeze_refiner()
        elif stage == TrainingStage.JOINT_FINETUNE:
            # 阶段3: 全部解冻，联合微调
            self._unfreeze_ddim()
            self._unfreeze_refiner()

    def _freeze_ddim(self):
        """冻结 DDIM (net) 参数"""
        for param in self.net.parameters():
            param.requires_grad = False

    def _unfreeze_ddim(self):
        """解冻 DDIM (net) 参数"""
        for param in self.net.parameters():
            param.requires_grad = True

    def _freeze_refiner(self):
        """冻结 Refiner 参数"""
        if self.refiner is not None:
            for param in self.refiner.parameters():
                param.requires_grad = False

    def _unfreeze_refiner(self):
        """解冻 Refiner 参数"""
        if self.refiner is not None:
            for param in self.refiner.parameters():
                param.requires_grad = True

    def get_trainable_parameters(self):
        """
        根据当前训练阶段返回可训练的参数

        Returns:
            list: 可训练参数的列表
        """
        if self.training_stage == TrainingStage.DDIM_WARMUP:
            return list(self.net.parameters())
        elif self.training_stage == TrainingStage.REFINER_TRAIN:
            if self.refiner is not None:
                return list(self.refiner.parameters())
            return []
        else:  # JOINT_FINETUNE
            params = list(self.net.parameters())
            if self.refiner is not None:
                params += list(self.refiner.parameters())
            return params

    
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

            # 如果启用了 Refiner，在推理阶段也应用几何精炼
            if self.enable_refiner and self.refiner is not None:
                x = self.refiner(x, item_content, return_attention=False)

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
        """
        根据训练阶段和预测类型计算损失

        三阶段训练:
        - 阶段1 (DDIM_WARMUP): 只训练 DDIM，使用原始的 L_x/L_eps/L_v + Norm Loss
        - 阶段2 (REFINER_TRAIN): 冻结 DDIM，只训练 Refiner，使用 Structure Loss + Recon Loss
        - 阶段3 (JOINT_FINETUNE): 联合微调，L_total = L_ddim + λ * L_refiner
        """
        if not self.enable_refiner:
            # 如果未启用 Refiner，使用原始逻辑
            if self.lb_type == 0:
                return self.loss_eps(users=users, pos_items=pos_items, neg_items=neg_items)
            elif self.lb_type == 1:
                return self.loss_x(users=users, pos_items=pos_items, neg_items=neg_items)
            elif self.lb_type == 2:
                return self.loss_v(users=users, pos_items=pos_items, neg_items=neg_items)

        # 启用 Refiner 的三阶段训练
        if self.training_stage == TrainingStage.DDIM_WARMUP:
            # 阶段1: 只训练 DDIM
            if self.lb_type == 0:
                return self.loss_eps(users=users, pos_items=pos_items, neg_items=neg_items)
            elif self.lb_type == 1:
                return self.loss_x(users=users, pos_items=pos_items, neg_items=neg_items)
            elif self.lb_type == 2:
                return self.loss_v(users=users, pos_items=pos_items, neg_items=neg_items)

        elif self.training_stage == TrainingStage.REFINER_TRAIN:
            # 阶段2: 只训练 Refiner
            return self.loss_refiner_only(users=users, pos_items=pos_items, neg_items=neg_items)

        else:  # TrainingStage.JOINT_FINETUNE
            # 阶段3: 联合微调 - Downstream-Aware Denoising
            return self.loss_joint_finetune(users=users, pos_items=pos_items, neg_items=neg_items)

    def forward(self, x, t, item_content):
        x = x.to(self.device)
        t = t.to(self.device)
        if item_content is not None:
            item_content = item_content.to(self.device)
        return self.net(x, t, item_content)

    def loss_refiner_only(self, users, pos_items, neg_items):
        """
        阶段2: 只训练 Refiner (冻结 DDIM)

        Loss 设计:
        - Structure Loss: 生成的 64x64 Attention 矩阵与真实 Embedding 的 Gram Matrix 之间的 MSE
        - Reconstruction Loss: Refiner 输出的 x'_0 与真实 x 的 L2 Loss

        梯度只在 Transformer 内部更新
        """
        batch_size = users.shape[0]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        x_0 = self.all_items_emb[pos_items]
        item_content = self.all_feature[pos_items]

        # 前向扩散
        noise = torch.randn_like(x_0).to(self.device)
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        x_t = sqrt_alphas_cumprod_t * x_0.to(self.device) + sqrt_one_minus_alphas_cumprod_t * noise

        # DDIM 预测 x_0 (无梯度，因为 DDIM 已冻结)
        with torch.no_grad():
            if self.lb_type == 0:  # eps prediction
                eps_pred = self.forward(x_t, t, item_content)
                x_0_pred = (x_t - sqrt_one_minus_alphas_cumprod_t * eps_pred) / (sqrt_alphas_cumprod_t + 1e-8)
            elif self.lb_type == 1:  # x prediction
                x_0_pred = self.forward(x_t, t, item_content)
            elif self.lb_type == 2:  # v prediction
                v_pred = self.forward(x_t, t, item_content)
                x_0_pred = sqrt_alphas_cumprod_t * x_t - sqrt_one_minus_alphas_cumprod_t * v_pred

        # Refiner 精炼 (有梯度)
        x_0_refined, pred_attention = self.refiner(x_0_pred, item_content, return_attention=True)

        # 计算真实 embedding 的 Gram Matrix
        with torch.no_grad():
            target_gram = self.refiner.compute_gram_matrix(x_0)

        #### Loss 计算 ####
        loss_dict = dict()
        total_loss = 0.0

        # Structure Loss: Attention 矩阵与 Gram Matrix 的 MSE
        structure_loss = self.structure_loss_fn(pred_attention, target_gram) * self.structure_loss_weight
        loss_dict["structure_loss"] = structure_loss
        total_loss += structure_loss

        # Reconstruction Loss: 精炼后的 x'_0 与真实 x_0 的 L2 Loss
        refiner_recon_loss = F.mse_loss(x_0_refined, x_0) * self.refiner_recon_loss_weight
        loss_dict["refiner_recon_loss"] = refiner_recon_loss
        total_loss += refiner_recon_loss

        # Norm alignment loss for refined output
        if self.norm_loss_weight > 0:
            x_0_norm = torch.norm(x_0, dim=1, keepdim=True)
            x_0_refined_norm = torch.norm(x_0_refined, dim=1, keepdim=True)
            norm_loss = F.mse_loss(x_0_refined_norm, x_0_norm) * self.norm_loss_weight
            loss_dict["norm_loss"] = norm_loss
            total_loss += norm_loss

        loss_dict["loss"] = total_loss
        return loss_dict

    def loss_joint_finetune(self, users, pos_items, neg_items):
        """
        阶段3: 联合微调 (全梯度回传) - Downstream-Aware Denoising

        核心创新点:
        L_total = L_ddim + λ * L_refiner

        让扩散模型意识到，它生成的每一维向量不仅要数值对齐，
        还要满足下游 Transformer 对"几何结构"的要求

        梯度流向: Transformer 的梯度可以流向 DDIM
        """
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        x_0 = self.all_items_emb[pos_items]
        neg_x_0 = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]

        # 前向扩散
        noise = torch.randn_like(x_0).to(self.device)
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        x_t = sqrt_alphas_cumprod_t * x_0.to(self.device) + sqrt_one_minus_alphas_cumprod_t * noise

        # CFG dropout
        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0

        # DDIM 预测 (保留梯度)
        if self.lb_type == 0:  # eps prediction
            eps_pred = self.forward(x_t, t, item_content_cfg)
            x_0_pred = (x_t - sqrt_one_minus_alphas_cumprod_t * eps_pred) / (sqrt_alphas_cumprod_t + 1e-8)
            ddim_pred_loss = mse_cold_items(eps_pred, noise)
        elif self.lb_type == 1:  # x prediction
            x_0_pred = self.forward(x_t, t, item_content_cfg)
            ddim_pred_loss = mse_cold_items(x_0_pred, x_0)
        elif self.lb_type == 2:  # v prediction
            v_pred = self.forward(x_t, t, item_content_cfg)
            v_target = sqrt_alphas_cumprod_t * noise - sqrt_one_minus_alphas_cumprod_t * x_0
            x_0_pred = sqrt_alphas_cumprod_t * x_t - sqrt_one_minus_alphas_cumprod_t * v_pred
            ddim_pred_loss = mse_cold_items(v_pred, v_target)

        # Refiner 精炼 (梯度可以流回 DDIM)
        x_0_refined, pred_attention = self.refiner(x_0_pred, item_content, return_attention=True)

        # 计算真实 embedding 的 Gram Matrix
        with torch.no_grad():
            target_gram = self.refiner.compute_gram_matrix(x_0)

        #### Loss 计算 ####
        loss_dict = dict()
        total_loss = 0.0

        # ========== DDIM Loss (L_ddim) ==========
        # DDIM prediction loss
        loss_dict["ddim_pred_loss"] = ddim_pred_loss * self.noise_loss_weight
        total_loss += ddim_pred_loss * self.noise_loss_weight

        # DDIM norm alignment loss
        if self.norm_loss_weight > 0:
            x_0_norm = torch.norm(x_0, dim=1, keepdim=True)
            x_0_pred_norm = torch.norm(x_0_pred, dim=1, keepdim=True)
            ddim_norm_loss = F.mse_loss(x_0_pred_norm, x_0_norm) * self.norm_loss_weight
            loss_dict["ddim_norm_loss"] = ddim_norm_loss
            total_loss += ddim_norm_loss

        # CF signal (optional)
        if self.cf_tau > 0 and self.cf_nce_weight > 0 and self.neg_k > 0:
            cf_nce_loss = sim_info_nce(user_embedding, x_0_pred, neg_x_0, self.cf_tau) * self.cf_nce_weight
            loss_dict["cf_nce_loss"] = cf_nce_loss
            total_loss += cf_nce_loss

        # ========== Refiner Loss (L_refiner) ==========
        # Structure Loss: 核心创新 - Attention 矩阵对齐
        structure_loss = self.structure_loss_fn(pred_attention, target_gram) * self.structure_loss_weight
        loss_dict["structure_loss"] = structure_loss * self.lambda_refiner
        total_loss += structure_loss * self.lambda_refiner

        # Refiner Reconstruction Loss
        refiner_recon_loss = F.mse_loss(x_0_refined, x_0) * self.refiner_recon_loss_weight
        loss_dict["refiner_recon_loss"] = refiner_recon_loss * self.lambda_refiner
        total_loss += refiner_recon_loss * self.lambda_refiner

        # Refiner norm alignment loss
        if self.norm_loss_weight > 0:
            x_0_refined_norm = torch.norm(x_0_refined, dim=1, keepdim=True)
            refiner_norm_loss = F.mse_loss(x_0_refined_norm, x_0_norm) * self.norm_loss_weight
            loss_dict["refiner_norm_loss"] = refiner_norm_loss * self.lambda_refiner
            total_loss += refiner_norm_loss * self.lambda_refiner

        # ========== Attention Matching Loss (可选的高级特性) ==========
        # 强制 DDIM 生成的中间表示的 attention 分布逼近真实向量的分布
        if self.attn_match_loss_weight > 0:
            # 计算 DDIM 预测的 x_0_pred 的 Gram Matrix (作为 attention proxy)
            with torch.no_grad():
                pred_gram = self.refiner.compute_gram_matrix(x_0_pred)
            attn_match_loss = self.attn_match_loss_fn(pred_gram, target_gram) * self.attn_match_loss_weight
            loss_dict["attn_match_loss"] = attn_match_loss
            total_loss += attn_match_loss

        loss_dict["loss"] = total_loss
        return loss_dict

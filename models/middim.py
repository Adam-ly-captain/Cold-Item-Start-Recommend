from .base import ColdItemStartModel, MLP, BaseComponent
from utils.criterion import *

from sklearn.cluster import KMeans
import torch.nn as nn
import torch
import math
import tqdm
import os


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


class AudienceGenerator(BaseComponent):
    """
    从物品内容预测目标受众分布，直接输出加权聚合的 audience 表示
    item content → logits over K clusters → softmax → weighted sum of cluster centers
    """
    def __init__(self, content_dim, num_clusters, hidden_dim=256):
        super().__init__()
        self.num_clusters = num_clusters

        # 从内容特征预测聚类分布
        self.content_encoder = nn.Sequential(
            nn.Linear(content_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # 输出 K 个聚类的 logits
        self.cluster_head = nn.Linear(hidden_dim, num_clusters)

    def forward(self, item_content, cluster_centers, temperature=1.0):
        """
        Args:
            item_content: [batch_size, content_dim]
            cluster_centers: [K, user_emb_dim] - 预训练的聚类中心
            temperature: softmax 温度
        Returns:
            audience: [batch_size, user_emb_dim] - 加权聚合的 audience 表示
            probs: [batch_size, K] - 聚类分布（用于 loss 计算）
            logits: [batch_size, K] - 原始 logits（用于 CrossEntropy loss）
        """
        h = self.content_encoder(item_content)
        logits = self.cluster_head(h)  # [B, K]

        # Softmax 得到聚类分布
        probs = torch.softmax(logits / temperature, dim=-1)  # [B, K]

        # 直接用 probs 加权所有聚类中心（完全可微）
        audience = torch.matmul(probs, cluster_centers)  # [B, D]

        return audience, probs, logits


# AudienceSelector 不再需要，已合并到 AudienceGenerator 中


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
    

class AudienceDiffusionMLP(BaseComponent):
    """
    支持 audience 条件的 Diffusion MLP
    条件 = time + content + audience
    """
    def __init__(
        self,
        emb_dim,
        hidden_dim,
        time_emb_dim,
        content_dim,
        audience_dim,
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None
    ):
        super().__init__()

        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)
        self.content_mlp = nn.Linear(content_dim, cond_dim)
        self.audience_mlp = nn.Linear(audience_dim, cond_dim)

        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            DiffusionBlock(hidden_dim, cond_dim, block_hidden_dim)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c, audience=None):
        """
        Args:
            x: noisy item embedding [B, emb_dim]
            t: timestep [B]
            c: item content [B, content_dim]
            audience: weighted audience representation [B, audience_dim]
        """
        if c is None:
            c = torch.zeros(x.size(0), self.content_mlp.in_features, device=x.device)

        t_emb = self.time_mlp(t)
        c_emb = self.content_mlp(c)

        # 融合 audience 条件
        if audience is not None:
            aud_emb = self.audience_mlp(audience)
            cond = t_emb + c_emb + aud_emb
        else:
            cond = t_emb + c_emb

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


class MIDDIM(ColdItemStartModel):
    def __init__(
            self,
            model_name="MIDDIM",
            dataset_config=None,
            model_config=None,
            **kwargs
        ):
        super(MIDDIM, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.T       = self.model_config.get("time_steps", 1000)
        self.S       = self.model_config.get("S", self.T // 4)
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

        # Audience Generator 相关配置
        self.use_audience        = self.model_config.get("use_audience", True)
        self.num_clusters        = self.model_config.get("num_clusters", 500)
        self.num_audiences       = self.model_config.get("num_audiences", 4)    # h个受众用户群体
        self.audience_hidden_dim = self.model_config.get("audience_hidden_dim", 256)
        self.audience_temp       = float(self.model_config.get("audience_temp", 1.0))
        self.audience_loss_weight    = float(self.model_config.get("audience_loss_weight", 0.2))
        self.audience_kl_loss_weight = float(self.model_config.get("audience_kl_loss_weight", self.audience_loss_weight))

    def _build(self):
        self.backbone_emb_dim = self.all_items_emb.shape[1]
        self.user_emb_dim = self.all_users_emb.shape[1]

        # Diffusion schedule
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
        self.posterior_variance = torch.clamp(
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod),
            min=1e-20
        ).to(self.device)

        if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0):
            # [Offline] User embedding clustering with local cache
            cache_dir = self.dataset_config.get("preprocessed_data_path", f"./data/{self.dataset_name}")
            cache_file = os.path.join(cache_dir, f"user_cluster_k{self.num_clusters}.pt")

            if os.path.exists(cache_file):
                # Load from cache
                self.log(f"Loading user clustering from cache: {cache_file}")
                cache_data = torch.load(cache_file)
                cluster_centers = cache_data['cluster_centers']
                user_cluster_labels = cache_data['user_cluster_labels']
                item_soft_targets = cache_data['item_soft_targets']
            else:
                # Compute clustering
                self.log(f"Clustering {self.all_users_emb.shape[0]} users into {self.num_clusters} clusters...")
                self.user_cluster = KMeans(
                    n_clusters=self.num_clusters,
                    random_state=0,
                    n_init=10
                ).fit(self.all_users_emb.detach().cpu().numpy())
                cluster_centers = torch.from_numpy(self.user_cluster.cluster_centers_).float()
                user_cluster_labels = torch.from_numpy(self.user_cluster.labels_).long()

                # Pre-compute item cluster distributions
                self.log(f"Pre-computing item cluster distributions...")
                num_items = self.all_items_emb.shape[0]
                item_soft_targets = torch.zeros(num_items, self.num_clusters)

                for item_id, hist_users in self.train_item_hist.items():
                    if len(hist_users) > 0:
                        hist_cluster_ids = user_cluster_labels[hist_users]
                        counts = torch.bincount(hist_cluster_ids, minlength=self.num_clusters).float()
                        item_soft_targets[item_id] = counts / counts.sum()

                # Save to cache
                cache_data = {
                    'cluster_centers': cluster_centers,
                    'user_cluster_labels': user_cluster_labels,
                    'item_soft_targets': item_soft_targets,
                    'num_clusters': self.num_clusters
                }
                torch.save(cache_data, cache_file)
                self.log(f"Saved clustering cache to: {cache_file}")

            # Register buffers
            self.register_buffer('cluster_centers', cluster_centers)
            self.register_buffer('user_cluster_labels', user_cluster_labels)
            self.register_buffer('item_soft_targets', item_soft_targets)
            self.log(f"Item soft targets shape: {item_soft_targets.shape}")

            # Audience Generator: item content → probs → weighted cluster centers
            self.audience_generator = AudienceGenerator(
                content_dim=self.side_info_dim,
                num_clusters=self.num_clusters,
                hidden_dim=self.audience_hidden_dim
            )

            # 使用支持 audience 条件的 Diffusion MLP
            self.net = AudienceDiffusionMLP(
                emb_dim=self.backbone_emb_dim,
                hidden_dim=self.mlp_latent_dim,
                time_emb_dim=self.time_emb_dim,
                content_dim=self.side_info_dim,
                audience_dim=self.user_emb_dim,
                cond_dim=self.cond_dim,
                num_layers=self.num_mlp_layers,
                block_hidden_dim=self.block_hidden_dim
            )
        else:
            # 不使用 audience，保持原有逻辑
            self.net = DiffusionMLP(
                emb_dim=self.backbone_emb_dim,
                hidden_dim=self.mlp_latent_dim,
                time_emb_dim=self.time_emb_dim,
                content_dim=self.side_info_dim,
                cond_dim=self.cond_dim,
                num_layers=self.num_mlp_layers,
                block_hidden_dim=self.block_hidden_dim
            )

    
    def get_index_from_list(self, vals, time_step, x_shape):
        """
        Returns a specific index t of a passed list of values vals
        while considering the batch dimension.
        """
        batch_size = time_step.shape[0]
        out = vals.gather(-1, time_step)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(time_step.device)
    
    def denoise_x_step(self, x_t, t, t_next, item_content, audience=None):
        x_0 = self.forward(x_t, t, item_content, audience)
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
    
    def denoise_v_step(self, x_t, t, t_next, item_content, audience=None):
        # v prediction
        v = self.forward(x_t, t, item_content, audience)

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

    def denoise_eps_step(self, x_t, t, t_next, item_content, audience=None):
        # eps prediction
        eps = self.forward(x_t, t, item_content, audience)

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

    def _compute_soft_targets(self, item_hist, users, batch_size):
        """
        根据 item_hist 计算软标签（聚类分布）- 向量化版本
        Args:
            item_hist: list of list, 每个物品的历史交互用户
            users: [B] 当前 batch 的用户 ID
            batch_size: batch 大小
        Returns:
            soft_targets: [B, K] 软标签
        """
        # 找到最大历史用户数，用于 padding
        max_hist_len = max(len(h) for h in item_hist) if item_hist else 0

        if max_hist_len == 0:
            # 全部使用当前用户的硬标签
            soft_targets = torch.zeros(batch_size, self.num_clusters, device=self.device)
            soft_targets.scatter_(1, self.user_cluster_labels[users].unsqueeze(1), 1.0)
            return soft_targets

        # Padding: 将不规则的 item_hist 补齐为 [B, max_hist_len]
        # 用 -1 作为 padding 值
        padded_hist = torch.full((batch_size, max_hist_len), -1, dtype=torch.long, device=self.device)
        hist_lens = torch.zeros(batch_size, dtype=torch.long, device=self.device)

        for i, hist_users in enumerate(item_hist):
            if len(hist_users) > 0:
                hist_lens[i] = len(hist_users)
                padded_hist[i, :len(hist_users)] = torch.tensor(hist_users, dtype=torch.long, device=self.device)

        # 创建 mask 标记有效位置
        valid_mask = padded_hist >= 0  # [B, max_hist_len]

        # 将 padding 位置临时设为 0（避免索引越界）
        padded_hist_safe = padded_hist.clamp(min=0)

        # 获取所有历史用户的聚类标签 [B, max_hist_len]
        hist_cluster_ids = self.user_cluster_labels[padded_hist_safe]

        # 使用 scatter_add 批量统计每个聚类的用户数
        soft_targets = torch.zeros(batch_size, self.num_clusters, device=self.device)

        # 展平后使用 scatter_add
        batch_idx = torch.arange(batch_size, device=self.device).unsqueeze(1).expand(-1, max_hist_len)
        flat_batch_idx = batch_idx.reshape(-1)  # [B * max_hist_len]
        flat_cluster_ids = hist_cluster_ids.reshape(-1)  # [B * max_hist_len]
        flat_valid_mask = valid_mask.reshape(-1).float()  # [B * max_hist_len]

        # 计算线性索引: batch_idx * num_clusters + cluster_id
        linear_idx = flat_batch_idx * self.num_clusters + flat_cluster_ids
        soft_targets_flat = soft_targets.reshape(-1)
        soft_targets_flat.scatter_add_(0, linear_idx, flat_valid_mask)
        soft_targets = soft_targets_flat.reshape(batch_size, self.num_clusters)

        # 归一化
        row_sums = soft_targets.sum(dim=1, keepdim=True)

        # 处理没有历史用户的样本（row_sum == 0）
        empty_mask = (row_sums.squeeze(1) == 0)
        if empty_mask.any():
            # 使用当前用户的硬标签
            empty_indices = empty_mask.nonzero(as_tuple=True)[0]
            soft_targets[empty_indices] = 0
            soft_targets[empty_indices, self.user_cluster_labels[users[empty_indices]]] = 1.0
            row_sums[empty_mask] = 1.0

        soft_targets = soft_targets / row_sums
        return soft_targets

    def recon_cold_item_embedding(self):
        """
        [Inference] 推理阶段：只需要物品内容，不需要真实用户
        item content → audience generator → {û₁, ..., û_h} → diffusion → x̂₀
        """
        for batch_idx in tqdm.tqdm(
            range(math.ceil(len(self.cold_items) / self.sample_batch_size)),
            desc="Sampling cold item embeddings"
        ):
            batch_start = batch_idx * self.sample_batch_size
            batch_end = (batch_idx + 1) * self.sample_batch_size
            item_content = self.all_feature[self.cold_items[batch_start:batch_end]].to(self.device)

            # 生成 audience 条件（推理时不需要真实用户）
            audience = None
            if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0):
                with torch.no_grad():
                    # item content → probs → weighted cluster centers
                    audience, _, _ = self.audience_generator(
                        item_content, self.cluster_centers, self.audience_temp
                    )

            # 从噪声开始采样
            x = torch.randn(item_content.shape[0], self.backbone_emb_dim).to(self.device)
            timesteps = torch.linspace(self.T - 1, 0, steps=self.S).long()

            for i in range(len(timesteps) - 1):
                t_val = timesteps[i]
                t_next_val = timesteps[i + 1]
                t = torch.full((x.shape[0],), t_val, device=self.device, dtype=torch.long)
                t_next = torch.full((x.shape[0],), t_next_val, device=self.device, dtype=torch.long)

                if self.lb_type == 0:
                    x = self.denoise_eps_step(x, t, t_next, item_content, audience)
                elif self.lb_type == 1:
                    x = self.denoise_x_step(x, t, t_next, item_content, audience)
                elif self.lb_type == 2:
                    x = self.denoise_v_step(x, t, t_next, item_content, audience)

            if batch_idx == 0:
                all_cold_item_embeddings = x
            else:
                all_cold_item_embeddings = torch.cat((all_cold_item_embeddings, x), dim=0)

        assert all_cold_item_embeddings.shape[0] == len(self.cold_items), \
            "Sampled cold item embeddings size mismatch!"
        return all_cold_item_embeddings
    
    def loss_x(self, users, pos_items, neg_items, item_hist=None):
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        x_0 = self.all_items_emb[pos_items]
        neg_x_0 = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]
        neg_item_content = self.all_feature[neg_items]

        # [Training] 生成 audience 条件
        # 训练时：用真实 user_emb 作为条件，同时训练 AudienceGenerator 去模拟
        pred_audience = None
        probs = None
        logits = None
        audience = None
        if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0):
            pred_audience, probs, logits = self.audience_generator(
                item_content, self.cluster_centers, self.audience_temp
            )
            # 训练时用真实用户作为条件
            audience = user_embedding

        noise = torch.randn_like(x_0).to(self.device)
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        # mean + variance, forward process
        x_t = sqrt_alphas_cumprod_t * x_0.to(self.device) + \
                    sqrt_one_minus_alphas_cumprod_t * noise

        # CFG dropout
        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0  # φ
        audience_cfg = audience
        if self.use_audience and audience is not None:
            audience_cfg = audience.clone()
            audience_cfg[mask] = 0.0

        x_0_pred = self.forward(x_t, t, item_content_cfg, audience_cfg)
        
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

        # Audience 监督损失（使用 item_hist 的所有用户计算软标签）
        if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0) and logits is not None:
            # 计算所有聚类中心与 item 的相似度
            cluster_pos_sim = torch.matmul(self.cluster_centers, x_0.T).T  # [B, K]

            # 处理负样本
            if len(neg_x_0.shape) == 2:  # [B, D]
                cluster_neg_sim = torch.matmul(self.cluster_centers, neg_x_0.T).T  # [B, K]
            else:  # [B, neg_k, D]
                neg_mean = neg_x_0.mean(dim=1)  # [B, D]
                cluster_neg_sim = torch.matmul(self.cluster_centers, neg_mean.T).T  # [B, K]

            # 用 probs 加权相似度（可微！）
            pos_weighted_sim = (probs * cluster_pos_sim).sum(-1)  # [B]
            neg_weighted_sim = (probs * cluster_neg_sim).sum(-1)  # [B]

            # BPR loss
            aud_item_loss = -F.logsigmoid(pos_weighted_sim - neg_weighted_sim).mean() * self.audience_loss_weight

            # 直接索引预计算的软标签
            soft_targets = self.item_soft_targets[pos_items]  # [B, K]
            # empty_mask = (soft_targets.sum(dim=1) == 0)
            # if empty_mask.any():
            #     soft_targets[empty_mask, self.user_cluster_labels[users[empty_mask]]] = 1.0

            log_probs = F.log_softmax(logits, dim=-1)
            aud_cluster_loss = F.kl_div(log_probs, soft_targets, reduction='batchmean') * self.audience_kl_loss_weight

            audience_loss = aud_item_loss + aud_cluster_loss 
            loss_dict["audience_loss"] = audience_loss
            loss_dict["aud_item_loss"] = aud_item_loss
            loss_dict["aud_cluster_loss"] = aud_cluster_loss
            total_loss += audience_loss

        loss_dict["loss"] = total_loss
        return loss_dict

    def loss_v(self, users, pos_items, neg_items, item_hist=None):
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        x_0 = self.all_items_emb[pos_items]
        neg_x_0 = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]
        neg_item_content = self.all_feature[neg_items]

        # [Training] 生成 audience 条件
        # 训练时：用真实 user_emb 作为条件，同时训练 AudienceGenerator 去模拟
        pred_audience = None
        probs = None
        logits = None
        audience = None
        if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0):
            pred_audience, probs, logits = self.audience_generator(
                item_content, self.cluster_centers, self.audience_temp
            )
            # 训练时用真实用户作为条件
            audience = user_embedding

        noise = torch.randn_like(x_0).to(self.device)
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        # mean + variance, forward process
        x_t = sqrt_alphas_cumprod_t * x_0.to(self.device) + \
                    sqrt_one_minus_alphas_cumprod_t * noise

        # CFG dropout
        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0  # φ
        audience_cfg = audience
        if self.use_audience and audience is not None:
            audience_cfg = audience.clone()
            audience_cfg[mask] = 0.0

        v_t_pred = self.forward(x_t, t, item_content_cfg, audience_cfg)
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

        # Audience 监督损失（使用 item_hist 的所有用户计算软标签）
        if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0) and logits is not None:
            # 计算所有聚类中心与 item 的相似度
            cluster_pos_sim = torch.matmul(self.cluster_centers, x_0.T).T  # [B, K]

            # 处理负样本
            if len(neg_x_0.shape) == 2:  # [B, D]
                cluster_neg_sim = torch.matmul(self.cluster_centers, neg_x_0.T).T  # [B, K]
            else:  # [B, neg_k, D]
                neg_mean = neg_x_0.mean(dim=1)  # [B, D]
                cluster_neg_sim = torch.matmul(self.cluster_centers, neg_mean.T).T  # [B, K]

            # 用 probs 加权相似度（可微！）
            pos_weighted_sim = (probs * cluster_pos_sim).sum(-1)  # [B]
            neg_weighted_sim = (probs * cluster_neg_sim).sum(-1)  # [B]

            # BPR loss
            aud_item_loss = -F.logsigmoid(pos_weighted_sim - neg_weighted_sim).mean() * self.audience_loss_weight

            # 直接索引预计算的软标签
            soft_targets = self.item_soft_targets[pos_items]  # [B, K]
            # empty_mask = (soft_targets.sum(dim=1) == 0)
            # if empty_mask.any():
            #     soft_targets[empty_mask, self.user_cluster_labels[users[empty_mask]]] = 1.0

            log_probs = F.log_softmax(logits, dim=-1)
            aud_cluster_loss = F.kl_div(log_probs, soft_targets, reduction='batchmean') * self.audience_kl_loss_weight

            audience_loss = aud_item_loss + aud_cluster_loss
            loss_dict["audience_loss"] = audience_loss
            loss_dict["aud_item_loss"] = aud_item_loss
            loss_dict["aud_cluster_loss"] = aud_cluster_loss
            total_loss += audience_loss

        loss_dict["loss"] = total_loss
        return loss_dict

    def loss_eps(self, users, pos_items, neg_items, item_hist=None):
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        x_0 = self.all_items_emb[pos_items]
        neg_x_0 = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]
        neg_item_content = self.all_feature[neg_items]

        # [Training] 生成 audience 条件
        # 训练时：用真实 user_emb 作为条件，同时训练 AudienceGenerator 去模拟
        pred_audience = None
        probs = None
        logits = None
        audience = None
        if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0):
            pred_audience, probs, logits = self.audience_generator(
                item_content, self.cluster_centers, self.audience_temp
            )
            # 训练时用真实用户作为条件（更准确）
            audience = user_embedding

        noise = torch.randn_like(x_0).to(self.device)
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        # mean + variance
        x_noise = sqrt_alphas_cumprod_t.to(self.device) * x_0.to(self.device) + \
                    sqrt_one_minus_alphas_cumprod_t.to(self.device) * noise

        # CFG: classifier-free guidance dropout
        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0  # φ

        # 同时对 audience 进行 dropout
        audience_cfg = audience
        if self.use_audience and audience is not None:
            audience_cfg = audience.clone()
            audience_cfg[mask] = 0.0

        noise_pred = self.forward(x_noise, t, item_content_cfg, audience_cfg)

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

        # Audience 监督损失（使用预计算的 item_soft_targets）
        if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0) and logits is not None:
            # 计算所有聚类中心与 item 的相似度
            cluster_pos_sim = torch.matmul(self.cluster_centers, x_0.T).T  # [B, K]

            # 处理负样本
            if len(neg_x_0.shape) == 2:  # [B, D]
                cluster_neg_sim = torch.matmul(self.cluster_centers, neg_x_0.T).T  # [B, K]
            else:  # [B, neg_k, D]
                neg_mean = neg_x_0.mean(dim=1)  # [B, D]
                cluster_neg_sim = torch.matmul(self.cluster_centers, neg_mean.T).T  # [B, K]

            # 用 probs 加权相似度（可微！）
            pos_weighted_sim = (probs * cluster_pos_sim).sum(-1)  # [B]
            neg_weighted_sim = (probs * cluster_neg_sim).sum(-1)  # [B]

            # BPR loss
            aud_item_loss = -F.logsigmoid(pos_weighted_sim - neg_weighted_sim).mean() * self.audience_loss_weight

            # 直接索引预计算的软标签（无需重复计算）
            soft_targets = self.item_soft_targets[pos_items]  # [B, K]
            # # 处理没有历史用户的 item（soft_targets 全为 0）
            # empty_mask = (soft_targets.sum(dim=1) == 0)
            # if empty_mask.any():
            #     soft_targets[empty_mask, self.user_cluster_labels[users[empty_mask]]] = 1.0

            log_probs = F.log_softmax(logits, dim=-1)
            aud_cluster_loss = F.kl_div(log_probs, soft_targets, reduction='batchmean') * self.audience_kl_loss_weight

            audience_loss = aud_item_loss + aud_cluster_loss
            loss_dict["audience_loss"] = audience_loss
            loss_dict["aud_item_loss"] = aud_item_loss
            loss_dict["aud_cluster_loss"] = aud_cluster_loss
            total_loss += audience_loss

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
    
    def loss(self, users, pos_items, neg_items, item_hist=None):
        if self.lb_type == 0:
            return self.loss_eps(users=users, pos_items=pos_items, neg_items=neg_items, item_hist=item_hist)
        elif self.lb_type == 1:
            return self.loss_x(users=users, pos_items=pos_items, neg_items=neg_items, item_hist=item_hist)
        elif self.lb_type == 2:
            return self.loss_v(users=users, pos_items=pos_items, neg_items=neg_items, item_hist=item_hist)
        
    def forward(self, x, t, item_content, audience=None):
        x = x.to(self.device)
        t = t.to(self.device)
        if item_content is not None:
            item_content = item_content.to(self.device)
        if audience is not None:
            audience = audience.to(self.device)

        if self.use_audience and (self.audience_loss_weight > 0 or self.audience_kl_loss_weight > 0):
            return self.net(x, t, item_content, audience)
        else:
            return self.net(x, t, item_content)

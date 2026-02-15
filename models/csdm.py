"""
CSDM (Coupled Score-based Diffusion Model) for Cold Item Start

Adapted from CSDM/model/diffusion.py with key modifications:
1. Network receives side info as condition (like DDPM)
2. Coupled diffusion formula with x_T terminal condition

The coupled forward process is:
    x_t = sqrt(alpha_bar_t) * x_0 + c_t * x_T + sqrt(1 - alpha_bar_t) * epsilon
"""

from .base import ColdItemStartModel, BaseComponent
from utils.metrics import plot_single_item_embedding_trajectory

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import tqdm


def get_named_beta_schedule(
    schedule_name: str = 'linear',
    num_diffusion_timesteps: int = 1000,
    noise_scale: float = 1.0,
    noise_min: float = 0.0001,
    noise_max: float = 0.02
) -> np.ndarray:
    if schedule_name == "linear":
        beta_start = noise_scale * noise_min
        beta_end = noise_scale * noise_max
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class SinusoidalPositionEmbeddings(BaseComponent):
    """Sinusoidal time step embeddings."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class TimeEmbedding(BaseComponent):
    """Time embedding layer."""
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


class DiffusionBlock(nn.Module):
    """Residual block for diffusion network with condition."""
    def __init__(self, dim, cond_dim, block_hidden_dim=None):
        super().__init__()
        self.norm = nn.BatchNorm1d(dim)
        if block_hidden_dim is None:
            block_hidden_dim = dim
        self.fc = nn.Sequential(
            nn.Linear(dim + cond_dim, block_hidden_dim),
            nn.ReLU(),
            nn.Linear(block_hidden_dim, dim),
        )

    def forward(self, x, cond):
        h = self.norm(x)
        h = torch.cat([h, cond], dim=-1)
        return x + self.fc(h)


class CSDMUnet(BaseComponent):
    """
    Denoising network for CSDM with optional condition input.

    Two modes:
    1. cond_dim=0: Original CSDM Unet (no condition input, side info only through coupled x_T)
    2. cond_dim>0: Conditional CSDM Unet (side info as network condition + coupled x_T)

    Condition fusion: cond_emb is ADDED to time_emb (not concatenated)
    This is more effective and doesn't change the network architecture.
    """
    def __init__(
        self,
        emb_dim,
        in_dims=None,
        out_dims=None,
        time_emb_dim=32,
        norm=False,
        dropout=0.5,
        cond_dim=0,
        cond_emb_dim=None
    ):
        super().__init__()
        # Default: matching original CSDM with in_dims=[emb_dim]*3, out_dims=[emb_dim]*3
        if in_dims is None:
            in_dims = [emb_dim, emb_dim, emb_dim]
        if out_dims is None:
            out_dims = [emb_dim, emb_dim, emb_dim]

        assert out_dims[0] == in_dims[-1], "In and out dimensions must equal to each other."

        self.emb_dim = emb_dim
        self.time_emb_dim = time_emb_dim
        self.norm = norm
        self.cond_dim = cond_dim

        # Condition embedding (if using condition)
        # cond_emb is projected to time_emb_dim and ADDED to time_emb
        if cond_dim > 0:
            self.cond_emb_dim = time_emb_dim  # Must match time_emb_dim for addition
            self.cond_layer = nn.Linear(cond_dim, time_emb_dim)
        else:
            self.cond_emb_dim = 0
            self.cond_layer = None

        # Time embedding layer
        self.emb_layer = nn.Linear(time_emb_dim, time_emb_dim)

        # Input layers: first layer receives [x, time_emb] (cond_emb is added to time_emb)
        # Architecture unchanged from original CSDM
        in_dims_temp = [in_dims[0] + time_emb_dim] + in_dims[1:]
        self.in_layers = nn.ModuleList([
            nn.Linear(d_in, d_out) for d_in, d_out in zip(in_dims_temp[:-1], in_dims_temp[1:])
        ])

        # Output layers: zip(out_dims[:-1], out_dims[1:])
        self.out_layers = nn.ModuleList([
            nn.Linear(d_in, d_out) for d_in, d_out in zip(out_dims[:-1], out_dims[1:])
        ])

        self.drop = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        """Xavier initialization matching original CSDM."""
        for layer in self.in_layers:
            size = layer.weight.size()
            fan_out, fan_in = size[0], size[1]
            std = np.sqrt(2.0 / (fan_in + fan_out))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        for layer in self.out_layers:
            size = layer.weight.size()
            fan_out, fan_in = size[0], size[1]
            std = np.sqrt(2.0 / (fan_in + fan_out))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        size = self.emb_layer.weight.size()
        fan_out, fan_in = size[0], size[1]
        std = np.sqrt(2.0 / (fan_in + fan_out))
        self.emb_layer.weight.data.normal_(0.0, std)
        self.emb_layer.bias.data.normal_(0.0, 0.001)

        # Initialize condition layer if present
        if self.cond_layer is not None:
            size = self.cond_layer.weight.size()
            fan_out, fan_in = size[0], size[1]
            std = np.sqrt(2.0 / (fan_in + fan_out))
            self.cond_layer.weight.data.normal_(0.0, std)
            self.cond_layer.bias.data.normal_(0.0, 0.001)

    def forward(self, x, t, c=None):
        """
        Args:
            x: noisy embedding [batch, emb_dim]
            t: timesteps [batch]
            c: condition (side info) [batch, cond_dim], used if cond_dim > 0
        """
        # Sinusoidal time embedding
        time_emb = timestep_embedding(t, self.time_emb_dim).to(x.device)
        emb = self.emb_layer(time_emb)

        # Add condition embedding to time embedding (if using condition)
        if self.cond_layer is not None and c is not None:
            cond_emb = self.cond_layer(c)
            emb = emb + cond_emb  # Add instead of concat

        # Optional normalization
        if self.norm:
            x = F.normalize(x)

        # Dropout
        x = self.drop(x)

        # Concat x and (time + cond) embedding
        h = torch.cat([x, emb], dim=-1)

        # Encoder layers with tanh
        for layer in self.in_layers:
            h = layer(h)
            h = torch.tanh(h)

        # Decoder layers with tanh (except last)
        for i, layer in enumerate(self.out_layers):
            h = layer(h)
            if i != len(self.out_layers) - 1:
                h = torch.tanh(h)

        return h


def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings (matching original CSDM).
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class CSDMDenoiseNet(BaseComponent):
    """
    Denoising network for CSDM.
    Receives x_t, timestep t, and side info condition c.
    """
    def __init__(
        self,
        emb_dim,
        hidden_dim,
        time_emb_dim,
        content_dim,
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None
    ):
        super().__init__()
        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)
        self.content_mlp = nn.Linear(content_dim, cond_dim)
        self.input_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            DiffusionBlock(hidden_dim, cond_dim, block_hidden_dim)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, t, c):
        """
        Args:
            x: noisy embedding [batch, emb_dim]
            t: timesteps [batch]
            c: condition (side info) [batch, content_dim]
        """
        if c is None:
            c = torch.zeros(x.size(0), self.content_mlp.in_features, device=x.device)

        t_emb = self.time_mlp(t)
        c_emb = self.content_mlp(c)
        cond = t_emb + c_emb

        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, cond)

        return self.output_proj(h)


class CSDM(ColdItemStartModel):
    """
    CSDM for Cold Item Start - Hybrid approach combining:
    1. Side info as network condition (like DDPM)
    2. Coupled diffusion process with terminal condition x_T
    """
    def __init__(
        self,
        model_name="CSDM",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super(CSDM, self).__init__(model_name, dataset_config, model_config, **kwargs)

        # Diffusion parameters
        self.T = self.model_config.get("time_steps", 100)
        self.noise_scale = float(self.model_config.get("noise_scale", 1.0))
        self.noise_min = float(self.model_config.get("noise_min", 0.0001))
        self.noise_max = float(self.model_config.get("noise_max", 0.02))
        self.timesteps = self.model_config.get("ddim_timesteps", 10)

        # Network architecture
        self.mlp_latent_dim = self.model_config.get("mlp_latent_dim", 256)
        self.time_emb_dim = self.model_config.get("time_emb_dim", 32)
        self.cond_dim = self.model_config.get("cond_dim", 64)
        self.num_mlp_layers = self.model_config.get("num_mlp_layers", 3)
        self.block_hidden_dim = self.model_config.get("block_hidden_dim", None)

        # Loss weights
        self.noise_loss_weight = float(self.model_config.get("noise_loss_weight", 1.0))
        self.recon_loss_weight = float(self.model_config.get("recon_loss_weight", 0.0))
        self.norm_loss_weight = float(self.model_config.get("norm_loss_weight", 0.0))
        self.cf_tau = float(self.model_config.get("cf_tau", 0.5))
        self.cf_nce_weight = float(self.model_config.get("cf_nce_weight", 0.0))
        self.neg_k = self.model_config.get("neg_k", 1)

        # Sampling
        self.sample_batch_size = self.model_config.get("sample_batch_size", 256)
        self.cfg_drop_prob = float(self.model_config.get("cfg_drop_prob", 0.1))

        # Coupled diffusion weight
        self.coupled_weight = float(self.model_config.get("coupled_weight", 0.5))

    def _build(self):
        """Build the model."""
        self.backbone_emb_dim = self.all_items_emb.shape[1]

        # Initialize beta schedule
        betas = get_named_beta_schedule(
            schedule_name='linear',
            num_diffusion_timesteps=self.T,
            noise_scale=self.noise_scale,
            noise_min=self.noise_min,
            noise_max=self.noise_max
        )
        self.betas = torch.tensor(betas, dtype=torch.float32).to(self.device)

        # Precompute diffusion coefficients
        self._precompute_diffusion_coefficients()

        # Build denoising network - use CSDMUnet (matching original CSDM)
        # Two modes for CSDMUnet:
        # 1. use_condition_input=False: Original CSDM (side info only through coupled x_T)
        # 2. use_condition_input=True: Conditional CSDM (side info as network condition + coupled x_T)
        use_original_unet = self.model_config.get("use_original_unet", True)
        use_condition_input = self.model_config.get("use_condition_input", True)  # Default: use condition

        if use_original_unet:
            # Use original CSDM Unet architecture
            # Original: Unet(in_dims=[emb_dim]*3, out_dims=[emb_dim]*3, emb_size=2*emb_dim)
            time_emb_dim = 2 * self.backbone_emb_dim  # original uses emb_size = 2 * emb_dim

            if use_condition_input:
                # CSDMUnet with condition input (side info as network condition + coupled x_T)
                # Condition embedding is ADDED to time embedding (not concatenated)
                self.net = CSDMUnet(
                    emb_dim=self.backbone_emb_dim,
                    in_dims=[self.backbone_emb_dim, self.backbone_emb_dim, self.backbone_emb_dim],
                    out_dims=[self.backbone_emb_dim, self.backbone_emb_dim, self.backbone_emb_dim],
                    time_emb_dim=time_emb_dim,
                    norm=False,
                    dropout=0.5,
                    cond_dim=self.side_info_dim
                )
                print(f"[CSDM] Using CSDMUnet with condition input (cond_dim={self.side_info_dim}, cond added to time_emb)")
            else:
                # Original CSDMUnet without condition input
                self.net = CSDMUnet(
                    emb_dim=self.backbone_emb_dim,
                    in_dims=[self.backbone_emb_dim, self.backbone_emb_dim, self.backbone_emb_dim],
                    out_dims=[self.backbone_emb_dim, self.backbone_emb_dim, self.backbone_emb_dim],
                    time_emb_dim=time_emb_dim,
                    norm=False,
                    dropout=0.5,
                    cond_dim=0
                )
                print(f"[CSDM] Using original CSDMUnet (no condition input)")
        else:
            # Use condition-based network (like DDPM)
            self.net = CSDMDenoiseNet(
                emb_dim=self.backbone_emb_dim,
                hidden_dim=self.mlp_latent_dim,
                time_emb_dim=self.time_emb_dim,
                content_dim=self.side_info_dim,
                cond_dim=self.cond_dim,
                num_layers=self.num_mlp_layers,
                block_hidden_dim=self.block_hidden_dim,
            )
            print(f"[CSDM] Using CSDMDenoiseNet (with condition input)")

        # ========== Original CSDM encoder/decoder structure ==========
        # Original CSDM uses:
        # - mean_encoder: maps GT embedding to diffusion space (x_0)
        # - mean_encoder_p: maps side info to diffusion space (x_T)
        # - decoder: maps diffusion output back to embedding space
        #
        # Alternative: use_encoder_decoder=False
        # - x_0 = GT_embedding (no encoding)
        # - x_T = encoder_p(side_info) (only need this mapping)
        # - output = DDIM result (no decoding)
        # This is more similar to DDPM, just starting from encoded side_info instead of noise
        self.use_encoder_decoder = self.model_config.get("use_encoder_decoder", True)

        if self.coupled_weight > 0:
            # encoder_p hidden dim (for multi-layer MLP)
            encoder_p_hidden = self.model_config.get("encoder_p_hidden", 256)

            if self.use_encoder_decoder:
                # Full encoder/decoder structure (original CSDM)
                self.mean_encoder = nn.Linear(self.backbone_emb_dim, self.backbone_emb_dim)
                # Multi-layer MLP for encoder_p (side_info -> embedding)
                self.mean_encoder_p = nn.Sequential(
                    nn.Linear(self.side_info_dim, encoder_p_hidden),
                    nn.ReLU(),
                    nn.Linear(encoder_p_hidden, encoder_p_hidden),
                    nn.ReLU(),
                    nn.Linear(encoder_p_hidden, self.backbone_emb_dim)
                )
                self.decoder = nn.Linear(self.backbone_emb_dim, self.backbone_emb_dim)
                print(f"[CSDM] Using full encoder/decoder structure (encoder_p: {self.side_info_dim}->{encoder_p_hidden}->{self.backbone_emb_dim})")
            else:
                # Simplified: only encoder_p to map side_info to embedding space
                # x_0 = GT, x_T = encoder_p(side_info), output = DDIM result
                self.mean_encoder = None
                # Multi-layer MLP for encoder_p (side_info -> embedding)
                self.mean_encoder_p = nn.Sequential(
                    nn.Linear(self.side_info_dim, encoder_p_hidden),
                    nn.ReLU(),
                    nn.Linear(encoder_p_hidden, encoder_p_hidden),
                    nn.ReLU(),
                    nn.Linear(encoder_p_hidden, self.backbone_emb_dim)
                )
                self.decoder = None
                print(f"[CSDM] Using simplified structure (encoder_p MLP: {self.side_info_dim}->{encoder_p_hidden}->{self.backbone_emb_dim})")

        print(f"[CSDM] Built with T={self.T}, timesteps={self.timesteps}")
        print(f"[CSDM] coupled_weight={self.coupled_weight}")
        print(f"[CSDM] betas range: [{self.betas.min().item():.6f}, {self.betas.max().item():.6f}]")

    def _precompute_diffusion_coefficients(self):
        """Precompute diffusion coefficients including coupled c_t (exactly matching original CSDM)."""
        self.alphas = (1.0 - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(self.device)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], [1, 0], 'constant', 1.0).to(self.device)

        # Log versions for numerical stability
        self.log_alphas = torch.log(self.alphas).to(self.device)
        self.log_alphas_cumprod = torch.log(self.alphas_cumprod).to(self.device)
        self.log_alphas_cumprod_prev = torch.log(self.alphas_cumprod_prev).to(self.device)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod).to(self.device)
        self.log_one_minus_alphas_cumprod_prev = torch.log(1.0 - self.alphas_cumprod_prev).to(self.device)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod).to(self.device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod).to(self.device)

        # coef1 = 1 / sqrt(alpha_t)
        self.log_sqrt_alphas = 0.5 * self.log_alphas
        self.coef1 = torch.exp(-self.log_sqrt_alphas).to(self.device)

        # coef2 = coef1 * beta_t / sqrt(1 - alpha_bar_t)
        self.coef2 = (self.coef1 * self.betas / self.sqrt_one_minus_alphas_cumprod).to(self.device)

        # Posterior variance: tilde_beta_t = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        self.tilde_betas = (self.betas * torch.exp(
            self.log_one_minus_alphas_cumprod_prev - self.log_one_minus_alphas_cumprod
        )).to(self.device)
        self.posterior_variance = self.tilde_betas

        # ========== Compute c_t for coupled diffusion (exactly matching original CSDM) ==========
        if self.coupled_weight > 0:
            # ele[t,s] = sqrt(alpha_bar_t * beta_s / alpha_bar_s)
            ele = torch.zeros((self.T, self.T), dtype=torch.float64, device=self.device)
            for t in range(self.T):
                for s in range(t + 1):
                    ele[t, s] = torch.exp(0.5 * (
                        self.log_alphas_cumprod[t] + torch.log(self.betas[s]) - self.log_alphas_cumprod[s]
                    ))

            c_numerator = torch.sum(ele, dim=1)
            c_denominator = c_numerator[-1]

            self.const_c = c_denominator.float().to(self.device)
            self.ct = (c_numerator / c_denominator).float().to(self.device)
            self.ct_prev = F.pad(self.ct[:-1], [1, 0], 'constant', 0.0).to(self.device)
            self.ct_prev_tmp = F.pad(self.ct[:-1], [1, 0], 'constant', 1.0).to(self.device)

            # ========== Compute coef3 = coef1 * (cp1 + cp2 + cp3) ==========
            # cp1 = ct_prev_tmp * beta * (0.5 * alpha) / (1 - alpha_bar)
            # IMPORTANT: original uses log(0.5 * alphas), NOT 0.5 * log(alphas)
            self.cp1 = torch.exp(
                torch.log(self.ct_prev_tmp) + torch.log(self.betas) + torch.log(0.5 * self.alphas)
                - self.log_one_minus_alphas_cumprod
            )
            self.cp1 = F.pad(self.cp1[1:], [1, 0], 'constant', 0.0).to(self.device)

            # cp2 = -(alpha - alpha_bar) * sqrt(beta) / (C * (1 - alpha_bar))
            alphas_minus_alphas_bar = self.alphas - self.alphas_cumprod
            alphas_minus_alphas_bar_padded = F.pad(alphas_minus_alphas_bar[1:], [1, 0], 'constant', 1.0).to(self.device)
            self.cp2 = -torch.exp(
                torch.log(alphas_minus_alphas_bar_padded) + 0.5 * torch.log(self.betas)
                - torch.log(self.const_c) - self.log_one_minus_alphas_cumprod
            )
            self.cp2 = F.pad(self.cp2[1:], [1, 0], 'constant', 0.0).to(self.device)

            # cp3 = -beta * ct / (1 - alpha_bar)
            self.cp3 = -torch.exp(
                torch.log(self.betas) + torch.log(self.ct) - self.log_one_minus_alphas_cumprod
            ).to(self.device)

            # coef3 = coef1 * (cp1 + cp2 + cp3)
            self.coef3 = (self.coef1 * (self.cp1 + self.cp2 + self.cp3)).float().to(self.device)

            print(f"[CSDM] ct range: [{self.ct.min().item():.6f}, {self.ct.max().item():.6f}]")
            print(f"[CSDM] const_c: {self.const_c.item():.6f}")
            print(f"[CSDM] coef3 range: [{self.coef3.min().item():.6f}, {self.coef3.max().item():.6f}]")
        else:
            self.ct = torch.zeros(self.T, device=self.device)
            self.ct_prev = torch.zeros(self.T, device=self.device)
            self.coef3 = torch.zeros(self.T, device=self.device)

    def get_index_from_list(self, vals, t, x_shape):
        """Extract values from list based on timestep indices."""
        batch_size = t.shape[0]
        out = vals.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

    def q_sample(self, x_0, t, noise, x_T=None):
        """
        Forward diffusion with coupled x_T term (original CSDM formula).
        x_t = sqrt(alpha_bar_t) * x_0 + c_t * dropout(x_T) + sqrt(1 - alpha_bar_t) * epsilon

        IMPORTANT: Original CSDM uses F.dropout(x_T, p=0.5) for regularization!
        """
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)

        # Standard term: sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
        x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise

        # Add coupled term: c_t * dropout(x_T) (original CSDM uses dropout!)
        if x_T is not None and self.coupled_weight > 0:
            ct = self.get_index_from_list(self.ct, t, x_0.shape)
            # CRITICAL: Original CSDM applies dropout to x_T during training
            x_T_dropped = F.dropout(x_T, p=0.5, training=self.training)
            x_t = x_t + ct * x_T_dropped

        return x_t

    def ddim_step(self, x_t, t, t_next, item_content, x_T=None):
        """
        DDIM denoising step (exactly matching original CSDM generalized_steps).

        Original CSDM DDIM formula:
        1. Predict x_0: x0_t = (x_t - c_t * x_T - eps * sqrt(1 - α̅_t)) / sqrt(α̅_t)
        2. Update: x_{t-1} = sqrt(α̅_{t-1}) * x0_t + c1 * noise + c2 * eps + c_{t-1} * x_T

        where:
        - c1 = eta * sqrt((1 - α̅_t/α̅_{t-1}) * (1 - α̅_{t-1}) / (1 - α̅_t))
        - c2 = sqrt(1 - α̅_{t-1} - c1^2)
        """
        # Get alpha_bar values
        at = self.get_index_from_list(self.alphas_cumprod, t, x_t.shape)

        # Handle t_next = -1 (final step)
        if t_next[0].item() < 0:
            at_next = torch.ones_like(at)
        else:
            at_next = self.get_index_from_list(self.alphas_cumprod, t_next, x_t.shape)

        # Predict noise
        eps = self.net(x_t, t, item_content)

        # Predict x_0 from x_t
        if x_T is not None and self.coupled_weight > 0:
            ct = self.get_index_from_list(self.ct, t, x_t.shape)
            # x0_t = (x_t - c_t * x_T - eps * sqrt(1 - α̅_t)) / sqrt(α̅_t)
            x0_t = (x_t - ct * x_T - eps * (1 - at).sqrt()) / at.sqrt()
        else:
            # Standard DDIM: x0_t = (x_t - eps * sqrt(1 - α̅_t)) / sqrt(α̅_t)
            x0_t = (x_t - eps * (1 - at).sqrt()) / at.sqrt()

        # DDIM coefficients
        eta = self.model_config.get("eta", 0.0)  # 0 = deterministic
        c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
        c2 = ((1 - at_next) - c1 ** 2).sqrt()

        # Update x_t
        if x_T is not None and self.coupled_weight > 0:
            # Handle t_next = -1 (final step, ct_next = 0)
            if t_next[0].item() < 0:
                ct_next = torch.zeros_like(ct)
            else:
                ct_next = self.get_index_from_list(self.ct, t_next, x_t.shape)
            # x_{t-1} = sqrt(α̅_{t-1}) * x0_t + c1 * noise + c2 * eps + c_{t-1} * x_T
            x_t_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x_t) + c2 * eps + ct_next * x_T
        else:
            # Standard DDIM update
            x_t_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x_t) + c2 * eps

        return x_t_next

    def denoise_step(self, x, t, item_content, x_T=None):
        """
        Single denoising step using DDPM formula (for backward compatibility).
        Used when not using DDIM sampling.

        Original CSDM DDPM formula:
        x_{t-1} = coef1 * x_t - coef2 * eps + coef3 * x_T
        """
        coef1_t = self.get_index_from_list(self.coef1, t, x.shape)
        coef2_t = self.get_index_from_list(self.coef2, t, x.shape)

        # Predict noise
        eps = self.net(x, t, item_content)

        # Compute mean: coef1 * x_t - coef2 * eps
        model_mean = coef1_t * x - coef2_t * eps

        # Add x_T coupled term: + coef3 * x_T (original CSDM)
        if x_T is not None and self.coupled_weight > 0:
            coef3_t = self.get_index_from_list(self.coef3, t, x.shape)
            model_mean = model_mean + coef3_t * x_T

        # Add noise for t > 0
        if t[0].item() == 0:
            return model_mean
        else:
            posterior_variance_t = self.get_index_from_list(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    def recon_cold_item_embedding(self):
        """
        Generate embeddings for all cold items.

        Two modes:
        1. skip_diffusion=True: directly use decoder(mean_encoder_p(side_info))
        2. skip_diffusion=False: use DDIM sampling then decoder
        """
        all_cold_item_embeddings = None
        is_save = False

        # Check if we should skip diffusion (for ablation study)
        skip_diffusion = self.model_config.get("skip_diffusion", False)

        # Get DDIM sequence (matching original CSDM get_seq)
        ddim_steps = self.timesteps
        stride = max(1, self.T // ddim_steps)
        seq = list(range(0, self.T, stride))
        seq_next = [-1] + list(seq[:-1])

        for batch_idx in tqdm.tqdm(
            range(math.ceil(len(self.cold_items) / self.sample_batch_size)),
            desc="Sampling cold item embeddings"
        ):
            cold_items_ids = self.cold_items[
                batch_idx * self.sample_batch_size:(batch_idx + 1) * self.sample_batch_size
            ]

            # Get side information for cold items
            item_content = self.all_feature[cold_items_ids].to(self.device)

            if self.coupled_weight > 0:
                # x_T = mean_encoder_p(side_info)
                x_T = self.mean_encoder_p(item_content)

                if skip_diffusion:
                    # Ablation: directly decode without diffusion
                    if self.use_encoder_decoder and self.decoder is not None:
                        x = self.decoder(x_T)
                    else:
                        x = x_T  # No decoder, x_T is the output
                    if not is_save:
                        embedding_list = [x_T[0].detach().cpu().tolist(), x[0].detach().cpu().tolist()]
                        cold_item_id = cold_items_ids[0]
                else:
                    # Full diffusion process
                    x = x_T.clone()

                    # Track trajectory for first item
                    if not is_save:
                        embedding_list = [x[0].detach().cpu().tolist()]
                        cold_item_id = cold_items_ids[0]

                    # DDIM reverse process
                    for i, j in zip(reversed(seq), reversed(seq_next)):
                        t = torch.full((x.shape[0],), i, device=self.device, dtype=torch.long)
                        t_next = torch.full((x.shape[0],), j, device=self.device, dtype=torch.long)
                        x = self.ddim_step(x, t, t_next, item_content, x_T=x_T)
                        if not is_save:
                            embedding_list.append(x[0].detach().cpu().tolist())

                    # Decode diffusion output (only if using encoder/decoder)
                    if self.use_encoder_decoder and self.decoder is not None:
                        x = self.decoder(x)
                    # else: x is already in embedding space, no decoding needed
            else:
                # Pure DDPM: start from random noise
                x = torch.randn(item_content.shape[0], self.backbone_emb_dim).to(self.device)

                # Track trajectory for first item (initial state)
                if not is_save:
                    embedding_list = [x[0].detach().cpu().tolist()]
                    cold_item_id = cold_items_ids[0]

                # DDIM reverse process with side info as condition only
                for i, j in zip(reversed(seq), reversed(seq_next)):
                    t = torch.full((x.shape[0],), i, device=self.device, dtype=torch.long)
                    t_next = torch.full((x.shape[0],), j, device=self.device, dtype=torch.long)
                    x = self.ddim_step(x, t, t_next, item_content, x_T=None)
                    if not is_save:
                        embedding_list.append(x[0].detach().cpu().tolist())

            if batch_idx == 0:
                all_cold_item_embeddings = x
            else:
                all_cold_item_embeddings = torch.cat((all_cold_item_embeddings, x), dim=0)
            is_save = True

        assert all_cold_item_embeddings.shape[0] == len(self.cold_items)

        # Plot trajectory for the first cold item
        coupled_mode = "coupled" if self.coupled_weight > 0 else "ddpm"
        plot_single_item_embedding_trajectory(
            item_embedding_list=embedding_list,
            gt_embedding=self.all_items_emb[cold_item_id].cpu(),
            save_fig_name=f"recon_item_trajectory_{coupled_mode}",
            dataset_name=self.args["dataset"],
            model_name=self.args["model"]
        )

        return all_cold_item_embeddings

    def loss(self, users, pos_items, neg_items):
        """
        Compute training loss.

        Original CSDM trains encoder/decoder through downstream CTR task.
        Since we don't have CTR, we add:
        1. Noise prediction loss (main diffusion loss)
        2. Encoder-decoder reconstruction loss: decoder(mean_encoder(x)) ≈ x
        3. Alignment loss: mean_encoder_p(side_info) should be close to mean_encoder(GT)

        CRITICAL: The align_loss is essential for training encoder_p!
        Without downstream task supervision (like CTR), encoder_p has no gradient
        to learn meaningful side_info -> embedding mapping.
        """
        batch_size = users.shape[0]

        # Get embeddings
        x_0_raw = self.all_items_emb[pos_items]  # GT embedding
        item_content = self.all_feature[pos_items]  # side info

        # Sample timesteps
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()

        # Generate noise
        noise = torch.randn_like(x_0_raw)

        # === Loss computation ===
        loss_dict = {}
        total_loss = 0.0

        if self.coupled_weight > 0:
            # Get x_0 and x_T based on use_encoder_decoder setting
            if self.use_encoder_decoder:
                # Full encoder/decoder: x_0 = encoder(GT), x_T = encoder_p(side_info)
                x_0 = self.mean_encoder(x_0_raw)
                x_T = self.mean_encoder_p(item_content)
            else:
                # Simplified: x_0 = GT, x_T = encoder_p(side_info)
                x_0 = x_0_raw
                x_T = self.mean_encoder_p(item_content)

            # Forward diffusion: q_sample with coupled x_T term
            x_t = self.q_sample(x_0, t, noise, x_T)

            # Predict noise
            pred_noise = self.net(x_t, t, item_content)

            # 1. Noise prediction loss (main loss)
            noise_loss = F.mse_loss(pred_noise, noise) * self.noise_loss_weight
            loss_dict["noise_loss"] = noise_loss
            total_loss += noise_loss

            # 2. Encoder-decoder reconstruction loss (only when using encoder/decoder)
            # decoder(mean_encoder(x)) should ≈ x
            if self.use_encoder_decoder and self.recon_loss_weight > 0 and self.decoder is not None:
                x_0_recon = self.decoder(x_0)
                recon_loss = F.mse_loss(x_0_recon, x_0_raw) * self.recon_loss_weight
                loss_dict["recon_loss"] = recon_loss
                total_loss += recon_loss

            # 3. Alignment loss: mean_encoder_p(side_info) ≈ x_0
            # CRITICAL: This is the key supervision for encoder_p!
            # Without this, encoder_p cannot learn to map side_info to embedding space.
            # Default weight is 1.0 to ensure encoder_p is properly trained.
            align_weight = self.model_config.get("align_loss_weight", 1.0)
            if align_weight > 0:
                align_loss = F.mse_loss(x_T, x_0.detach()) * align_weight
                loss_dict["align_loss"] = align_loss
                total_loss += align_loss

            # 4. End-to-end prediction loss (only when using encoder/decoder)
            if self.use_encoder_decoder and self.model_config.get("e2e_loss_weight", 0.0) > 0 and self.decoder is not None:
                pred_emb = self.decoder(x_T)
                e2e_loss = F.mse_loss(pred_emb, x_0_raw) * self.model_config.get("e2e_loss_weight", 0.0)
                loss_dict["e2e_loss"] = e2e_loss
                total_loss += e2e_loss

        else:
            x_0 = x_0_raw
            x_T = None
            x_t = self.q_sample(x_0, t, noise, x_T)
            pred_noise = self.net(x_t, t, item_content)
            noise_loss = F.mse_loss(pred_noise, noise) * self.noise_loss_weight
            loss_dict["noise_loss"] = noise_loss
            total_loss += noise_loss

        loss_dict["loss"] = total_loss
        return loss_dict

    def get_user_item_embedding(self):
        """Get all embeddings with generated cold item embeddings."""
        item_embedding_result = self.all_items_emb.detach().clone()
        recon_embedding = self.recon_cold_item_embedding()
        item_embedding_result[self.cold_items] = recon_embedding
        return self.all_users_emb, item_embedding_result

    def get_user_cold_item_embedding(self):
        """Get user embeddings and cold item embeddings only."""
        cold_item_embedding = self.recon_cold_item_embedding()
        return self.all_users_emb, cold_item_embedding

    def forward(self, x, t, item_content=None):
        """Forward pass."""
        return self.net(x.to(self.device), t.to(self.device), item_content)

"""
Conditional Flow Matching for Cold Item Start

Flow Matching learns to transport samples from a source distribution (e.g., CVAE prior)
to a target distribution (item embeddings) via an ODE.

Key advantages over DDIM:
1. Direct transport from any prior distribution (no need for Gaussian assumption)
2. Simpler training objective (velocity field regression)
3. Faster inference with fewer ODE steps
"""

from .base import ColdItemStartModel, MLP, BaseComponent, ColdItemStartPipelineModel
from utils.criterion import *

import torch.nn as nn
import torch
import math
import tqdm


class SinusoidalPositionEmbeddings(BaseComponent):
    """Sinusoidal positional embeddings for continuous time t in [0, 1]."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        if len(time.shape) == 2:
            embeddings = time[:, :, None] * embeddings[None, None, :]
        else:
            embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class TimeEmbedding(BaseComponent):
    """Time embedding module for flow matching."""
    def __init__(self, emb_dim, H):
        super().__init__()
        self.emb_dim = emb_dim
        self.position_encoder = SinusoidalPositionEmbeddings(dim=emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(emb_dim, H),
            nn.SiLU(),
            nn.Linear(H, H)
        )

    def forward(self, time):
        time_emb = self.position_encoder(time)
        return self.time_mlp(time_emb)


class FlowBlock(nn.Module):
    """Residual block for velocity network."""
    def __init__(self, dim, cond_dim, hidden_dim=None):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        if hidden_dim is None:
            hidden_dim = dim * 2

        self.fc = nn.Sequential(
            nn.Linear(dim + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )
        # Zero-init for residual stability
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x, cond):
        h = self.norm(x)
        h = torch.cat([h, cond], dim=-1)
        return x + self.fc(h)


class VelocityNet(BaseComponent):
    """
    Velocity network for Flow Matching.
    Predicts v(x_t, t, c) where x_t = (1-t)*x_0 + t*x_1
    """
    def __init__(
        self,
        emb_dim,
        hidden_dim,
        time_emb_dim,
        content_dim,
        prior_dim,
        cond_dim=64,
        num_layers=3,
        block_hidden_dim=None
    ):
        super().__init__()

        self.time_mlp = TimeEmbedding(time_emb_dim, cond_dim)
        self.content_mlp = nn.Linear(content_dim, cond_dim)
        self.prior_mlp = nn.Linear(prior_dim, cond_dim)

        self.input_proj = nn.Linear(emb_dim, hidden_dim)

        self.blocks = nn.ModuleList([
            FlowBlock(hidden_dim, cond_dim, block_hidden_dim)
            for _ in range(num_layers)
        ])

        self.output_proj = nn.Linear(hidden_dim, emb_dim)
        # Zero-init output for stability
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x_t, t, content, z_prior=None):
        """
        Args:
            x_t: interpolated state [B, emb_dim]
            t: time in [0, 1], shape [B] or [B, 1]
            content: side information [B, content_dim]
            z_prior: CVAE prior latent (optional) [B, prior_dim]
        Returns:
            velocity: predicted velocity field [B, emb_dim]
        """
        if content is None:
            content = torch.zeros(x_t.size(0), self.content_mlp.in_features, device=x_t.device)

        # Ensure t is 1D for time embedding
        if len(t.shape) == 2:
            t = t.squeeze(-1)

        t_emb = self.time_mlp(t)
        c_emb = self.content_mlp(content)

        # Combine conditions
        if z_prior is not None:
            z_emb = self.prior_mlp(z_prior)
            cond = t_emb + c_emb + z_emb
        else:
            cond = t_emb + c_emb

        h = self.input_proj(x_t)
        for block in self.blocks:
            h = block(h, cond)

        return self.output_proj(h)


class FlowCVAE(ColdItemStartModel):
    """
    CVAE for learning the source distribution in Flow Matching.
    Provides structured prior z_p conditioned on side information.
    """
    def __init__(
        self,
        model_name="FlowCVAE",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super().__init__(model_name, dataset_config, model_config, **kwargs)

        self.latent_dim = self.model_config.get("cvae_latent_dim", [128, 64])
        self.kl_loss_weight = float(self.model_config.get("cvae_kl_loss_weight", 0.1))
        self.std_weight = float(self.model_config.get("cvae_std_weight", 1.0))

    def _build(self):
        self.emb_dim = self.all_items_emb.shape[1]

        # Posterior: q(z|x, c)
        self.q_encoder = MLP(
            input_dim=self.emb_dim + self.side_info_dim,
            hidden_dim=self.latent_dim,
            output_dim=self.latent_dim[-1] * 2,
            act_class=nn.SiLU,
            use_bn=False
        )

        # Prior: p(z|c)
        self.p_encoder = MLP(
            input_dim=self.side_info_dim,
            hidden_dim=self.latent_dim,
            output_dim=self.latent_dim[-1] * 2,
            act_class=nn.SiLU,
            use_bn=False
        )

        # Decoder: p(x|z, c)
        self.decoder = MLP(
            input_dim=self.latent_dim[-1] + self.side_info_dim,
            hidden_dim=self.latent_dim[::-1],
            output_dim=self.emb_dim,
            act_class=nn.SiLU,
            use_bn=False
        )

        return self

    def reparameterize(self, mu, logvar, std_weight=1.0):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std * std_weight

    def loss(self, x, side_info):
        # Posterior
        h_q = self.q_encoder(torch.cat([x, side_info], dim=-1))
        q_mu, q_logvar = h_q.chunk(2, dim=-1)

        # Prior
        h_p = self.p_encoder(side_info)
        p_mu, p_logvar = h_p.chunk(2, dim=-1)

        # Sample from posterior
        z_q = self.reparameterize(q_mu, q_logvar)

        # KL divergence: KL(q(z|x,c) || p(z|c))
        kl_loss = kl_divergence_gaussian_v2(q_mu, q_logvar, p_mu, p_logvar) * self.kl_loss_weight

        # Reconstruction
        recon = self.decoder(torch.cat([z_q, side_info], dim=-1))
        recon_loss = mse_cold_items(recon, x)

        return {
            "loss": recon_loss + kl_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss
        }

    def sample_prior(self, side_info, deterministic=False):
        """Sample from prior p(z|c)."""
        h = self.p_encoder(side_info)
        p_mu, p_logvar = h.chunk(2, dim=-1)
        if deterministic:
            return p_mu
        return self.reparameterize(p_mu, p_logvar, std_weight=self.std_weight)

    def decode(self, z, side_info):
        """Decode from latent to embedding space."""
        return self.decoder(torch.cat([z, side_info], dim=-1))

    def forward(self, side_info, deterministic=False):
        """Generate embedding from side info."""
        z = self.sample_prior(side_info, deterministic=deterministic)
        recon = self.decode(z, side_info)
        return recon, z


class ConditionalFlowMatching(ColdItemStartPipelineModel):
    """
    Conditional Flow Matching for cold item embedding generation.

    Training: Learn velocity field v(x_t, t, c) where
        x_t = (1-t) * x_source + t * x_target
        target_velocity = x_target - x_source

    Inference: Solve ODE from x_0 (source) to x_1 (target)
        dx/dt = v(x_t, t, c)
    """
    def __init__(
        self,
        model_name="ConditionalFlowMatching",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super().__init__(model_name, dataset_config, model_config, **kwargs)

        # Flow matching config
        self.num_steps = self.model_config.get("num_steps", 10)
        self.sigma_min = float(self.model_config.get("sigma_min", 0.0))
        self.ot_ode = self.model_config.get("ot_ode", True)

        # Source distribution type
        self.source_type = self.model_config.get("source_type", "cvae")  # "cvae", "gaussian", "zero"

        # Network config
        self.mlp_latent_dim = self.model_config.get("mlp_latent_dim", 128)
        self.time_emb_dim = self.model_config.get("time_emb_dim", 32)
        self.cond_dim = self.model_config.get("cond_dim", 64)
        self.num_layers = self.model_config.get("num_layers", 3)
        self.block_hidden_dim = self.model_config.get("block_hidden_dim", None)
        self.prior_dim = self.model_config.get("cvae_latent_dim", [128, 64])[-1]

        # Loss weights
        self.velocity_loss_weight = float(self.model_config.get("velocity_loss_weight", 1.0))
        self.recon_loss_weight = float(self.model_config.get("recon_loss_weight", 0.1))
        self.norm_loss_weight = float(self.model_config.get("norm_loss_weight", 0.05))
        self.cf_nce_weight = float(self.model_config.get("cf_nce_weight", 0.0))
        self.cf_tau = float(self.model_config.get("cf_tau", 0.5))
        self.neg_k = self.model_config.get("neg_k", 128)

        # Sampling config
        self.sample_batch_size = self.model_config.get("sample_batch_size", 128)
        self.cfg_drop_prob = float(self.model_config.get("cfg_drop_prob", 0.0))

    def _build(self):
        self.backbone_emb_dim = self.all_items_emb.shape[1]

        # Velocity network
        self.velocity_net = VelocityNet(
            emb_dim=self.backbone_emb_dim,
            hidden_dim=self.mlp_latent_dim,
            time_emb_dim=self.time_emb_dim,
            content_dim=self.side_info_dim,
            prior_dim=self.prior_dim,
            cond_dim=self.cond_dim,
            num_layers=self.num_layers,
            block_hidden_dim=self.block_hidden_dim
        )

        # CVAE for structured prior (if using cvae source)
        if self.source_type == "cvae":
            self.cvae = FlowCVAE(
                model_config=self.model_config,
                dataset_config=self.dataset_config,
                **self.args
            )
            self.pipeline_models.append(self.cvae)

    def get_source_sample(self, item_content, batch_size=None):
        """Get samples from source distribution."""
        if self.source_type == "cvae":
            _, z_prior = self.cvae(item_content)
            x_source = self.cvae.decode(z_prior, item_content)
            return x_source, z_prior
        elif self.source_type == "gaussian":
            x_source = torch.randn(batch_size, self.backbone_emb_dim, device=self.device)
            return x_source, None
        else:  # zero
            x_source = torch.zeros(batch_size, self.backbone_emb_dim, device=self.device)
            return x_source, None

    def interpolate(self, x_0, x_1, t):
        """
        Optimal transport interpolation.
        x_t = (1 - t) * x_0 + t * x_1
        """
        if len(t.shape) == 1:
            t = t.unsqueeze(-1)
        return (1 - t) * x_0 + t * x_1

    def loss(self, users, pos_items, neg_items):
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        x_target = self.all_items_emb[pos_items]  # Target: true embeddings
        neg_x = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]

        # Sample time uniformly from [0, 1]
        t = torch.rand(batch_size, 1, device=self.device)

        # Get source samples
        x_source, z_prior = self.get_source_sample(item_content, batch_size)

        # Add small noise for numerical stability (optional)
        if self.sigma_min > 0:
            noise = torch.randn_like(x_target) * self.sigma_min
            x_target = x_target + noise * (1 - t)

        # Interpolate: x_t = (1-t) * x_source + t * x_target
        x_t = self.interpolate(x_source, x_target, t)

        # Target velocity: dx/dt = x_target - x_source (OT path)
        target_velocity = x_target - x_source

        # Classifier-free guidance dropout
        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0

        # Predict velocity
        pred_velocity = self.velocity_net(x_t, t.squeeze(-1), item_content_cfg, z_prior)

        # Loss calculation
        loss_dict = {}
        total_loss = 0.0

        # Velocity matching loss (main objective)
        velocity_loss = F.mse_loss(pred_velocity, target_velocity) * self.velocity_loss_weight
        loss_dict["velocity_loss"] = velocity_loss
        total_loss += velocity_loss

        # Reconstruction loss at t=1 (optional, for monitoring)
        if self.recon_loss_weight > 0:
            # Estimate x_1 from x_t using predicted velocity
            # x_1 ≈ x_t + (1-t) * v
            x_1_pred = x_t + (1 - t) * pred_velocity
            recon_loss = F.mse_loss(x_1_pred, x_target) * self.recon_loss_weight
            loss_dict["recon_loss"] = recon_loss
            total_loss += recon_loss

        # Norm alignment loss
        if self.norm_loss_weight > 0:
            x_1_pred = x_t + (1 - t) * pred_velocity
            target_norm = torch.norm(x_target, dim=1, keepdim=True)
            pred_norm = torch.norm(x_1_pred, dim=1, keepdim=True)
            norm_loss = F.mse_loss(pred_norm, target_norm) * self.norm_loss_weight
            loss_dict["norm_loss"] = norm_loss
            total_loss += norm_loss

        # Contrastive loss (optional)
        if self.cf_nce_weight > 0 and self.neg_k > 0:
            x_1_pred = x_t + (1 - t) * pred_velocity
            cf_nce_loss = sim_info_nce(user_embedding, x_1_pred, neg_x, self.cf_tau) * self.cf_nce_weight
            loss_dict["cf_nce_loss"] = cf_nce_loss
            total_loss += cf_nce_loss

        loss_dict["loss"] = total_loss
        return loss_dict

    @torch.no_grad()
    def sample(self, item_content, num_steps=None):
        """
        Generate embeddings using ODE integration.
        Euler method: x_{t+dt} = x_t + dt * v(x_t, t, c)
        """
        if num_steps is None:
            num_steps = self.num_steps

        batch_size = item_content.shape[0]

        # Start from source distribution
        x_t, z_prior = self.get_source_sample(item_content, batch_size)

        # Time steps from 0 to 1
        dt = 1.0 / num_steps

        for step in range(num_steps):
            t = torch.full((batch_size,), step * dt, device=self.device)

            # Predict velocity
            v = self.velocity_net(x_t, t, item_content, z_prior)

            # Euler step
            x_t = x_t + dt * v

        return x_t

    @torch.no_grad()
    def sample_midpoint(self, item_content, num_steps=None):
        """
        Generate embeddings using midpoint method (2nd order).
        More accurate than Euler with same number of function evaluations.
        """
        if num_steps is None:
            num_steps = self.num_steps

        batch_size = item_content.shape[0]
        x_t, z_prior = self.get_source_sample(item_content, batch_size)

        dt = 1.0 / num_steps

        for step in range(num_steps):
            t = torch.full((batch_size,), step * dt, device=self.device)
            t_mid = torch.full((batch_size,), (step + 0.5) * dt, device=self.device)

            # Half step
            v1 = self.velocity_net(x_t, t, item_content, z_prior)
            x_mid = x_t + 0.5 * dt * v1

            # Full step using midpoint velocity
            v2 = self.velocity_net(x_mid, t_mid, item_content, z_prior)
            x_t = x_t + dt * v2

        return x_t

    def recon_cold_item_embedding(self):
        """Generate embeddings for all cold items."""
        all_cold_embeddings = []

        num_batches = math.ceil(len(self.cold_items) / self.sample_batch_size)
        for batch_idx in tqdm.tqdm(range(num_batches), desc="Sampling cold item embeddings"):
            start_idx = batch_idx * self.sample_batch_size
            end_idx = min((batch_idx + 1) * self.sample_batch_size, len(self.cold_items))

            item_content = self.all_feature[self.cold_items[start_idx:end_idx]].to(self.device)

            # Use midpoint method for better accuracy
            embeddings = self.sample_midpoint(item_content)
            all_cold_embeddings.append(embeddings)

        all_cold_embeddings = torch.cat(all_cold_embeddings, dim=0)
        assert all_cold_embeddings.shape[0] == len(self.cold_items)
        return all_cold_embeddings

    def get_user_item_embedding(self):
        item_embedding_result = self.all_items_emb.detach().clone()
        recon_embedding = self.recon_cold_item_embedding()
        item_embedding_result[self.cold_items] = recon_embedding
        return self.all_users_emb, item_embedding_result

    def get_user_cold_item_embedding(self):
        cold_item_embedding = self.recon_cold_item_embedding()
        return self.all_users_emb, cold_item_embedding

    def forward(self, item_content):
        """Forward pass for generating embeddings."""
        return self.sample(item_content)


class RectifiedFlow(ConditionalFlowMatching):
    """
    Rectified Flow variant that learns straighter paths.

    Uses reflow procedure to iteratively straighten the learned flow.
    """
    def __init__(
        self,
        model_name="RectifiedFlow",
        dataset_config=None,
        model_config=None,
        **kwargs
    ):
        super().__init__(model_name, dataset_config, model_config, **kwargs)
        self.reflow_iter = self.model_config.get("reflow_iter", 0)

    def loss(self, users, pos_items, neg_items):
        """
        Rectified flow loss with optional reflow.
        For reflow_iter > 0, uses previously generated samples as source.
        """
        batch_size = users.shape[0]
        user_embedding = self.all_users_emb[users]
        x_target = self.all_items_emb[pos_items]
        neg_x = self.all_items_emb[neg_items]
        item_content = self.all_feature[pos_items]

        t = torch.rand(batch_size, 1, device=self.device)

        # For reflow, generate source using current model
        if self.reflow_iter > 0 and self.training:
            with torch.no_grad():
                x_source = self.sample(item_content)
            z_prior = None
        else:
            x_source, z_prior = self.get_source_sample(item_content, batch_size)

        x_t = self.interpolate(x_source, x_target, t)
        target_velocity = x_target - x_source

        mask = torch.rand(batch_size, device=self.device) < self.cfg_drop_prob
        item_content_cfg = item_content.clone()
        item_content_cfg[mask] = 0.0

        pred_velocity = self.velocity_net(x_t, t.squeeze(-1), item_content_cfg, z_prior)

        loss_dict = {}
        total_loss = 0.0

        velocity_loss = F.mse_loss(pred_velocity, target_velocity) * self.velocity_loss_weight
        loss_dict["velocity_loss"] = velocity_loss
        total_loss += velocity_loss

        if self.recon_loss_weight > 0:
            x_1_pred = x_t + (1 - t) * pred_velocity
            recon_loss = F.mse_loss(x_1_pred, x_target) * self.recon_loss_weight
            loss_dict["recon_loss"] = recon_loss
            total_loss += recon_loss

        if self.norm_loss_weight > 0:
            x_1_pred = x_t + (1 - t) * pred_velocity
            target_norm = torch.norm(x_target, dim=1, keepdim=True)
            pred_norm = torch.norm(x_1_pred, dim=1, keepdim=True)
            norm_loss = F.mse_loss(pred_norm, target_norm) * self.norm_loss_weight
            loss_dict["norm_loss"] = norm_loss
            total_loss += norm_loss

        if self.cf_nce_weight > 0 and self.neg_k > 0:
            x_1_pred = x_t + (1 - t) * pred_velocity
            cf_nce_loss = sim_info_nce(user_embedding, x_1_pred, neg_x, self.cf_tau) * self.cf_nce_weight
            loss_dict["cf_nce_loss"] = cf_nce_loss
            total_loss += cf_nce_loss

        loss_dict["loss"] = total_loss
        return loss_dict

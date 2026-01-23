"""
DMCIR: Diffusion Model for Cold-start Item Representation

PyTorch implementation migrated from official TensorFlow version.
Reference: DMCIR/src/DMCIR.py
"""
from .base import ColdItemStartModel, MLP, BaseComponent
from utils.metrics import plot_single_item_embedding_trajectory
from utils.criterion import *

import torch.nn as nn
import torch
import torch.nn.functional as F
import math
import tqdm
import numpy as np


class TimeEmbedding(BaseComponent):
    """
    Sinusoidal time step embedding.
    Converts integer time steps to continuous embeddings.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.half_dim = dim // 2

        # Precompute embedding coefficients
        emb = math.log(10000.0) / (self.half_dim - 1)
        emb = torch.exp(torch.arange(self.half_dim, dtype=torch.float32) * -emb)
        self.register_buffer('emb', emb)

    def forward(self, time):
        """
        Args:
            time: [batch_size] integer time steps
        Returns:
            [batch_size, dim] time embeddings
        """
        time = time.float()
        emb = time[:, None] * self.emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class TimeMLP(BaseComponent):
    """
    MLP to process time embeddings.
    """
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.SiLU(),  # Swish activation
            nn.Linear(output_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class DDPMUtil:
    """
    DDPM utility class for noise schedule and sampling.
    Migrated from official TensorFlow implementation.
    """
    def __init__(self, T, clip_min=-1.0, clip_max=1.0, device='cuda'):
        self.T = T
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.device = device

        # Will be populated by gen_noise_schedule
        self.alphas = None
        self.sqrt_alphas = None
        self.betas = None
        self.pi_alphas = None  # cumulative product of alphas
        self.one_minus_pi_alphas = None
        self.sqrt_pi_alphas = None
        self.sqrt_one_minus_pi_alphas = None
        self.p_vars = None
        self.p_sigmas = None

    @staticmethod
    def linear_beta_func(ts, end_ts, start_beta=0.0001, end_beta=0.02, noise_scale=1.0):
        """Linear beta schedule."""
        start = noise_scale * start_beta
        end = noise_scale * end_beta
        step = (end - start) / end_ts
        delta = (ts - 1) * step
        beta = start + delta
        return beta

    @staticmethod
    def cosine_beta_func(ts, end_ts):
        """Cosine beta schedule."""
        if ts == 0:
            return 1.0
        i_4_zero = -1.0 / (end_ts - 1.0)
        i_4_t = (ts - 1.0) / (end_ts - 1.0)
        i_4_t_minus_1 = (ts - 1.0 - 1.0) / (end_ts - 1.0)
        f_0 = math.cos((i_4_zero + 0.008) / 1.008 * math.pi / 2) ** 2
        f_i = math.cos((i_4_t + 0.008) / 1.008 * math.pi / 2) ** 2
        f_i_minus_1 = math.cos((i_4_t_minus_1 + 0.008) / 1.008 * math.pi / 2) ** 2
        alpha_bar_t = f_i / f_0
        alpha_bar_t_minus_1 = f_i_minus_1 / f_0
        beta_t = min(1.0 - alpha_bar_t / alpha_bar_t_minus_1, 0.999)
        return beta_t

    def gen_noise_schedule(self, start_beta=0.0001, end_beta=0.02, noise_scale=1.0, mode="linear"):
        """
        Generate noise schedule parameters.

        Args:
            start_beta: Starting beta value
            end_beta: Ending beta value
            noise_scale: Scale factor for noise
            mode: "linear" or "cosine"
        """
        alphas = [1.0]
        sqrt_alphas = [1.0]
        betas = [0.0]
        pi_alphas = [1.0]
        one_minus_pi_alphas = [0.0001]  # small value to avoid division by zero
        sqrt_pi_alphas = [1.0]
        sqrt_one_minus_pi_alphas = [0.0]
        p_vars = [0.0]
        p_sigmas = [0.0]

        pi_alpha_t = pi_alphas[0]

        for ts in range(1, self.T + 1):
            if mode == "cosine":
                beta_t = self.cosine_beta_func(ts, self.T)
            else:  # linear
                beta_t = self.linear_beta_func(ts, self.T, start_beta=start_beta,
                                               end_beta=end_beta, noise_scale=noise_scale)

            alpha_t = 1.0 - beta_t
            pi_alpha_t *= alpha_t
            one_minus_pi_alpha_t = 1.0 - pi_alpha_t
            sqrt_alpha_t = math.sqrt(alpha_t)
            sqrt_pi_alpha_t = math.sqrt(pi_alpha_t)
            sqrt_one_minus_pi_alpha_t = math.sqrt(one_minus_pi_alpha_t)

            alphas.append(alpha_t)
            sqrt_alphas.append(sqrt_alpha_t)
            betas.append(beta_t)
            pi_alphas.append(pi_alpha_t)
            one_minus_pi_alphas.append(one_minus_pi_alpha_t)
            sqrt_pi_alphas.append(sqrt_pi_alpha_t)
            sqrt_one_minus_pi_alphas.append(sqrt_one_minus_pi_alpha_t)

            # Posterior variance
            var_t = (betas[ts] * one_minus_pi_alphas[ts - 1]) / one_minus_pi_alphas[ts]
            sd_t = math.sqrt(var_t)
            p_vars.append(var_t)
            p_sigmas.append(sd_t)

        # Convert to tensors
        self.alphas = torch.tensor(alphas, dtype=torch.float32, device=self.device)
        self.sqrt_alphas = torch.tensor(sqrt_alphas, dtype=torch.float32, device=self.device)
        self.betas = torch.tensor(betas, dtype=torch.float32, device=self.device)
        self.pi_alphas = torch.tensor(pi_alphas, dtype=torch.float32, device=self.device)
        self.one_minus_pi_alphas = torch.tensor(one_minus_pi_alphas, dtype=torch.float32, device=self.device)
        self.sqrt_pi_alphas = torch.tensor(sqrt_pi_alphas, dtype=torch.float32, device=self.device)
        self.sqrt_one_minus_pi_alphas = torch.tensor(sqrt_one_minus_pi_alphas, dtype=torch.float32, device=self.device)
        self.p_vars = torch.tensor(p_vars, dtype=torch.float32, device=self.device)
        self.p_sigmas = torch.tensor(p_sigmas, dtype=torch.float32, device=self.device)

    def q_sample(self, x_0, t, eps):
        """
        Forward diffusion process: q(x_t | x_0).

        Args:
            x_0: [batch_size, emb_dim] original data
            t: [batch_size] time steps (1 to T)
            eps: [batch_size, emb_dim] noise
        Returns:
            x_t: [batch_size, emb_dim] noised data
        """
        sqrt_pi_alpha_t = self.sqrt_pi_alphas[t].unsqueeze(-1)
        sqrt_one_minus_pi_alpha_t = self.sqrt_one_minus_pi_alphas[t].unsqueeze(-1)

        x_t = sqrt_pi_alpha_t * x_0 + sqrt_one_minus_pi_alpha_t * eps
        return x_t

    def p_sample_eps_lb(self, x_t, t, eps_pred, noise, clip=True):
        """
        Reverse diffusion step with epsilon prediction (noise prediction).

        Args:
            x_t: [batch_size, emb_dim] current noisy data
            t: integer time step
            eps_pred: [batch_size, emb_dim] predicted noise
            noise: [batch_size, emb_dim] random noise for sampling
            clip: whether to clip output
        Returns:
            x_prev: [batch_size, emb_dim] denoised data at t-1
        """
        sqrt_alpha_t = self.sqrt_alphas[t]
        coef1 = 1.0 / sqrt_alpha_t
        beta_t = self.betas[t]
        sqrt_one_minus_pi_alpha_t = self.sqrt_one_minus_pi_alphas[t]
        coef2 = beta_t / sqrt_one_minus_pi_alpha_t
        sigma_t = self.p_sigmas[t]

        p_mean = coef1 * (x_t - coef2 * eps_pred)
        x_prev = p_mean + sigma_t * noise

        if clip:
            x_prev = torch.clamp(x_prev, self.clip_min, self.clip_max)

        return x_prev

    def p_sample_x0_lb(self, x_t, t, x0_pred, noise, clip=True):
        """
        Reverse diffusion step with x0 prediction.

        Args:
            x_t: [batch_size, emb_dim] current noisy data
            t: integer time step
            x0_pred: [batch_size, emb_dim] predicted original data
            noise: [batch_size, emb_dim] random noise for sampling
            clip: whether to clip output
        Returns:
            x_prev: [batch_size, emb_dim] denoised data at t-1
        """
        sqrt_alpha_t = self.sqrt_alphas[t]
        sqrt_alpha_t_minus_1 = self.sqrt_alphas[t - 1] if t > 1 else torch.tensor(1.0, device=self.device)
        one_minus_pi_alpha_t_minus_1 = self.one_minus_pi_alphas[t - 1] if t > 1 else torch.tensor(0.0001, device=self.device)
        one_minus_pi_alpha_t = self.one_minus_pi_alphas[t]
        inv_one_minus_pi_alpha_t = 1.0 / one_minus_pi_alpha_t
        beta_t = self.betas[t]
        sigma_t = self.p_sigmas[t]

        coef1 = sqrt_alpha_t * one_minus_pi_alpha_t_minus_1
        coef2 = sqrt_alpha_t_minus_1 * beta_t
        p_mean = inv_one_minus_pi_alpha_t * (coef1 * x_t + coef2 * x0_pred)

        x_prev = p_mean + sigma_t * noise

        if clip:
            x_prev = torch.clamp(x_prev, self.clip_min, self.clip_max)

        return x_prev


class DMCIRPredictor(BaseComponent):
    """
    DMCIR Predictor Network with Mixture of Experts.

    Architecture:
    1. Time embedding: sinusoidal + MLP
    2. Condition embedding: linear projection
    3. MoE: multiple expert networks with gating
    4. Main predictor: MLP with skip connections

    Outputs two predictions:
    - x_predicted_1: from MoE (coarse prediction)
    - x_predicted_2: from main predictor (refined prediction)
    """
    def __init__(
        self,
        emb_dim,           # item embedding dimension
        cond_dim,          # condition (side info) dimension
        cond_emb_dim,      # condition embedding dimension
        num_experts=5,     # number of experts in MoE
        hlayers=[200, 200], # hidden layers for main predictor
        reg_weight=0.0001,  # L2 regularization weight
        time_emb_dim=4      # time embedding dimension
    ):
        super().__init__()

        self.emb_dim = emb_dim
        self.cond_dim = cond_dim
        self.cond_emb_dim = cond_emb_dim
        self.num_experts = num_experts
        self.hlayers = hlayers
        self.reg_weight = reg_weight

        # Time embedding
        self.time_embedding = TimeEmbedding(dim=time_emb_dim)
        self.time_mlp = TimeMLP(time_emb_dim, time_emb_dim)

        # Condition embedding
        self.cond_encoder = nn.Linear(cond_dim, cond_emb_dim)

        # Mixture of Experts
        if num_experts > 0:
            # Gating network
            self.gate = nn.Linear(cond_emb_dim, num_experts)

            # Expert networks
            self.experts = nn.ModuleList([
                nn.Linear(cond_emb_dim, emb_dim)
                for _ in range(num_experts)
            ])

        # Main predictor MLP
        # Input: [data, time_emb, x_pred_1, cond_emb]
        if num_experts > 0:
            input_dim = emb_dim + time_emb_dim + emb_dim + cond_emb_dim
        else:
            input_dim = emb_dim + time_emb_dim + cond_emb_dim

        layers = []
        prev_dim = input_dim
        for h_dim in hlayers:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.SiLU())  # Swish activation
            prev_dim = h_dim
        self.predictor_mlp = nn.Sequential(*layers)

        # Output layer
        self.output_layer = nn.Linear(prev_dim, emb_dim)

    def forward(self, x_t, time_steps, conditions, dropout_indicator=None, return_both=False):
        """
        Forward pass of the predictor.

        Args:
            x_t: [batch_size, emb_dim] noised data
            time_steps: [batch_size] time steps
            conditions: [batch_size, cond_dim] condition features (side info)
            dropout_indicator: [batch_size] binary mask for classifier-free guidance
            return_both: if True, return both predictions (for training)

        Returns:
            x_predicted_2: [batch_size, emb_dim] refined prediction
            (x_predicted_1, x_predicted_2): if return_both=True
        """
        batch_size = x_t.shape[0]

        # Time embedding
        time_emb = self.time_embedding(time_steps)
        time_emb = self.time_mlp(time_emb)

        # Condition embedding
        cond_emb = self.cond_encoder(conditions)

        # Apply classifier-free guidance dropout
        if dropout_indicator is not None:
            do_coef = 1.0 - dropout_indicator.unsqueeze(-1)
            cond_emb_after_do = do_coef * cond_emb
        else:
            cond_emb_after_do = cond_emb

        if self.num_experts > 0:
            # MoE: Compute gate weights
            gate_weights = torch.tanh(self.gate(cond_emb_after_do))  # [batch_size, num_experts]

            # Expert outputs
            expert_outputs = []
            for expert in self.experts:
                expert_out = expert(cond_emb_after_do)  # [batch_size, emb_dim]
                expert_outputs.append(expert_out.unsqueeze(1))  # [batch_size, 1, emb_dim]

            expert_outputs = torch.cat(expert_outputs, dim=1)  # [batch_size, num_experts, emb_dim]

            # Weighted sum of expert outputs
            gate_weights = gate_weights.unsqueeze(1)  # [batch_size, 1, num_experts]
            x_predicted_1 = torch.bmm(gate_weights, expert_outputs).squeeze(1)  # [batch_size, emb_dim]
            x_predicted_1 = torch.tanh(x_predicted_1)

            # Main predictor input: [data, time_emb, x_pred_1, cond_emb]
            h = torch.cat([x_t, time_emb, x_predicted_1, cond_emb_after_do], dim=-1)
        else:
            x_predicted_1 = None
            # Main predictor input: [data, time_emb, cond_emb]
            h = torch.cat([x_t, time_emb, cond_emb_after_do], dim=-1)

        # Main predictor
        h = self.predictor_mlp(h)
        x_predicted_2 = self.output_layer(h)

        if return_both:
            if x_predicted_1 is None:
                x_predicted_1 = x_predicted_2  # For compatibility when num_experts=0
            return x_predicted_1, x_predicted_2
        else:
            return x_predicted_2

    def get_reg_loss(self):
        """Compute L2 regularization loss."""
        reg_loss = 0.0
        for param in self.parameters():
            reg_loss += torch.sum(param ** 2)
        return self.reg_weight * reg_loss


class DMCIR(ColdItemStartModel):
    """
    DMCIR: Diffusion Model for Cold-start Item Representation.

    Key features:
    1. Diffusion-based generative model for cold item embedding
    2. Mixture of Experts for condition processing
    3. Dual prediction: MoE prediction + refined MLP prediction
    4. Classifier-free guidance support
    5. Supports both epsilon (noise) and x0 prediction modes
    """
    def __init__(
            self,
            model_name="DMCIR",
            dataset_config=None,
            model_config=None,
            **kwargs
        ):
        super(DMCIR, self).__init__(model_name, dataset_config, model_config, **kwargs)

        # Diffusion parameters
        self.T = self.model_config.get("d_max_t", 400)  # Max diffusion steps
        self.lb_type = self.model_config.get("d_lb_type", 1)  # 0: eps prediction, 1: x0 prediction
        self.gamma = self.model_config.get("d_gamma", 1.0)  # Classifier-free guidance param

        # Noise schedule
        self.noise_mode = self.model_config.get("d_noise_mode", "linear")
        self.start_beta = self.model_config.get("d_start_beta", 0.0001)
        self.end_beta = self.model_config.get("d_end_beta", 0.02)
        self.clip_range = self.model_config.get("d_clip", [-1.0, 1.0])

        # Network architecture
        self.cond_emb_dim = self.model_config.get("d_cond_emb_dim", 200)
        self.num_experts = self.model_config.get("d_moe_num_experts", 5)
        self.hlayers = self.model_config.get("d_hlayers", [200, 200])
        self.reg_weight = self.model_config.get("d_reg_w", 0.00001)
        self.time_emb_dim = self.model_config.get("d_time_emb_dim", 4)

        # Sampling
        self.sample_batch_size = self.model_config.get("sample_batch_size", 256)
        self.num_samples = self.model_config.get("i_num_samples", 1)

    def _build(self):
        """Build model components after loading backbone embeddings."""
        self.backbone_emb_dim = self.all_items_emb.shape[1]
        self.cond_dim = self.side_info_dim  # From parent MultiModalModel

        # Initialize DDPM utility
        self.ddpm_util = DDPMUtil(
            T=self.T,
            clip_min=self.clip_range[0],
            clip_max=self.clip_range[1],
            device=self.device
        )
        self.ddpm_util.gen_noise_schedule(
            start_beta=self.start_beta,
            end_beta=self.end_beta,
            noise_scale=1.0,
            mode=self.noise_mode
        )

        # Build predictor network
        self.predictor = DMCIRPredictor(
            emb_dim=self.backbone_emb_dim,
            cond_dim=self.cond_dim,
            cond_emb_dim=self.cond_emb_dim,
            num_experts=self.num_experts,
            hlayers=self.hlayers,
            reg_weight=self.reg_weight,
            time_emb_dim=self.time_emb_dim
        )

    def get_noised_data(self, x_0, t, eps):
        """
        Add noise to data according to forward diffusion process.

        Args:
            x_0: [batch_size, emb_dim] original data
            t: [batch_size] time steps
            eps: [batch_size, emb_dim] noise
        Returns:
            x_t: [batch_size, emb_dim] noised data
        """
        return self.ddpm_util.q_sample(x_0, t, eps)

    def loss(self, users, pos_items, neg_items):
        """
        Compute training loss.

        Args:
            users: [batch_size] user IDs
            pos_items: [batch_size] positive item IDs
            neg_items: [batch_size, num_neg] negative item IDs
        Returns:
            loss_dict: dictionary containing loss components
        """
        batch_size = pos_items.shape[0]

        # Get embeddings
        user_embedding = self.all_users_emb[users].to(self.device)
        batch_data = self.all_items_emb[pos_items].to(self.device)  # x_0: target embeddings
        batch_conditions = self.all_feature[pos_items].to(self.device)  # side info
        neg_x_0 = self.all_items_emb[neg_items].to(self.device)

        # Sample time steps
        time_steps = torch.randint(1, self.T + 1, (batch_size,), device=self.device)

        # Sample noise
        eps = torch.randn_like(batch_data, device=self.device)

        # Forward diffusion: add noise
        x_t = self.get_noised_data(batch_data, time_steps, eps)

        # Classifier-free guidance dropout
        dropout_rate = 1.0 - self.gamma
        if dropout_rate > 0:
            n_to_drop = int(np.floor(dropout_rate * batch_size))
            zero_indices = np.random.choice(batch_size, n_to_drop, replace=False)
            dropout_indicator = torch.zeros(batch_size, device=self.device)
            if len(zero_indices) > 0:
                dropout_indicator[zero_indices] = 1.0
        else:
            dropout_indicator = None

        # Forward pass: get both predictions for training
        predictions1, predictions2 = self.predictor(
            x_t, time_steps, batch_conditions,
            dropout_indicator=dropout_indicator,
            return_both=True
        )

        # Compute losses
        loss_dict = {}
        total_loss = 0.0

        # L2 regularization
        reg_loss = self.predictor.get_reg_loss()
        loss_dict["reg_loss"] = reg_loss
        total_loss += reg_loss

        if self.lb_type == 0:
            # Epsilon (noise) prediction mode
            pred_loss_1 = F.l1_loss(predictions1, eps)
            pred_loss_2 = F.l1_loss(predictions2, eps)
            loss_dict["eps_loss_1"] = pred_loss_1
            loss_dict["eps_loss_2"] = pred_loss_2
        else:
            # x0 prediction mode
            pred_loss_1 = F.l1_loss(predictions1, batch_data)
            pred_loss_2 = F.l1_loss(predictions2, batch_data)
            loss_dict["x0_loss_1"] = pred_loss_1
            loss_dict["x0_loss_2"] = pred_loss_2

        total_loss += pred_loss_1 + pred_loss_2

        loss_dict["loss"] = total_loss
        return loss_dict

    @torch.no_grad()
    def generate(self, conditions, clip=True):
        """
        Generate item embeddings from conditions via reverse diffusion.

        Args:
            conditions: [num_items, cond_dim] condition features
            clip: whether to clip output
        Returns:
            x_0: [num_items, emb_dim] generated embeddings
        """
        num_items = conditions.shape[0]

        # Start from pure noise
        x_t = torch.randn(num_items, self.backbone_emb_dim, device=self.device)
        x_t = torch.clamp(x_t, self.ddpm_util.clip_min, self.ddpm_util.clip_max)

        # No dropout during inference
        dropout_indicator = torch.zeros(num_items, device=self.device)

        # Reverse diffusion
        embedding_list = [x_t[0].cpu().tolist()]
        for t in range(self.T, 0, -1):
            if t > 1:
                noise = torch.randn_like(x_t, device=self.device)
            else:
                noise = torch.zeros_like(x_t, device=self.device)

            time_steps = torch.full((num_items,), t, device=self.device, dtype=torch.long)

            # Get prediction
            predictions = self.predictor(x_t, time_steps, conditions,
                                         dropout_indicator=dropout_indicator,
                                         return_both=False)

            # Reverse step
            if self.lb_type == 0:
                x_t = self.ddpm_util.p_sample_eps_lb(x_t, t, predictions, noise, clip=clip)
            else:
                x_t = self.ddpm_util.p_sample_x0_lb(x_t, t, predictions, noise, clip=clip)\
            
            embedding_list.append(x_t[0].cpu().tolist())

        return x_t, embedding_list

    @torch.no_grad()
    def gen_cold_item_embeddings(self, num_samples=1):
        """
        Generate embeddings for all cold items.

        Args:
            num_samples: number of samples to average (for stability)
        Returns:
            cold_item_emb: [num_cold_items, emb_dim]
        """
        sample_list = []

        for _ in range(num_samples):
            # Process in batches to avoid OOM
            all_embeddings = []
            is_save = False
            for batch_idx in tqdm.tqdm(range(math.ceil(len(self.cold_items) / self.sample_batch_size)),
                                       desc="Generating cold item embeddings"):
                start_idx = batch_idx * self.sample_batch_size
                end_idx = min((batch_idx + 1) * self.sample_batch_size, len(self.cold_items))
                batch_items = self.cold_items[start_idx:end_idx]

                item_content = self.all_feature[batch_items].to(self.device)
                batch_emb, emb_list = self.generate(item_content)
                all_embeddings.append(batch_emb)
                if not is_save:
                    emb_list_res = emb_list
                    cold_item_id = batch_items[0]
                    is_save = True

            plot_single_item_embedding_trajectory(
                item_embedding_list=emb_list_res, 
                gt_embedding=self.all_items_emb[cold_item_id].cpu(), 
                save_fig_name=f"recon_item_trajectory_{self.lb_type}", 
                dataset_name=self.args["dataset"], 
                model_name=self.args["model"]
            )
            sample_embeddings = torch.cat(all_embeddings, dim=0)
            sample_list.append(sample_embeddings)

        # Average over samples
        if num_samples > 1:
            stacked = torch.stack(sample_list, dim=0)
            cold_item_emb = torch.mean(stacked, dim=0)
        else:
            cold_item_emb = sample_list[0]

        return cold_item_emb

    def get_user_item_embedding(self):
        """
        Get user and all item embeddings for evaluation.
        Cold items use generated embeddings.

        Returns:
            user_emb: [num_users, emb_dim]
            item_emb: [num_items, emb_dim]
        """
        item_embedding_result = self.all_items_emb.detach().clone()
        cold_item_emb = self.gen_cold_item_embeddings(num_samples=self.num_samples)
        item_embedding_result[self.cold_items] = cold_item_emb

        return self.all_users_emb, item_embedding_result

    def get_user_cold_item_embedding(self):
        """
        Get user and cold item embeddings for cold-start evaluation.

        Returns:
            user_emb: [num_users, emb_dim]
            cold_item_emb: [num_cold_items, emb_dim]
        """
        cold_item_emb = self.gen_cold_item_embeddings(num_samples=self.num_samples)
        return self.all_users_emb, cold_item_emb

    def forward(self, x_t, time_steps, conditions, dropout_indicator=None):
        """
        Forward pass for noise/x0 prediction.

        Args:
            x_t: [batch_size, emb_dim] noised data
            time_steps: [batch_size] time steps
            conditions: [batch_size, cond_dim] condition features
            dropout_indicator: [batch_size] dropout mask
        Returns:
            predictions: [batch_size, emb_dim]
        """
        return self.predictor(x_t, time_steps, conditions,
                              dropout_indicator=dropout_indicator,
                              return_both=False)

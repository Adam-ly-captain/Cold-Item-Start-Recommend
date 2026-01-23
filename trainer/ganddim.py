from .base import WarmColdEndToEndBackboneTrainer
from utils.optimizer import get_optimizer

import torch


class GANDDIMEndToEndTrainer(WarmColdEndToEndBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GANDDIMEndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

        # GAN training config
        self.d_learning_rate = float(self.model_config.get("d_learning_rate", self.learning_rate))
        self.d_weight_decay = float(self.model_config.get("d_weight_decay", self.weight_decay))
        self.d_beta1 = float(self.model_config.get("d_beta1", 0.5))  # commonly 0.5 for GAN
        self.d_beta2 = float(self.model_config.get("d_beta2", 0.999))
        self.d_steps = self.model_config.get("d_steps", 1)  # D update frequency per G update
        self.g_steps = self.model_config.get("g_steps", 1)  # G update frequency per D update

    def init_model(self):
        """
        Override init_model to set up separate optimizers for generator and discriminator.
        """
        if self.args['pretrained']:
            checkpoint_dic_path = f"{self.model_config.get('checkpoint_path', './results/checkpoints')}/{self.args['model']}"
            pretrained_model = self.model_config.get("pretrained_model")
            self.cold_rec_model.load(f"{checkpoint_dic_path}/model/{pretrained_model}")
            all_parameters = self.cold_rec_model.count_parameters()
            self.log(f"load successfully and parameters count: {all_parameters}")
        else:
            init_method = self.model_config.get("weight_init", "")
            mean = self.model_config.get("weight_init_mean", 0)
            std = self.model_config.get("weight_init_std", 0.1)
            if init_method:
                self.cold_rec_model._init_weight(method=init_method, mean=mean, std=std)
                self.log(f"init weight of model params using `{init_method}` method")

        # Generator optimizer (diffusion network)
        g_params = list(self.cold_rec_model.net.parameters())
        self.optimizer = get_optimizer(
            self.model_config.get("optimizer", 'adam'),
            g_params,
            self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(self.beta1, self.beta2)
        )

        # Discriminator optimizer (if GAN is enabled)
        if self.cold_rec_model.use_gan:
            d_params = list(self.cold_rec_model.discriminator.parameters())
            self.d_optimizer = get_optimizer(
                self.model_config.get("d_optimizer", 'adam'),
                d_params,
                self.d_learning_rate,
                weight_decay=self.d_weight_decay,
                betas=(self.d_beta1, self.d_beta2)
            )
            self.log(f"GAN training enabled with discriminator, gan_type={self.cold_rec_model.gan_type}")

        self.cold_rec_model.to(self.device)
        self.is_init = True

    def get_pretrained_users_and_items_embedding(self):
        """
        Get user and all item embeddings for evaluation
        Returns:
            user_emb: [num_users, emb_dim]
            item_emb: [num_items, emb_dim]
        """
        return self.cold_rec_model.get_user_item_embedding()

    def get_pretrained_users_and_warm_items_embedding(self):
        return self.all_users_emb, self.all_items_emb[self.warm_item_list]

    def get_pretrained_users_and_cold_items_embedding(self):
        """
        Get user and cold item embeddings for evaluation
        Returns:
            user_emb: [num_users, emb_dim]
            cold_item_emb: [num_cold_items, emb_dim]
        """
        return self.cold_rec_model.get_user_cold_item_embedding()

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
        if len(neg_items.shape) == 1:
            neg_items = neg_items.unsqueeze(1)
        loss_dict = self.cold_rec_model.loss(users, pos_items, neg_items)

        return loss_dict

    def loss_backward(self, batch):
        """
        Override loss_backward to implement GAN alternating training.
        """
        users, pos_items, neg_items = batch
        users = torch.tensor(users).to(self.device)
        pos_items = torch.tensor(pos_items).to(self.device)
        neg_items = torch.tensor(neg_items).to(self.device)

        if len(neg_items.shape) == 1:
            neg_items = neg_items.unsqueeze(1)

        # Get current step
        if self.cold_rec_model.use_gan:
            self.cold_rec_model.global_step += 1
            current_step = self.cold_rec_model.global_step

        # Compute diffusion loss (always)
        loss_dict = self.cold_rec_model.loss(users, pos_items, neg_items)

        # Extract x_0_pred and x_0 for GAN training
        # Need to recompute prediction for GAN loss
        if self.cold_rec_model.use_gan:
            # Forward pass to get x_0_pred (need to match the logic in loss functions)
            batch_size = users.shape[0]
            t = torch.randint(0, self.cold_rec_model.T, (batch_size,), device=self.device).long()
            x_0 = self.cold_rec_model.all_items_emb[pos_items]
            item_content = self.cold_rec_model.all_feature[pos_items]

            noise = torch.randn_like(x_0).to(self.device)
            sqrt_alphas_cumprod_t = self.cold_rec_model.get_index_from_list(
                self.cold_rec_model.sqrt_alphas_cumprod, t, x_0.shape
            )
            sqrt_one_minus_alphas_cumprod_t = self.cold_rec_model.get_index_from_list(
                self.cold_rec_model.sqrt_one_minus_alphas_cumprod, t, x_0.shape
            )

            # Forward diffusion
            x_t = sqrt_alphas_cumprod_t * x_0.to(self.device) + sqrt_one_minus_alphas_cumprod_t * noise

            # Apply CFG dropout
            mask = torch.rand(batch_size, device=self.device) < self.cold_rec_model.cfg_drop_prob
            item_content_cfg = item_content.clone()
            item_content_cfg[mask] = 0.0

            # Predict based on lb_type
            if self.cold_rec_model.lb_type == 0:  # eps prediction
                noise_pred = self.cold_rec_model.forward(x_t, t, item_content_cfg)
                x_0_pred = (x_t - sqrt_one_minus_alphas_cumprod_t * noise_pred) / (sqrt_alphas_cumprod_t + 1e-8)
            elif self.cold_rec_model.lb_type == 1:  # x prediction
                x_0_pred = self.cold_rec_model.forward(x_t, t, item_content_cfg)
            elif self.cold_rec_model.lb_type == 2:  # v prediction
                v_pred = self.cold_rec_model.forward(x_t, t, item_content_cfg)
                x_0_pred = sqrt_alphas_cumprod_t * x_t - sqrt_one_minus_alphas_cumprod_t * v_pred

            # ========== Discriminator Update ==========
            if current_step % (self.d_steps + self.g_steps) < self.d_steps:
                self.d_optimizer.zero_grad()
                d_loss = self.cold_rec_model.compute_d_loss(x_0, x_0_pred, item_content)
                d_loss.backward()
                self.d_optimizer.step()
                loss_dict["d_loss"] = d_loss

            # ========== Generator (Diffusion) Update with Adversarial Loss ==========
            else:
                g_adv_loss = self.cold_rec_model.compute_g_loss(x_0_pred, item_content)
                loss_dict["g_adv_loss"] = g_adv_loss
                loss_dict["loss"] = loss_dict["loss"] + g_adv_loss

        # Record losses
        rec_loss = loss_dict
        if isinstance(rec_loss, dict):
            for k in rec_loss:
                if k not in self.epoch_loss:
                    self.epoch_loss[k] = 0
                self.epoch_loss[k] += rec_loss[k].cpu().item() if isinstance(rec_loss[k], torch.Tensor) else rec_loss[k]
            rec_loss_val = rec_loss["loss"]
        else:
            if 'loss' not in self.epoch_loss:
                self.epoch_loss['loss'] = 0
            self.epoch_loss['loss'] += rec_loss.cpu().item()
            rec_loss_val = rec_loss

        rec_loss_val.backward()

    def optimizer_zero_grad(self):
        """Zero gradients for generator optimizer."""
        self.optimizer.zero_grad()

    def optimizer_step(self):
        """Step generator optimizer."""
        self.optimizer.step()

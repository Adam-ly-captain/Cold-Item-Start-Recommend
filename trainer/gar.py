from .base import ColdItemStartBackboneTrainer, ColdItemStartBackboneBPRTrainer, WarmColdEndToEndBackboneTrainer
import torch
import tqdm


class GARTrainer(ColdItemStartBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GARTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

        self.rec_model = models[0]

        # Set num_users and num_items for training
        self.num_users = self.dataset_config.get("all_num_users")
        self.num_items = self.dataset_config.get("all_num_items")

        # Then set pretrained embeddings from backbone model (sets emb_dim and builds model)
        self.rec_model.set_pretrained_embeddings(self.all_users_emb, self.all_items_emb)

        # Create separate optimizers for generator and discriminator
        self.g_optimizer = torch.optim.Adam(
            self.rec_model.generator.parameters(),
            lr=self.rec_model.g_lr
        )
        self.d_optimizer = torch.optim.Adam(
            list(self.rec_model.d_user_mlp.parameters()) + list(self.rec_model.d_item_mlp.parameters()),
            lr=self.rec_model.d_lr
        )

    def init_model(self):
        """Override init_model to handle dual optimizers"""
        if self.args['pretrained']:
            checkpoint_dic_path = f"{self.model_config.get('checkpoint_path', './results/checkpoints')}/{self.args['model']}"
            pretrained_model = self.model_config.get("pretrained_model")
            self.rec_model.load(f"{checkpoint_dic_path}/model/{pretrained_model}")
            self.log(f"load successfully and parameters count: {self.rec_model.count_parameters()}")
        else:
            init_method = self.model_config.get("weight_init", "")
            mean = self.model_config.get("weight_init_mean", 0)
            std = self.model_config.get("weight_init_std", 0.1)
            if init_method:
                self.rec_model._init_weight(method=init_method, mean=mean, std=std)
                self.log(f"init weight of model params using `{init_method}` method")

        self.rec_model.to(self.device)
        self.is_init = True

    def get_pretrained_users_and_cold_items_embedding(self, cold_items_side_info):
        """
        Get user embeddings and cold item embeddings for inference
        Args:
            cold_items_side_info: side information for cold items (not used, we get from dataset)
        Returns:
            all_user_emb: user embeddings (经过discriminator转换)
            cold_items_emb: cold item embeddings (经过generator生成+discriminator转换)
        """
        # Get all items feature tensor
        all_items_feature = self.train_loader.dataset.get_all_items_feature_tensor().to(self.device)

        # Get user embeddings (transform through discriminator's user MLP)
        all_user_emb = self.rec_model.get_user_embeddings(self.all_users_emb)

        # Get all item embeddings (cold items use generator, then all through discriminator's item MLP)
        all_item_emb = self.rec_model.get_item_embeddings(all_items_feature, self.all_items_emb)

        # Extract only cold item embeddings
        cold_items_emb = all_item_emb[self.cold_item_list]

        return all_user_emb, cold_items_emb

    def loss(self, user_emb, pos_item_emb, neg_item_emb, content):
        """
        GAN training with discriminator and generator losses
        Args:
            user_emb: (batch_size, emb_dim)
            pos_item_emb: (batch_size, emb_dim)
            neg_item_emb: (batch_size, emb_dim)
            content: (batch_size, content_dim)
        Returns:
            loss_dict: dict with d_loss, g_loss, sim_loss
        """
        # Train discriminator for d_steps
        d_loss_sum = 0.0
        for _ in range(self.rec_model.d_steps):
            self.d_optimizer.zero_grad()
            d_loss = self.rec_model.train_discriminator(user_emb, pos_item_emb, neg_item_emb, content)
            d_loss.backward()
            # Gradient clipping for discriminator
            torch.nn.utils.clip_grad_norm_(
                list(self.rec_model.d_user_mlp.parameters()) + list(self.rec_model.d_item_mlp.parameters()),
                max_norm=1.0
            )
            self.d_optimizer.step()
            d_loss_sum += d_loss.item()

        # Train generator for g_steps
        g_loss_sum = 0.0
        sim_loss_sum = 0.0
        for _ in range(self.rec_model.g_steps):
            self.g_optimizer.zero_grad()
            g_loss, sim_loss = self.rec_model.train_generator(user_emb, pos_item_emb, content)
            g_loss.backward()
            # Gradient clipping for generator
            torch.nn.utils.clip_grad_norm_(
                self.rec_model.generator.parameters(),
                max_norm=1.0
            )
            self.g_optimizer.step()
            g_loss_sum += g_loss.item()
            sim_loss_sum += sim_loss.item()

        # Average losses
        d_loss_avg = d_loss_sum / self.rec_model.d_steps
        g_loss_avg = g_loss_sum / self.rec_model.g_steps
        sim_loss_avg = sim_loss_sum / self.rec_model.g_steps

        return {
            'd_loss': torch.tensor(d_loss_avg),
            'g_loss': torch.tensor(g_loss_avg),
            'sim_loss': torch.tensor(sim_loss_avg),
            'loss': torch.tensor(d_loss_avg + g_loss_avg)
        }

    def train_epoch(self, batch):
        """
        Train one epoch with GAN dual optimization
        Args:
            batch: (warm_items, side_info) from dataloader
        Returns:
            rec_loss: dict with losses
        """
        warm_items, side_info = batch
        warm_items, side_info = warm_items.to(self.device), side_info.to(self.device)

        # Get pretrained embeddings for warm items
        warm_item_emb = self.all_items_emb[warm_items]  # (batch_size, emb_dim)

        # Sample users and negative items
        batch_size = warm_items.size(0)
        user_ids = torch.randint(0, self.num_users, (batch_size,), device=self.device)
        neg_item_ids = torch.randint(0, self.all_items_emb.size(0), (batch_size,), device=self.device)

        user_emb = self.all_users_emb[user_ids]  # (batch_size, emb_dim)
        neg_item_emb = self.all_items_emb[neg_item_ids]  # (batch_size, emb_dim)

        # Train with dual optimization
        rec_loss = self.loss(user_emb, warm_item_emb, neg_item_emb, side_info)

        return rec_loss

    def fit(self):
        """Override fit to handle GAN training"""
        if not self.is_init:
            self.init_model()

        total_loss = 0
        topk_list = self.rec_metrics.topk
        topk_idx = 0  # use first topk for early stopping
        max_ndcg = -1.0
        epochs_no_improve = 0

        self.log(f"Starting GAN training ...", mode='train')
        for epoch in range(self.rec_model.current_epoch, self.num_epochs):
            epoch_loss = {'d_loss': 0, 'g_loss': 0, 'sim_loss': 0, 'loss': 0}
            self.rec_model.train()

            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                rec_loss = self.train_epoch(batch=batch)

                for k in rec_loss:
                    epoch_loss[k] += rec_loss[k].cpu().item()

            loss_str = ""
            for key in epoch_loss:
                epoch_loss[key] /= len(self.train_loader)
                loss_str += f"{key}: {epoch_loss[key]:.4f}  "
            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - {loss_str}", mode='train')

            if self.args['tensorboard']:
                for key in epoch_loss:
                    self.writer.add_scalar(f'train/{key}', epoch_loss[key], epoch + 1)

            total_loss += epoch_loss['loss']
            self.rec_model.current_epoch = epoch + 1
            self.overall_gradient_norm(log=True)

            if (epoch + 1) % self.eval_interval == 0:
                if self.dataset_config.get("valid_dataset", False):
                    metrics = self.valid()
                    mode = "valid"
                else:
                    metrics = self.test()
                    mode = "test"

                if self.args['tensorboard']:
                    for metric in self.rec_metrics.metrics_name:
                        for i, k in enumerate(self.rec_metrics.topk):
                            self.writer.add_scalar(f'{mode}/top-{k}-{metric}', metrics[metric][i], self.rec_model.current_epoch)

                if metrics["ndcg"][topk_idx] > max_ndcg:
                    max_ndcg = metrics["ndcg"][topk_idx]
                    epochs_no_improve = 0
                    self.best_model_path = self.rec_model.save()
                    self.save_best_metrics(metrics, mode=mode)
                else:
                    epochs_no_improve += 1

                if self.early_stopping_patience > 0 and epochs_no_improve >= self.early_stopping_patience:
                    self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                    break

        self.test_best_model()
        return total_loss / self.num_epochs


class GARv2Trainer(ColdItemStartBackboneBPRTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GARv2Trainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

    def get_pretrained_users_and_cold_items_embedding(self):    
        # get all users embedding and items embedding to fully rank
        all_user_emb, cold_items_emb = self.rec_model.get_user_cold_item_embedding()
        return all_user_emb, cold_items_emb

    def loss(self, users, pos_items, neg_items):
        loss, rec_loss, gen_loss = self.rec_model.loss(users, pos_items, neg_items)
        return {
            'loss': loss,
            'rec_loss': rec_loss,
            'gen_loss': gen_loss
        }


class GARv2EndToEndTrainer(WarmColdEndToEndBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GARv2EndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

    def get_pretrained_users_and_cold_items_embedding(self):    
        # get all users embedding and items embedding to fully rank
        all_user_emb, cold_items_emb = self.rec_model.get_user_cold_item_embedding()
        return all_user_emb, cold_items_emb
    
    def get_pretrained_users_and_items_embedding(self):
        all_item_emb = self.all_items_emb.clone()
        _, rec_cold_items_emb = self.get_pretrained_users_and_cold_items_embedding()  # to update cold items embedding
        all_item_emb[self.cold_item_list] = rec_cold_items_emb
        return self.all_users_emb, all_item_emb
        
    def get_pretrained_users_and_warm_items_embedding(self):
        # get warm item embedding
        warm_item_emb = self.all_items_emb[self.warm_item_list]
        
        return self.all_users_emb, warm_item_emb

    def loss(self, users, pos_items, neg_items):
        loss, rec_loss, gen_loss = self.rec_model.loss(users, pos_items, neg_items)
        return {
            'loss': loss,
            'rec_loss': rec_loss,
            'gen_loss': gen_loss
        }


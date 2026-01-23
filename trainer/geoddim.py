from .base import WarmColdEndToEndBackboneTrainer
from utils.optimizer import get_optimizer
from models.geoddim import TrainingStage

import torch
import tqdm
import numpy as np


class GeoDDIMEndToEndTrainer(WarmColdEndToEndBackboneTrainer):
    """
    GeoDDIM 端到端训练器

    支持三阶段训练:
    - 阶段1 (DDIM_WARMUP): 冻结 Refiner，只训练 DDIM
    - 阶段2 (REFINER_TRAIN): 冻结 DDIM，只训练 Refiner
    - 阶段3 (JOINT_FINETUNE): 联合微调，全梯度回传
    """

    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GeoDDIMEndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

        # 三阶段训练配置
        self.enable_refiner = model_config.get("enable_refiner", True)
        self.stage1_epochs = model_config.get("stage1_epochs", 1000)    # 阶段1 训练轮数
        self.stage2_epochs = model_config.get("stage2_epochs", 20)    # 阶段2 训练轮数
        self.stage3_epochs = model_config.get("stage3_epochs", 30)    # 阶段3 训练轮数

        # 各阶段学习率配置
        self.stage1_lr = float(model_config.get("stage1_lr", self.learning_rate))
        self.stage2_lr = float(model_config.get("stage2_lr", self.learning_rate * 0.5))
        self.stage3_lr = float(model_config.get("stage3_lr", self.learning_rate * 0.1))

        # 当前阶段
        self.current_stage = TrainingStage.DDIM_WARMUP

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

    def _setup_optimizer_for_stage(self, stage: TrainingStage):
        """
        根据训练阶段设置优化器

        Args:
            stage: 训练阶段
        """
        # 获取当前阶段的学习率
        if stage == TrainingStage.DDIM_WARMUP:
            lr = self.stage1_lr
        elif stage == TrainingStage.REFINER_TRAIN:
            lr = self.stage2_lr
        else:
            lr = self.stage3_lr

        # 获取可训练参数
        trainable_params = self.cold_rec_model.get_trainable_parameters()

        if not trainable_params:
            self.log(f"Warning: No trainable parameters for stage {stage.name}", mode='train')
            return

        # 创建优化器
        self.optimizer = get_optimizer(
            self.model_config.get("optimizer", 'adam'),
            trainable_params,
            lr,
            weight_decay=self.weight_decay,
            betas=(self.beta1, self.beta2)
        )

        self.log(f"Setup optimizer for stage {stage.name} with lr={lr}, "
                 f"trainable params: {sum(p.numel() for p in trainable_params)}", mode='train')

    def _switch_to_stage(self, stage: TrainingStage):
        """
        切换到指定的训练阶段

        Args:
            stage: 目标训练阶段
        """
        self.current_stage = stage
        self.cold_rec_model.set_training_stage(stage)
        self._setup_optimizer_for_stage(stage)

        stage_names = {
            TrainingStage.DDIM_WARMUP: "阶段1: Diffusion Warm-up (冻结 Refiner)",
            TrainingStage.REFINER_TRAIN: "阶段2: Geometric Refinement (冻结 DDIM)",
            TrainingStage.JOINT_FINETUNE: "阶段3: Joint Fine-tuning (全梯度回传)"
        }
        self.log(f"\n{'='*60}\n{stage_names[stage]}\n{'='*60}", mode='train')

    def fit(self):
        """
        三阶段训练主流程
        """
        if not self.is_init:
            self.init_model()

        if not self.enable_refiner:
            # 如果未启用 Refiner，使用原始单阶段训练
            return self._fit_single_stage()

        # 三阶段训练
        return self._fit_three_stages()

    def _fit_single_stage(self):
        """
        原始单阶段训练（不使用 Refiner）
        """
        return super().fit()

    def _fit_three_stages(self):
        """
        三阶段训练流程
        """
        total_loss = 0

        # ========== 阶段1: Diffusion Warm-up ==========
        self._switch_to_stage(TrainingStage.DDIM_WARMUP)
        stage1_loss, _ = self._train_stage_with_ranking_eval(
            num_epochs=self.stage1_epochs,
            stage_name="Stage1_DDIM_Warmup"
        )
        total_loss += stage1_loss

        # ========== 阶段2: Geometric Refinement ==========
        # 阶段2使用 loss 评估，因为 DDIM 被冻结，冷启动评估意义不大
        self._switch_to_stage(TrainingStage.REFINER_TRAIN)
        stage2_loss, _ = self._train_stage_with_loss_eval(
            num_epochs=self.stage2_epochs,
            stage_name="Stage2_Refiner_Train"
        )
        total_loss += stage2_loss

        # ========== 阶段3: Joint Fine-tuning ==========
        self._switch_to_stage(TrainingStage.JOINT_FINETUNE)
        stage3_loss, _ = self._train_stage_with_ranking_eval(
            num_epochs=self.stage3_epochs,
            stage_name="Stage3_Joint_Finetune"
        )
        total_loss += stage3_loss

        # 最终评估
        self.log("\n" + "="*60, mode='train')
        self.log("三阶段训练完成，进行最终评估...", mode='train')
        self.log("="*60, mode='train')

        best_metrics = self.test_best_model(topk_idx=0)

        total_epochs = self.stage1_epochs + self.stage2_epochs + self.stage3_epochs
        return total_loss / total_epochs, best_metrics

    def _train_stage_with_ranking_eval(self, num_epochs, stage_name=""):
        """
        使用排名指标评估的阶段训练（适用于阶段1和阶段3）

        Args:
            num_epochs: 训练轮数
            stage_name: 阶段名称（用于日志）

        Returns:
            total_loss: 总损失
            best_metrics: 最佳评估指标
        """
        total_loss = 0
        topk_list = np.array(self.rec_metrics.topk)
        topk_idx = np.argmin(topk_list)

        # 重置早停计数
        self.max_ndcg = -1.0
        self.epochs_no_improve = 0

        self.log(f"Starting {stage_name} training for {num_epochs} epochs (ranking eval)...", mode='train')

        start_epoch = self.rec_model.current_epoch
        end_epoch = start_epoch + num_epochs

        for epoch in range(start_epoch, end_epoch):
            self.epoch_loss = {}
            self.rec_model.train()

            if "cf" in self.task or "both" in self.task or "bpr" in self.task:
                self.train_loader.dataset.switch2train()
                self.train_loader.dataset.build_bpr_samples()

            for batch in tqdm.tqdm(self.train_loader, desc=f"{stage_name} Training"):
                self.optimizer_zero_grad()
                self.loss_backward(batch)

                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(
                        self.cold_rec_model.get_trainable_parameters(),
                        max_norm=self.max_grad_norm
                    )

                self.optimizer_step()

            # 记录损失
            loss_str = ""
            for key in self.epoch_loss:
                self.epoch_loss[key] /= len(self.train_loader)
                loss_str += f"{key}: {self.epoch_loss[key]:.4f}  "

            self.log(f"[{stage_name}] Epoch {epoch + 1}/{end_epoch} - {loss_str}", mode='train')

            if self.args['tensorboard']:
                for key in self.epoch_loss:
                    self.writer.add_scalar(f'train/{stage_name}/{key}', self.epoch_loss[key], epoch + 1)

            total_loss += self.epoch_loss['loss']
            self.rec_model.current_epoch = epoch + 1

            self.overall_gradient_norm(log=True)

            # 使用排名指标评估和早停
            if self.eval_model(epoch=epoch, topk_idx=topk_idx):
                self.log(f"[{stage_name}] Early stopping triggered at epoch {epoch + 1}", mode='train')
                break

        return total_loss, self.max_ndcg

    def _train_stage_with_loss_eval(self, num_epochs, stage_name=""):
        """
        使用验证集 loss 评估的阶段训练（适用于阶段2: Refiner 训练）

        由于阶段2冻结了 DDIM，冷启动评估没有意义，
        因此使用验证集上的 loss 来评估 Refiner 的收敛情况

        Args:
            num_epochs: 训练轮数
            stage_name: 阶段名称（用于日志）

        Returns:
            total_loss: 总损失
            min_eval_loss: 最小验证集损失
        """
        total_loss = 0

        # 重置早停计数（使用 loss 评估）
        self.min_eval_loss = float("inf")
        self.epochs_no_improve = 0

        self.log(f"Starting {stage_name} training for {num_epochs} epochs (loss eval)...", mode='train')

        start_epoch = self.rec_model.current_epoch
        end_epoch = start_epoch + num_epochs

        for epoch in range(start_epoch, end_epoch):
            self.epoch_loss = {}
            self.rec_model.train()

            if "cf" in self.task or "both" in self.task or "bpr" in self.task:
                self.train_loader.dataset.switch2train()
                self.train_loader.dataset.build_bpr_samples()

            for batch in tqdm.tqdm(self.train_loader, desc=f"{stage_name} Training"):
                self.optimizer_zero_grad()
                self.loss_backward(batch)

                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(
                        self.cold_rec_model.get_trainable_parameters(),
                        max_norm=self.max_grad_norm
                    )

                self.optimizer_step()

            # 记录损失
            loss_str = ""
            for key in self.epoch_loss:
                self.epoch_loss[key] /= len(self.train_loader)
                loss_str += f"{key}: {self.epoch_loss[key]:.4f}  "

            self.log(f"[{stage_name}] Epoch {epoch + 1}/{end_epoch} - {loss_str}", mode='train')

            if self.args['tensorboard']:
                for key in self.epoch_loss:
                    self.writer.add_scalar(f'train/{stage_name}/{key}', self.epoch_loss[key], epoch + 1)

            total_loss += self.epoch_loss['loss']
            self.rec_model.current_epoch = epoch + 1

            self.overall_gradient_norm(log=True)

            if self.min_eval_loss > self.epoch_loss['loss']:
                self.min_eval_loss = self.epoch_loss['loss']
                self.best_model_path = self.rec_model.save()
                self.epochs_no_improve = 0
            else:
                self.epochs_no_improve += 1

            if self.early_stopping_patience > 0 and self.epochs_no_improve >= self.early_stopping_patience:
                break
            # # 使用 loss 评估和早停
            # if self._eval_model_by_loss(epoch=epoch, stage_name=stage_name):
            #     self.log(f"[{stage_name}] Early stopping triggered at epoch {epoch + 1}", mode='train')
            #     break

        return total_loss, self.min_eval_loss

    def _eval_model_by_loss(self, epoch, stage_name=""):
        """
        使用验证集 loss 评估模型（阶段2专用）

        Args:
            epoch: 当前 epoch
            stage_name: 阶段名称

        Returns:
            bool: 是否触发早停
        """
        if (epoch + 1) % self.eval_interval == 0:
            if self.dataset_config.get("valid_dataset", False):
                eval_loss = self._compute_valid_loss()
                mode = "valid"
            else:
                eval_loss = self._compute_test_loss()
                mode = "test"

            self.log(f"[{stage_name}] {mode} loss: {eval_loss:.6f}", mode=mode)

            if self.args['tensorboard']:
                self.writer.add_scalar(f'{mode}/{stage_name}/eval_loss', eval_loss, self.rec_model.current_epoch)

            if eval_loss < self.min_eval_loss:
                self.min_eval_loss = eval_loss
                self.epochs_no_improve = 0
                # 保存阶段2的检查点
                self.best_model_path = self.rec_model.save()
                self.log(f"[{stage_name}] New best {mode} loss: {eval_loss:.6f}, model saved.", mode=mode)
            else:
                self.epochs_no_improve += 1

            if self.early_stopping_patience > 0 and self.epochs_no_improve >= self.early_stopping_patience:
                return True

        return False

    def _compute_valid_loss(self):
        """
        计算验证集上的平均 loss

        Returns:
            float: 平均验证集 loss
        """
        self.rec_model.eval()
        total_loss = 0.0
        num_batches = 0

        if "cf" in self.task or "both" in self.task or "bpr" in self.task:
            self.valid_loader.dataset.switch2valid()
            self.valid_loader.dataset.build_bpr_samples()

        with torch.no_grad():
            for batch in tqdm.tqdm(self.valid_loader, desc="Validation (loss)"):
                loss_dict = self.train_epoch(batch)
                total_loss += loss_dict["loss"].item() if isinstance(loss_dict["loss"], torch.Tensor) else loss_dict["loss"]
                num_batches += 1

        return total_loss / max(num_batches, 1)

    def _compute_test_loss(self):
        """
        计算测试集上的平均 loss

        Returns:
            float: 平均测试集 loss
        """
        self.rec_model.eval()
        total_loss = 0.0
        num_batches = 0

        if "cf" in self.task or "both" in self.task or "bpr" in self.task:
            self.test_loader.dataset.switch2test()
            self.test_loader.dataset.build_bpr_samples()

        with torch.no_grad():
            for batch in tqdm.tqdm(self.test_loader, desc="Testing (loss)"):
                loss_dict = self.train_epoch(batch)
                total_loss += loss_dict["loss"].item() if isinstance(loss_dict["loss"], torch.Tensor) else loss_dict["loss"]
                num_batches += 1

        return total_loss / max(num_batches, 1)

    def init_model(self):
        """
        重写初始化方法，支持三阶段训练
        """
        # 调用父类初始化
        super().init_model()

        if self.enable_refiner:
            # 设置初始阶段
            self._switch_to_stage(TrainingStage.DDIM_WARMUP)


class GeoDDIMThreeStageTrainer(GeoDDIMEndToEndTrainer):
    """
    GeoDDIM 显式三阶段训练器

    提供更细粒度的阶段控制，支持：
    - 单独训练某个阶段
    - 从检查点恢复特定阶段
    - 自定义阶段切换条件
    """

    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GeoDDIMThreeStageTrainer, self).__init__(
            models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs
        )

        # 阶段切换条件
        self.stage1_min_loss = float(model_config.get("stage1_min_loss", 0.1))
        self.stage2_min_loss = float(model_config.get("stage2_min_loss", 0.05))

        # 是否跳过某些阶段
        self.skip_stage1 = model_config.get("skip_stage1", False)
        self.skip_stage2 = model_config.get("skip_stage2", False)

    def fit_stage1_only(self):
        """
        仅训练阶段1 (DDIM Warm-up)
        """
        if not self.is_init:
            self.init_model()

        self._switch_to_stage(TrainingStage.DDIM_WARMUP)
        return self._train_stage_with_ranking_eval(
            num_epochs=self.stage1_epochs,
            stage_name="Stage1_DDIM_Warmup"
        )

    def fit_stage2_only(self, load_checkpoint=None):
        """
        仅训练阶段2 (Refiner Training)

        Args:
            load_checkpoint: 加载阶段1的检查点路径
        """
        if not self.is_init:
            self.init_model()

        if load_checkpoint:
            self.cold_rec_model.load(load_checkpoint)
            self.log(f"Loaded checkpoint from {load_checkpoint}", mode='train')

        self._switch_to_stage(TrainingStage.REFINER_TRAIN)
        return self._train_stage_with_loss_eval(
            num_epochs=self.stage2_epochs,
            stage_name="Stage2_Refiner_Train"
        )

    def fit_stage3_only(self, load_checkpoint=None):
        """
        仅训练阶段3 (Joint Fine-tuning)

        Args:
            load_checkpoint: 加载阶段2的检查点路径
        """
        if not self.is_init:
            self.init_model()

        if load_checkpoint:
            self.cold_rec_model.load(load_checkpoint)
            self.log(f"Loaded checkpoint from {load_checkpoint}", mode='train')

        self._switch_to_stage(TrainingStage.JOINT_FINETUNE)
        return self._train_stage_with_ranking_eval(
            num_epochs=self.stage3_epochs,
            stage_name="Stage3_Joint_Finetune"
        )

    def fit(self):
        """
        完整三阶段训练，支持跳过特定阶段
        """
        if not self.is_init:
            self.init_model()

        if not self.enable_refiner:
            return self._fit_single_stage()

        total_loss = 0

        # 阶段1: 使用排名指标评估
        if not self.skip_stage1:
            self._switch_to_stage(TrainingStage.DDIM_WARMUP)
            stage1_loss, _ = self._train_stage_with_ranking_eval(
                num_epochs=self.stage1_epochs,
                stage_name="Stage1_DDIM_Warmup"
            )
            total_loss += stage1_loss
            # 保存阶段1检查点
            self.cold_rec_model.save(suffix="_stage1")

        # 阶段2: 使用 loss 评估（因为 DDIM 冻结，冷启动评估无意义）
        if not self.skip_stage2:
            self._switch_to_stage(TrainingStage.REFINER_TRAIN)
            stage2_loss, _ = self._train_stage_with_loss_eval(
                num_epochs=self.stage2_epochs,
                stage_name="Stage2_Refiner_Train"
            )
            total_loss += stage2_loss
            # 保存阶段2检查点
            self.cold_rec_model.save(suffix="_stage2")

        # 阶段3: 使用排名指标评估
        self._switch_to_stage(TrainingStage.JOINT_FINETUNE)
        stage3_loss, _ = self._train_stage_with_ranking_eval(
            num_epochs=self.stage3_epochs,
            stage_name="Stage3_Joint_Finetune"
        )
        total_loss += stage3_loss

        # 最终评估
        best_metrics = self.test_best_model(topk_idx=0)

        total_epochs = (
            (0 if self.skip_stage1 else self.stage1_epochs) +
            (0 if self.skip_stage2 else self.stage2_epochs) +
            self.stage3_epochs
        )

        return total_loss / max(total_epochs, 1), best_metrics

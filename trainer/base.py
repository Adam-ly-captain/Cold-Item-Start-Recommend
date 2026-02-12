from utils.logger import Logger
from utils.criterion import get_criterion
from utils.optimizer import get_optimizer
from utils.metrics import RecMetrics
from utils.timer import timer

import os
import tqdm
import torch
import numpy as np
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter


class BaseTrainer:
    def __init__(
        self, 
        models, 
        train_loader, 
        valid_loader, 
        test_loader,
        model_config,
        dataset_config,
        **kwargs
    ):
        self.models = models
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.model_config = model_config
        self.dataset_config = dataset_config
        self.args = kwargs
        
        self.task = self.args.get("task", "cf_graph")
        self.num_models = len(models)
        if self.args['tensorboard']:
            self.tensorboard_log_dir = f"{self.args.get('log_dir', './logs')}/runs/{self.args['model']}/{self.args['dataset']}/{self.args['model']}-{self.args['dataset']}-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
            self.writer = SummaryWriter(log_dir=self.tensorboard_log_dir)
            self.save_model_dataset_config()
        self.device = model_config.get("device", "cpu")
        self.beta1 = float(self.model_config.get("beta1", 0.9))
        self.beta2 = float(self.model_config.get("beta2", 0.999))
        self.weight_decay = float(model_config.get("weight_decay", 0.0))
        self.learning_rate = float(model_config.get("learning_rate", 0.001))
        self.batch_size = model_config.get("batch_size", 128)
        self.criterion = get_criterion(model_config.get("criterion", 'bce'))
        self.num_epochs = model_config.get("num_epochs", 10)
        self.eval_interval = model_config.get("eval_interval", 1)
        self.early_stopping_patience = model_config.get(f"{self.args['model']}_early_stopping_patience", model_config.get("early_stopping_patience", 5))
        self.max_grad_norm = model_config.get("max_grad_norm", None)
        
        self.is_init = False
        
    def init_model(self):
        if self.args['pretrained']:
            checkpoint_dic_path = f"{self.model_config.get('checkpoint_path', './results/checkpoints')}/{self.args['model']}"
            pretrained_model = self.model_config.get("pretrained_model")
            all_parameters = 0
            if self.num_models > 1:
                if isinstance(pretrained_model, list):
                    for i in range(self.num_models):
                        self.models[i].load(f"{checkpoint_dic_path}/{pretrained_model[i]}")
                        all_parameters += self.models[i].count_parameters()
                else:
                    raise ValueError("`pretained_model` in model.yaml should be list")
            else:
                self.models[0].load(f"{checkpoint_dic_path}/model/{pretrained_model}")
                all_parameters += self.models[0].count_parameters()
            self.log(f"load successfully and parameters count: {all_parameters}")
        else:
            init_method = self.model_config.get("weight_init", "")
            mean = self.model_config.get("weight_init_mean", 0)
            std = self.model_config.get("weight_init_std", 0.1)
            if init_method:
                for i in range(self.num_models):
                    if isinstance(init_method, list):
                        self.models[i]._init_weight(method=init_method[i], mean=mean, std=std)
                    else:
                        self.models[i]._init_weight(method=init_method, mean=mean, std=std)
                self.log(f"init weight of model params using `{init_method}` method")
        
        # get optimizer
        if isinstance(self.model_config.get("optimizer"), list):
            optimizer_str_list = self.model_config.get("optimizer", ['adam'] * self.num_models)
            assert len(optimizer_str_list) == self.num_models, "The number of optimizers must be equal to the number of the models to be trained"
            
            self.optimizers = []
            for i, optimizer_name in enumerate(optimizer_str_list):
                self.optimizers.append(get_optimizer(optimizer_name, self.models[i].parameters(), self.learning_rate, weight_decay=self.weight_decay, betas=(self.beta1, self.beta2)))

        else:
            if self.num_models > 1:
                self.optimizers = []
                for i in range(self.num_models):
                    self.optimizers.append(get_optimizer(self.model_config.get("optimizer", 'adam'), self.models[i].parameters(), self.learning_rate, weight_decay=self.weight_decay, betas=(self.beta1, self.beta2)))
            else:
                # only one model to be trained
                self.optimizer = get_optimizer(self.model_config.get("optimizer", 'adam'), self.models[0].parameters(), self.learning_rate, weight_decay=self.weight_decay, betas=(self.beta1, self.beta2))
        
        for model in self.models:
            model.to(self.device)  # load weights to specific device, e.g. cuda:0
        self.is_init = True

    def fit(self):
        if not self.is_init:
            self.init_model()
        total_loss = 0
        epochs_no_improve = 0
        min_val_loss = float('inf')

        self.log(f"Starting training ...", mode='train')
        for epoch in range(self.models[0].current_epoch, self.num_epochs):
            epoch_loss = 0
            self.models[0].train()
            self.train_loader.dataset.build_bpr_samples()  # reset samples for training
            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                y_pred = self.model((data, labels))
                loss = self.criterion(y_pred, labels)
                loss.backward()
                # gradient clipping
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.models[0].parameters(), max_norm=self.max_grad_norm)
                self.optimizer.step()
                epoch_loss += loss.item()

            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - Loss: {epoch_loss / len(self.train_loader)}", mode='train')
            if self.args['tensorboard']:
                self.writer.add_scalar('train/loss', loss, epoch + 1)
            total_loss += epoch_loss
            self.models[0].current_epoch = epoch + 1
            
            if (epoch + 1) % self.eval_interval == 0:
                val_loss = self.valid()
                self.log(f"Epoch {epoch + 1}/{self.num_epochs} - Validation Loss: {val_loss}", mode='eval')

                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    epochs_no_improve = 0
                    self.best_model_path = self.models[0].save()
                    self.save_best_metrics({'loss': min_val_loss}, mode='valid')
                else:
                    epochs_no_improve += 1

                if self.early_stopping_patience > 0 and epochs_no_improve >= self.early_stopping_patience:
                    self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                    break
        
        metrics = self.test_best_model()
        return total_loss / self.num_epochs, metrics

    def valid(self):
        if not self.is_init_weights:
            self.init_model_weights()
        self.models[0].eval()
        total_loss = 0

        with torch.no_grad():
            self.log(f"Starting validation ...", mode='valid')
            for batch in tqdm.tqdm(self.valid_loader, desc="Validation"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                output = self.model((data, labels))
                loss = self.criterion(output, labels)

                total_loss += loss.item()

        return total_loss / len(self.valid_loader)

    def test(self, model=None):
        test_model = model if model else self.models[0]
        if not self.is_init_weights:
            self.init_model_weights()
        test_model.eval()
        total_loss = 0

        with torch.no_grad():
            self.log(f"Starting testing ...", mode='test')
            for batch in tqdm.tqdm(self.test_loader, desc="Testing"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                output = test_model((data, labels))
                loss = self.criterion(output, labels)

                total_loss += loss.item()

        return total_loss / len(self.test_loader)
    
    def overall_gradient_norm(self, log=False):
        total_norm = 0
        for p in self.models[0].parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
                
        total_norm = total_norm ** 0.5
        if log:
            self.log(
                message=f"Epoch {self.models[0].current_epoch} - Gradient norm: {total_norm:.4f}",
                log_file_name=f"{self.args['model']}_{self.args['dataset']}", save_to_file=True, sub_dic_path="gradient-norm"
            )
        
        return total_norm

    def test_best_model(self):
        best_model = self.models[0].load(self.best_model_path)
        metrics = self.test(model=best_model)
        return metrics
    
    def save_best_metrics(self, metrics, mode='valid'):
        if self.args['tensorboard']:
            for k, v in metrics.items():
                self.writer.add_scalar(f'{mode}/{k}', v, self.models[0].current_epoch)
            
        dic_path = f"./results/metrics/{self.args.get('model')}"
        if not os.path.exists(dic_path):
            os.makedirs(dic_path, exist_ok=True)
        
        with open(f"{dic_path}/{self.args.get('model')}_{self.args.get('dataset')}_best_{mode}_metrics.txt", 'a') as f:
            now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            for k, v in metrics.items():
                f.write(f"{now} - Epoch {self.models[0].current_epoch} - {k}: {v}\n")
    
    def log(self, message, mode='train', save_to_file=False, log_file_name=None, sub_dic_path=None):
        content = f"[Model {self.models[0].model_name} ({mode})] : {message}"
        Logger().log(content)
        if save_to_file:
            Logger().save(message=content, log_file_name=log_file_name, sub_dic_path=sub_dic_path)

    def save_model_dataset_config(self):
        if not os.path.exists(self.tensorboard_log_dir):
            os.makedirs(self.tensorboard_log_dir, exist_ok=True)
        
        model_name = self.args.get('model')
        dataset_name = self.args.get('dataset')
        with open(f"{self.tensorboard_log_dir}/{model_name}_{dataset_name}_config.txt", 'w') as f:
            f.write("Model Configuration\n")
            for key, value in self.model_config.items():
                f.write(f"{key}: {value}\n")
            f.write("\n********************************\n")
            f.write("\nDataset Configuration\n")
            for key, value in self.dataset_config.items():
                f.write(f"{key}: {value}\n")


class RecommendTrainer(BaseTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(RecommendTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        self.rec_metrics = RecMetrics(
            topk=dataset_config.get("top_k", [10, 20, 50]), 
            multicore=dataset_config.get("multicore", True),
            num_cores=dataset_config.get("num_cores", 8)
        )
        
        self.num_users = dataset_config.get("num_users")
        self.num_items = dataset_config.get("num_items")

    def log_metrics(self, metrics, mode="valid"):
        for i, k in enumerate(self.rec_metrics.topk):
            self.log(
                message=f"[Results @ Top-{k}] : Precision: {metrics['precision'][i]:.4f}, Recall: {metrics['recall'][i]:.4f}, NDCG: {metrics['ndcg'][i]:.4f}, MRR: {metrics['mrr'][i]:.4f}, HR: {metrics['hr'][i]:.4f}",
                mode=mode
            )
    
    def save_best_metrics(self, metrics, mode="valid", log_file_name=None):
        dic_path = f"./results/metrics/{self.args.get('model')}"
        if not os.path.exists(dic_path):
            os.makedirs(dic_path, exist_ok=True)
        
        # tensorboard log
        if self.args["tensorboard"]:
            for metric, value in metrics.items():
                for i, k in enumerate(self.rec_metrics.topk):
                    self.writer.add_scalar(f'{mode}/top-{k}-{metric}', value[i], self.models[0].current_epoch)
        
        # local file log
        log_file_name = log_file_name if log_file_name else f"{self.args.get('model')}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        with open(f"{dic_path}/{log_file_name}", 'a') as f:
            for i, k in enumerate(self.rec_metrics.topk):
                now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                f.write(f"{now} - [Epoch {self.models[0].current_epoch} Results @ Top-{k}] : Precision: {metrics['precision'][i]:.4f}, Recall: {metrics['recall'][i]:.4f}, NDCG: {metrics['ndcg'][i]:.4f}, MRR: {metrics['mrr'][i]:.4f}, HR: {metrics['hr'][i]:.4f}\n")


class RankingRecommendTrainer(RecommendTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(RankingRecommendTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        if len(rec_models) == 1:
            self.rec_model = rec_models[0]  # only one model to train in most of cf frameworks, except by GAN variants
            self.build_model()
        else:
            # TODO: new trainer for multiple models training
            raise ValueError("Multiple models are not supported yet.")  # for GAN based models, e.g., GAR

        self.early_stop_eval_metric = model_config.get("early_stop_eval_metric", "ndcg")
    
    def build_model(self):
        pass
    
    def train_epoch(self, batch):
        """
        train one epoch
        Args:
            batch: A batch of training data
        Returns:
            rec_loss: The recommendation loss for the batch
        """
        raise NotImplementedError
    
    def ranking(self, data_loader=None, desc="Testing"):
        """
        ranking for all users in test/validation set
        Args:
            data_loader: DataLoader for test/validation set
            desc: Description for tqdm progress bar
        Returns:
            topk_items_pred: List of top-k item predictions for each user
            ground_truth_list: List of ground truth items for each user
        """
        raise NotImplementedError
    
    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()
    
    def loss_backward(self, batch):
        rec_loss = self.train_epoch(batch=batch)
        if isinstance(rec_loss, dict):
            for k in rec_loss:
                if k not in self.epoch_loss:
                    self.epoch_loss[k] = 0
                self.epoch_loss[k] += rec_loss[k].cpu().item()
            rec_loss = rec_loss["loss"]
        else:
            if 'loss' not in self.epoch_loss:
                self.epoch_loss['loss'] = 0
            self.epoch_loss['loss'] += rec_loss.cpu().item()
        rec_loss.backward()
        
    def optimizer_step(self):
        self.optimizer.step()

    def fit(self):
        if not self.is_init:
            self.init_model()
        total_loss = 0
        topk_list = np.array(self.rec_metrics.topk)
        topk_idx = np.argmin(topk_list)
        self.max_ndcg = -1.0  # first test or validation stage will save model
        self.epochs_no_improve = 0
        if self.args['pretrained']:
            # update max_ndcg if load pretrained model
            self.eval_model(epoch=self.rec_model.current_epoch - 1, topk_idx=topk_idx)
        
        self.log(f"Starting training ...", mode='train')
        for epoch in range(self.rec_model.current_epoch, self.num_epochs):
            self.epoch_loss = {}
            self.rec_model.train()
            if "cf" in self.task or "both" in self.task or "bpr" in self.task:
                self.train_loader.dataset.switch2train()
                self.train_loader.dataset.build_bpr_samples()  # !!! reset samples for constrastive learning
            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                self.optimizer_zero_grad()
                self.loss_backward(batch)
                # gradient clipping
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.rec_model.parameters(), max_norm=self.max_grad_norm)
                self.optimizer_step()
            
            loss_str = ""
            for key in self.epoch_loss:
                self.epoch_loss[key] /= len(self.train_loader)
                loss_str += f"{key}: {self.epoch_loss[key]:.4f}  "
            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - {loss_str}", mode='train')
            if self.args['tensorboard']:
                for key in self.epoch_loss:
                    self.writer.add_scalar(f'train/{key}', self.epoch_loss[key], epoch + 1)
            total_loss += self.epoch_loss['loss']
            
            self.rec_model.current_epoch = epoch + 1
            self.overall_gradient_norm(log=True)
            if self.eval_model(epoch=epoch, topk_idx=topk_idx):
                break
                
        test_best_metrics = self.test_best_model(topk_idx=topk_idx)       
        return total_loss / self.num_epochs, test_best_metrics
    
    def eval_model(self, epoch, topk_idx=0):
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
            
            epoch_max_ndcg = self.get_early_stop_eval_metrics(metrics, topk_idx=topk_idx)
            if epoch_max_ndcg > self.max_ndcg:
                # better performance on min topk ndcg
                self.max_ndcg = epoch_max_ndcg
                self.epochs_no_improve = 0
                # save model checkpoint
                self.best_model_path = self.rec_model.save()
                self.save_best_metrics(metrics, mode=mode)
            else:
                self.epochs_no_improve += 1
                
            if self.early_stopping_patience > 0 and self.epochs_no_improve >= self.early_stopping_patience:
                self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                
                return True
            
        return False
    
    def get_early_stop_eval_metrics(self, metrics_dict, topk_idx=0):
        return metrics_dict[self.early_stop_eval_metric][topk_idx]

    def test_best_model(self, topk_idx=0):
        self.rec_model.load(self.best_model_path)
        metrics = self.test()
        self.save_best_metrics(metrics, mode="test")
        return self.get_early_stop_eval_metrics(metrics, topk_idx=topk_idx)
        
    def test(self, model=None):
        self.rec_model = model if model else self.rec_model
        if not self.is_init:
            self.init_model()
        self.rec_model.eval()
        with torch.no_grad():
            self.log(f"Starting testing ...", mode="test")
            topk_items_pred, ground_truth_list = self.ranking(data_loader=self.test_loader, desc="Testing")
            test_results = self.rec_metrics.evaluate(topk_items_pred=topk_items_pred, ground_truth_list=ground_truth_list)
            self.log_metrics(test_results, mode="test")
        return test_results
    
    def valid(self):
        if not self.is_init:
            self.init_model()
        self.rec_model.eval()
        with torch.no_grad():
            self.log(f"Starting validation ...", mode='valid')
            topk_items_pred, ground_truth_list = self.ranking(data_loader=self.valid_loader, desc="Validation")
            eval_results = self.rec_metrics.evaluate(topk_items_pred=topk_items_pred, ground_truth_list=ground_truth_list)
            self.log_metrics(eval_results, mode='valid')   
        return eval_results

    def inference(self):
        pass
    

class CollaborativeFilteringTrainer(RankingRecommendTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(CollaborativeFilteringTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        self.cf_model = rec_models[0]  # only one model to train in most of cf frameworks, except by GAN variants
    
    def loss(self, users, pos_items, neg_items):
        # # template
        # loss = self.cf_model(users, pos_items, neg_items)
        # return loss
        raise NotImplementedError
    
    def get_pretrained_users_and_items_embedding(self):
        """
        return: all_users_emb, all_items_emb
        """
        raise NotImplementedError
    
    def ranking(self, data_loader=None, desc="Testing"):
        """
        ranking items by faiss index instead of matrix multiplication
        
        data_loader: test_loader or valid_loader
        recommend model is eval mode
        """
        pretrained_user_emb, pretrained_item_emb = self.get_pretrained_users_and_items_embedding()
        self.rec_metrics.build_faiss_index(item_emb=pretrained_item_emb)
        
        topk_items_pred = []
        ground_truth_list = []
        for batch in tqdm.tqdm(data_loader, desc=desc):
            users, pos_items, ground_truth = batch
            
            topk_items_ids = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=pos_items)  # length == len(topk)
            ground_truth_list.extend(ground_truth)
            topk_items_pred.extend(topk_items_ids)
            
        return topk_items_pred, ground_truth_list
        
    def train_epoch(self, batch):
        users, pos_items, neg_items = batch
        users, pos_items, neg_items = torch.tensor(users).to(self.device), torch.tensor(pos_items).to(self.device), torch.tensor(neg_items).to(self.device)
        rec_loss = self.loss(users, pos_items, neg_items)
        return rec_loss
    

class ColdItemStartTrainer(RankingRecommendTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ColdItemStartTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        if len(rec_models) == 1:
            self.cold_rec_model = rec_models[0]
        else:
            raise ValueError("Multiple models are not supported yet.")  # for GAN based models, e.g., GAR
            
        self.cold_item_list = self.train_loader.dataset.cold_item_list
        self.idx2item = {i: item_id for i, item_id in enumerate(self.cold_item_list)}

    def build_model(self):
        self.rec_model.init_cold_items_feature(self.train_loader.dataset)
    
    def loss(self, warm_items, side_info):
        # # template
        # loss = self.cold_rec_model(warm_items, side_info)
        # return loss
        raise NotImplementedError
    
    def get_pretrained_users_and_cold_items_embedding(self, cold_items_side_info):
        """
        Invoke this function in inference stage to get all users and cold items embedding
        
        args: cold_items_side_info: side information tensor for all cold items
        return: all_users_emb, all_cold_items_emb
        """
        raise NotImplementedError
    
    def ranking(self, data_loader=None, desc="Testing"):
        """
        data_loader: test_loader or valid_loader
        """
        cold_items_side_info = self.train_loader.dataset.get_items_feature_tensor(self.cold_item_list).to(self.device)
        cold_items_side_info = self.cold_rec_model.convert_items_side_info_to_embedding(cold_items_side_info)
        pretrained_user_emb, pretrained_cold_item_emb = self.get_pretrained_users_and_cold_items_embedding(cold_items_side_info)
        self.rec_metrics.build_faiss_index(item_emb=pretrained_cold_item_emb)
        
        topk_items_pred = []
        ground_truth_list = []
        for batch in tqdm.tqdm(data_loader, desc=desc):
            users, ground_truth = batch
            
            topk_items_indices = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=None)  # length == len(topk)
            topk_items_ids = [[self.idx2item[idx] for idx in indices] for indices in topk_items_indices]
            ground_truth_list.extend(ground_truth)
            topk_items_pred.extend(topk_items_ids)
            
        return topk_items_pred, ground_truth_list
        
    def train_epoch(self, batch):
        warm_items, side_info = batch
        side_info = self.cold_rec_model.convert_items_side_info_to_embedding(side_info)
        warm_items, side_info = warm_items.to(self.device), side_info.to(self.device)
        # warm item id to item id embedding
        warm_emb = self.train_loader.dataset.get_pretrained_items_embedding(warm_items).to(self.device)
        rec_loss = self.loss(warm_emb, side_info)
        return rec_loss
    
    def save_best_metrics(self, metrics, mode='valid', log_file_name=None):
        backbone_name = self.cold_rec_model.backbone_name if hasattr(self.cold_rec_model, 'backbone_name') else ""
        if backbone_name:
            backbone_emb_dim = self.train_loader.dataset.all_item_embedding.shape[1]
            log_file_name = f"{self.args.get('model')}_{backbone_name}_{backbone_emb_dim}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        else:
            log_file_name = f"{self.args.get('model')}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        return super().save_best_metrics(metrics, mode, log_file_name)


class ColdItemStartBackboneTrainer(ColdItemStartTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ColdItemStartBackboneTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
    def build_model(self):
        self.get_backbone_pretrained_users_and_items_embedding()
        return super().build_model()
    
    def get_backbone_pretrained_users_and_items_embedding(self):
        self.all_users_emb = self.train_loader.dataset.all_user_embedding
        self.all_items_emb = self.train_loader.dataset.all_item_embedding
        self.rec_model.load_user_item_backbone_embedding(self.train_loader.dataset)

    def save_best_metrics(self, metrics, mode='valid', log_file_name=None):
        backbone_name = self.cold_rec_model.backbone_name if hasattr(self.cold_rec_model, 'backbone_name') else ""
        if backbone_name:
            backbone_emb_dim = self.all_users_emb.shape[1]
            log_file_name = f"{self.args.get('model')}_{backbone_name}_{backbone_emb_dim}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        else:
            log_file_name = f"{self.args.get('model')}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        return super().save_best_metrics(metrics, mode, log_file_name)


class ColdItemStartBPRTrainer(ColdItemStartTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ColdItemStartBPRTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        self.rec_model = rec_models[0]
        
    def loss(self, users, pos_items, neg_items):
        # # template
        # loss = self.rec_model(users, pos_items, neg_items)
        # return loss
        raise NotImplementedError
    
    def ranking(self, data_loader=None, desc="Testing"):
        """
        data_loader: test_loader or valid_loader
        """
        pretrained_user_emb, pretrained_cold_item_emb = self.get_pretrained_users_and_cold_items_embedding()
        self.rec_metrics.build_faiss_index(item_emb=pretrained_cold_item_emb)
        
        topk_items_pred = []
        ground_truth_list = []
        for batch in tqdm.tqdm(data_loader, desc=desc):
            users, _, ground_truth = batch
            
            topk_items_indices = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=None)  # length == len(topk)
            topk_items_ids = [[self.idx2item[idx] for idx in indices] for indices in topk_items_indices]
            ground_truth_list.extend(ground_truth)
            topk_items_pred.extend(topk_items_ids)
            
        return topk_items_pred, ground_truth_list

    def train_epoch(self, batch):
        users, pos_items, neg_items = batch
        users, pos_items, neg_items = torch.tensor(users).to(self.device), torch.tensor(pos_items).to(self.device), torch.tensor(neg_items).to(self.device)
        rec_loss = self.loss(users, pos_items, neg_items)
        return rec_loss
    

class ColdItemStartBackboneBPRTrainer(ColdItemStartBPRTrainer, ColdItemStartBackboneTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ColdItemStartBackboneBPRTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
    

class ColdItemStartBackboneBPRNotEvalTrainer(ColdItemStartBPRTrainer, ColdItemStartBackboneTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ColdItemStartBackboneBPRNotEvalTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
    
    def fit(self):
        if not self.is_init:
            self.init_model()
        total_loss = 0
        self.min_loss = float("inf")  # first test or validation stage will save model
        self.epochs_no_improve = 0
        self.log(f"Starting training ...", mode='train')
        for epoch in range(self.rec_model.current_epoch, self.num_epochs):
            self.epoch_loss = {}
            self.rec_model.train()
            if "cf" in self.task or "both" in self.task or "bpr" in self.task:
                self.train_loader.dataset.switch2train()
                self.train_loader.dataset.build_bpr_samples()  # !!! reset samples for constrastive learning
            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                self.optimizer_zero_grad()
                self.loss_backward(batch)
                # gradient clipping
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.rec_model.parameters(), max_norm=self.max_grad_norm)
                self.optimizer_step()
            
            loss_str = ""
            for key in self.epoch_loss:
                self.epoch_loss[key] /= len(self.train_loader)
                loss_str += f"{key}: {self.epoch_loss[key]:.4f}  "
            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - {loss_str}", mode='train')
            if self.args['tensorboard']:
                for key in self.epoch_loss:
                    self.writer.add_scalar(f'train/{key}', self.epoch_loss[key], epoch + 1)
            total_loss += self.epoch_loss['loss']
            epoch_min_loss = self.epoch_loss['loss']
            
            self.rec_model.current_epoch = epoch + 1
            self.overall_gradient_norm(log=True)
            if epoch_min_loss < self.min_loss:
                # better performance on min topk ndcg
                self.min_loss = epoch_min_loss
                self.epochs_no_improve = 0
                # save model checkpoint
                self.best_model_path = self.rec_model.save()
            else:
                self.epochs_no_improve += 1
                
            if self.early_stopping_patience > 0 and self.epochs_no_improve >= self.early_stopping_patience:
                self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                break
            
        return total_loss / self.num_epochs, epoch_min_loss
    
    
class ColdItemStartBackboneBPRLossEvalTrainer(ColdItemStartBPRTrainer, ColdItemStartBackboneTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ColdItemStartBackboneBPRLossEvalTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
    
    def fit(self):
        if not self.is_init:
            self.init_model()
        total_loss = 0
        self.min_eval_loss = float("inf")  # first test or validation stage will save model
        self.epochs_no_improve = 0
        if self.args['pretrained']:
            # update max_ndcg if load pretrained model
            self.eval_model(epoch=self.rec_model.current_epoch - 1)
        
        self.log(f"Starting training ...", mode='train')
        for epoch in range(self.rec_model.current_epoch, self.num_epochs):
            self.epoch_loss = {}
            self.rec_model.train()
            if "cf" in self.task or "both" in self.task or "bpr" in self.task:
                self.train_loader.dataset.switch2train()
                self.train_loader.dataset.build_bpr_samples()  # !!! reset samples for constrastive learning
            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                self.optimizer_zero_grad()
                self.loss_backward(batch)
                # gradient clipping
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.rec_model.parameters(), max_norm=self.max_grad_norm)
                self.optimizer_step()
            
            loss_str = ""
            for key in self.epoch_loss:
                self.epoch_loss[key] /= len(self.train_loader)
                loss_str += f"{key}: {self.epoch_loss[key]:.4f}  "
            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - {loss_str}", mode='train')
            if self.args['tensorboard']:
                for key in self.epoch_loss:
                    self.writer.add_scalar(f'train/{key}', self.epoch_loss[key], epoch + 1)
            total_loss += self.epoch_loss['loss']
            
            self.rec_model.current_epoch = epoch + 1
            self.overall_gradient_norm(log=True)
            if self.eval_model(epoch=epoch):
                break
                
        test_best_metrics = self.test_best_model()       
        return total_loss / self.num_epochs, test_best_metrics
    
    def eval_model(self, epoch):
        if (epoch + 1) % self.eval_interval == 0:
            if self.dataset_config.get("valid_dataset", False):
                loss = self.valid()
                mode = "valid"
            else:
                loss = self.test()
                mode = "test"
                
            if self.args['tensorboard']:
                self.writer.add_scalar(f'{mode}/loss', loss, self.rec_model.current_epoch)
            
            epoch_min_epoch = self.get_early_stop_eval_metrics(loss)
            if epoch_min_epoch < self.min_eval_loss:
                # better performance on min topk ndcg
                self.min_eval_loss = epoch_min_epoch
                self.epochs_no_improve = 0
                # save model checkpoint
                self.best_model_path = self.rec_model.save()
                self.save_best_metrics(loss, mode=mode)
            else:
                self.epochs_no_improve += 1
                
            if self.early_stopping_patience > 0 and self.epochs_no_improve >= self.early_stopping_patience:
                self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                
                return True
            
        return False
    
    def get_early_stop_eval_metrics(self, loss):
        return loss
    
    def ranking(self, data_loader=None, desc="Testing", mode="test"):
        """
        data_loader: test_loader or valid_loader
        """
        total_loss = 0
        if "cf" in self.task or "both" in self.task or "bpr" in self.task:
            if mode == "test":
                data_loader.dataset.switch2test()
            elif mode == "valid":
                data_loader.dataset.switch2valid()
            self.train_loader.dataset.build_bpr_samples()  # !!! reset samples for constrastive learning
        for batch in tqdm.tqdm(data_loader, desc=desc):
            loss = self.train_epoch(batch=batch)
            total_loss += loss["loss"]
        return total_loss / len(data_loader)

    def test_best_model(self):
        best_model = self.rec_model.load(self.best_model_path)
        loss = self.test(model=best_model)
        self.save_best_metrics(loss, mode="test")
        return self.get_early_stop_eval_metrics(loss)
        
    def test(self, model=None):
        self.rec_model = model if model else self.rec_model
        if not self.is_init:
            self.init_model()
        self.rec_model.eval()
        with torch.no_grad():
            self.log(f"Starting testing ...", mode="test")
            mean_loss = self.ranking(data_loader=self.test_loader, desc="Testing", mode="test")
            self.log_metrics(mean_loss, mode="test")
        return mean_loss
    
    def valid(self):
        if not self.is_init:
            self.init_model()
        self.rec_model.eval()
        with torch.no_grad():
            self.log(f"Starting validation ...", mode='valid')
            mean_loss = self.ranking(data_loader=self.valid_loader, desc="Validation", mode="valid")
            self.log_metrics(mean_loss, mode='valid')   
        return mean_loss
    
    def log_metrics(self, loss, mode="valid"):
        self.log(
            message=f"[Eval Loss] : {loss}",
            mode=mode
        )
    
    def save_best_metrics(self, loss, mode="valid", log_file_name=None):
        dic_path = f"./results/metrics/{self.args.get('model')}"
        if not os.path.exists(dic_path):
            os.makedirs(dic_path, exist_ok=True)
        
        # tensorboard log
        if self.args["tensorboard"]:
            self.writer.add_scalar(f'{mode}/loss', loss, self.models[0].current_epoch)
        
        # local file log
        log_file_name = log_file_name if log_file_name else f"{self.args.get('model')}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        with open(f"{dic_path}/{log_file_name}", 'a') as f:
            for i, k in enumerate(self.rec_metrics.topk):
                now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                f.write(f"{now} - [Epoch {self.models[0].current_epoch} Eval Loss] : {loss}\n")

    
class WarmColdEndToEndTrainer(RankingRecommendTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(WarmColdEndToEndTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.all_item_list = self.train_loader.dataset.item_list
        self.train_item_list = self.train_loader.dataset.train_item_list
        self.warm_item_list = self.train_loader.dataset.warm_item_list
        self.warm_idx2item = {i: item_id for i, item_id in enumerate(self.warm_item_list)}
        self.cold_item_list = self.train_loader.dataset.cold_item_list
        self.cold_idx2item = {i: item_id for i, item_id in enumerate(self.cold_item_list)}
        self.eval_ranges = ["warm", "cold", "overall"]
        self.warm_item2idx = {item_id: i for i, item_id in enumerate(self.warm_item_list)}
        
    def build_model(self):
        self.rec_model.init_all_items_feature(self.train_loader.dataset)
        
    def loss(self, users, pos_items, neg_items):
        # # template
        # loss = self.rec_model(users, pos_items, neg_items)
        # return loss
        raise NotImplementedError
    
    def get_pretrained_users_and_warm_items_embedding(self):
        """
        return: all_users_emb, all_warm_items_emb
        """
        raise NotImplementedError
    
    def get_pretrained_users_and_cold_items_embedding(self):
        """
        return: all_users_emb, all_cold_items_emb
        """
        raise NotImplementedError

    def get_pretrained_users_and_items_embedding(self):
        """
        return: all_users_emb, all_items_emb
        """
        raise NotImplementedError
    
    def eval_model(self, epoch, topk_idx=0):
        if (epoch + 1) % self.eval_interval == 0:
            if self.dataset_config.get("valid_dataset", False):
                metrics_dict = self.valid()
                mode = "valid"
            else:
                metrics_dict = self.test()
                mode = "test"
            
            if self.args['tensorboard']:
                for eval_range in self.eval_ranges:
                    metrics = metrics_dict.get(eval_range)
                    for metric in self.rec_metrics.metrics_name:
                        for i, k in enumerate(self.rec_metrics.topk):
                            self.writer.add_scalar(f'{mode}/{eval_range}-top-{k}-{metric}', metrics[metric][i], self.rec_model.current_epoch)
            
            epoch_max_ndcg = self.get_early_stop_eval_metrics(metrics_dict, topk_idx=topk_idx)
            if  epoch_max_ndcg > self.max_ndcg:
                # better performance on min topk ndcg
                self.max_ndcg = epoch_max_ndcg
                self.epochs_no_improve = 0
                # save model checkpoint
                self.best_model_path = self.rec_model.save()
                self.save_best_metrics(metrics_dict, mode=mode)
            else:
                self.epochs_no_improve += 1
                
            if self.early_stopping_patience > 0 and self.epochs_no_improve >= self.early_stopping_patience:
                self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                
                return True
            
        return False

    def get_eval_metrics(self, metrics_dict):
        if ("bwc" in self.args["task"] or "rl" in self.args["task"]) and ("DDIM" not in self.args["model"] and "DDPM" not in self.args["model"]):
            metrics = metrics_dict.get("cold")  # use cold mode to early stopping
        else:
            metrics = metrics_dict.get("overall")  # use overall mode to early stopping
        # metrics = metrics_dict.get("overall")
        return metrics

    def get_early_stop_eval_metrics(self, metrics_dict, topk_idx=0):
        metrics = self.get_eval_metrics(metrics_dict)
        return metrics[self.early_stop_eval_metric][topk_idx]
    
    def test(self, model=None):
        self.rec_model = model if model else self.rec_model
        if not self.is_init:
            self.init_model()
        self.rec_model.eval()
        test_results_dict = {}
        with torch.no_grad():
            self.log(f"Starting testing ...", mode="test")
            for eval_range in self.eval_ranges:
                topk_items_pred, ground_truth_list = self.ranking(eval_range=eval_range, data_loader=self.test_loader, desc="Testing")
                test_results = self.rec_metrics.evaluate(topk_items_pred=topk_items_pred, ground_truth_list=ground_truth_list)
                self.log_metrics(test_results, mode=f"test-{eval_range}")
                test_results_dict[eval_range] = test_results
        return test_results_dict
    
    def valid(self):
        if not self.is_init:
            self.init_model()
        self.rec_model.eval()
        valid_results_dict = {}
        with torch.no_grad():
            self.log(f"Starting validation ...", mode="valid")
            for eval_range in self.eval_ranges:
                topk_items_pred, ground_truth_list = self.ranking(eval_range=eval_range, data_loader=self.valid_loader, desc="Validation")
                valid_results = self.rec_metrics.evaluate(topk_items_pred=topk_items_pred, ground_truth_list=ground_truth_list)
                self.log_metrics(valid_results, mode=f"valid-{eval_range}")   
                valid_results_dict[eval_range] = valid_results
        return valid_results_dict

    def ranking(self, eval_range="cold", data_loader=None, desc="Testing"):
        """
        eval_range: "cold", "warm" or "overall"
        data_loader: test_loader or valid_loader
        """
        if eval_range == "warm":
            pretrained_user_emb, pretrained_warm_item_emb = self.get_pretrained_users_and_warm_items_embedding()
            self.rec_metrics.build_faiss_index(item_emb=pretrained_warm_item_emb)
            data_loader.dataset.switch_warm_eval()
        elif eval_range == "cold":
            pretrained_user_emb, pretrained_cold_item_emb = self.get_pretrained_users_and_cold_items_embedding()
            self.rec_metrics.build_faiss_index(item_emb=pretrained_cold_item_emb)
            data_loader.dataset.switch_cold_eval()
        else:  # overall
            pretrained_user_emb, pretrained_item_emb = self.get_pretrained_users_and_items_embedding()
            self.rec_metrics.build_faiss_index(item_emb=pretrained_item_emb)
            data_loader.dataset.switch_overall_eval()
        
        topk_items_pred = []
        ground_truth_list = []
        for batch in tqdm.tqdm(data_loader, desc=desc):
            users, train_pos_items, ground_truth = batch

            if eval_range == "warm":
                train_pos_items_indices = []
                for batch_pos_items in train_pos_items:
                    indices = [self.warm_item2idx[item_id] for item_id in batch_pos_items if item_id in self.warm_item2idx]
                    train_pos_items_indices.append(indices)
                topk_items_indices = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=train_pos_items_indices)  # length == len(topk)
                topk_items_ids = [[self.warm_idx2item[idx] for idx in indices] for indices in topk_items_indices]
            elif eval_range == "cold":
                topk_items_indices = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=None)  # length == len(topk)
                topk_items_ids = [[self.cold_idx2item[idx] for idx in indices] for indices in topk_items_indices]
            else:  # overall
                topk_items_ids = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=train_pos_items)  # length == len(topk)

            ground_truth_list.extend(ground_truth)
            topk_items_pred.extend(topk_items_ids)
            
        return topk_items_pred, ground_truth_list
    
    def train_epoch(self, batch):
        users, pos_items, neg_items = batch
        users, pos_items, neg_items = torch.tensor(users).to(self.device), torch.tensor(pos_items).to(self.device), torch.tensor(neg_items).to(self.device)
        rec_loss = self.loss(users, pos_items, neg_items)
        return rec_loss
    
    def save_best_metrics(self, metrics, mode="valid", log_file_name=None):
        dic_path = f"./results/metrics/{self.args.get('model')}"
        if not os.path.exists(dic_path):
            os.makedirs(dic_path, exist_ok=True)
        
        # tensorboard log
        if self.args["tensorboard"]:
            for eval_range in self.eval_ranges:
                _metrics = metrics.get(eval_range)
                for metric in self.rec_metrics.metrics_name:
                    for i, k in enumerate(self.rec_metrics.topk):
                        self.writer.add_scalar(f'{mode}/top-{k}-{metric}', _metrics[metric][i], self.models[0].current_epoch)
        
        # local file log
        log_file_name = log_file_name if log_file_name else f"{self.args.get('model')}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        with open(f"{dic_path}/{log_file_name}", 'a') as f:
            for eval_range in self.eval_ranges:
                _metrics = metrics.get(eval_range)
                for i, k in enumerate(self.rec_metrics.topk):
                    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    f.write(f"{now} - [Epoch {self.models[0].current_epoch} ({eval_range}) Results @ Top-{k}] : Precision: {_metrics['precision'][i]:.4f}, Recall: {_metrics['recall'][i]:.4f}, NDCG: {_metrics['ndcg'][i]:.4f}, MRR: {_metrics['mrr'][i]:.4f}, HR: {_metrics['hr'][i]:.4f}\n")


class WarmColdEndToEndBackboneTrainer(WarmColdEndToEndTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(WarmColdEndToEndBackboneTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        self.cold_rec_model = rec_models[0]
    
    def build_model(self):
        self.get_backbone_pretrained_users_and_items_embedding()
        return super().build_model()
    
    def get_backbone_pretrained_users_and_items_embedding(self):
        self.all_users_emb = self.train_loader.dataset.all_user_embedding
        self.all_items_emb = self.train_loader.dataset.all_item_embedding
        self.rec_model.load_user_item_backbone_embedding(self.train_loader.dataset)

    def save_best_metrics(self, metrics, mode="valid", log_file_name=None):
        dic_path = f"./results/metrics/{self.args.get('model')}"
        if not os.path.exists(dic_path):
            os.makedirs(dic_path, exist_ok=True)
        
        # tensorboard log
        if self.args["tensorboard"]:
            for eval_range in self.eval_ranges:
                _metrics = metrics.get(eval_range)
                for metric in self.rec_metrics.metrics_name:
                    for i, k in enumerate(self.rec_metrics.topk):
                        self.writer.add_scalar(f'{mode}/top-{k}-{metric}', _metrics[metric][i], self.models[0].current_epoch)
        
        # local file log
        backbone_name = self.cold_rec_model.backbone_name if hasattr(self.cold_rec_model, 'backbone_name') else ""
        if backbone_name:
            backbone_emb_dim = self.all_items_emb.shape[1]
            log_file_name = f"{self.args.get('model')}_{backbone_name}_{backbone_emb_dim}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        else:
            log_file_name = f"{self.args.get('model')}_{self.args.get('dataset')}_best_{mode}_metrics.txt"
        with open(f"{dic_path}/{log_file_name}", 'a') as f:
            for eval_range in self.eval_ranges:
                _metrics = metrics.get(eval_range)
                for i, k in enumerate(self.rec_metrics.topk):
                    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    f.write(f"{now} - [Epoch {self.models[0].current_epoch} ({eval_range}) Results @ Top-{k}] : Precision: {_metrics['precision'][i]:.4f}, Recall: {_metrics['recall'][i]:.4f}, NDCG: {_metrics['ndcg'][i]:.4f}, MRR: {_metrics['mrr'][i]:.4f}, HR: {_metrics['hr'][i]:.4f}\n")


class WarmColdEndToEndBackboneForColdItemStartTrainer(WarmColdEndToEndBackboneTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(WarmColdEndToEndBackboneForColdItemStartTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        self.cold_rec_model = rec_models[0]
        
    def loss(self, warm_emb, side_info):
        # # template
        # loss = self.rec_model(warm_emb, side_info)
        # return loss
        raise NotImplementedError
        
    def train_epoch(self, batch):
        warm_items, side_info = batch
        side_info = self.cold_rec_model.convert_items_side_info_to_embedding(side_info)
        warm_items, side_info = warm_items.to(self.device), side_info.to(self.device)
        # warm item id to item id embedding
        warm_emb = self.train_loader.dataset.get_pretrained_items_embedding(warm_items).to(self.device)
        rec_loss = self.loss(warm_emb, side_info)
        return rec_loss


class RLActorCriticWarmColdEndToEndTrainer(WarmColdEndToEndTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(RLActorCriticWarmColdEndToEndTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

        self.actor_learning_rate = float(self.model_config.get("actor_learning_rate", self.learning_rate))
        self.critic_learning_rate = float(self.model_config.get("critic_learning_rate", self.learning_rate))
        self.actor_weight_decay = float(self.model_config.get("actor_weight_decay", self.weight_decay))
        self.critic_weight_decay = float(self.model_config.get("critic_weight_decay", self.weight_decay))
        self.actor_beta1 = float(self.model_config.get("beta1", self.beta1))
        self.critic_beta1 = float(self.model_config.get("beta1", self.beta1))
        self.actor_beta2 = float(self.model_config.get("beta2", self.beta2))
        self.critic_beta2 = float(self.model_config.get("beta2", self.beta2))

    def init_model(self):
        if self.args['pretrained']:
            checkpoint_dic_path = f"{self.model_config.get('checkpoint_path', './results/checkpoints')}/{self.args['model']}"
            pretrained_model = self.model_config.get("pretrained_model")
            self.rec_model.load(f"{checkpoint_dic_path}/model/{pretrained_model}")
            all_parameters = self.rec_model.count_parameters()
            self.log(f"load successfully and parameters count: {all_parameters}")
        else:
            init_method = self.model_config.get("weight_init", "")
            mean = self.model_config.get("weight_init_mean", 0)
            std = self.model_config.get("weight_init_std", 0.1)
            if init_method:
                self.rec_model._init_weight(method=init_method, mean=mean, std=std)
                self.log(f"init weight of model params using `{init_method}` method")
        
        # get optimizer
        if isinstance(self.model_config.get("optimizer"), list):
            optimizer_str_list = self.model_config.get("optimizer", ['adam'] * 2)

            self.actor_optimizer = get_optimizer(optimizer_str_list[0], self.rec_model.actor.parameters(), self.actor_learning_rate, weight_decay=self.actor_weight_decay, betas=(self.actor_beta1, self.actor_beta2))
            self.critic_optimizer = get_optimizer(optimizer_str_list[1], self.rec_model.critic.parameters(), self.critic_learning_rate, weight_decay=self.critic_weight_decay, betas=(self.critic_beta1, self.critic_beta2))
        else:
            self.actor_optimizer = get_optimizer(self.model_config.get("optimizer", 'adam'), self.rec_model.actor.parameters(), self.actor_learning_rate, weight_decay=self.actor_weight_decay, betas=(self.actor_beta1, self.actor_beta2))
            self.critic_optimizer = get_optimizer(self.model_config.get("optimizer", 'adam'), self.rec_model.critic.parameters(), self.critic_learning_rate, weight_decay=self.critic_weight_decay, betas=(self.critic_beta1, self.critic_beta2))
        self.rec_model.to(self.device)
        self.is_init = True
        
    def train_epoch(self, batch):
        items, user_lists, item_contents = batch
        items = torch.tensor(items).to(self.device)
        user_lists = [torch.tensor(user_list).to(self.device) for user_list in user_lists]
        item_contents = item_contents.to(self.device)
        rec_loss = self.loss(items, user_lists, item_contents)
        return rec_loss
        
    def optimizer_zero_grad(self):
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
    
    def loss_backward(self, batch):
        rec_loss = self.train_epoch(batch=batch)
        if isinstance(rec_loss, dict):
            for k in rec_loss:
                if k not in self.epoch_loss:
                    self.epoch_loss[k] = 0
                self.epoch_loss[k] += rec_loss[k].cpu().item()
            actor_loss = rec_loss["actor_loss"]
            critic_loss = rec_loss["critic_loss"]
        else:
            raise ValueError("The loss should be a dict with 'actor_loss' and 'critic_loss' keys.")

        actor_loss.backward()
        critic_loss.backward()
        
    def optimizer_step(self):
        self.actor_optimizer.step()
        self.critic_optimizer.step()


class RLActorCriticWarmColdEndToEndBackboneTrainer(RLActorCriticWarmColdEndToEndTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(RLActorCriticWarmColdEndToEndBackboneTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
    
    def build_model(self):
        self.get_backbone_pretrained_users_and_items_embedding()
        return super().build_model()
    
    def get_backbone_pretrained_users_and_items_embedding(self):
        self.all_users_emb = self.train_loader.dataset.all_user_embedding
        self.all_items_emb = self.train_loader.dataset.all_item_embedding
        self.rec_model.load_user_item_backbone_embedding(self.train_loader.dataset)


class SelfContrastWarnColdEndToEndTrainer(WarmColdEndToEndTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(SelfContrastWarnColdEndToEndTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)

    def loss(self, users, pos_items, pos_items_list, neg_items, neg_users, self_neg_items):
        # # template
        # loss = self.rec_model(users, pos_items, pos_items_list, neg_items, neg_users, self_neg_items)
        # return loss
        raise NotImplementedError

    def train_epoch(self, batch):
        users, pos_items, pos_items_list, neg_items, neg_users, self_neg_items = batch
        users, pos_items, pos_items_list, neg_items, neg_users, self_neg_items = torch.tensor(users).to(self.device), torch.tensor(pos_items).to(self.device), torch.tensor(pos_items_list).to(self.device), torch.tensor(neg_items).to(self.device), torch.tensor(neg_users).to(self.device), torch.tensor(self_neg_items).to(self.device)
        rec_loss = self.loss(users, pos_items, pos_items_list, neg_items, neg_users, self_neg_items)
        return rec_loss


class WarmColdEndToEndBackboneForColdItemStartAndItemHistTrainer(WarmColdEndToEndBackboneTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(WarmColdEndToEndBackboneForColdItemStartAndItemHistTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        self.cold_rec_model = rec_models[0]
        
    def build_model(self):
        self.rec_model.init_train_item_hist(self.train_loader.dataset)
        super().build_model()
        
    def loss(self, users, pos_items, neg_items, item_hist):
        # # template
        # loss = self.rec_model(users, pos_items, neg_items, item_hist)
        # return loss
        raise NotImplementedError
        
    def train_epoch(self, batch):
        users, pos_items, neg_items, item_hist = batch
        users, pos_items, neg_items = torch.tensor(users).to(self.device), torch.tensor(pos_items).to(self.device), torch.tensor(neg_items).to(self.device)
        rec_loss = self.loss(users, pos_items, neg_items, item_hist)
        return rec_loss


class WarmColdEndToEndBackboneForColdItemStartAndOnlyInitItemHistTrainer(WarmColdEndToEndBackboneTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(WarmColdEndToEndBackboneForColdItemStartAndOnlyInitItemHistTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        self.cold_rec_model = rec_models[0]
        
    def build_model(self):
        self.rec_model.init_train_item_hist(self.train_loader.dataset)
        super().build_model()


from utils.logger import Logger
from utils.criterion import get_criterion
from utils.optimizer import get_optimizer
from utils.metrics import RecMetrics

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
        
        self.num_models = len(models)
        if self.args['tensorboard']:
            self.writer = SummaryWriter(log_dir=f"{self.args.get('log_dir', './logs')}/runs/{self.args['model']}-{self.args['dataset']}-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
        self.device = model_config.get("device", "cpu")
        self.beta1 = self.model_config.get("beta1", 0.9)
        self.beta2 = self.model_config.get("beta2", 0.999)
        self.weight_decay = model_config.get("weight_decay", 0.0)
        self.learning_rate = model_config.get("learning_rate", 0.001)
        self.batch_size = model_config.get("batch_size", 128)
        self.criterion = get_criterion(model_config.get("criterion", 'bce'))
        self.num_epochs = model_config.get("num_epochs", 10)
        self.eval_interval = model_config.get("eval_interval", 1)
        self.early_stopping_patience = model_config.get("early_stopping_patience", 5)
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
            if init_method:
                for i in range(self.num_models):
                    if isinstance(init_method, list):
                        self.models[i]._init_weight(method=init_method[i])
                    else:
                        self.models[i]._init_weight(method=init_method)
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
        self.models[0].train()
        total_loss = 0

        self.log(f"Starting training ...", mode='train')
        min_val_loss = float('inf')
        epochs_no_improve = 0
        for epoch in range(self.models[0].current_epoch, self.num_epochs):
            epoch_loss = 0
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
                val_loss = self.evaluate()
                self.log(f"Epoch {epoch + 1}/{self.num_epochs} - Validation Loss: {val_loss}", mode='eval')

                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    epochs_no_improve = 0
                    self.models[0].save()
                    self.save_best_metrics({'loss': min_val_loss}, mode='valid')
                else:
                    epochs_no_improve += 1

                if self.early_stopping_patience > 0 and epochs_no_improve >= self.early_stopping_patience:
                    self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                    break

        return total_loss / self.num_epochs

    def evaluate(self):
        if not self.is_init_weights:
            self.init_model_weights()
        self.models[0].eval()
        total_loss = 0

        with torch.no_grad():
            self.log(f"Starting evaluation ...", mode='eval')
            for batch in tqdm.tqdm(self.valid_loader, desc="Evaluating"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                output = self.model((data, labels))
                loss = self.criterion(output, labels)

                total_loss += loss.item()

        return total_loss / len(self.valid_loader)

    def test(self):
        if not self.is_init_weights:
            self.init_model_weights()
        self.models[0].eval()
        total_loss = 0

        with torch.no_grad():
            self.log(f"Starting testing ...", mode='test')
            for batch in tqdm.tqdm(self.test_loader, desc="Testing"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                output = self.model((data, labels))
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


class RecommendTrainer(BaseTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(RecommendTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        self.rec_metrics = RecMetrics(
            topk=dataset_config.get("top_k", [10, 20, 50]), 
            multicore=dataset_config.get("multicore", True),
            num_cores=dataset_config.get("num_cores", 8)
        )
    
    def save_best_metrics(self, metrics, mode='valid'):
        dic_path = f"./results/metrics/{self.args.get('model')}"
        if not os.path.exists(dic_path):
            os.makedirs(dic_path, exist_ok=True)
        
        # tensorboard log
        if self.args['tensorboard']:
            for metric, value in metrics.items():
                for i, k in enumerate(self.rec_metrics.topk):
                    self.writer.add_scalar(f'{mode}/top-{k}-{metric}', value[i], self.models[0].current_epoch)
        
        # local file log
        with open(f"{dic_path}/{self.args.get('model')}_{self.args.get('dataset')}_best_{mode}_metrics.txt", 'a') as f:
            for i, k in enumerate(self.rec_metrics.topk):
                now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                f.write(f"{now} - [Epoch {self.models[0].current_epoch} Results @ Top-{k}] : Precision: {metrics['precision'][i]:.4f}, Recall: {metrics['recall'][i]:.4f}, NDCG: {metrics['ndcg'][i]:.4f}\n")

class CollaborativeFilteringTrainer(RecommendTrainer):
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
        return: users_emb, items_emb
        """
        raise NotImplementedError

    def fit(self):
        if not self.is_init:
            self.init_model()
        self.cf_model.train()
        total_loss = 0
        topk_list = np.array(self.rec_metrics.topk)
        topk_idx = np.argmin(topk_list)
        max_ndcg = -1.0  # fisrt test or validation stage will save model
        epochs_no_improve = 0
        
        self.log(f"Starting training ...", mode='train')
        for epoch in range(self.cf_model.current_epoch, self.num_epochs):
            epoch_loss = 0
            self.train_loader.dataset.build_bpr_samples()  # !!! reset samples for training
            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                users, pos_items, neg_items = batch
                users, pos_items, neg_items = torch.tensor(users).to(self.device), torch.tensor(pos_items).to(self.device), torch.tensor(neg_items).to(self.device)
                
                self.optimizer.zero_grad()
                cf_loss = self.loss(users, pos_items, neg_items)
                cf_loss.backward()
                # gradient clipping
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.cf_model.parameters(), max_norm=self.max_grad_norm)
                self.optimizer.step()
                epoch_loss += cf_loss.cpu().item()

            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - Loss: {epoch_loss / len(self.train_loader)}", mode='train')
            if self.args['tensorboard']:
                self.writer.add_scalar('train/loss', epoch_loss, epoch + 1)
            total_loss += epoch_loss
            
            self.cf_model.current_epoch = epoch + 1
            self.overall_gradient_norm(log=True)
            
            if (epoch + 1) % self.eval_interval == 0:
                if self.dataset_config.get("valid_dataset", False):
                    metrics = self.evaluate()
                else:
                    metrics = self.test()
                    
                if metrics["ndcg"][topk_idx] > max_ndcg:
                    # better performance on min topk ndcg
                    max_ndcg = metrics["ndcg"][topk_idx]
                    epochs_no_improve = 0
                    # save model checkpoint
                    self.cf_model.save()
                    if self.dataset_config.get("valid_dataset", False):
                        self.save_best_metrics(metrics, mode='valid')
                    else:
                        self.save_best_metrics(metrics, mode='test')
                else:
                    epochs_no_improve += 1
                    
                if self.early_stopping_patience > 0 and epochs_no_improve >= self.early_stopping_patience:
                    self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                    break
                
        return total_loss / self.num_epochs
        
    def test(self):
        if not self.is_init:
            self.init_model()
        self.cf_model.eval()
        with torch.no_grad():
            self.log(f"Starting testing ...", mode='test')
            
            pretrained_user_emb, pretrained_item_emb = self.get_pretrained_users_and_items_embedding()
            self.rec_metrics.build_faiss_index(item_emb=pretrained_item_emb)
            topk_items_pred = []
            ground_truth_list = []
            for batch in tqdm.tqdm(self.test_loader, desc="Testing"):
                users, pos_items, ground_truth = batch
                
                topk_items_ids = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=pos_items)  # length == len(topk)
                ground_truth_list.extend(ground_truth)
                topk_items_pred.extend(topk_items_ids)
            
            test_results = self.rec_metrics.evaluate(topk_items_pred=topk_items_pred, ground_truth_list=ground_truth_list)
            for i, k in enumerate(self.rec_metrics.topk):
                self.log(
                    message=f"[Results @ Top-{k}] : Precision: {test_results['precision'][i]:.4f}, Recall: {test_results['recall'][i]:.4f}, NDCG: {test_results['ndcg'][i]:.4f}",
                    mode='test'
                )
            
        return test_results
    
    def evaluate(self):
        if not self.is_init:
            self.init_model()
        # alias validation
        self.cf_model.eval()
        with torch.no_grad():
            self.log(f"Starting validation ...", mode='eval')
            
            pretrained_user_emb, pretrained_item_emb = self.get_pretrained_users_and_items_embedding()
            self.rec_metrics.build_faiss_index(item_emb=pretrained_item_emb)
            topk_items_pred = []
            ground_truth_list = []
            for batch in tqdm.tqdm(self.valid_loader, desc="Evaluating"):
                users, pos_items, ground_truth = batch
                
                topk_items_ids = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=pos_items)  # length == len(topk)
                ground_truth_list.extend(ground_truth)
                topk_items_pred.extend(topk_items_ids)
            
            eval_results = self.rec_metrics.evaluate(topk_items_pred=topk_items_pred, ground_truth_list=ground_truth_list)
            for i, k in enumerate(self.rec_metrics.topk):
                self.log(
                    message=f"[Results @ Top-{k}] : Precision: {eval_results['precision'][i]:.4f}, Recall: {eval_results['recall'][i]:.4f}, NDCG: {eval_results['ndcg'][i]:.4f}",
                    mode='eval'
                )
            
        return eval_results

    def inference(self):
        pass


class ColdItemStartTrainer(RecommendTrainer):
    def __init__(self, rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(ColdItemStartTrainer, self).__init__(rec_models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        if len(rec_models) == 1:
            self.cold_rec_model = rec_models[0]
        else:
            self.cold_rec_models = rec_models

    def loss(self, users, pos_items, neg_items):
        # # template
        # loss = self.cf_model(users, pos_items, neg_items)
        # return loss
        raise NotImplementedError
    
    def get_pretrained_users_and_items_embedding(self):
        """
        return: users_emb, items_emb
        """
        raise NotImplementedError

    def fit(self):
        if not self.is_init:
            self.init_model()
        self.cf_model.train()
        total_loss = 0
        topk_list = np.array(self.rec_metrics.topk)
        topk_idx = np.argmin(topk_list)
        max_ndcg = -1.0  # fisrt test or validation stage will save model
        epochs_no_improve = 0
        
        self.log(f"Starting training ...", mode='train')
        for epoch in range(self.cf_model.current_epoch, self.num_epochs):
            epoch_loss = 0
            self.train_loader.dataset.build_bpr_samples()  # !!! reset samples for training
            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                users, pos_items, neg_items = batch
                users, pos_items, neg_items = torch.tensor(users).to(self.device), torch.tensor(pos_items).to(self.device), torch.tensor(neg_items).to(self.device)
                
                self.optimizer.zero_grad()
                cf_loss = self.loss(users, pos_items, neg_items)
                cf_loss.backward()
                # gradient clipping
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.cf_model.parameters(), max_norm=self.max_grad_norm)
                self.optimizer.step()
                epoch_loss += cf_loss.cpu().item()

            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - Loss: {epoch_loss / len(self.train_loader)}", mode='train')
            if self.args['tensorboard']:
                self.writer.add_scalar('train/loss', epoch_loss, epoch + 1)
            total_loss += epoch_loss
            
            self.cf_model.current_epoch = epoch + 1
            self.overall_gradient_norm(log=True)
            
            if (epoch + 1) % self.eval_interval == 0:
                # validation or test
                if self.dataset_config.get("valid_dataset", False):
                    metrics = self.evaluate()
                else:
                    metrics = self.test()
                    
                if metrics["ndcg"][topk_idx] > max_ndcg:
                    # better performance on min topk ndcg
                    max_ndcg = metrics["ndcg"][topk_idx]
                    epochs_no_improve = 0
                    # save model checkpoint
                    self.cf_model.save()
                    # save the best metrics
                    if self.dataset_config.get("valid_dataset", False):
                        self.save_best_metrics(metrics, mode='valid')
                    else:
                        self.save_best_metrics(metrics, mode='test')
                else:
                    epochs_no_improve += 1
                    
                if self.early_stopping_patience > 0 and epochs_no_improve >= self.early_stopping_patience:
                    self.log(f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs.", mode='train')
                    break
                
        return total_loss / self.num_epochs
        
    def test(self):
        if not self.is_init:
            self.init_model()
        self.cf_model.eval()
        with torch.no_grad():
            self.log(f"Starting testing ...", mode='test')
            
            pretrained_user_emb, pretrained_item_emb = self.get_pretrained_users_and_items_embedding()
            self.rec_metrics.build_faiss_index(item_emb=pretrained_item_emb)
            topk_items_pred = []
            ground_truth_list = []
            for batch in tqdm.tqdm(self.test_loader, desc="Testing"):
                users, pos_items, ground_truth = batch
                
                topk_items_ids = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=pos_items)  # length == len(topk)
                ground_truth_list.extend(ground_truth)
                topk_items_pred.extend(topk_items_ids)
            
            test_results = self.rec_metrics.evaluate(topk_items_pred=topk_items_pred, ground_truth_list=ground_truth_list)
            for i, k in enumerate(self.rec_metrics.topk):
                self.log(
                    message=f"[Results @ Top-{k}] : Precision: {test_results['precision'][i]:.4f}, Recall: {test_results['recall'][i]:.4f}, NDCG: {test_results['ndcg'][i]:.4f}",
                    mode='test'
                )
            
        return test_results
    
    def evaluate(self):
        if not self.is_init:
            self.init_model()
        # alias validation
        self.cf_model.eval()
        with torch.no_grad():
            self.log(f"Starting validation ...", mode='eval')
            
            pretrained_user_emb, pretrained_item_emb = self.get_pretrained_users_and_items_embedding()
            self.rec_metrics.build_faiss_index(item_emb=pretrained_item_emb)
            topk_items_pred = []
            ground_truth_list = []
            for batch in tqdm.tqdm(self.valid_loader, desc="Evaluating"):
                users, pos_items, ground_truth = batch
                
                topk_items_ids = self.rec_metrics.topk_ranking(user_emb=pretrained_user_emb[users], pos_items=pos_items)  # length == len(topk)
                ground_truth_list.extend(ground_truth)
                topk_items_pred.extend(topk_items_ids)
            
            eval_results = self.rec_metrics.evaluate(topk_items_pred=topk_items_pred, ground_truth_list=ground_truth_list)
            for i, k in enumerate(self.rec_metrics.topk):
                self.log(
                    message=f"[Results @ Top-{k}] : Precision: {eval_results['precision'][i]:.4f}, Recall: {eval_results['recall'][i]:.4f}, NDCG: {eval_results['ndcg'][i]:.4f}",
                    mode='eval'
                )
            
        return eval_results

    def inference(self):
        pass

import os
import torch.nn as nn
import torch
from datetime import datetime
from functools import wraps

from utils.logger import Logger
from utils.dataset import build_feature_map
from utils.activation import get_activation_module, get_activation_module_class


class BaseComponent(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self):
        raise NotImplementedError("Subclasses should implement this method.")


class MLP(BaseComponent):
    def __init__(self, input_dim, hidden_dim, output_dim=None, act_class=nn.ReLU, dropout=0.0, use_bn=False, **kwargs):
        super().__init__(**kwargs)
        
        if isinstance(hidden_dim, int):
            self.hidden_dim = [input_dim, hidden_dim]
        elif isinstance(hidden_dim, list):
            self.hidden_dim = [input_dim] + hidden_dim
        else:
            raise TypeError("The type of hidden_dim must be list or integer")
        
        if output_dim:
            self.hidden_dim.append(output_dim)
        layers = []
        for i in range(1, len(self.hidden_dim)):
            layer = nn.Linear(in_features=self.hidden_dim[i - 1], out_features=self.hidden_dim[i])
            layers.append(layer)

            is_last = (i == len(self.hidden_dim) - 1)

            if use_bn and not is_last:
                layers.append(nn.BatchNorm1d(self.hidden_dim[i]))

            if act_class is not None and not is_last:
                layers.append(act_class())

                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))

        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.mlp(x)
    

class FactorizationMachine(BaseComponent):

    def __init__(self, reduce_sum=True):
        super().__init__()
        self.reduce_sum = reduce_sum

    def forward(self, x):
        """
        :param x: Float tensor of size `(batch_size, num_fields, embed_dim)`
        """
        square_of_sum = torch.sum(x, dim=1) ** 2
        sum_of_square = torch.sum(x ** 2, dim=1)
        ix = square_of_sum - sum_of_square
        if self.reduce_sum:
            ix = torch.sum(ix, dim=1, keepdim=True)
        return 0.5 * ix
    
    
def truncated_normal_(tensor, mean=0, std=1):
    size = tensor.shape
    tmp = tensor.new_empty(size + (4,)).normal_()
    valid = (tmp < 2) & (tmp > -2)
    ind = valid.max(-1, keepdim=True)[1]
    tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
    tensor.data.mul_(std).add_(mean)


class BaseModel(nn.Module):
    def __init__(self, model_name, dataset_config, model_config, **kwargs):
        super().__init__()
        
        self.model_config = model_config
        self.act_str = model_config.get("activation", "relu")
        
        self.dataset_config = dataset_config or {}
        self.device = model_config.get("device", "cpu")
        
        self.args = kwargs
        self.task = self.args.get("task")
        self.model_name = model_name
        self.dataset_name = self.args["dataset"]
        self.current_epoch = 0
    
    def _init_weight(self, mean=0, std=0.1, method="xavier_uniform"):
        # init model weights
        if method == "xavier_uniform":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.xavier_uniform_(m.weight)
        elif method == "normal":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=mean, std=std)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.normal_(m.weight, mean=mean, std=std)
        elif method == "uniform":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.uniform_(m.weight, a=-std, b=std)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.uniform_(m.weight, a=-std, b=std)
        elif method == "xavier_normal":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.xavier_normal_(m.weight)
        elif method == "kaiming_uniform":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        elif method == "kaiming_normal":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        elif method == "truncated_normal":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    truncated_normal_(m.weight, mean=mean, std=std)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    truncated_normal_(m.weight, mean=mean, std=std)
        elif method == "nn_truncated_normal":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.trunc_normal_(m.weight, std=0.01)
        else:
            raise ValueError(f"Unknown initialization method: {method}")
        self.after_init()
    
    def after_init(self):
        pass
        
    def forward(self, *args, **kwargs):
        raise NotImplementedError("Subclasses should implement this method.")
    
    def inference(self, *args, **kwargs):
        pass
    
    def get_act(self):
        return get_activation_module(self.act_str)
    
    def get_act_class(self):
        return get_activation_module_class(self.act_str)

    def save(self, checkpoint_file_name="", model_alias_name=""):
        checkpoint_path = self.model_config.get("checkpoint_path", "./results/checkpoints")
        if model_alias_name:
            model_name = model_alias_name
        else:
            model_name = self.model_name
        checkpoint_path = f"{checkpoint_path}/{model_name}/model"
        if os.path.exists(checkpoint_path) is False:
            os.makedirs(checkpoint_path, exist_ok=True)
        if not checkpoint_path.endswith("/"):
            checkpoint_path += "/"
        if not checkpoint_file_name:
            now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            checkpoint_file_name = f"{model_name}_{self.dataset_name}_{str(self.current_epoch)}_{now}_checkpoint.pt"
        if not checkpoint_file_name.endswith(".pt"):
            checkpoint_file_name += ".pt"

        full_path = os.path.join(checkpoint_path, checkpoint_file_name)
        self.clear_old_checkpoints(checkpoint_path, model_name)
        # Save the model checkpoint
        torch.save(self.state_dict(), full_path)
        self.log(f"Model saved to {full_path}")
        
        return full_path
    
    def get_clear_checkpoint_file_dict(self, checkpoint_path, model_name, mode="model", embedding_dim=None):
        file_dict = {}
        for file in os.listdir(checkpoint_path):
            if mode == "model":
                if file.startswith(f"{model_name}_{self.dataset_name}_") and file.endswith("_checkpoint.pt"):
                    epoch = int(file.split("_")[-4])
                    if epoch not in file_dict:
                        file_dict[epoch] = []
                    file_dict[epoch].append(file)
            elif mode == "embedding" and embedding_dim is not None:
                if file.startswith(f"{model_name}_{self.dataset_name}_") and (f"_embedding_{embedding_dim}_" in file) and file.endswith("_checkpoint.pt"):
                    epoch = int(file.split("_")[-4])
                    if epoch not in file_dict:
                        file_dict[epoch] = []
                    file_dict[epoch].append(file)
        return file_dict

    def clear_old_checkpoints(self, checkpoint_path, model_name, keep_last=2, mode="model", embedding_dim=None):
        file_dict = self.get_clear_checkpoint_file_dict(checkpoint_path, model_name, mode=mode, embedding_dim=embedding_dim)
                
        if len(file_dict) > keep_last:
            # need to remove old checkpoints
            sorted_epochs = sorted(file_dict.keys())
            epochs_to_remove = sorted_epochs[:-keep_last]
            for epoch in epochs_to_remove:
                for file in file_dict[epoch]:
                    file_to_remove = os.path.join(checkpoint_path, file)
                    if os.path.exists(file_to_remove):
                        os.remove(file_to_remove)

    def load_state_dict(self, state_dict, strict = True, assign = False):
        return super().load_state_dict(state_dict, strict, assign)

    def load(self, checkpoint_file_path):
        if not checkpoint_file_path.endswith(".pt") and not checkpoint_file_path.endswith(".pth") and not checkpoint_file_path.endswith(".bin"):
            checkpoint_file_path += ".pt"
        if not os.path.exists(checkpoint_file_path):
            raise FileNotFoundError(f"Checkpoint file {checkpoint_file_path} does not exist.")
        
        self.load_state_dict(torch.load(checkpoint_file_path))
        self.current_epoch = int(checkpoint_file_path.split("_")[-4])
        self.log(f"Model loaded from {checkpoint_file_path} successfully")

    def log(self, message, save_to_file=False):
        Logger().log(f"{self.model_name} invoking : {message}")
        if save_to_file:
            Logger().save(message)
            
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CollaborativeFilteringModel(BaseModel):
    def __init__(self, 
                 model_name,
                 dataset_config=None,
                 model_config=None, 
                 **kwargs):
        super(CollaborativeFilteringModel, self).__init__(model_name, dataset_config, model_config, **kwargs)

    def save(self, checkpoint_file_name="", model_alias_name=""):
        checkpoint_path = self.model_config.get("checkpoint_path", "./results/checkpoints")
        if model_alias_name:
            model_name = model_alias_name
        else:
            model_name = self.model_name
        model_checkpoint_path = f"{checkpoint_path}/{model_name}/model"
        if os.path.exists(model_checkpoint_path) is False:
            os.makedirs(model_checkpoint_path, exist_ok=True)
        if not model_checkpoint_path.endswith("/"):
            model_checkpoint_path += "/"
        if not checkpoint_file_name:
            now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            checkpoint_file_name = f"{model_name}_{self.dataset_name}_{str(self.current_epoch)}_{now}_checkpoint.pt"
        if not checkpoint_file_name.endswith(".pt"):
            checkpoint_file_name += ".pt"

        model_full_path = os.path.join(model_checkpoint_path, checkpoint_file_name)
        self.clear_old_checkpoints(model_checkpoint_path, model_name)
        # Save the model checkpoint
        torch.save(self.state_dict(), model_full_path)
        self.log(f"Model saved to {model_full_path}")
        
        if "graph" in self.task:  # e.g. cf_graph task
            # invoke `get_user_and_item_embedding` method to get user and item embedding
            user_embedding, item_embedding = self.get_user_and_item_embedding()
        else:  # e.g. BPRMF
            user_embedding = getattr(self, "embedding_user", getattr(self, "user_embedding", None))
            item_embedding = getattr(self, "embedding_item", getattr(self, "item_embedding", None))
        if (isinstance(user_embedding, nn.Embedding) and isinstance(item_embedding, nn.Embedding)) or (isinstance(user_embedding, torch.Tensor) and isinstance(item_embedding, torch.Tensor)):
            if isinstance(user_embedding, torch.Tensor):
                user_emb_dim = user_embedding.shape[1]
                item_emb_dim = item_embedding.shape[1]
            else:
                user_emb_dim = user_embedding.weight.data.shape[1]
                item_emb_dim = item_embedding.weight.data.shape[1]
            assert user_emb_dim == item_emb_dim, "User embedding dimension must be equal to item embedding dimension."
            checkpoint_user_emb_file_name = f"{model_name}_{self.dataset_name}_user_embedding_{user_emb_dim}_{str(self.current_epoch)}_{now}_checkpoint.pt"
            checkpoint_item_emb_file_name = f"{model_name}_{self.dataset_name}_item_embedding_{item_emb_dim}_{str(self.current_epoch)}_{now}_checkpoint.pt"
            
            emb_checkpoint_path = f"{checkpoint_path}/{model_name}/embeddings"
            if os.path.exists(emb_checkpoint_path) is False:
                os.makedirs(emb_checkpoint_path, exist_ok=True)
            # clear old user and item embedding checkpoints
            self.clear_old_checkpoints(emb_checkpoint_path, model_name, mode="embedding", embedding_dim=user_emb_dim)
            # Save user embedding
            full_path = os.path.join(emb_checkpoint_path, checkpoint_user_emb_file_name)
            if isinstance(user_embedding, torch.Tensor):
                torch.save(user_embedding, full_path)
            else:
                torch.save(user_embedding.weight.data, full_path)
            self.log(f"User embedding saved to {full_path}")
            
            full_path = os.path.join(emb_checkpoint_path, checkpoint_item_emb_file_name)
            # Save item embedding
            if isinstance(item_embedding, torch.Tensor):
                torch.save(item_embedding, full_path)
            else:
                torch.save(item_embedding.weight.data, full_path)
            self.log(f"Item embedding saved to {full_path}")
            
        return model_full_path


class MultiModalModel(BaseModel):
    def __init__(self, 
                model_name,
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(MultiModalModel, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.feature_map, self.feature_cols, self.all_feature = build_feature_map(dataset_config=dataset_config)
        for feat_name, feat_info in self.feature_map.items():
            if feat_info["type"] == "categorical":
                attr_emb = nn.Embedding(
                    num_embeddings=feat_info["num_attrs"], 
                    embedding_dim=feat_info["emb_dim"], 
                    padding_idx=feat_info["padding_idx"]
                )
                setattr(self, f"{feat_name}_embedding", attr_emb)
        self.side_info_dim = sum(
            feat["emb_dim"] if feat["type"] == "categorical" else feat["dim"]
            for feat in self.feature_map.values()
        )
        self.all_feature = self.convert_items_side_info_to_embedding(self.all_feature).to(self.device)
        
    def convert_items_side_info_to_embedding(self, side_info):
        # run in the gpu
        item_embs = []
        start_dim = 0
        device = self.device
        for feature_name in self.feature_cols: 
            feat_type = self.feature_map[feature_name]["type"]
            dim = self.feature_map[feature_name]["dim"]
            x = side_info[:, start_dim: start_dim + dim]
            if feat_type == "continuous":
                emb = x
            elif feat_type == "categorical":
                embedding_layer = getattr(self, f"{feature_name}_embedding", None)
                if embedding_layer is None:
                    raise ValueError(f"Embedding layer for feature {feature_name} not found.")
                
                device = embedding_layer.weight.device
                x = x.long().to(device)
                emb = embedding_layer(x) \
                        .sum(dim=1, keepdim=True).squeeze()  # sum pool
            elif feat_type == "dense":
                emb = x
            else:
                raise ValueError(f"illegal feature type : {feature_name}")
            item_embs.append(emb)
            start_dim += dim
            
        for i in range(len(item_embs)):
            item_embs[i] = item_embs[i].to(device)
        side_info_emb = torch.concat(item_embs, dim=1)
        return side_info_emb
    
    def get_sparse_feature_embedding(self, feature_name, feature_indices):
        """
        feature_name: str, name of the feature
        feature_indices: LongTensor, shape: (batch_size, ...)
        """
        if feature_name not in self.feature_map:
            raise ValueError(f"Feature {feature_name} not found in feature_map.")
        feat_info = self.feature_map[feature_name]
        if feat_info["type"] != "categorical":
            raise ValueError(f"Feature {feature_name} is not categorical, cannot get sparse embedding.")
        embedding_layer = getattr(self, f"{feature_name}_embedding", None)
        if embedding_layer is None:
            raise ValueError(f"Embedding layer for feature {feature_name} not found.")
        return embedding_layer(feature_indices)


class ColdItemStartModel(MultiModalModel):
    def __init__(self, 
                model_name,
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(ColdItemStartModel, self).__init__(model_name, dataset_config, model_config, **kwargs)
        
        self.warm_backbone = self.model_config.get("warm_backbone", True)
        if self.warm_backbone:
            self.backbone_name = self.args.get("backbone")
        self.has_build = False        

    def build_once(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if getattr(self, "has_build", False):
                return
            result = func(self, *args, **kwargs)
            self.has_build = True
            return result
        return wrapper

    @build_once
    def build(self):
        self._build()
    
    def _build(self):
        raise NotImplementedError
        
    def init_cold_items_feature(self, dataset):
        self.cold_items = dataset.cold_item_list
        self.build()

    def init_all_items_feature(self, dataset):
        self.cold_items = dataset.cold_item_list
        self.warm_items = dataset.train_item_list
        self.eval_warm_items = dataset.warm_item_list
        self.build()

    def load_user_item_backbone_embedding(self, dataset):
        self.all_users_emb = dataset.all_user_embedding
        self.all_items_emb = dataset.all_item_embedding
        self.build()
        
    def init_train_item_hist(self, dataset):
        self.train_item_hist = dataset.train_item_hist

    def save(self, checkpoint_file_name="", model_alias_name="", backbone_name=""):
        checkpoint_path = self.model_config.get("checkpoint_path", "./results/checkpoints")
        if model_alias_name:
            model_name = model_alias_name
        else:
            model_name = self.model_name
        checkpoint_path = f"{checkpoint_path}/{model_name}/model"
        if os.path.exists(checkpoint_path) is False:
            os.makedirs(checkpoint_path, exist_ok=True)
        if not checkpoint_path.endswith("/"):
            checkpoint_path += "/"
        if not checkpoint_file_name:
            now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            if self.warm_backbone:
                if backbone_name:
                    model_name = f"{model_name}_{backbone_name}"
                else:
                    model_name = f"{model_name}_{self.backbone_name}"
            checkpoint_file_name = f"{model_name}_{self.dataset_name}_{str(self.current_epoch)}_{now}_checkpoint.pt"
        if not checkpoint_file_name.endswith(".pt"):
            checkpoint_file_name += ".pt"

        full_path = os.path.join(checkpoint_path, checkpoint_file_name)
        # clear old checkpoints
        self.clear_old_checkpoints(checkpoint_path, model_name)
        # Save the model checkpoint
        torch.save(self.state_dict(), full_path)
        self.log(f"Model saved to {full_path}")
        
        return full_path

        
class ColdItemStartPipelineModel(ColdItemStartModel):
    def __init__(self, 
                model_name,
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(ColdItemStartPipelineModel, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.pipeline_models = []
        
    def build_once(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if getattr(self, "has_build", False):
                return
            result = func(self, *args, **kwargs)
            self.has_build = True
            return result
        return wrapper
        
    @build_once
    def build(self):
        self._build()
    
    def after_init(self):
        self.load_pretrained_models()

    def load_pretrained_models(self):
        pretrained_pipeline_models_path = self.model_config.get("pretrained_pipeline_models_path", [])
        assert len(pretrained_pipeline_models_path) == len(self.pipeline_models), "The number of model paths must be equal to the number of pipeline models"
        for i, checkpoint_path in enumerate(pretrained_pipeline_models_path):
            try:
                self.pipeline_models[i].all_users_emb = self.all_users_emb
                self.pipeline_models[i].all_items_emb = self.all_items_emb
                self.pipeline_models[i].cold_items = self.cold_items
                self.pipeline_models[i].warm_items = self.warm_items
                self.pipeline_models[i].eval_warm_items = self.eval_warm_items
            except:
                pass
            self.pipeline_models[i]._build()
            # load pretrained backbone model
            self.pipeline_models[i].load_state_dict(torch.load(checkpoint_path, map_location=self.device))
            self.log(f"Loaded pretrained model from {checkpoint_path}")
        self.frozen_backbone()

    def frozen_backbone(self):
        for pipeline_model in self.pipeline_models:
            for param in pipeline_model.parameters():
                param.requires_grad = False

class MultiModalCTRModel(MultiModalModel):
    def __init__(self, 
                model_name,
                dataset_config=None,
                model_config=None, 
                **kwargs):
        super(MultiModalCTRModel, self).__init__(model_name, dataset_config, model_config, **kwargs)
        
        self.num_users = self.dataset_config.get("num_users", 0)
        self.num_items = self.dataset_config.get("num_items", 0)
        self.item_id_feat_name = self.dataset_config.get("item_id_feat_name", "item_id")
        self.feature_map["user_id"] = {"dim": self.num_users, "type": "sparse", "samples": self.num_users}
        self.feature_map[self.item_id_feat_name] = {"dim": self.num_items, "type": "sparse", "samples": self.num_items}
        self.feature_cols = ["user_id", self.item_id_feat_name] + self.feature_cols

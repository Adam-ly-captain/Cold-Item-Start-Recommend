import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import scipy.sparse as sp
from os.path import join
import time

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate

from utils.logger import Logger


class BaseDataset(Dataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__()
        
        self.dataset_type = dataset_type
        self.dataset_config = kwargs
        self.dataset_name = self.dataset_config.get("dataset_name", "")
        self.device = self.dataset_config.get("device", "cuda")

    def __getitem__(self, index):
        raise NotImplementedError("Subclasses should implement this method.")

    def __len__(self):
        raise NotImplementedError("Subclasses should implement this method.")

    def get_dataset_type(self):
        return self.dataset_type
    
    def log(self, message, save_to_file=False):
        Logger().log(f"[{self.dataset_name} dataset] : {message}")
        if save_to_file:
            Logger().save(message)


class BaseCollator(object):
    def __init__(self, **kwargs):
        pass

    def __call__(self, batch):
        return default_collate(batch)
    
    
class ContrastiveLearningCollator(BaseCollator):
    def __init__(self):
        super().__init__()

    def __call__(self, batch):
        user_ids = []
        all_pos = []
        all_neg = []  # also can be `test_pos`
        
        for user_id, pos_list, neg_list in batch:
            user_ids.append(user_id)
            all_pos.append(pos_list)
            all_neg.append(neg_list)
        
        return user_ids, all_pos, all_neg


class BaseDataLoader(DataLoader):
    """
    A base data loader class that can be extended for specific datasets.
    """
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or default_collate)
        
        self.num_samples = len(self.dataset)
        self.num_batches = int(np.ceil(self.num_samples / self.batch_size))
        self.dataset_config = kwargs

    def __len__(self):
        return self.num_batches
    
    def log(self, message, save_to_file=False):
        Logger().log(f"[{self.dataset.get_dataset_type()} dataloader] : {message}")
        if save_to_file:
            Logger().save(message)
            
    def get_dataset_config(self):
        return self.dataset_config
    

class MultiModalDataset(BaseDataset):
    """
    MultiModalDataset is designed for cold-start item recommendation or multi-modal collaborative filtering with side information.
    """
    def __init__(self, task='cf', dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

        self.task = task
        self.neg_k = self.dataset_config.get("neg_k", 1)
        self.sample_strategy = self.dataset_config.get("sample_strategy", "original")
        self.load_data()

    def load_data(self):
        processed_data_path = self.dataset_config.get("processed_data_path", "./data/baby")
        cold_item_idx_path = self.dataset_config.get("cold_item_idx_file", "cold_item_idx.npy")
        if self.dataset_type == 'train':
            data_path = self.dataset_config.get("train_data_file", "train.txt")
        elif self.dataset_type == 'valid':
            data_path = self.dataset_config.get("valid_data_file", "val.txt")
        elif self.dataset_type == 'test':
            data_path = self.dataset_config.get("test_data_file", "test.txt")
        else:
            raise Exception("dataset_type must be one of ['train', 'test', 'valid']")

        self.feature_map = {}
        self.feature_cols = []
        for feature in self.dataset_config.get("side_info"):
            item_feature = np.load(f"{processed_data_path}/{feature['file']}")    
            self.feature_map[feature['name']] = {
                "feature": torch.from_numpy(item_feature),
                "type": feature['type'],
                "samples": item_feature.shape[0],
                "dim": item_feature.shape[1]
            }
            self.feature_cols.append(feature['name'])
        
        self.cold_item_idx = np.load(f"{processed_data_path}/{cold_item_idx_path}")
        self.warm_item_idx = np.setdiff1d(np.array(self.get_all_items()), self.cold_item_idx)
        if self.dataset_type == 'valid':
            self.item_list = self.cold_item_idx[:len(self.cold_item_idx) // 2]
        elif self.dataset_type == 'test':
            self.item_list = self.cold_item_idx[len(self.cold_item_idx) // 2:]
        else:
            self.item_list = self.warm_item_idx
        
        with open(f"{processed_data_path}/{data_path}", 'r') as f:
            lines = f.readlines()
            self.user_pos = {}
            self.user_set = set()
            self.item_id_feature = {}
            self.data_size = 0
            for line in lines:
                record = line.strip().split(" ")
                user_id = int(record[0])
                item_list = record[1:]
                if user_id not in self.user_pos:
                    self.user_pos[user_id] = []
                for item_id in item_list:
                    item_id = int(item_id)
                    self.user_pos[user_id].append(item_id)
                self.user_set.add(user_id)
                self.data_size += len(item_list)
                
            self.num_users = len(self.user_pos) # == len(self.user_set)
            self.num_items = len(self.item_list)
            
        for item_id in self.item_list:
            if item_id not in self.item_id_feature:
                self.item_id_feature[item_id] = {}
                
            for feature_name in self.feature_map:
                self.item_id_feature[item_id][feature_name] = self.feature_map[feature_name]['feature'][item_id]
        
        # self.build_neg_items(shuffle=True)
        
    def build_neg_items(self, shuffle=False):
        self.user_neg = {}
        for user_id in self.get_all_users():
            neg_items = self.get_user_neg_items(user_id=user_id, shuffle=shuffle)
            self.user_neg[user_id] = neg_items
                
    def get_all_items(self):
        # includes train items, test items and valid items
        return list(np.arange(self.dataset_config.get("all_num_items")))
    
    def get_all_users(self):
        # includes train users, test users and valid users
        return list(np.arange(self.dataset_config.get("all_num_users")))

    def get_user_pos_items(self, user_id):
        return self.user_pos[user_id]
    
    def get_user_neg_items(self, user_id, shuffle=False):
        if shuffle:
            return set(self.get_all_items()) - set(self.get_user_pos_items(user_id=user_id))

        neg_items = [item_id for item_id in self.get_all_items() if item_id not in self.get_user_pos_items(user_id=user_id)]
        return neg_items

    def sample_neg_item(self, pos_items, user_id, k=None):
        """
        sample k negative items uniformly for specific user
        """
        if k is None:
            k = self.neg_k
            
        neg_items = []
        if len(pos_items) == 0:
            return neg_items
        if self.m_item - len(pos_items) <= k:
            return self.get_user_neg_items(user_id=user_id)
        
        while True:
            if k <= len(neg_items):
                break
            
            neg_item_id = np.random.randint(0, self.m_item)
            if neg_item_id not in pos_items and neg_item_id not in neg_items:
                neg_items.append(neg_item_id)
                
        return neg_items

    def sample(self, user_id):
        pos_items = self.user_pos[user_id]
        # neg_items = self.user_neg[user_id]
        
        # uniformly sample
        pos_item_id = np.random.randint(len(pos_items))
        pos_item_feature = {pos_item_id: self.item_id_feature[pos_item_id]}
        # k = min(self.neg_k, len(neg_items))
        # sampled_ids = np.random.choice(neg_items, size=k, replace=False)
        sampled_ids = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
        neg_items_feature = {
            neg_id: self.item_id_feature[neg_id]
            for neg_id in sampled_ids
        }
        return (user_id, pos_item_feature, neg_items_feature)
    
    def build_bpr_samples(self, strategy=None):
        """
        build training samples of contrastive learning, eg. (user_id, pos_item_id, k_neg_items)
        """
        if not strategy:
            strategy = self.sample_strategy
        self.bpr_samples = []
        unique_users = self.get_all_users()
        data_size = getattr(self, "data_size", getattr(self, "train_data_size", 0))
            
        if strategy == 'full':
            for user_id in unique_users:
                pos_items = self.user_pos[user_id]
                for pos_item_id in pos_items:
                    k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                    if len(k_neg_items) == 1:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items[0])
                        )
                    else:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items)
                        )
                
        elif strategy == 'probabilistic':
            # per-user fixed-size sampling
            for user_id in unique_users:
                pos_items = self._allPos[user_id]
                for _ in pos_items:
                    pos_item_id = pos_items[np.random.randint(len(pos_items))]
                    k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                    if len(k_neg_items) == 1:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items[0])
                        )
                    else:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items)
                        )
                    
        elif strategy == 'original':
            users = np.random.randint(0, self.n_users, data_size)
            for user_id in users:
                pos_items = self._allPos[user_id]
                pos_item_id = pos_items[np.random.randint(len(pos_items))]
                k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                if len(k_neg_items) == 1:
                    self.bpr_samples.append(
                        (user_id, pos_item_id, k_neg_items[0])
                    )
                else:
                    self.bpr_samples.append(
                        (user_id, pos_item_id, k_neg_items)
                    )
        else:
            raise ValueError(f"Unsupported bpr sample strategy: {strategy}")

    def get_items_feature(self, item_ids):
        item_features = [
            self.item_id_feature[item_id]
            for item_id in item_ids
        ]
        return item_features
    
    def load_user_item_embedding(self):
        pass

    def __getitem__(self, index):
        if self.task == 'cf':
            # result tuple: (user_id, pos_item_id_and_side_info:dict, neg_item_id_and_side_info:dict)
            return self.bpr_samples[index]
        elif self.task == 'cold-item-start':
            # result tuple: (warm_item_id during training or cold_item_id during validation and testing, side_info)
            return (self.item_list[index], self.item_id_feature[index])
    
    def __len__(self):
        if self.task == 'cf':
            return self.data_size
        elif self.task == 'cold-item-start':
            return len(self.item_list)
        else:
            raise Exception(f"'task' param can only be one of ['cf', 'cold-item-start'], not support '{self.task}'")
    

class MultiModalDatasetV2(MultiModalDataset):
    def __init__(self, task='cf', dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
    def load_data(self):
        processed_data_path = self.dataset_config.get("processed_data_path", "./data/baby")
        cold_item_idx_path = self.dataset_config.get("cold_item_idx_file", "cold_item_idx.npy")
        dataset_data_files = [self.dataset_config.get("train_data_file", "train.txt"),
                             self.dataset_config.get("valid_data_file", "val.txt"),
                             self.dataset_config.get("test_data_file", "test.txt")]
            
        self.feature_map = {}
        self.feature_cols = []
        for feature in self.dataset_config.get("side_info"):
            item_feature = np.load(f"{processed_data_path}/{feature['file']}")    
            self.feature_map[feature['name']] = {
                "feature": torch.from_numpy(item_feature),
                "type": feature['type'],
                "samples": item_feature.shape[0],
                "dim": item_feature.shape[1]
            }
            self.feature_cols.append(feature['name'])
        
        self.cold_item_idx = np.load(f"{processed_data_path}/{cold_item_idx_path}")
        self.warm_item_idx = np.setdiff1d(np.array(self.get_all_items()), self.cold_item_idx)
        self.valid_item_list = self.cold_item_idx[:len(self.cold_item_idx) // 2]
        self.test_item_list = self.cold_item_idx[len(self.cold_item_idx) // 2:]
        self.train_item_list = self.warm_item_idx
        
        # load training data
        with open(f"{processed_data_path}/{dataset_data_files[0]}", 'r') as f:
            lines = f.readlines()
            self.train_user_pos = {}
            self.train_user_list = []
            self.train_data_size = 0
            for line in lines:
                record = line.strip().split(" ")
                user_id = int(record[0])
                item_list = record[1:]
                if user_id not in self.train_user_pos:
                    self.train_user_pos[user_id] = []
                for item_id in item_list:
                    item_id = int(item_id)
                    self.train_user_pos[user_id].append(item_id)
                self.train_user_list.append(user_id)
                self.train_data_size += len(item_list)
                
            self.train_num_users = len(self.train_user_pos) # == len(self.train_user_list)
        
        # load validation data
        with open(f"{processed_data_path}/{dataset_data_files[1]}", 'r') as f:
            lines = f.readlines()
            self.valid_user_pos = {}
            self.valid_user_list = []
            self.valid_data_size = 0
            for line in lines:
                record = line.strip().split(" ")
                user_id = int(record[0])
                item_list = record[1:]
                if user_id not in self.user_pos:
                    self.user_pos[user_id] = []
                for item_id in item_list:
                    item_id = int(item_id)
                    self.user_pos[user_id].append(item_id)
                self.valid_user_list.append(user_id)
                self.valid_data_size += len(item_list)
                
            self.valid_num_users = len(self.valid_user_pos) # == len(self.valid_user_list)
        
        # load testing data
        with open(f"{processed_data_path}/{dataset_data_files[2]}", 'r') as f:
            lines = f.readlines()
            self.test_user_pos = {}
            self.test_user_list = []
            self.test_data_size = 0
            for line in lines:
                record = line.strip().split(" ")
                user_id = int(record[0])
                item_list = record[1:]
                if user_id not in self.test_user_pos:
                    self.test_user_pos[user_id] = []
                for item_id in item_list:
                    item_id = int(item_id)
                    self.test_user_pos[user_id].append(item_id)
                self.test_user_list.append(user_id)
                self.test_data_size += len(item_list)
                
            self.test_num_users = len(self.test_user_pos) # == len(self.test_user_list)    
        
        self.item_id_feature = {}
        self.item_list = self.get_all_items()
        for item_id in self.item_list:
            if item_id not in self.item_id_feature:
                self.item_id_feature[item_id] = {}
                
            for feature_name in self.feature_map:
                self.item_id_feature[item_id][feature_name] = self.feature_map[feature_name]['feature'][item_id]

    def switch2test(self):
        # train -> test
        self.dataset_type = "test"
    
    def switch2valid(self):
        # train -> valid
        self.dataset_type = "valid"
    
    def __getitem__(self, index):
        if self.task == 'cf':
            # result tuple: (user_id, pos_item_id_and_side_info:dict, neg_item_id_and_side_info:dict)
            if self.dataset_type == 'train':
                return self.bpr_samples[index]
            elif self.dataset_type == 'valid':
                assert len(self.valid_user_pos) == len(self.valid_user_list), "The number of valid users is ambiguous"
                user_id = self.valid_user_list[index]
                # (valid_user_id, train_user_pos, valid_user_pos)
                return (user_id, self.train_user_pos[user_id], self.valid_user_pos[user_id])
            elif self.dataset_type == 'test':
                assert len(self.test_user_pos) == len(self.test_user_list), "The number of test users is ambiguous"
                user_id = self.test_user_list[index]
                # (test_user_id, train_user_pos, test_user_pos)
                return (user_id, self.train_user_pos[user_id], self.test_user_pos[user_id])
        elif self.task == 'cold-item-start':
            # result tuple: (warm_item_id during training or cold_item_id during validation and testing, side_info)
            return (self.item_list[index], self.item_id_feature[index])
    
    def __len__(self):
        if self.task == 'cf':
            if self.dataset_type == 'train':
                return self.train_data_size
            elif self.dataset_type == 'valid':
                return len(self.valid_user_list)
            elif self.dataset_type == 'test':
                return len(self.test_user_list)
        elif self.task == 'cold-item-start':
            if self.dataset_type == 'train':
                return len(self.warm_item_idx)
            elif self.dataset_type == 'valid':
                return len(self.valid_item_list)
            elif self.dataset_type == 'test':
                return len(self.test_item_list)
        else:
            raise Exception(f"MultiModalDatasetV2 class 'task' param can only be one of ['cf', 'cold-item-start'], not support '{self.task}'")


class SingleModalDataset(BaseDataset):
    """
    SingleModalDataset is designed for collaborative filtering tasks using tabular data, not graph data.
    """
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

        self.neg_k = self.dataset_config.get("neg_k", 1)
        self.all_num_users = self.dataset_config.get("all_num_users")
        self.all_num_items = self.dataset_config.get("all_num_items")
        self.sample_strategy = self.dataset_config.get("sample_strategy", "original")
        self.load_data()

    def load_data(self):
        processed_data_path = self.dataset_config.get("processed_data_path", "./data/baby")
        if self.dataset_type == 'train':
            data_path = self.dataset_config.get("train_data_file", "train.txt")
        elif self.dataset_type == 'valid':
            data_path = self.dataset_config.get("valid_data_file", "val.txt")
        elif self.dataset_type == 'test':
            data_path = self.dataset_config.get("test_data_file", "test.txt")
        else:
            raise Exception("dataset_type must be one of ['train', 'test', 'valid']")
        
        with open(f"{processed_data_path}/{data_path}", 'r') as f:
            lines = f.readlines()
            self.user_pos = {}
            self.user_set = set()
            self.item_set = set()
            self.item_id_feature = {}
            self.data_size = 0
            for line in lines:
                record = line.strip().split(" ")
                user_id = int(record[0])
                item_list = record[1:]
                if user_id not in self.user_pos:
                    self.user_pos[user_id] = []
                for item_id in item_list:
                    item_id = int(item_id)
                    self.user_pos[user_id].append(item_id)
                    self.item_set.add(item_id)
                self.user_set.add(user_id)
                self.data_size += len(item_list)
                
            self.num_users = len(self.user_pos) # == len(self.user_set)
            self.num_items = len(self.item_set)
        
        # self.build_neg_items(shuffle=True)
        
    def build_neg_items(self, shuffle=False):
        self.user_neg = {}
        for user_id in self.get_all_users():
            neg_items = self.get_user_neg_items(user_id=user_id, shuffle=shuffle)
            self.user_neg[user_id] = neg_items
                
    def get_all_items(self):
        # includes train items, test items and valid items
        return list(np.arange(self.all_num_items))
    
    def get_all_users(self):
        # includes train users, test users and valid users
        return list(np.arange(self.all_num_users))

    def get_sorted_item_list(self):
        # radix sort
        temp_item_list = [0] * self.num_items
        for item_id in self.item_set:
            temp_item_list[item_id] = 1
        
        self.item_list = []
        for i in range(self.num_items):
            if self.temp_item_list[i] == 1:
                self.item_list.append(i)
                
        del temp_item_list
        return self.item_list

    def get_user_pos_items(self, user_id):
        return self.user_pos[user_id]
    
    def get_user_neg_items(self, user_id, shuffle=False):
        if shuffle:
            return set(self.get_all_items()) - set(self.get_user_pos_items(user_id=user_id))

        neg_items = [item_id for item_id in self.get_all_items() if item_id not in self.get_user_pos_items(user_id=user_id)]
        return neg_items

    def sample_neg_item(self, pos_items, user_id, k=None):
        """
        sample k negative items uniformly for specific user
        """
        if k is None:
            k = self.neg_k
            
        neg_items = []
        if len(pos_items) == 0:
            return neg_items
        if self.m_item - len(pos_items) <= k:
            return self.get_user_neg_items(user_id=user_id)
        
        while True:
            if k <= len(neg_items):
                break
            
            neg_item_id = np.random.randint(0, self.m_item)
            if neg_item_id not in pos_items and neg_item_id not in neg_items:
                neg_items.append(neg_item_id)
                
        return neg_items

    def sample(self, user_id):
        pos_items = self.user_pos[user_id]
        # neg_items = self.user_neg[user_id]
        
        # uniformly sample
        pos_item_id = np.random.randint(len(pos_items))
        # k = min(self.neg_k, len(neg_items))
        # neg_items_ = np.random.choice(neg_items, size=k, replace=False).tolist()
        neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
        
        return (user_id, pos_item_id, neg_items)
    
    def build_bpr_samples(self, strategy=None):
        """
        build training samples of contrastive learning, eg. (user_id, pos_item_id, k_neg_items)
        """
        if not strategy:
            strategy = self.sample_strategy
        self.bpr_samples = []
        unique_users = self.get_all_users()
        data_size = self.data_size
            
        if strategy == 'full':
            for user_id in unique_users:
                pos_items = self.user_pos[user_id]
                for pos_item_id in pos_items:
                    k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                    if len(k_neg_items) == 1:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items[0])
                        )
                    else:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items)
                        )
                
        elif strategy == 'probabilistic':
            # per-user fixed-size sampling
            for user_id in unique_users:
                pos_items = self._allPos[user_id]
                for _ in pos_items:
                    pos_item_id = pos_items[np.random.randint(len(pos_items))]
                    k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                    if len(k_neg_items) == 1:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items[0])
                        )
                    else:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items)
                        )
                    
        elif strategy == 'original':
            users = np.random.randint(0, self.n_users, data_size)
            for user_id in users:
                pos_items = self._allPos[user_id]
                pos_item_id = pos_items[np.random.randint(len(pos_items))]
                k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                if len(k_neg_items) == 1:
                    self.bpr_samples.append(
                        (user_id, pos_item_id, k_neg_items[0])
                    )
                else:
                    self.bpr_samples.append(
                        (user_id, pos_item_id, k_neg_items)
                    )
        else:
            raise ValueError(f"Unsupported bpr sample strategy: {strategy}")

    def __getitem__(self, index):
        # result tuple: (user_id, pos_item_id, neg_item_id)
        return self.bpr_samples[index]

    def __len__(self):
        return self.data_size
    
    
# from https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/dataloader.py
class GraphDataset(BaseDataset):
    """
    Dataset type for pytorch \n
    Incldue graph information
    gowalla dataset
    """

    def __init__(self, task="cf", dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        config = self.dataset_config
        self.neg_k = self.dataset_config.get("neg_k", 1)
        path = self.dataset_config.get("processed_data_path")  # e.g. "./data/gowalla"
        # train or test
        self.log(f'loading [{path}]')
        self.split = config['A_split']
        self.folds = config['A_n_fold']
        self.mode_dict = {'train': 0, "test": 1}
        self.mode = self.mode_dict[dataset_type]
        self.n_user = 0
        self.m_item = 0
        train_file = path + f'/{self.dataset_config.get("train_data_file", "train.txt")}'
        test_file = path + f'/{self.dataset_config.get("test_data_file", "test.txt")}'
        self.path = path
        trainUniqueUsers, trainItem, trainUser = [], [], []
        testUniqueUsers, testItem, testUser = [], [], []
        self.traindataSize = 0
        self.testDataSize = 0

        with open(train_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n').split(' ')
                    items = [int(i) for i in l[1:]]
                    uid = int(l[0])
                    trainUniqueUsers.append(uid)
                    trainUser.extend([uid] * len(items))
                    trainItem.extend(items)
                    self.m_item = max(self.m_item, max(items))
                    self.n_user = max(self.n_user, uid)
                    self.traindataSize += len(items)
        self.trainUniqueUsers = np.array(trainUniqueUsers)
        self.trainUser = np.array(trainUser)
        self.trainItem = np.array(trainItem)

        with open(test_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n').split(' ')
                    items = [int(i) for i in l[1:]]
                    uid = int(l[0])
                    testUniqueUsers.append(uid)
                    testUser.extend([uid] * len(items))
                    testItem.extend(items)
                    self.m_item = max(self.m_item, max(items))
                    self.n_user = max(self.n_user, uid)
                    self.testDataSize += len(items)
        self.m_item += 1
        self.n_user += 1
        self.testUniqueUsers = np.array(testUniqueUsers)
        self.testUser = np.array(testUser)
        self.testItem = np.array(testItem)
        
        self.Graph = None
        self.log(f"{self.trainDataSize} interactions for training")
        self.log(f"{self.testDataSize} interactions for testing")
        self.log(f"{self.dataset_name} Sparsity : {(self.trainDataSize + self.testDataSize) / self.n_users / self.m_items}")

        # (users,items), bipartite graph
        self.UserItemNet = csr_matrix((np.ones(len(self.trainUser)), (self.trainUser, self.trainItem)),
                                      shape=(self.n_user, self.m_item))
        self.users_D = np.array(self.UserItemNet.sum(axis=1)).squeeze()
        self.users_D[self.users_D == 0.] = 1
        self.items_D = np.array(self.UserItemNet.sum(axis=0)).squeeze()
        self.items_D[self.items_D == 0.] = 1.
        # pre-calculate
        self._allPos = self.getUserPosItems(list(range(self.n_user)))
        self._allItems = list(range(self.m_item))
        self.__testDict = self.__build_test()
        # self.build_neg_items()
        self.sample_strategy = self.dataset_config.get("sample_strategy", "original")
        self.log(f"{self.dataset_name} is ready to go")

    @property
    def n_users(self):
        return self.n_user
    
    @property
    def m_items(self):
        return self.m_item
    
    @property
    def trainDataSize(self):
        return self.traindataSize
    
    @property
    def testDict(self):
        return self.__testDict

    @property
    def allPos(self):
        return self._allPos

    def _split_A_hat(self,A):
        A_fold = []
        fold_len = (self.n_users + self.m_items) // self.folds
        for i_fold in range(self.folds):
            start = i_fold*fold_len
            if i_fold == self.folds - 1:
                end = self.n_users + self.m_items
            else:
                end = (i_fold + 1) * fold_len
            A_fold.append(self._convert_sp_mat_to_sp_tensor(A[start:end]).coalesce().to(self.device))
        return A_fold

    def _convert_sp_mat_to_sp_tensor(self, X):
        coo = X.tocoo().astype(np.float32)
        row = torch.Tensor(coo.row).long()
        col = torch.Tensor(coo.col).long()
        index = torch.stack([row, col])
        data = torch.FloatTensor(coo.data)
        return torch.sparse.FloatTensor(index, data, torch.Size(coo.shape))
        
    def getSparseGraph(self):
        self.log("loading adjacency matrix")
        if self.Graph is None:
            try:
                pre_adj_mat = sp.load_npz(self.path + '/s_pre_adj_mat.npz')
                self.log("successfully loaded...")
                norm_adj = pre_adj_mat
            except :
                self.log("generating adjacency matrix")
                s = time.time()
                adj_mat = sp.dok_matrix((self.n_users + self.m_items, self.n_users + self.m_items), dtype=np.float32)
                adj_mat = adj_mat.tolil()
                R = self.UserItemNet.tolil()
                adj_mat[:self.n_users, self.n_users:] = R
                adj_mat[self.n_users:, :self.n_users] = R.T
                adj_mat = adj_mat.todok()
                # adj_mat = adj_mat + sp.eye(adj_mat.shape[0])
                
                rowsum = np.array(adj_mat.sum(axis=1))
                d_inv = np.power(rowsum, -0.5).flatten()
                d_inv[np.isinf(d_inv)] = 0.
                d_mat = sp.diags(d_inv)
                
                norm_adj = d_mat.dot(adj_mat)
                norm_adj = norm_adj.dot(d_mat)
                norm_adj = norm_adj.tocsr()
                end = time.time()
                self.log(f"costing {end-s}s, saved norm_mat...")
                sp.save_npz(self.path + '/s_pre_adj_mat.npz', norm_adj)

            if self.split == True:
                self.Graph = self._split_A_hat(norm_adj)
                self.log("done split matrix")
            else:
                self.Graph = self._convert_sp_mat_to_sp_tensor(norm_adj)
                self.Graph = self.Graph.coalesce().to(self.device)
                self.log("don't split the matrix")
        return self.Graph

    def __build_test(self):
        """
        return:
            dict: {user: [items]}
        """
        test_data = {}
        for i, item in enumerate(self.testItem):
            user = self.testUser[i]
            if test_data.get(user):
                test_data[user].append(item)
            else:
                test_data[user] = [item]
        return test_data

    def getUserItemFeedback(self, users, items):
        """
        users:
            shape [-1]
        items:
            shape [-1]
        return:
            feedback [-1]
        """
        # print(self.UserItemNet[users, items])
        return np.array(self.UserItemNet[users, items]).astype('uint8').reshape((-1,))

    def getUserPosItems(self, users):
        posItems = []
        for user in users:
            posItems.append(self.UserItemNet[user].nonzero()[1])
        return posItems
    
    def get_user_neg_items(self, user_id, shuffle=False):
        if shuffle:
            return set(list(range(self.m_item))) - set(self.getUserPosItems(users=[user_id])[0])

        neg_items = [item_id for item_id in range(self.m_item) if item_id not in self.getUserPosItems(users=[user_id])[0]]
        return neg_items
    
    def build_neg_items(self, shuffle=False):
        self.log("start build negative items for all users")
        self.allNeg = []
        allItems    = set(range(self.m_items))
        for i in range(self.n_users):
            pos = set(self._allPos[i])
            neg = allItems - pos
            self.allNeg.append(np.array(list(neg)))

    def getUserNegItems(self, users):
        negItems = []
        for user in users:
            negItems.append(self.allNeg[user])
        return negItems
    
    def sample_neg_item(self, pos_items, user_id, k=None):
        """
        sample k negative items uniformly for specific user
        """
        if k is None:
            k = self.neg_k
            
        neg_items = []
        if len(pos_items) == 0:
            return neg_items
        if self.m_item - len(pos_items) <= k:
            return self.get_user_neg_items(user_id=user_id)
        
        while True:
            if k <= len(neg_items):
                break
            
            neg_item_id = np.random.randint(0, self.m_item)
            if neg_item_id not in pos_items and neg_item_id not in neg_items:
                neg_items.append(neg_item_id)
                
        return neg_items
    
    def sample(self, user_id):
        pos_items = self.getUserPosItems(users=[user_id])[0]
        
        # uniformly sample
        neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
        neg_items = torch.tensor(neg_items)
        pos_item_id = pos_items[np.random.randint(len(pos_items))]
        return (user_id, pos_item_id, neg_items)
    
    def build_bpr_samples(self, strategy=None):
        """
        build training samples of contrastive learning, eg. (user_id, pos_item_id, k_neg_items)
        """
        if not strategy:
            strategy = self.sample_strategy
        self.bpr_samples = []
        unique_users = self.trainUniqueUsers
        data_size = self.trainDataSize
            
        if strategy == 'full':
            for user_id in unique_users:
                pos_items = self._allPos[user_id]
                for pos_item_id in pos_items:
                    k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                    if len(k_neg_items) == 1:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items[0])
                        )
                    else:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items)
                        )
                
        elif strategy == 'probabilistic':
            # per-user fixed-size sampling
            for user_id in unique_users:
                pos_items = self._allPos[user_id]
                for _ in pos_items:
                    pos_item_id = pos_items[np.random.randint(len(pos_items))]
                    k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                    if len(k_neg_items) == 1:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items[0])
                        )
                    else:
                        self.bpr_samples.append(
                            (user_id, pos_item_id, k_neg_items)
                        )
                    
        elif strategy == 'original':
            users = np.random.randint(0, self.n_users, data_size)
            for user_id in users:
                pos_items = self._allPos[user_id]
                pos_item_id = pos_items[np.random.randint(len(pos_items))]
                k_neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
                if len(k_neg_items) == 1:
                    self.bpr_samples.append(
                        (user_id, pos_item_id, k_neg_items[0])
                    )
                else:
                    self.bpr_samples.append(
                        (user_id, pos_item_id, k_neg_items)
                    )
        else:
            raise ValueError(f"Unsupported bpr sample strategy: {strategy}")
    
    def __getitem__(self, index):
        if self.mode == 0:
            assert len(self.bpr_samples) == self.trainDataSize, "The number of samples is not equal to train data size"
            # return user_id and the positive and negative items of the user
            return self.bpr_samples[index]
        else:
            assert len(self.testDict) == len(self.testUniqueUsers), "The number of test users is ambiguous"
            user_id = self.testUniqueUsers[index]
            # (test_user_id, train_user_pos, test_user_pos)
            return (user_id, self._allPos[user_id], self.testDict[user_id])
            
    def switch2test(self):
        """
        change dataset mode to offer test data to dataloader
        """
        self.mode = self.mode_dict['test']
        
    def switch2train(self):
        """
        change dataset mode to offer train data to dataloader
        """
        self.mode = self.mode_dict['train']
    
    def __len__(self):
        if self.mode == 0:
            return self.trainDataSize
        else:
            return len(self.testUniqueUsers)

# from https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/dataloader.py
class GraphDatasetV2(BaseDataset):
    """
    Dataset type for pytorch \n
    Incldue graph information
    LastFM dataset
    """
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        path = self.dataset_config.get("processed_data_path", "./data/lastfm")
        # train or test
        self.log("loading [last fm]")
        self.mode_dict = {'train':0, "test":1}
        self.mode    = self.mode_dict['train']
        # self.n_users = 1892
        # self.m_items = 4489
        trainData = pd.read_table(join(path, 'data1.txt'), header=None)
        # print(trainData.head())
        testData  = pd.read_table(join(path, 'test1.txt'), header=None)
        # print(testData.head())
        trustNet  = pd.read_table(join(path, 'trustnetwork.txt'), header=None).to_numpy()
        # print(trustNet[:5])
        trustNet -= 1
        trainData-= 1
        testData -= 1
        self.trustNet  = trustNet
        self.trainData = trainData
        self.testData  = testData
        self.trainUser = np.array(trainData[:][0])
        self.trainUniqueUsers = np.unique(self.trainUser)
        self.trainItem = np.array(trainData[:][1])
        # self.trainDataSize = len(self.trainUser)
        self.testUser  = np.array(testData[:][0])
        self.testUniqueUsers = np.unique(self.testUser)
        self.testItem  = np.array(testData[:][1])
        self.Graph = None
        print(f"LastFm Sparsity : {(len(self.trainUser) + len(self.testUser))/self.n_users/self.m_items}")
        
        # (users,users)
        self.socialNet    = csr_matrix((np.ones(len(trustNet)), (trustNet[:,0], trustNet[:,1]) ), shape=(self.n_users,self.n_users))
        # (users,items), bipartite graph
        self.UserItemNet  = csr_matrix((np.ones(len(self.trainUser)), (self.trainUser, self.trainItem) ), shape=(self.n_users,self.m_items)) 
        
        # pre-calculate
        self._allPos = self.getUserPosItems(list(range(self.n_users)))
        self.allNeg = []
        allItems    = set(range(self.m_items))
        for i in range(self.n_users):
            pos = set(self._allPos[i])
            neg = allItems - pos
            self.allNeg.append(np.array(list(neg)))
        self.__testDict = self.__build_test()

    @property
    def n_users(self):
        return 1892
    
    @property
    def m_items(self):
        return 4489
    
    @property
    def trainDataSize(self):
        return len(self.trainUser)
    
    @property
    def testDict(self):
        return self.__testDict

    @property
    def allPos(self):
        return self._allPos

    def getSparseGraph(self):
        if self.Graph is None:
            user_dim = torch.LongTensor(self.trainUser)
            item_dim = torch.LongTensor(self.trainItem)
            
            first_sub = torch.stack([user_dim, item_dim + self.n_users])
            second_sub = torch.stack([item_dim+self.n_users, user_dim])
            index = torch.cat([first_sub, second_sub], dim=1)
            data = torch.ones(index.size(-1)).int()
            self.Graph = torch.sparse.IntTensor(index, data, torch.Size([self.n_users+self.m_items, self.n_users+self.m_items]))
            dense = self.Graph.to_dense()
            D = torch.sum(dense, dim=1).float()
            D[D==0.] = 1.
            D_sqrt = torch.sqrt(D).unsqueeze(dim=0)
            dense = dense/D_sqrt
            dense = dense/D_sqrt.t()
            index = dense.nonzero()
            data  = dense[dense >= 1e-9]
            assert len(index) == len(data)
            self.Graph = torch.sparse.FloatTensor(index.t(), data, torch.Size([self.n_users+self.m_items, self.n_users+self.m_items]))
            self.Graph = self.Graph.coalesce().to(self.device)
        return self.Graph

    def __build_test(self):
        """
        return:
            dict: {user: [items]}
        """
        test_data = {}
        for i, item in enumerate(self.testItem):
            user = self.testUser[i]
            if test_data.get(user):
                test_data[user].append(item)
            else:
                test_data[user] = [item]
        return test_data
    
    def getUserItemFeedback(self, users, items):
        """
        users:
            shape [-1]
        items:
            shape [-1]
        return:
            feedback [-1]
        """
        # print(self.UserItemNet[users, items])
        return np.array(self.UserItemNet[users, items]).astype('uint8').reshape((-1, ))
    
    def getUserPosItems(self, users):
        posItems = []
        for user in users:
            posItems.append(self.UserItemNet[user].nonzero()[1])
        return posItems
    
    def getUserNegItems(self, users):
        negItems = []
        for user in users:
            negItems.append(self.allNeg[user])
        return negItems
            
    def sample(self, user_id):
        pos_items = self.getUserPosItems(users=[user_id])[0]
        neg_items = self.getUserNegItems(users=[user_id])[0]
        
        # uniformly sample
        pos_item_id = np.random.randint(len(pos_items))
        k = min(self.neg_k, len(neg_items))
        neg_items_ = np.random.choice(neg_items, size=k, replace=False).tolist()
        
        return (user_id, pos_item_id, neg_items_)
    
    def __getitem__(self, index):
        user = self.trainUniqueUsers[index]
        # return user_id and the positive items of the user
        return self.sample(user_id=user)
    
    def switch2test(self):
        """
        change dataset mode to offer test data to dataloader
        """
        self.mode = self.mode_dict['test']
    
    def __len__(self):
        return len(self.trainUniqueUsers)

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import scipy.sparse as sp
from os.path import join
import time
import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate

from utils.logger import Logger
from utils.dataset import build_feature_map, read_rec_data


class BaseDataset(Dataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__()
        
        self.task = kwargs['task']
        self.dataset_type = dataset_type
        self.dataset_config = kwargs
        self.enable_valid = self.dataset_config.get("valid_dataset", False)
        self.dataset_name = self.dataset_config.get("dataset_name", "")
        self.device = self.dataset_config.get("device", "cuda")

    def __getitem__(self, index):
        raise NotImplementedError("Subclasses should implement this method.")

    def __len__(self):
        raise NotImplementedError("Subclasses should implement this method.")

    def get_dataset_type(self):
        return self.dataset_type
    
    def log(self, message, save_to_file=False):
        Logger().log(f"[{self.dataset_name} {self.dataset_type} dataset] : {message}")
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
    
    
class ColdStartItemCollator(BaseCollator):
    def __init__(self, dataset_type):
        super().__init__()
        
        self.dataset_type = dataset_type

    def __call__(self, batch):
        if self.dataset_type == 'test' or self.dataset_type == 'valid':
            user_ids = []
            all_test_pos = []
            
            for user_id, test_pos in batch:
                user_ids.append(user_id)
                all_test_pos.append(test_pos)
            
            return user_ids, all_test_pos
        else:
            return default_collate(batch)
        

class ColdStartItemEndToEndCollator(BaseCollator):
    def __init__(self, dataset_type):
        super().__init__()
        
        self.dataset_type = dataset_type

    def __call__(self, batch):
        if self.dataset_type == 'test' or self.dataset_type == 'valid':
            user_ids = []
            all_pos = []
            all_neg = []  # also can be `test_pos`
            
            for user_id, pos_list, neg_list in batch:
                user_ids.append(user_id)
                all_pos.append(pos_list)
                all_neg.append(neg_list)
            
            return user_ids, all_pos, all_neg
        else:
            return default_collate(batch)
        
        
class RLCollator(BaseCollator):
    def __init__(self, dataset_type='train'):
        super().__init__()
        
        self.dataset_type = dataset_type

    def __call__(self, batch):
        if self.dataset_type == 'test' or self.dataset_type == 'valid':
            user_ids = []
            all_pos = []
            all_neg = []  # also can be `test_pos`
            
            for user_id, pos_list, neg_list in batch:
                user_ids.append(user_id)
                all_pos.append(pos_list)
                all_neg.append(neg_list)
            
            return user_ids, all_pos, all_neg
        else:
            # train stage
            items = []
            user_lists = []
            item_contents = torch.tensor([])
            
            for item_id, user_list, item_content in batch:
                items.append(item_id)
                user_lists.append(user_list)
                item_contents = torch.cat((item_contents, item_content.clone().detach().unsqueeze(0)), dim=0)
            
            return items, user_lists, item_contents
        

class SelfContrastCollator(BaseCollator):
    def __init__(self, dataset_type='train'):
        super().__init__()
        
        self.dataset_type = dataset_type

    def __call__(self, batch):
        if self.dataset_type == 'test' or self.dataset_type == 'valid':
            user_ids = []
            all_pos = []
            all_neg = []  # also can be `test_pos`
            
            for user_id, pos_list, neg_list in batch:
                user_ids.append(user_id)
                all_pos.append(pos_list)
                all_neg.append(neg_list)
            
            return user_ids, all_pos, all_neg
        
        user_ids = []
        pos_item_ids = []
        sampled_pos_item_ids_list = []
        all_neg = []
        all_neg_users = []
        all_neg_self_items = []
        for user_id, pos_item_id, sampled_pos_item_ids, sampled_neg_item_ids, neg_user, self_neg_items in batch:
            user_ids.append(user_id)
            pos_item_ids.append(pos_item_id)
            sampled_pos_item_ids_list.append(sampled_pos_item_ids)
            all_neg.append(sampled_neg_item_ids)
            all_neg_users.append(neg_user)
            all_neg_self_items.append(self_neg_items)
        
        return user_ids, pos_item_ids, sampled_pos_item_ids_list, all_neg, all_neg_users, all_neg_self_items


class ColdStartItemHistCollator(BaseCollator):
    def __init__(self, dataset_type):
        super().__init__()
        
        self.dataset_type = dataset_type

    def __call__(self, batch):
        user_ids = []
        all_pos = []
        all_neg = []
        if self.dataset_type == 'test' or self.dataset_type == 'valid':
            for user_id, pos_list, neg_list in batch:
                user_ids.append(user_id)
                all_pos.append(pos_list)
                all_neg.append(neg_list)
            
            return user_ids, all_pos, all_neg
        else:
            all_item_hist = []
            for user_id, pos_list, neg_list, item_hist in batch:
                user_ids.append(user_id)
                all_pos.append(pos_list)
                all_neg.append(neg_list)
                all_item_hist.append(item_hist)
            
            return user_ids, all_pos, all_neg, all_item_hist


class BaseDataLoader(DataLoader):
    """
    A base data loader class that can be extended for specific datasets.
    """
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or default_collate)
        
        # self.num_samples = len(self.dataset)
        # self.num_batches = int(np.ceil(self.num_samples / self.batch_size))
        self.loader_type = kwargs.get("loader_type", "train")
        self.dataset_config = kwargs

    def __len__(self):
        if self.loader_type == 'train':
            self.dataset.switch2train()
        elif self.loader_type == 'valid':
            self.dataset.switch2valid()
        elif self.loader_type == 'test':
            self.dataset.switch2test()
        else:
            raise ValueError(f"Unsupported loader type: {self.loader_type}")
        self.num_samples = len(self.dataset)
        self.num_batches = int(np.ceil(self.num_samples / self.batch_size))
        return self.num_batches
    
    def log(self, message, save_to_file=False):
        Logger().log(f"[{self.loader_type} dataloader] : {message}")
        if save_to_file:
            Logger().save(message)
            
    def get_dataset_config(self):
        return self.dataset_config


class BPRDataLoader(BaseDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or ContrastiveLearningCollator(), **kwargs)


class ColdItemStartDataLoader(BaseDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        self.loader_type = kwargs.get("loader_type", "train")
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or ColdStartItemCollator(self.loader_type), **kwargs)


class EndToEndDataLoader(BaseDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or ContrastiveLearningCollator(), **kwargs)


class ColdItemStartEndToEndDataLoader(BaseDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        self.loader_type = kwargs.get("loader_type", "train")
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or ColdStartItemEndToEndCollator(self.loader_type), **kwargs)


class RLDataLoader(BaseDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        self.loader_type = kwargs.get("loader_type", "train")
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or RLCollator(self.loader_type), **kwargs)


class SelfContrastDataLoader(BaseDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        self.loader_type = kwargs.get("loader_type", "train")
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or SelfContrastCollator(self.loader_type), **kwargs)


class ItemHistBPRDataLoader(BaseDataLoader):
    def __init__(self, dataset, batch_size=64, shuffle=False,
                 num_workers=1, collate_fn=None, **kwargs):
        self.loader_type = kwargs.get("loader_type", "train")
        super().__init__(dataset=dataset, batch_size=batch_size,
                         shuffle=shuffle, num_workers=num_workers,
                         collate_fn=collate_fn or ColdStartItemHistCollator(self.loader_type), **kwargs)


class TabularDataset(BaseDataset):
    """
    TabularDataset is designed for cold-start item recommendation or multi-modal collaborative filtering with side information.
    """
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

        self.all_num_users = self.dataset_config.get("all_num_users")
        self.all_num_items = self.dataset_config.get("all_num_items")
        self.pos_k = self.dataset_config.get("pos_k", 1)
        self.neg_k = self.dataset_config.get("neg_k", 1)
        self.sample_strategy = self.dataset_config.get("sample_strategy", "original")
        
        # load training/validation/testing data
        self.load_data()
        self.pre_sample = self.dataset_config.get("pre_sample", False)
        if self.pre_sample and self.dataset_type == "train" and self.task != "cold_item_start":
            self.load_pre_sampled_bpr_samples()

    def load_data(self):
        """
        load data from files and build necessary data structures
        """
        preprocessed_data_path = self.dataset_config.get("preprocessed_data_path", "./data/baby")
        dataset_data_files = [self.dataset_config.get("train_data_file", "train.txt"),
                             self.dataset_config.get("test_data_file", "test.txt")]
        if self.enable_valid:
            dataset_data_files.append(self.dataset_config.get("valid_data_file", "val.txt"))
        self.item_list = self.get_all_items()
        self.user_list = self.get_all_users()
        
        # load training data
        _, _, self.train_user_pos, _, self.train_data_size, self.train_user_list, self.train_item_hist = \
            read_rec_data(data_path=f"{preprocessed_data_path}/{dataset_data_files[0]}", build_dataset=True)
        self.train_num_users = len(self.train_user_pos) # == len(self.train_user_list)
        
        # load validation data
        if self.enable_valid:
            _, _, self.valid_user_pos, _, self.valid_data_size, self.valid_user_list, self.valid_item_hist = \
                read_rec_data(data_path=f"{preprocessed_data_path}/{dataset_data_files[2]}", build_dataset=True)
            self.valid_num_users = len(self.valid_user_pos) # == len(self.valid_user_list)
        
        # load testing data
        _, _, self.test_user_pos, _, self.test_data_size, self.test_user_list, self.test_item_hist = \
            read_rec_data(data_path=f"{preprocessed_data_path}/{dataset_data_files[1]}", build_dataset=True)
        self.test_num_users = len(self.test_user_pos) # == len(self.test_user_list)    
        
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
    
    def get_user_pos_items(self, user_id):
        return self.train_user_pos[user_id]
    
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
        if len(pos_items) > 0:
            if self.all_num_items - len(pos_items) <= k:
                return self.get_user_neg_items(user_id=user_id)
            
            while True:
                if k <= len(neg_items):
                    break
                
                neg_item_id = np.random.randint(0, self.all_num_items)
                if neg_item_id not in pos_items and neg_item_id not in neg_items:
                    neg_items.append(neg_item_id)
                    
        return neg_items
    
    def sample(self, user_id):
        pos_items = self.train_user_pos[user_id]
        # neg_items = self.user_neg[user_id]
        
        # uniformly sample
        pos_item_id = np.random.randint(len(pos_items))
        # k = min(self.neg_k, len(neg_items))
        # neg_items_ = np.random.choice(neg_items, size=k, replace=False).tolist()
        neg_items = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
        
        return (user_id, pos_item_id, neg_items)
    
    def build_pre_bpr_samples(self):
        for _, row in tqdm.tqdm(self.user_pos_neg_df.iterrows(), total=len(self.user_pos_neg_df), desc="Building pre-sampled BPR samples"):
            user_id = row['user_id']
            pos_item_id = row['pos_item_id']
            neg_item_ids = row['neg_item_ids']
            # sample
            sampled_neg_item_ids = np.random.choice(neg_item_ids, size=self.neg_k, replace=True).tolist()
            self.bpr_samples.append((user_id, pos_item_id, sampled_neg_item_ids))
    
    def build_bpr_samples(self, strategy=None):
        """
        build training samples of contrastive learning, eg. (user_id, pos_item_id, k_neg_items)
        """
        # if self.dataset_type != 'train':
        #     raise ValueError("BPR samples can only be built for training dataset.")
        
        if not strategy:
            strategy = self.sample_strategy
        self.bpr_samples = []
        
        if self.pre_sample:
            self.build_pre_bpr_samples()
            return
        
        unique_users = self.get_all_users()
        data_size = getattr(self, "data_size", getattr(self, "train_data_size", 0))
        if strategy == 'full':
            for user_id in tqdm.tqdm(unique_users, desc="Building BPR samples"):
                pos_items = self.train_user_pos[user_id]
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
            for user_id in tqdm.tqdm(unique_users, desc="Building BPR samples"):
                pos_items = self.train_user_pos[user_id]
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
            # assert self.train_num_users == self.all_num_users, "The number of users in training set is different from the total number of users"
            users = np.random.randint(0, self.train_num_users, data_size)
            for user_id in tqdm.tqdm(users, desc="Building BPR samples"):
                pos_items = self.train_user_pos[user_id]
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
    
    def load_pre_sampled_bpr_samples(self):
        # if self.dataset_type != 'train':
        #     raise ValueError("Pre-sampled BPR samples can only be loaded for training dataset.")
        if self.pre_sample is False:
            raise ValueError("pre_sample flag is not set to True.")
        
        self.log("loading pre-sampled training data...")
        
        # read user_pos_neg file
        user_pos_neg_file = f"{self.dataset_config.get('preprocessed_data_path', './data/baby')}/user_pos_neg_samples_each_rating.pkl"
        self.user_pos_neg_df = pd.read_pickle(user_pos_neg_file)
        assert len(self.user_pos_neg_df) == self.train_data_size, "The number of pre-sampled BPR samples is not equal to train data size"
        
    def switch2train(self):
        # valid/test -> train
        self.dataset_type = "train"

    def switch2test(self):
        # train -> test
        self.dataset_type = "test"
    
    def switch2valid(self):
        # train -> valid
        self.dataset_type = "valid"

    def __getitem__(self, index):
        if self.dataset_type == "train":
            assert len(self.bpr_samples) == self.train_data_size, "The number of samples is not equal to train data size"
            # return user_id and the positive and negative items of the user
            return self.bpr_samples[index]
        elif self.dataset_type == "valid":
            assert len(self.valid_user_pos) == self.valid_num_users, "The number of test users is ambiguous"
            user_id = self.valid_user_list[index]
            # (test_user_id, train_user_pos, test_user_pos)
            return (user_id, self.train_user_pos[user_id], self.valid_user_pos[user_id])
        else:
            assert len(self.test_user_pos) == self.test_num_users, "The number of test users is ambiguous"
            user_id = self.test_user_list[index]
            # (test_user_id, train_user_pos, test_user_pos)
            return (user_id, self.train_user_pos[user_id], self.test_user_pos[user_id])
    
    def __len__(self):
        if self.dataset_type == "train":
            return self.train_data_size
        elif self.dataset_type == "valid":
            return self.valid_num_users
        else:
            return self.test_num_users


class SelfContrastDataset(TabularDataset):
    def __init__(self, dataset_type='train', **kwargs):
        kwargs['pre_sample'] = True  # always pre-sample for self contrast dataset
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        self.load_pre_sampled_self_contrast_samples()
        
    def load_pre_sampled_self_contrast_samples(self):
        if self.dataset_type != 'train':
            raise ValueError("Pre-sampled self contrast samples can only be loaded for training dataset.")

        # read neg_users file
        neg_users_file = f"{self.dataset_config.get('preprocessed_data_path', './data/baby')}/warm_emb_with_neg_users.csv"
        self.neg_users_df = pd.read_csv(neg_users_file)
        assert len(self.neg_users_df) == self.train_data_size, "The number of pre-sampled negative users is not equal to train data size"
        
        # read item self contrast file
        item_self_contrast_file = f"{self.dataset_config.get('preprocessed_data_path', './data/baby')}/item_self_contrast.pkl"
        self.item_self_contrast_df = pd.read_pickle(item_self_contrast_file)  # the length of rows are equal to the number of train items, processed by warm_emb.csv
        
        # rename df columns
        user_col = self.dataset_config.get("user_col", "user_id")
        item_col = self.dataset_config.get("item_col", "item_id")
        self.neg_users_df = self.neg_users_df.rename(columns={user_col: "user_id", item_col: "item_id"})
    
    def build_pre_bpr_samples(self):
        user_hist = self.user_pos_neg_df.groupby('user_id')['pos_item_id'].apply(list).to_dict()
        for i, row in tqdm.tqdm(self.user_pos_neg_df.iterrows(), total=len(self.user_pos_neg_df), desc="Building pre-sampled BPR samples"):
            user_id = row['user_id']
            pos_item_id = row['pos_item_id']
            neg_item_ids = row['neg_item_ids']
            neg_user_id = self.neg_users_df.iloc[i]['neg_user']
            # assert user_id == self.neg_users_df.iloc[i]['user_id'] and pos_item_id  == self.neg_users_df.iloc[i]['item_id'], "User ID mismatch between user_pos_neg_df and neg_users_df"
            # sample
            pos_items = user_hist[user_id]
            sampled_pos_item_ids = np.random.choice(pos_items, size=self.pos_k, replace=True).tolist()
            sampled_neg_item_ids_list = []
            for _ in range(self.pos_k):
                sampled_neg_item_ids = np.random.choice(neg_item_ids, size=self.neg_k, replace=True).tolist()
                sampled_neg_item_ids_list.append(sampled_neg_item_ids)
            self.bpr_samples.append((user_id, pos_item_id, sampled_pos_item_ids, sampled_neg_item_ids_list, neg_user_id))
    
    
class MultiModalDataset(TabularDataset):
    def __init__(self, dataset_type='train', **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

        # load item side information
        self.load_side_info() 
        
    def load_side_info(self):
        self.feature_map, self.feature_cols, self.all_feature = build_feature_map(self.dataset_config)
        
        # build item_id to side information mapping
        self.item_id_feature = {}
        for item_id in self.item_list:
            if item_id not in self.item_id_feature:
                self.item_id_feature[item_id] = {}     
            for feature_name in self.feature_map:
                self.item_id_feature[item_id][feature_name] = self.feature_map[feature_name]['feature'][item_id]
        
    def get_items_feature_dict(self, item_ids):
        """
        given a list of item ids, return their side information as a list of dicts
        e.g. [{feature_name1: feature_value1, feature_name2: feature_value2, ...}, ...]
        """
        if isinstance(item_ids, int) or isinstance(item_ids, np.integer):
            item_ids = [item_ids]
        items_feature = [
            self.item_id_feature[item_id]
            for item_id in item_ids
        ]
        return items_feature
    
    def get_items_feature_tensor(self, item_ids):
        if isinstance(item_ids, (int, np.integer)):
            item_ids = [item_ids]

        items_feature_list = []

        for item_id in item_ids:
            feat_list = []
            for feature_name in self.feature_cols:
                feat = self.item_id_feature[item_id][feature_name]
                feat_list.append(feat)

            item_feature = torch.cat(feat_list, dim=-1)
            items_feature_list.append(item_feature)

        return torch.stack(items_feature_list, dim=0)
    
    def get_all_items_feature_tensor(self):
        return self.all_feature  # shape: (num_items, side_info_dim)
    
    def sample(self, user_id):
        pos_items = self.user_pos[user_id]
        # neg_items = self.user_neg[user_id]
        
        # uniformly sample
        pos_item_idx = np.random.randint(len(pos_items))
        pos_item_feature = self.get_items_feature_tensor([pos_items[pos_item_idx]])[0]
        # k = min(self.neg_k, len(neg_items))
        # sampled_ids = np.random.choice(neg_items, size=k, replace=False)
        sampled_ids = self.sample_neg_item(pos_items=pos_items, user_id=user_id)
        neg_items_feature = self.get_items_feature_tensor(sampled_ids)
        return (user_id, pos_item_feature, neg_items_feature)


class WarmColdEndToEndDataset(MultiModalDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        self.eval_range = "cold"
        
    def load_data(self):
        preprocessed_data_path = self.dataset_config.get("preprocessed_data_path", "./data/baby")
        warm_item_ids_path     = self.dataset_config.get("warm_item_ids_file", "warm_item_ids.npy")
        cold_item_ids_path     = self.dataset_config.get("cold_item_ids_file", "cold_item_ids.npy")
        train_item_ids_file    = self.dataset_config.get("train_item_ids_file", "train_item_ids.npy")
        train_data_file        = self.dataset_config.get("train_data_file", "train.txt")
        cold_test_data_file    = self.dataset_config.get("cold_test_data_file", "cold_test.txt")
        warm_test_data_file    = self.dataset_config.get("warm_test_data_file", "warm_test.txt")
        overall_test_data_file = self.dataset_config.get("overall_test_data_file", "overall_test.txt")
        
        if self.enable_valid:
            cold_valid_data_file   = self.dataset_config.get("cold_valid_data_file", "cold_val.txt")
            warm_valid_data_file   = self.dataset_config.get("warm_valid_data_file", "warm_val.txt")
            overall_valid_data_file = self.dataset_config.get("overall_valid_data_file", "overall_val.txt")
            
        self.cold_item_list  = np.load(f"{preprocessed_data_path}/{cold_item_ids_path}")
        self.warm_item_list  = np.load(f"{preprocessed_data_path}/{warm_item_ids_path}")  # not equal to train items, i.e. len(train_item_list) >= len(warm_item_list)
        self.train_item_list = np.load(f"{preprocessed_data_path}/{train_item_ids_file}")  # true all warm items
        self.item_list = self.get_all_items()
        self.user_list = self.get_all_users()
        
        # load training data
        _, _, self.train_user_pos, _, self.train_data_size, self.train_user_list, self.train_item_hist = \
            read_rec_data(data_path=f"{preprocessed_data_path}/{train_data_file}", build_dataset=True)
        self.train_item_pad_hist = self.pad_item_hist(self.train_item_hist)
        self.train_num_users = len(self.train_user_pos) # == len(self.train_user_list)
        
        # load validation data
        if self.enable_valid:
            _, _, self.warm_valid_user_pos, _, self.warm_valid_data_size, self.warm_valid_user_list, self.warm_valid_item_hist = \
                read_rec_data(data_path=f"{preprocessed_data_path}/{warm_valid_data_file}", build_dataset=True)
            self.warm_valid_num_users = len(self.warm_valid_user_pos) # == len(self.valid_user_list)

            _, _, self.cold_valid_user_pos, _, self.cold_valid_data_size, self.cold_valid_user_list, self.cold_valid_item_hist = \
                read_rec_data(data_path=f"{preprocessed_data_path}/{cold_valid_data_file}", build_dataset=True)
            self.cold_valid_num_users = len(self.cold_valid_user_pos) # == len(self.valid_user_list)
            
            _, _, self.overall_valid_user_pos, _, self.overall_valid_data_size, self.overall_valid_user_list, self.overall_valid_item_hist = \
                read_rec_data(data_path=f"{preprocessed_data_path}/{overall_valid_data_file}", build_dataset=True)
            self.overall_valid_num_users = len(self.overall_valid_user_pos) # == len(self.valid_user_list)
            
        # load testing data
        _, _, self.cold_test_user_pos, _, self.cold_test_data_size, self.cold_test_user_list, self.cold_test_item_hist = \
            read_rec_data(data_path=f"{preprocessed_data_path}/{cold_test_data_file}", build_dataset=True)
        self.cold_test_num_users = len(self.cold_test_user_pos) # == len(self.test_user_list)
        
        _, _, self.warm_test_user_pos, _, self.warm_test_data_size, self.warm_test_user_list, self.warm_test_item_hist = \
            read_rec_data(data_path=f"{preprocessed_data_path}/{warm_test_data_file}", build_dataset=True)
        self.warm_test_num_users = len(self.warm_test_user_pos) # == len(self.test_user_list)
        
        _, _, self.overall_test_user_pos, _, self.overall_test_data_size, self.overall_test_user_list, self.overall_test_item_hist = \
            read_rec_data(data_path=f"{preprocessed_data_path}/{overall_test_data_file}", build_dataset=True)
        self.overall_test_num_users = len(self.overall_test_user_pos) # == len(self.test_user_list)
    
    def pad_item_hist(self, item_hist):
        max_len = -1
        new_item_hist = {}
        for hist in item_hist.values():
            if len(hist) > max_len:
                max_len = len(hist)
        for user_id in item_hist:
            hist = item_hist[user_id]
            if len(hist) < max_len:
                padded_hist = hist + [-1] * (max_len - len(hist))
                new_item_hist[user_id] = padded_hist
            else:
                new_item_hist[user_id] = hist
        return new_item_hist
    
    def switch_cold_eval(self):
        self.eval_range = "cold"
    
    def switch_warm_eval(self):
        self.eval_range = "warm"
        
    def switch_overall_eval(self):
        self.eval_range = "overall"
        
    def sample_neg_item(self, pos_items, user_id, k=None):
        """
        sample k negative items uniformly for specific user, exclude cold items
        """
        if k is None:
            k = self.neg_k
            
        neg_items = []
        if len(pos_items) > 0:
            if len(self.train_item_list) - len(pos_items) <= k:
                return self.get_user_neg_items(user_id=user_id)
            
            while True:
                if k <= len(neg_items):
                    break
                
                neg_item_id = np.random.randint(0, self.all_num_items)
                if neg_item_id not in pos_items and neg_item_id not in neg_items and neg_item_id not in self.cold_item_list:
                    neg_items.append(neg_item_id)
                    
        return neg_items

    def get_train_sample(self, index):
        assert len(self.bpr_samples) == self.train_data_size, "The number of samples is not equal to train data size"
        # return user_id and the positive and negative items of the user
        return self.bpr_samples[index]
    
    def __getitem__(self, index):
        if self.dataset_type == "train":
            return self.get_train_sample(index)
        elif self.dataset_type == "valid":
            if self.eval_range == "cold":
                assert len(self.cold_valid_user_pos) == self.cold_valid_num_users, "The number of test users is ambiguous"
                user_id = self.cold_valid_user_list[index]
                # (test_user_id, train_user_pos, test_user_pos)
                train_pos = self.train_user_pos.get(user_id, [])  # Use .get() with default empty list
                return (user_id, train_pos, self.cold_valid_user_pos[user_id])
            elif self.eval_range == "warm":
                assert len(self.warm_valid_user_pos) == self.warm_valid_num_users, "The number of test users is ambiguous"
                user_id = self.warm_valid_user_list[index]
                # (test_user_id, train_user_pos, test_user_pos)
                train_pos = self.train_user_pos.get(user_id, [])  # Use .get() with default empty list
                return (user_id, train_pos, self.warm_valid_user_pos[user_id])
            else:
                assert len(self.overall_valid_user_pos) == self.overall_valid_num_users, "The number of test users is ambiguous"
                user_id = self.overall_valid_user_list[index]
                # (test_user_id, train_user_pos, test_user_pos)
                train_pos = self.train_user_pos.get(user_id, [])  # Use .get() with default empty list
                return (user_id, train_pos, self.overall_valid_user_pos[user_id])
        else:
            # test stage
            if self.eval_range == "cold":
                assert len(self.cold_test_user_pos) == self.cold_test_num_users, "The number of test users is ambiguous"
                user_id = self.cold_test_user_list[index]
                # (test_user_id, train_user_pos, test_user_pos)
                train_pos = self.train_user_pos.get(user_id, [])  # Use .get() with default empty list
                return (user_id, train_pos, self.cold_test_user_pos[user_id])
            elif self.eval_range == "warm":
                assert len(self.warm_test_user_pos) == self.warm_test_num_users, "The number of test users is ambiguous"
                user_id = self.warm_test_user_list[index]
                # (test_user_id, train_user_pos, test_user_pos)
                train_pos = self.train_user_pos.get(user_id, [])  # Use .get() with default empty list
                return (user_id, train_pos, self.warm_test_user_pos[user_id])
            else:
                assert len(self.overall_test_user_pos) == self.overall_test_num_users, "The number of test users is ambiguous"
                user_id = self.overall_test_user_list[index]
                # (test_user_id, train_user_pos, test_user_pos)
                train_pos = self.train_user_pos.get(user_id, [])  # Use .get() with default empty list
                return (user_id, train_pos, self.overall_test_user_pos[user_id])
    
    def get_train_data_size(self):
        return self.train_data_size
    
    def __len__(self):
        if self.dataset_type == "train":
            return self.get_train_data_size()
        elif self.dataset_type == "valid":
            if self.eval_range == "cold":
                return self.cold_valid_num_users
            elif self.eval_range == "warm":
                return self.warm_valid_num_users
            else:
                return self.overall_valid_num_users
        else:
            if self.eval_range == "cold":
                return self.cold_test_num_users
            elif self.eval_range == "warm":
                return self.warm_test_num_users
            else:
                return self.overall_test_num_users


class ColdItemStartMultiModalDataset(MultiModalDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
    def load_data(self):
        preprocessed_data_path = self.dataset_config.get("preprocessed_data_path", "./data/baby")
        cold_item_idx_path = self.dataset_config.get("cold_item_ids_file", "cold_item_idx.npy")
        dataset_data_files = [self.dataset_config.get("train_data_file", "train.txt"),
                             self.dataset_config.get("cold_test_data_file", "test.txt")]
        if self.enable_valid:
            dataset_data_files.insert(1, self.dataset_config.get("cold_valid_data_file", "val.txt"))
        
        self.cold_item_list = np.load(f"{preprocessed_data_path}/{cold_item_idx_path}")
        self.warm_item_list = np.setdiff1d(np.array(self.get_all_items()), self.cold_item_list)
        if self.enable_valid:
            self.valid_item_list = self.cold_item_list[:len(self.cold_item_list) // 2]
            self.test_item_list = self.cold_item_list[len(self.cold_item_list) // 2:]
        else:
            self.test_item_list = self.cold_item_list
        self.train_item_list = self.warm_item_list
        self.item_list = self.get_all_items()
        
        # load training data
        _, _, self.train_user_pos, _, self.train_data_size, self.train_user_list, self.train_item_hist = \
            read_rec_data(data_path=f"{preprocessed_data_path}/{dataset_data_files[0]}", build_dataset=True)
        self.train_num_users = len(self.train_user_pos) # == len(self.train_user_list)
        
        # load validation data
        if self.enable_valid:
            _, _, self.valid_user_pos, _, self.valid_data_size, self.valid_user_list, self.valid_item_hist = \
                read_rec_data(data_path=f"{preprocessed_data_path}/{dataset_data_files[1]}", build_dataset=True)
            self.valid_num_users = len(self.valid_user_pos) # == len(self.valid_user_list)
        
        # load testing data
        _, _, self.test_user_pos, _, self.test_data_size, self.test_user_list, self.test_item_hist = \
            read_rec_data(data_path=f"{preprocessed_data_path}/{dataset_data_files[2]}", build_dataset=True)
        self.test_num_users = len(self.test_user_pos) # == len(self.test_user_list)   
    
    def get_warm_items_feature_tensor(self):
        return self.get_items_feature_tensor(self.warm_item_list)
    
    def get_cold_items_feature_tensor(self):
        return self.get_items_feature_tensor(self.cold_item_list)
    
    def sample_neg_item(self, pos_items, user_id, k=None):
        """
        sample k negative items uniformly for specific user, exclude cold items
        """
        if k is None:
            k = self.neg_k
            
        neg_items = []
        if len(pos_items) > 0:
            if len(self.warm_item_list) - len(pos_items) <= k:
                return self.get_user_neg_items(user_id=user_id)
            
            while True:
                if k <= len(neg_items):
                    break
                
                neg_item_id = np.random.randint(0, self.all_num_items)
                if neg_item_id not in pos_items and neg_item_id not in neg_items and neg_item_id not in self.cold_item_list:
                    neg_items.append(neg_item_id)
                    
        return neg_items
    
    def __getitem__(self, index):
        if self.dataset_type == 'train':
            # result tuple: (warm_item_id, side_info)
            warm_item_id = self.warm_item_list[index]
            side_info = self.get_items_feature_tensor(warm_item_id)[0]
            return (warm_item_id, side_info)
        elif self.dataset_type == 'valid':
            user_id = self.valid_user_list[index]
            return (user_id, self.valid_user_pos[user_id])
        else:
            # test stage
            user_id = self.test_user_list[index]
            return (user_id, self.test_user_pos[user_id])

    def __len__(self):
        if self.dataset_type == 'train':
            return len(self.warm_item_list)
        elif self.dataset_type == 'valid':
            return self.valid_num_users
        elif self.dataset_type == 'test':
            return self.test_num_users


class ColdItemStartBPRDataset(ColdItemStartMultiModalDataset):
    # not Backbone model and eval noly in cold items
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
    def get_train_sample(self, index):
        assert len(self.bpr_samples) == self.train_data_size, "The number of samples is not equal to train data size"
        # return user_id and the positive and negative items of the user
        return self.bpr_samples[index]

    def __getitem__(self, index):
        # result tuple: (user_id, pos_item_id, neg_item_id)
        if self.dataset_type == 'train':
            return self.get_train_sample(index)
        elif self.dataset_type == 'valid':
            assert len(self.valid_user_pos) == len(self.valid_user_list), "The number of valid users is ambiguous"
            user_id = self.valid_user_list[index]
            # (valid_user_id, train_user_pos, valid_user_pos)
            return (user_id, self.train_user_pos[user_id], self.valid_user_pos[user_id])
        else:
            assert len(self.test_user_pos) == len(self.test_user_list), "The number of test users is ambiguous"
            user_id = self.test_user_list[index]
            # (test_user_id, train_user_pos, test_user_pos)
            return (user_id, self.train_user_pos[user_id], self.test_user_pos[user_id])

    def __len__(self):
        if self.dataset_type == 'train':
            return self.train_data_size
        elif self.dataset_type == 'valid':
            return self.valid_num_users
        elif self.dataset_type == 'test':
            return self.test_num_users


class ColdItemStartBPRLossEvalDataset(ColdItemStartBPRDataset):
    # not Backbone model and eval noly in loss metrics
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

    def __getitem__(self, index):
        # result tuple: (user_id, pos_item_id, neg_item_id)
        return self.get_train_sample(index)

    def __len__(self):
        return self.train_data_size


class BackboneDataset(ColdItemStartMultiModalDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

        self.backbone_name = self.dataset_config.get("backbone")
        # load pre-trained user and item embeddings
        self.load_user_item_embedding()
        
    def load_user_item_embedding(self):
        """
        load pre-trained user and item embeddings from files
        """
        checkpoint_path = self.dataset_config.get("checkpoint_path", "./results/checkpoints")
        user_embedding_file = self.dataset_config.get("user_embedding_file").get(self.backbone_name)
        item_embedding_file = self.dataset_config.get("item_embedding_file").get(self.backbone_name)
        pretrained_model_name = user_embedding_file.split("_")[0]
        embedding_checkpoint_path = f"{checkpoint_path}/{pretrained_model_name}/embeddings"
        self.all_user_embedding = torch.load(f"{embedding_checkpoint_path}/{user_embedding_file}", map_location=self.device)
        self.all_item_embedding = torch.load(f"{embedding_checkpoint_path}/{item_embedding_file}", map_location=self.device)
        
    def get_pretrained_users_embedding(self, user_ids):
        return self.all_user_embedding[user_ids]    
    
    def get_pretrained_items_embedding(self, item_ids):
        return self.all_item_embedding[item_ids]


class BackBoneBPRDataset(BackboneDataset, ColdItemStartBPRDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        
class BackBoneBPRLossEvalDataset(BackboneDataset, ColdItemStartBPRLossEvalDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs) 


class BackBoneWarmColdEndToEndDataset(WarmColdEndToEndDataset, BackboneDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        

class WarmColdEndToEndForColdItemStartDataset(BackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
    def get_train_sample(self, index):
        # result tuple: (warm_item_id, side_info)
        warm_item_id = self.train_item_list[index]
        side_info = self.get_items_feature_tensor(warm_item_id)[0]
        return (warm_item_id, side_info)

    def get_train_data_size(self):
        return len(self.train_item_list)
    
    
class WarmColdEndToEndForColdItemStartIdsDataset(BackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
    def get_train_sample(self, index):
        # result tuple: (warm_item_id, side_info)
        cold_item_id = self.cold_item_list[index]
        side_info = self.get_items_feature_tensor(cold_item_id)[0]
        return (cold_item_id, side_info)

    def get_train_data_size(self):
        return len(self.cold_item_list)
        
        
class RLBackBoneWarmColdEndToEndDataset(BackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        self.load_interaction()
        
    def load_interaction(self):
        train_data_file = self.dataset_config.get("train_data_file", "train.txt")
        train_data_csv_file = train_data_file.replace(".txt", ".csv")
        preprocessed_data_path = self.dataset_config.get("preprocessed_data_path")
        self.user_col = self.dataset_config.get("user_col", "user")
        self.item_col = self.dataset_config.get("item_col", "item")
        self.train_user_pos_df = pd.read_csv(f"{preprocessed_data_path}/{train_data_csv_file}")
        self.train_item_user_dict = self.train_user_pos_df.groupby(self.item_col)[self.user_col].agg(list).to_dict()
        self.train_item_content = self.get_items_feature_tensor(self.train_item_list)
        self.interaction = {
            "item": list(self.train_item_user_dict.keys()), 
            "user": list(self.train_item_user_dict.values()), 
            "item_content": self.train_item_content
        }
        
    def get_train_sample(self, index):
        assert len(self.interaction["item"]) == len(self.interaction["user"]) == len(self.interaction["item_content"]), "The number of items, users and item contents is ambiguous"
        assert len(self.train_item_list) == len(self.interaction["item"]), "The number of training items is ambiguous"
        return (self.interaction["item"][index], 
                self.interaction["user"][index], 
                self.interaction["item_content"][index])
    
    def __len__(self):
        if self.dataset_type == "train":
            return len(self.train_item_list)
        elif self.dataset_type == "valid":
            if self.eval_range == "cold":
                return self.cold_valid_num_users
            elif self.eval_range == "warm":
                return self.warm_valid_num_users
            else:
                return self.overall_valid_num_users
        else:
            if self.eval_range == "cold":
                return self.cold_test_num_users
            elif self.eval_range == "warm":
                return self.warm_test_num_users
            else:
                return self.overall_test_num_users


class ColdItemStartSelfContrastDataset(ColdItemStartBPRDataset, SelfContrastDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

    def get_train_sample(self, index):
        assert len(self.bpr_samples) == self.train_data_size, "The number of samples is not equal to train data size"
        # return user_id and the positive and negative items of the user
        user_id = self.bpr_samples[index][0]
        pos_item_id = self.bpr_samples[index][1]
        sampled_pos_item_ids = self.bpr_samples[index][2]
        sampled_neg_item_ids = self.bpr_samples[index][3]
        neg_user = self.bpr_samples[index][4]
        item_self_neg_contrast = self.item_self_contrast_df[self.item_self_contrast_df['item_id'] == pos_item_id]['neg_item_ids'].values[0]  # numpy array
        # sample neg_k negative items for item self-contrast
        if len(item_self_neg_contrast) >= self.neg_k:
            self_neg_items = np.random.choice(item_self_neg_contrast, size=self.neg_k, replace=False)
        else:
            self_neg_items = item_self_neg_contrast
        return (user_id, pos_item_id, sampled_pos_item_ids, sampled_neg_item_ids, neg_user, list(self_neg_items))


class ColdItemStartBackboneSelfContrastDataset(ColdItemStartSelfContrastDataset, BackboneDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)


class WarmColdEndtoEndSelfContrastDataset(WarmColdEndToEndDataset, SelfContrastDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)

    def get_train_sample(self, index):
        assert len(self.bpr_samples) == self.train_data_size, "The number of samples is not equal to train data size"
        # return user_id and the positive and negative items of the user
        user_id = self.bpr_samples[index][0]
        pos_item_id = self.bpr_samples[index][1]
        sampled_pos_item_ids = self.bpr_samples[index][2]
        sampled_neg_item_ids = self.bpr_samples[index][3]
        neg_user = self.bpr_samples[index][4]
        item_self_neg_contrast = self.item_self_contrast_df[self.item_self_contrast_df['item_id'] == pos_item_id]['neg_item_ids'].values[0]  # numpy array
        # sample neg_k negative items for item self-contrast
        if len(item_self_neg_contrast) >= self.neg_k:
            self_neg_items = np.random.choice(item_self_neg_contrast, size=self.neg_k, replace=False)
        else:
            self_neg_items = item_self_neg_contrast
        return (user_id, pos_item_id, sampled_pos_item_ids, sampled_neg_item_ids, neg_user, list(self_neg_items))


class WarmColdEndToEndForColdItemStartAndItemHistDataset(BackBoneWarmColdEndToEndDataset):
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
    
    def get_train_sample(self, index):
        assert len(self.bpr_samples) == self.train_data_size, "The number of samples is not equal to train data size"
        # return user_id and the positive and negative items of the user
        pos_item_id   = self.bpr_samples[index][1]
        pos_item_hist = self.train_item_hist.get(pos_item_id, [])
        return self.bpr_samples[index] + (pos_item_hist,)


# from https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/dataloader.py
class GraphDataset(BaseDataset):
    """
    for collaborative filtering task

    Include graph information
    """
    def __init__(self, dataset_type="train", **kwargs):
        super().__init__(dataset_type=dataset_type, **kwargs)
        
        config = self.dataset_config
        self.neg_k = self.dataset_config.get("neg_k", 1)
        self.valid_dataset = self.dataset_config.get("valid_dataset", False)
        
        path = self.dataset_config.get("preprocessed_data_path")  # e.g. "./data/gowalla"
        # train or test
        self.log(f'loading [{path}]')
        self.split = config['A_split']
        self.folds = config['A_n_fold']
        self.mode_dict = {'train': 0, "test": 1, "valid": 2}
        self.mode = self.mode_dict[dataset_type]
        self.n_user = self.dataset_config.get("all_num_users")
        self.m_item = self.dataset_config.get("all_num_items")
        train_file = path + f'/{self.dataset_config.get("train_data_file", "train.txt")}'
        valid_file = path + f'/{self.dataset_config.get("valid_data_file", "valid.txt")}'
        test_file = path + f'/{self.dataset_config.get("test_data_file", "test.txt")}'
        self.path = path
        trainUniqueUsers, trainItem, trainUser = [], [], []
        validUniqueUsers, validItem, validUser = [], [], []
        testUniqueUsers, testItem, testUser = [], [], []
        self.traindataSize = 0
        self.validDataSize = 0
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
                    self.traindataSize += len(items)
        self.trainUniqueUsers = np.array(trainUniqueUsers)
        self.trainUser = np.array(trainUser)
        self.trainItem = np.array(trainItem)
        
        if self.valid_dataset:
            with open(valid_file) as f:
                for l in f.readlines():
                    if len(l) > 0:
                        l = l.strip('\n').split(' ')
                        items = [int(i) for i in l[1:]]
                        uid = int(l[0])
                        validUniqueUsers.append(uid)
                        validUser.extend([uid] * len(items))
                        validItem.extend(items)
                        self.validDataSize += len(items)
            self.validUniqueUsers = np.array(validUniqueUsers)
            self.validUser = np.array(validUser)
            self.validItem = np.array(validItem)

        with open(test_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n').split(' ')
                    items = [int(i) for i in l[1:]]
                    uid = int(l[0])
                    testUniqueUsers.append(uid)
                    testUser.extend([uid] * len(items))
                    testItem.extend(items)
                    self.testDataSize += len(items)

        self.testUniqueUsers = np.array(testUniqueUsers)
        self.testUser = np.array(testUser)
        self.testItem = np.array(testItem)
        
        self.Graph = None
        self.log(f"{self.trainDataSize} interactions for training")
        self.log(f"{self.testDataSize} interactions for testing")
        if self.valid_dataset:
            self.log(f"{self.validDataSize} interactions for validation")
            self.log(f"{self.dataset_name} Sparsity : {(self.trainDataSize + self.validDataSize + self.testDataSize) / self.n_users / self.m_items}")
        else:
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
        
        if self.valid_dataset:
            self.__validDict = self.__build_valid()
        self.__testDict = self.__build_test()
        # self.build_neg_items()
        self.sample_strategy = self.dataset_config.get("sample_strategy", "original")
        
        self.pre_sample = self.dataset_config.get("pre_sample", False)
        if self.pre_sample and self.dataset_type == 'train':
            self.load_pre_sampled_bpr_samples()
        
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
    def validDict(self):
        return self.__validDict
    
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
        return torch.sparse_coo_tensor(index, data, torch.Size(coo.shape))
        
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

            self.norm_adj = norm_adj  # D*A*D
            if self.split == True:
                self.Graph = self._split_A_hat(norm_adj)
                self.log("done split matrix")
            else:
                self.Graph = self._convert_sp_mat_to_sp_tensor(norm_adj)
                self.Graph = self.Graph.coalesce().to(self.device)
                self.log("don't split the matrix")
        return self.Graph, self.norm_adj

    def __build_valid(self):
        """
        return:
            dict: {user: [items]}
        """
        valid_data = {}
        for i, item in enumerate(self.validItem):
            user = self.validUser[i]
            if valid_data.get(user):
                valid_data[user].append(item)
            else:
                valid_data[user] = [item]
        return valid_data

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
        if self.dataset_type != "train":
            raise ValueError("BPR samples can only be built for training dataset")
        if not strategy:
            strategy = self.sample_strategy
        self.bpr_samples = []
        
        if self.pre_sample:
            for _, row in tqdm.tqdm(self.user_pos_neg_df.iterrows(), total=len(self.user_pos_neg_df), desc="Building pre-sampled BPR samples"):
                user_id = row['user_id']
                pos_item_id = row['pos_item_id']
                neg_item_ids = row['neg_item_ids']
                # sample
                sampled_neg_item_ids = np.random.choice(neg_item_ids, size=self.neg_k, replace=True).tolist()
                self.bpr_samples.append((user_id, pos_item_id, sampled_neg_item_ids))
            return
            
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
    
    def load_pre_sampled_bpr_samples(self):
        if self.dataset_type != 'train':
            raise ValueError("Pre-sampled BPR samples can only be loaded for training dataset.")
        if self.pre_sample is False:
            raise ValueError("pre_sample flag is not set to True.")
        
        self.log("loading pre-sampled training data...")
        
        # read user_pos_neg file
        user_pos_neg_file = f"{self.dataset_config.get('preprocessed_data_path', './data/baby')}/user_pos_neg_samples_each_rating.pkl"
        self.user_pos_neg_df = pd.read_pickle(user_pos_neg_file)
        assert len(self.user_pos_neg_df) == self.trainDataSize, "The number of pre-sampled BPR samples is not equal to train data size"
        
        # # read neg_users file
        # neg_users_file = f"{self.dataset_config.get('preprocessed_data_path', './data/baby')}/warm_emb_with_neg_users.csv"
        # self.neg_users_df = pd.read_csv(neg_users_file)
        # assert len(self.neg_users_df) == self.trainDataSize, "The number of pre-sampled negative users is not equal to train data size"
        
        # # read item self contrast file
        # item_self_contrast_file = f"{self.dataset_config.get('preprocessed_data_path', './data/baby')}/item_self_contrast.pkl"
        # self.item_self_contrast_df = pd.read_pickle(item_self_contrast_file)  # the length of rows are equal to the number of train items, processed by warm_emb.csv
        # assert len(self.item_self_contrast_df) == len(set(list(self.trainItem))), "The number of item self contrast samples is not equal to train items"
        
        # # rename df columns
        # user_col = self.dataset_config.get("user_col", "user_id")
        # item_col = self.dataset_config.get("item_col", "item_id")
        # self.neg_users_df = self.neg_users_df.rename(columns={user_col: "user_id", item_col: "item_id"})
    
    def __getitem__(self, index):
        if self.mode == 0:
            assert len(self.bpr_samples) == self.trainDataSize, "The number of samples is not equal to train data size"
            # return user_id and the positive and negative items of the user
            return self.bpr_samples[index]
        elif self.mode == 2:
            assert len(self.validDict) == len(self.validUniqueUsers), "The number of valid users is ambiguous"
            user_id = self.validUniqueUsers[index]
            # (valid_user_id, train_user_pos, valid_user_pos)
            return (user_id, self._allPos[user_id], self.validDict[user_id])
        elif self.mode == 1:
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
        
    def switch2valid(self):
        """
        change dataset mode to offer valid data to dataloader
        """
        self.mode = self.mode_dict['valid']
    
    def __len__(self):
        if self.mode == 0:
            return self.trainDataSize
        elif self.mode == 2:
            return len(self.validUniqueUsers)
        elif self.mode == 1:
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
        
        path = self.dataset_config.get("preprocessed_data_path", "./data/lastfm")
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

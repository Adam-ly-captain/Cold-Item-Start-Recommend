from .base import ColdItemStartTrainer

import torch
import numpy as np
import os


class GoRecTrainer(ColdItemStartTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GoRecTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
    def get_pretrained_users_and_cold_items_embedding(self):
        all_users_emb = self.train_loader.dataset.all_user_embedding
        all_items_emb = self.train_loader.dataset.all_item_embedding
        preprocessed_data_path = self.dataset_config.get("preprocessed_data_path", "")
        cluster_label_file = self.dataset_config.get("cluster_label_file", "cluster_label.npy")

        cluster_cfmean = []
        pre_cluster_num = self.dataset_config.get("num_clusters", 2000)
        cluster_label = np.load(f"{preprocessed_data_path}/{cluster_label_file}")
        for i in range(pre_cluster_num):
            cluster_cfmean.append(all_items_emb[np.where(cluster_label==i)].mean(0))
        cluster_cfmean = torch.stack(cluster_cfmean)
        cluster_cfmean = cluster_cfmean[cluster_label]
        
        # get all cold items embedding
        cold_item_list = self.train_loader.dataset.cold_item_list
        cold_items_emb = cluster_cfmean[cold_item_list]
        cold_items_side_info = self.train_loader.dataset.get_items_feature(cold_item_list)
        rec_cold_items_emb = self.cold_rec_model(cold_items_emb, cold_items_side_info)
        return all_users_emb, rec_cold_items_emb
        
    def loss(self, warm_items, side_info):
        neg_items = neg_items.reshape(-1)
        loss, reg_loss = self.cold_rec_model(warm_items, side_info)
        reg_loss = reg_loss * self.l2_lambda
        loss = loss + reg_loss
        
        return loss

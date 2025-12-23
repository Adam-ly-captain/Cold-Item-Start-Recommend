from .base import ColdItemStartBackboneTrainer, WarmColdEndToEndBackboneForColdItemStartTrainer
from utils.criterion import uniformity, mse_cold_items, kl_div_batchmean, kl_divergence_gaussian

import torch
import numpy as np


class GoRecTrainer(ColdItemStartBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GoRecTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.uni_coeff = self.model_config.get("uni_coeff", 0.1)
        self.kl_coeff = self.model_config.get("kl_coeff", 0.1)
        
    def get_pretrained_users_and_cold_items_embedding(self, cold_items_side_info):
        preprocessed_data_path = self.dataset_config.get("preprocessed_data_path", "")
        cluster_label_file = self.dataset_config.get("cluster_label_file", "cluster_label.npy")

        cluster_cfmean = []
        pre_cluster_num = self.dataset_config.get("num_clusters", 2000)
        cluster_label = np.load(f"{preprocessed_data_path}/{cluster_label_file}")
        for i in range(pre_cluster_num):
            cluster_cfmean.append(self.all_items_emb[np.where(cluster_label==i)].mean(0))
        cluster_cfmean = torch.stack(cluster_cfmean)
        cluster_cfmean = cluster_cfmean[cluster_label]
        
        # get all cold items embedding
        cold_items_emb = cluster_cfmean[self.cold_item_list]
        rec_cold_items_emb = self.cold_rec_model(cold_items_emb, cold_items_side_info)
        return self.all_users_emb, rec_cold_items_emb
        
    def loss(self, warm_emb, side_info):
        rec_warm, q_mu, q_log_variances, z, zgc, p_mu, p_log_variances = self.cold_rec_model(warm_emb, side_info)
        
        rec_loss = mse_cold_items(rec_warm, warm_emb)
        uni_loss = uniformity(q_mu)
        uni_loss= self.uni_coeff * uni_loss
        # kl_loss = kl_div_batchmean(z, zgc, logits=True)  # approximate discrete distribution
        kl_loss = kl_divergence_gaussian(q_mu, q_log_variances, p_mu, p_log_variances)  # closed form
        kl_loss = self.kl_coeff * kl_loss

        loss = rec_loss + kl_loss + uni_loss
        return {
            "loss": loss,
            "recon_term": rec_loss,
            "kl_term": kl_loss,
            "uni_term": uni_loss
        }


class GoRecEndToEndTrainer(WarmColdEndToEndBackboneForColdItemStartTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(GoRecEndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.uni_coeff = self.model_config.get("uni_coeff", 0.1)
        self.kl_coeff = self.model_config.get("kl_coeff", 0.1)
        
    def get_pretrained_users_and_items_embedding(self):
        all_item_emb = self.all_items_emb.clone()
        _, rec_cold_items_emb = self.get_pretrained_users_and_cold_items_embedding()  # to update cold items embedding
        all_item_emb[self.cold_item_list] = rec_cold_items_emb
        return self.all_users_emb, all_item_emb
        
    def get_pretrained_users_and_warm_items_embedding(self):
        # get warm item embedding
        warm_item_emb = self.all_items_emb[self.warm_item_list]
        
        return self.all_users_emb, warm_item_emb
        
    def get_pretrained_users_and_cold_items_embedding(self):
        cold_items_side_info = self.cold_rec_model.all_feature[self.cold_item_list].to(self.device)
        preprocessed_data_path = self.dataset_config.get("preprocessed_data_path", "")
        cluster_label_file = self.dataset_config.get("cluster_label_file", "cluster_label.npy")

        cluster_cfmean = []
        pre_cluster_num = self.dataset_config.get("num_clusters", 2000)
        cluster_label = np.load(f"{preprocessed_data_path}/{cluster_label_file}")
        for i in range(pre_cluster_num):
            cluster_cfmean.append(self.all_items_emb[np.where(cluster_label==i)].mean(0))
        cluster_cfmean = torch.stack(cluster_cfmean)
        cluster_cfmean = cluster_cfmean[cluster_label]
        
        # get all cold items embedding
        cold_items_emb = cluster_cfmean[self.cold_item_list]
        rec_cold_items_emb = self.cold_rec_model(cold_items_emb, cold_items_side_info)
        return self.all_users_emb, rec_cold_items_emb
        
    def loss(self, warm_emb, side_info):
        rec_warm, q_mu, q_log_variances, z, zgc, p_mu, p_log_variances = self.cold_rec_model(warm_emb, side_info)
        
        rec_loss = mse_cold_items(rec_warm, warm_emb)
        uni_loss = uniformity(q_mu)
        uni_loss= self.uni_coeff * uni_loss
        # kl_loss = kl_div_batchmean(z, zgc, logits=True)  # approximate discrete distribution
        kl_loss = kl_divergence_gaussian(q_mu, q_log_variances, p_mu, p_log_variances)  # closed form
        kl_loss = self.kl_coeff * kl_loss

        loss = rec_loss + kl_loss + uni_loss
        return {
            "loss": loss,
            "recon_term": rec_loss,
            "kl_term": kl_loss,
            "uni_term": uni_loss
        }



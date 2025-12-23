from .base import ColdItemStartBackboneTrainer, WarmColdEndToEndBackboneForColdItemStartTrainer


class CVARTrainer(ColdItemStartBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(CVARTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.l2_coeff = float(self.model_config.get("l2_coeff", 1e-4))
        
    def get_pretrained_users_and_cold_items_embedding(self, cold_items_side_info):    
        # get all cold items embedding
        cold_items_emb = self.all_items_emb[self.cold_item_list]
        rec_cold_items_emb = self.cold_rec_model(cold_items_emb, cold_items_side_info)
    
        return self.all_users_emb, rec_cold_items_emb
        
    def loss(self, warm_emb, side_info):
        rec_warm, reg_term, recon_term = self.cold_rec_model(warm_emb, side_info)
        loss = recon_term + self.l2_coeff * reg_term
        return {
            "loss": loss,
            "recon_term": recon_term,
            "reg_term": reg_term
        }


class CVAREndToEndTrainer(WarmColdEndToEndBackboneForColdItemStartTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(CVAREndToEndTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.l2_coeff = float(self.model_config.get("l2_coeff", 1e-4))
    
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
        # get all cold items embedding
        cold_items_side_info = self.cold_rec_model.all_feature[self.cold_item_list].to(self.device)
        cold_items_emb = self.all_items_emb[self.cold_item_list]
        rec_cold_items_emb = self.cold_rec_model(cold_items_emb, cold_items_side_info)
    
        return self.all_users_emb, rec_cold_items_emb
        
    def loss(self, warm_emb, side_info):
        rec_warm, reg_term, recon_term = self.cold_rec_model(warm_emb, side_info)
        loss = recon_term + self.l2_coeff * reg_term
        return {
            "loss": loss,
            "recon_term": recon_term,
            "reg_term": reg_term
        }


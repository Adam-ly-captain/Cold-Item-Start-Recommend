from .base import ColdItemStartBackboneTrainer
from utils.criterion import mse_cold_items
import torch


class DropoutNetTrainer(ColdItemStartBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(DropoutNetTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.dropout = model_config.get('dropout_rate', 0.5)
        
    def get_pretrained_users_and_cold_items_embedding(self, cold_items_side_info):    
        # get all cold items embedding
        num_cold_items = len(self.cold_item_list)
        zero_emb = torch.zeros(num_cold_items, self.model_config.get('backbone_emb_dim', 64)).to(self.device)
        rec_cold_items_emb = self.cold_rec_model(zero_emb, cold_items_side_info)
    
        return self.all_users_emb, rec_cold_items_emb
    
    def loss(self, warm_emb, side_info):
        warm_emb_train = warm_emb.clone()
        if self.dropout > 0:
            # set all embeddings of some items to zero with probability dropout
            dropout_mask_indices = torch.randperm(warm_emb.size(0))[:int(self.dropout * warm_emb.size(0))]
            warm_emb_train[dropout_mask_indices] = 0.0
            
        V_embedding = self.cold_rec_model(warm_emb_train, side_info)
        # targets = self.all_users_emb @ warm_emb.t()
        # loss = torch.nn.functional.mse_loss(preds, targets)
        loss = mse_cold_items(rec_emb=V_embedding, src_emb=warm_emb)
        return loss

from .base import RLActorCriticWarmColdEndToEndBackboneTrainer, ColdItemStartBackboneTrainer, WarmColdEndToEndBackboneForColdItemStartTrainer


class USIMTrainer(RLActorCriticWarmColdEndToEndBackboneTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(USIMTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.rec_model.load_warm_model_embedding(self.all_users_emb, self.all_items_emb)  # customized for USIM
        
        # FIX: Load pretrained MLP weights for content mapper
        self.load_MLP_pretrained_weights()
    
    def load_MLP_pretrained_weights(self):
        if self.args['dataset'] != 'XING':
            pretrained_model_path = self.model_config.get('mlp_checkpoint_path')
            self.rec_model.get_pred_MLP(pretrained_model_path)
            self.log(f"Loaded pretrained MLP from {pretrained_model_path}", mode='train')
            
    def get_pretrained_users_and_items_embedding(self):    
        # get all users embedding and items embedding to fully rank
        item_content = self.train_loader.dataset.get_items_feature_tensor(self.cold_item_list).to(self.device)
        item_content = self.rec_model.convert_items_side_info_to_embedding(item_content)
        all_items_emb = self.rec_model.get_item_emb(item_content, self.cold_item_list)
        return self.all_users_emb, all_items_emb
    
    def get_pretrained_users_and_cold_items_embedding(self):    
        # get all users embedding and items embedding to fully rank
        _, all_items_emb = self.get_pretrained_users_and_items_embedding()
        return self.all_users_emb, all_items_emb[self.cold_item_list]
    
    def get_pretrained_users_and_warm_items_embedding(self):
        """
        return: all_users_emb, all_warm_items_emb
        """
        _, all_items_emb = self.get_pretrained_users_and_items_embedding()
        return self.all_users_emb, all_items_emb[self.warm_item_list]
    
    def optimizer_zero_grad(self):
        pass
    
    def loss_backward(self, batch):
        rec_loss = self.train_epoch(batch=batch)
        if isinstance(rec_loss, dict):
            for k in rec_loss:
                if k not in self.epoch_loss:
                    self.epoch_loss[k] = 0
                self.epoch_loss[k] += rec_loss[k].cpu().item()
        else:
            raise ValueError("The loss should be a dict with 'actor_loss' and 'critic_loss' keys.")
        
    def optimizer_step(self):
        pass

    def loss(self, items, user_lists, item_contents):
        termination_critic_loss = self.rec_model.update_buffer(items, user_lists, item_contents)
        self.critic_optimizer.zero_grad()
        termination_critic_loss.backward()
        self.critic_optimizer.step()
        self.rec_model.hard_update()

        actor_loss, critic_loss = self.rec_model.optimize(self.actor_optimizer, self.critic_optimizer)

        self.rec_model.buffer_clear()

        return {
            'loss': actor_loss + critic_loss + termination_critic_loss,
            'actor_loss': actor_loss,
            'critic_loss': critic_loss,
            'termination_critic_loss': termination_critic_loss
        }


# class USIMMLPTrainer(ColdItemStartBackboneTrainer):
#     def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
#         super(USIMMLPTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
#     def get_pretrained_users_and_cold_items_embedding(self, cold_items_side_info):    
#         # get all cold items embedding
#         # cold_items_emb = self.all_items_emb[self.cold_item_list]
#         rec_cold_items_emb = self.cold_rec_model.get_item_emb(cold_items_side_info)
    
#         return self.all_users_emb, rec_cold_items_emb

#     def loss(self, warm_emb, side_info):
#         loss = self.cold_rec_model.loss(warm_emb, side_info)
#         return loss


class USIMMLPTrainer(WarmColdEndToEndBackboneForColdItemStartTrainer):
    def __init__(self, models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs):
        super(USIMMLPTrainer, self).__init__(models, train_loader, valid_loader, test_loader, model_config, dataset_config, **kwargs)
        
        self.kl_coeff = float(self.model_config.get("kl_coeff", 1e-4))
        
    def get_pretrained_users_and_items_embedding(self):
        all_item_emb = self.all_items_emb.clone()
        _, rec_cold_items_emb = self.get_pretrained_users_and_cold_items_embedding()  # to update cold items embedding
        all_item_emb[self.cold_item_list] = rec_cold_items_emb
        return self.all_users_emb, all_item_emb
        
    def get_pretrained_users_and_warm_items_embedding(self):
        # get warm item embedding
        warm_item_emb = self.all_items_emb[self.warm_item_list]
        
        return self.all_users_emb, warm_item_emb
    
    def get_pretrained_users_and_cold_items_embedding(self, cold_items_side_info):    
        # get all cold items embedding
        # cold_items_emb = self.all_items_emb[self.cold_item_list]
        rec_cold_items_emb = self.cold_rec_model.get_item_emb(cold_items_side_info)
    
        return self.all_users_emb, rec_cold_items_emb

    def loss(self, warm_emb, side_info):
        loss = self.cold_rec_model.loss(warm_emb, side_info)
        return loss

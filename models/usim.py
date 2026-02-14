from .base import BaseComponent, ColdItemStartModel

import copy
import random

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from collections import deque
import torch.optim as optim
from torch.distributions import Categorical



class Buffer:
    """
    Memory-efficient buffer that stores sparse mask indices instead of dense masks.
    For XING dataset with 106k users, this reduces memory from ~6GB to ~50MB.
    """
    def __init__(self, max_len, n_user=None):
        self.buffer = deque(maxlen=max_len)
        self.n_user = n_user  # Will be set when first mask_indices is added

    def append(self, state, action, reward, next_state, dones, mask_indices):
        """
        Args:
            mask_indices: tuple of (pos_indices, neg_indices, topk_indices, max_indices)
                         Each is a tensor of shape [batch_size, k]
        """
        transition = (state, action, reward, next_state, dones, mask_indices)
        self.buffer.append(transition)

    def sample(self, batch_size, device):
        batch_size = min(batch_size, len(self.buffer))
        batch = random.sample(self.buffer, batch_size)
        batch_state = [t[0] for t in batch]
        batch_action = [t[1] for t in batch]
        batch_reward = [t[2] for t in batch]
        batch_next_state = [t[3] for t in batch]
        batch_dones = [t[4] for t in batch]
        batch_mask_indices = [t[5] for t in batch]

        batch_state = torch.cat(batch_state, dim=0)
        batch_action = torch.cat(batch_action, dim=0)
        batch_reward = torch.cat(batch_reward, dim=0)
        batch_next_state = torch.cat(batch_next_state, dim=0)
        batch_dones = torch.cat(batch_dones, dim=0)

        # Reconstruct mask from sparse indices - do this lazily in optimize()
        # Just concatenate the indices for now
        pos_indices = torch.cat([m[0] for m in batch_mask_indices], dim=0)
        neg_indices = torch.cat([m[1] for m in batch_mask_indices], dim=0)
        topk_indices = torch.cat([m[2] for m in batch_mask_indices], dim=0)
        max_indices = torch.cat([m[3] for m in batch_mask_indices], dim=0)

        return batch_state, batch_action, batch_reward, batch_next_state, batch_dones, (pos_indices, neg_indices, topk_indices, max_indices)

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)

    def __getitem__(self, index):
        return self.buffer[index]


class Actor(BaseComponent):
    # state(embedding_dim ) -> action embedding -> action prob
    def __init__(self, state_dim, action_dim, embedding_table):
        super(Actor, self).__init__()
        self.encoding_dim = state_dim
        self.map = nn.Linear(self.encoding_dim + 1, self.encoding_dim)
        self.end_map = nn.Linear(self.encoding_dim + 1, 2)
        # self.map = nn.Sequential(
        #     nn.Linear(self.encoding_dim, self.encoding_dim - 1))  #
        # self.end_map = nn.Sequential(
        #     nn.Linear(self.encoding_dim, 2) )
        self.embedding_table = embedding_table[ :-1].detach() #除去最后一个表示终止的token
        self.temperature = 1
        #self.initialize_mlp()

    def forward(self, state, is_training):
        # TODO 改with torch.no_grad()
        action = self.choose_action(state, is_training)
        return action

    def choose_action(self, s, is_training):
        embedding = self.map(s)
        end = self.end_map(s)
        end_probs = F.softmax(end / self.temperature, dim=-1)
        action_probs = F.softmax(torch.matmul(embedding, self.embedding_table.T) / self.temperature, dim=-1)
        probs = torch.concat([action_probs * end_probs[:, 0].unsqueeze(dim=-1), end_probs[:, 1].unsqueeze(dim=-1)],
                             dim=-1)  # 最后一维为停止的概率
        if is_training:
            sampler = Categorical(probs)
            action = sampler.sample()
        else:
            _,action = torch.max(probs, 1, keepdim=False)

        return action

    def get_log_probs(self, s, action):
        embedding = self.map(s)
        end = self.end_map(s)
        end_probs = F.softmax(end / self.temperature, dim=-1)
        action_probs = F.softmax(torch.matmul(embedding, self.embedding_table.T) / self.temperature, dim=-1)
        probs = torch.concat([action_probs * end_probs[:, 0].unsqueeze(dim=-1) , end_probs[:, 1].unsqueeze(dim=-1)], dim = -1)  # 最后一维为停止的概率
        sampler = Categorical(probs)
        log_probs = sampler.log_prob(action)
        return log_probs

    def action_probs(self, s):
        embedding = self.map(s)
        end = self.end_map(s)
        end_probs = F.softmax(end / self.temperature, dim=-1)
        action_probs = F.softmax(torch.matmul(embedding, self.embedding_table.T) / self.temperature, dim=-1)
        probs = torch.concat([action_probs * end_probs[:, 0].unsqueeze(dim=-1), end_probs[:, 1].unsqueeze(dim=-1)],
                             dim=-1)  # 最后一维为停止的概率

        return probs

    def sample_probs(self, s, sample):
        embedding = self.map(s)
        end = self.end_map(s)
        end_probs = F.softmax(end / self.temperature, dim=-1)
        action_probs = F.softmax(torch.matmul(embedding, self.embedding_table.T) / self.temperature, dim=-1)
        probs = torch.concat([action_probs * end_probs[:, 0].unsqueeze(dim=-1), end_probs[:, 1].unsqueeze(dim=-1)],
                             dim=-1)
        probs = F.softmax(torch.gather(probs,dim=-1,index=sample) / self.temperature)

        return probs

    def state_probs(self, s):
        embedding = self.map(s)
        end = self.end_map(s)
        end_probs = F.softmax(end / self.temperature, dim=-1)
        action_probs = F.softmax(torch.matmul(embedding, self.embedding_table.T) / self.temperature, dim=-1)
        probs = torch.concat([action_probs * end_probs[:, 0].unsqueeze(dim=-1), end_probs[:, 1].unsqueeze(dim=-1)],
                             dim=-1)

        return probs

    def state_probs2(self, s, mask, training = False):
        embedding = self.map(s)

        if training == True:
            mask_porbs = F.softmax(torch.matmul(embedding, self.embedding_table.T) * mask / self.temperature)
            probs = torch.concat([mask_porbs , torch.zeros([len(mask_porbs),1]).to(mask_porbs.device)],
                             dim=-1)
        else:
            end = self.end_map(s)
            end_probs = F.softmax(end / self.temperature, dim=-1)
            mask_porbs = F.softmax(torch.matmul(embedding, self.embedding_table.T) * mask / self.temperature)
            probs = torch.concat([mask_porbs * end_probs[:, 0].unsqueeze(dim=-1), end_probs[:, 1].unsqueeze(dim=-1)],
                                 dim=-1)
        return probs

    def get_log_probs2(self, s, action, mask):
        sample_probs = self.state_probs(s)
        masked_probs = sample_probs * mask
        masked_probs = masked_probs / masked_probs.sum(dim=-1).unsqueeze(dim=1)

        sampler = Categorical(masked_probs)
        log_probs = sampler.log_prob(action)
        return log_probs

    def get_log_probs3(self, s, action, mask):
        masked_probs = self.state_probs2(s, mask)
        sampler = Categorical(masked_probs)
        log_probs = sampler.log_prob(action)
        return log_probs

    def no_repeat_action(self, state, action_list):
        embedding = self.map(state)
        end = self.end_map(state)
        end_probs = F.softmax(end / self.temperature, dim=-1)
        action_probs = F.softmax(torch.matmul(embedding, self.embedding_table.T) / self.temperature, dim=-1)
        probs = torch.concat([action_probs * end_probs[:, 0].unsqueeze(dim=-1), end_probs[:, 1].unsqueeze(dim=-1)],
                             dim=-1)
        if action_list != None:
            one_hot_action = F.one_hot(action_list, num_classes=probs.shape[1]).sum(dim=1)
            action_mask = torch.abs(1 - one_hot_action) # 取反得到mask
            probs = action_mask * probs

        _, action = torch.max(probs, 1, keepdim=False)

        return action
    def state_mask_probs(self, state, mask):
        embedding = self.map(state)
        end = self.end_map(state)
        end_probs = F.softmax(end / self.temperature, dim=-1)
        action_probs = F.softmax(torch.matmul(embedding, self.embedding_table.T) / self.temperature, dim=-1)
        probs = torch.concat([action_probs * end_probs[:, 0].unsqueeze(dim=-1), end_probs[:, 1].unsqueeze(dim=-1)],
                             dim=-1)
        masked_probs = probs * mask
        masked_probs = masked_probs / masked_probs.sum(dim=-1).unsqueeze(dim=1)

        return masked_probs


class Critic(BaseComponent):
    def __init__(self, state_dim, hidden_dim):
        super(Critic, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + 1, 1)

    def forward(self, state):
        score = self.fc1(state)
        return score


# class content_mapping(torch.nn.Module):
#     def __init__(self, content_dim, item_embedding_dim):
#         super(content_mapping, self).__init__()
#         self.fc1 = torch.nn.Linear(content_dim, item_embedding_dim)
#
#     def forward(self, content):
#         score = self.fc1(content)
#         return score
class content_mapping(BaseComponent):
    def __init__(self, content_dim, hidden_dim, item_embedding_dim):
        super(content_mapping, self).__init__()
        self.fc1 = torch.nn.Linear(content_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, item_embedding_dim)

    def forward(self, content):
        score = F.relu(self.fc1(content))
        return self.fc2(score)


# from https://github.com/Ruochen1003/USIM
class USIM(ColdItemStartModel):
    """
    不适用token表示终结状态，而是actor单独判断是否结束
    """
    def __init__(self, 
                 model_name="usim",
                 dataset_config=None,
                 model_config=None, 
                 **kwargs):
        super(USIM, self).__init__(model_name, dataset_config, model_config, **kwargs)

        # self.warm_model = warm_model.RLmodel()

        self.cold_item_ids = None
        self.warm_item_ids = None
        self.content_dim = self.side_info_dim
        self.mlp_hidden_dim = self.model_config.get("mlp_hidden_dim", 100)
        # self.factor_num = self.model_config.get("factor_num", 200)
        
        #self.one_hot_matirx = torch.eye(self.n_user).to(self.device)
        #self.one_hot_matirx = np.eye(self.n_user)

        self.buffer_max_len = self.model_config.get("buffer_max_len", 1024)
        self.sample_buffer_multiple = self.model_config.get("sample_buffer_multiple", 20)

        self.transition_rate = self.model_config.get("transition_rate", 0.07)  #CiteULike最好结果 transition_rate:0.07 max_time:7 ml-1m 0.05 15

        self.max_time = self.model_config.get("max_time", 7)

        self.discount = 0.99

        self.lmbda = 0.95

        self.k = self.model_config.get("k", 10) #固定
        self.k2 = self.model_config.get("k2", 10)
        self.negative_k = self.model_config.get("negative_k", 10) #固定

        self.weight = self.model_config.get("weight", 1)
        self.reward_cost = self.model_config.get("reward_cost", 0.05) #固定初始0.05

        self.noise_rate = 0#没用
        self.noise_rate2 = 0
        
    def _build(self):
        self.factor_num = self.all_items_emb.shape[1]
        # self.embedding_size = self.model_config.get("backbone_emb_dim")
        self.embedding_size = self.all_items_emb.shape[1]

        self.CEloss = torch.nn.CrossEntropyLoss()

        #self.content_mapper = content_mapping(args.content_dim , args.factor_num)
        self.content_mapper = content_mapping(self.content_dim, self.mlp_hidden_dim, self.factor_num)

        # self.actor_optimizer = optim.Adam(self.actor.parameters(),
        #                                        lr=0.0005, weight_decay=1e-6)
        # self.critic_optimizer = optim.Adam(self.critic.parameters(),
        #                                    lr=0.001, weight_decay=1e-6)
        self.buffer = Buffer(max_len = self.buffer_max_len)  # Increase buffer capacity 10x
        
    def load_warm_model_embedding(self, pretrained_user_emb, pretrained_item_emb):
        self.item_embedding = pretrained_item_emb
        self.user_embedding = torch.cat([pretrained_user_emb, torch.zeros(self.embedding_size).unsqueeze(0).to(self.device)],dim=0)
        self.n_user = len(self.user_embedding)  # 包含终止动作token
        self.embeddingtable = self.user_embedding.to(self.device).detach()

        self.actor = Actor(self.factor_num, self.n_user, self.embeddingtable)
        self.target_actor = Actor(self.factor_num, self.n_user, self.embeddingtable)

        self.critic = Critic(self.factor_num, int(self.factor_num/2))
        self.target_critic = Critic(self.factor_num, int(self.factor_num/2))
        
        self.hard_update()
    
    def hard_update(self):
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_actor.load_state_dict(self.actor.state_dict())

    def soft_update(self, scale, type):
        if type == 'critic':
            for target_param, param in zip(self.target_critic.parameters(),
                                           self.critic.parameters()):
                target_param.data.copy_(
                    param.data * scale + target_param.data * (1 - scale))
        if type == 'actor':
            for target_param, param in zip(self.target_actor.parameters(),
                                           self.actor.parameters()):
                target_param.data.copy_(target_param.data)
        if type == 'all':
            for target_param, param in zip(self.target_critic.parameters(),
                                           self.critic.parameters()):
                target_param.data.copy_(
                    param.data * scale + target_param.data * (1 - scale))
            for target_param, param in zip(self.target_actor.parameters(),
                                           self.actor.parameters()):
                target_param.data.copy_(target_param.data)

    def _reconstruct_mask_batch(self, pos_indices, neg_indices, topk_indices, max_indices, batch_size):
        """Reconstruct mask from sparse indices for a batch."""
        device = self.device
        mask_pos = torch.zeros(batch_size, self.n_user, dtype=torch.bool, device=device)
        mask_neg = torch.zeros(batch_size, self.n_user, dtype=torch.bool, device=device)
        mask_user = torch.zeros(batch_size, self.n_user, dtype=torch.bool, device=device)
        mask_max = torch.zeros(batch_size, self.n_user, dtype=torch.bool, device=device)

        mask_pos.scatter_(1, pos_indices, True)
        mask_neg.scatter_(1, neg_indices, True)
        mask_user.scatter_(1, topk_indices, True)
        mask_max.scatter_(1, max_indices, True)

        mask = mask_pos & mask_user
        empty_rows = ~mask.any(dim=-1)
        mask[empty_rows] = mask_pos[empty_rows]
        mask = mask | mask_neg
        mask = mask & ~mask_max

        return mask

    def optimize(self, actor_optimizer, critic_optimizer):
        """
        Memory-optimized PPO update using mini-batch processing.
        For large user counts (e.g., XING: 106k users), processing all samples at once
        would require ~6GB+ for mask tensors alone. Mini-batching reduces peak memory.
        """
        # Sample from buffer - returns sparse indices
        batch_state, batch_action, batch_reward, batch_next_state, batch_dones, mask_indices = \
            self.buffer.sample(self.buffer_max_len * self.sample_buffer_multiple, self.device)
        batch_dones = batch_dones.float().unsqueeze(1)

        pos_indices, neg_indices, topk_indices, max_indices = mask_indices
        total_samples = batch_state.shape[0]

        # Use mini-batch size to control memory usage
        # For XING (106k users), each mini-batch mask is ~430MB at mini_batch_size=4096
        mini_batch_size = min(4096, total_samples)

        # Pre-compute target values (no gradient needed)
        with torch.no_grad():
            target_Q = batch_reward.unsqueeze(1) + self.discount * torch.mul(
                self.target_critic(batch_next_state), (1 - batch_dones))
            advantage = target_Q - self.target_critic(batch_state)

            # Compute target_probs in mini-batches to save memory
            target_probs_list = []
            for start_idx in range(0, total_samples, mini_batch_size):
                end_idx = min(start_idx + mini_batch_size, total_samples)
                mini_mask = self._reconstruct_mask_batch(
                    pos_indices[start_idx:end_idx],
                    neg_indices[start_idx:end_idx],
                    topk_indices[start_idx:end_idx],
                    max_indices[start_idx:end_idx],
                    end_idx - start_idx
                )
                mini_target_probs = self.target_actor.get_log_probs2(
                    batch_state[start_idx:end_idx],
                    batch_action[start_idx:end_idx],
                    mini_mask
                )
                target_probs_list.append(mini_target_probs)
                del mini_mask
            target_probs = torch.cat(target_probs_list, dim=0)

        total_actor_loss = 0
        total_critic_loss = 0

        for _ in range(5):
            # Process in mini-batches to reduce peak memory
            actor_loss_accum = 0
            critic_loss_accum = 0

            for start_idx in range(0, total_samples, mini_batch_size):
                end_idx = min(start_idx + mini_batch_size, total_samples)
                mini_batch_size_actual = end_idx - start_idx

                # Reconstruct mask for this mini-batch
                mini_mask = self._reconstruct_mask_batch(
                    pos_indices[start_idx:end_idx],
                    neg_indices[start_idx:end_idx],
                    topk_indices[start_idx:end_idx],
                    max_indices[start_idx:end_idx],
                    mini_batch_size_actual
                )

                # Critic loss
                Q = self.critic(batch_state[start_idx:end_idx])
                mini_critic_loss = F.mse_loss(Q, target_Q[start_idx:end_idx].detach())

                # Actor loss (PPO)
                log_probs = self.actor.get_log_probs2(
                    batch_state[start_idx:end_idx],
                    batch_action[start_idx:end_idx],
                    mini_mask
                )
                ratio = torch.exp(log_probs - target_probs[start_idx:end_idx])
                mini_advantage = advantage[start_idx:end_idx].squeeze()
                surr1 = ratio * mini_advantage
                surr2 = torch.clamp(ratio, 1 - 0.2, 1 + 0.2) * mini_advantage
                mini_actor_loss = -torch.min(surr1, surr2).mean()

                # Scale loss by mini-batch proportion for correct gradient accumulation
                scale = mini_batch_size_actual / total_samples
                scaled_actor_loss = mini_actor_loss * scale
                scaled_critic_loss = mini_critic_loss * scale

                # Backward pass for this mini-batch
                scaled_actor_loss.backward()
                scaled_critic_loss.backward()

                actor_loss_accum += mini_actor_loss.item() * scale
                critic_loss_accum += mini_critic_loss.item() * scale

                # Free memory
                del mini_mask, Q, log_probs

            # Update parameters after processing all mini-batches
            actor_optimizer.step()
            critic_optimizer.step()
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()

            total_actor_loss += actor_loss_accum
            total_critic_loss += critic_loss_accum

        self.hard_update()
        # Return as tensors for compatibility
        return torch.tensor(total_actor_loss), torch.tensor(total_critic_loss), 

    def update_buffer(self, items, user_lists, item_contents):
        item = items
        target_user = user_lists
        item_content = item_contents

        with torch.no_grad():
            item_embedding = self.item_embedding[item]
            #state = self.content_mapper(item_content).detach()
            #target_user = self.enlarge_user(target_user, state, item_embedding)

        for _ in range(3): #采样3轮
            action_list = None
            dones = torch.zeros(len(item), dtype=torch.bool).to(self.device)
            state = self.content_mapper(item_content).detach()
            state_time = torch.zeros(len(item), dtype=torch.float32).to(self.device) + self.max_time
            state = state + torch.randn_like(state).to(self.device) * self.noise_rate

            for i in range(self.max_time): #每个item最多生成10个user
                with torch.no_grad():
                    action, mask_indices = self.sample_from_negative_distance6(state, item_embedding, i, state_time, action_list)  # corresponding to section 3.4
                    if action_list is None:
                        action_list = action.unsqueeze(dim=1)
                    else:
                        action_list = torch.concat((action_list, action.unsqueeze(dim=1)), dim=1)
                    #dones = self.check_dones(action, dones).detach()
                    reward = self.get_reward(target_user, item_embedding, state,
                                             action, dones).detach()  # batch_size * embedding_dim
                    next_state = self.state_transition(state, action, dones)
                    dones = self.check_dones(action, dones).detach()

                    index_state = torch.concat((state, state_time.unsqueeze(dim=1)), dim=1)
                    state_time = state_time - 1
                    index_next_state = torch.concat((next_state, state_time.unsqueeze(dim=1)), dim=1)
                    # mask_indices is already detached tuple from sample_from_negative_distance6
                    self.buffer.append(index_state, action, reward, index_next_state, dones, mask_indices)
                    state = next_state
                    if dones.all() == True:
                        break

        radom_index = torch.randint(low=0,high=self.max_time, size=((len(item_embedding),))).to(self.device)
        termination_state = torch.concat((item_embedding, radom_index.unsqueeze(dim=1)), dim=1)
        termination_critic_loss = torch.mean(F.mse_loss(self.critic(termination_state), torch.zeros(termination_state.shape[0], 1).to(self.device)))
        # self.critic_optimizer.zero_grad()
        # termination_critic_loss.backward()
        # self.critic_optimizer.step()

        # termination_action = (torch.zeros(len(dones),dtype=torch.float32) + self.n_user - 1).to(self.device)
        # probs = self.actor.action_probs(termination_state)
        # termination_actor_loss = 0.001*self.CEloss(probs, termination_action.long())
        # self.actor_optimizer.zero_grad()
        # termination_actor_loss.backward()
        # self.actor_optimizer.step()
        #TODO 完善评价指标的计算
        # result = 1
        #self.content_mapping_optimizer.zero_grad()
        #content_mapping_loss.backward()
        #self.content_mapping_optimizer.step()

        # NOTE: Do NOT call hard_update() here!
        # Official implementation calls it here, but we optimize termination_critic_loss in trainer AFTER this returns
        # If we call hard_update() here, the termination_critic gradient update will be overwritten
        # hard_update() will be called in optimize() instead
        # self.hard_update()

        return termination_critic_loss


    def get_reward(self, target_user, item_embedding, state, action, dones):
        #check if predicted action in the action list
        '''
        expanded_tensor = action.expand(-1, action_list.size(1))
        comparison = (action_list == expanded_tensor)
        if_in_action_list = (~comparison.any(dim=1, keepdim=True)).float()

        # check if predicted action in the target_user
        expanded_tensor = action.expand(-1, target_user.size(1))
        comparison = (target_user == expanded_tensor)
        if_in_target_user = comparison.any(dim=1, keepdim=True).float()

        weight = torch.mul(item_embedding, if_in_action_list)
        reward = weight + if_in_target_user
        '''
        with torch.no_grad():
            similarity1 = torch.norm((item_embedding - state),p=2, dim=1, keepdim=True)
            user_embedding = self.user_embedding[action]
            next_state = state + user_embedding * self.transition_rate
            similarity2 = torch.norm((item_embedding - next_state), p=2, dim=1, keepdim=True)

            target_score = torch.matmul(item_embedding, self.embeddingtable.T)
            top_k_score, index = torch.topk(target_score, 10, dim=-1)

            state_score = torch.matmul(state, self.embeddingtable.T)
            top_k_state_score = torch.gather(state_score, -1, index)

            next_state_score = torch.matmul(next_state, self.embeddingtable.T)
            top_k_next_state_score = torch.gather(next_state_score, -1, index)
            differ_score = torch.abs(top_k_score - top_k_state_score) - torch.abs(top_k_score - top_k_next_state_score)

            log_discount = torch.log2(torch.tensor([i + 2 for i in range(10)])).to(self.device)
            differ_score = differ_score / log_discount

            reward1 = self.weight * (similarity1 - similarity2).squeeze() + (1 - self.weight) * differ_score.mean(dim = -1)


            #mask = (similarity2 < self.sim_distance).float().squeeze() * 100
            #reward2 = similarityb - similaritya

            #reward1 = (action == self.n_user - 1).float() * (similarity2 < self.sim_distance).float() + reward1
            reward = (reward1 - self.reward_cost) * (1 - dones.float())   # + reward2 + punishment
            #reward = reward

            #scores_next = self.full_sort_predict(next_state)
            #scores = self.full_sort_predict(state)
            #reward2 = utils.hit_score(target_user, scores_next, 10, sum=False) - utils.hit_score(target_user, scores, 10, sum=False)
            #reward3 = utils.ndcg_score(target_user, scores_next, 10, sum=False) - utils.ndcg_score(target_user, scores, 10, sum=False)

        return reward

    def infer(self, content):
        action_list = None
        dones = torch.zeros(len(content),dtype=torch.bool).to(self.device)
        state = self.content_mapper(content)
        state_time = torch.zeros(len(content), dtype=torch.float32).to(self.device) + self.max_time
        length= 0
        pre_dones = 0
        for i in range(self.max_time):
            with torch.no_grad():
                index_state = torch.concat((state, state_time.unsqueeze(dim=1)), dim=1)
                action = self.actor(index_state, is_training= False)
                state = self.state_transition(state, action, dones, is_training=False)
                if action_list == None:
                    action_list = action
                else:
                    action_list = torch.cat([action_list,action],dim=-1)
                dones = self.check_dones(action, dones)
            if i == self.max_time - 1:
                now_dones = len(content)
            else:
                now_dones = (dones == True).sum()
            length += (now_dones - pre_dones) * (i + 1)
            pre_dones = now_dones
        avg_length = length / len(content)

        return state,action_list

    def state_transition(self, state, action, dones, is_training = False):
        with torch.no_grad():
            user_embedding = self.user_embedding[action]
            if is_training:
                user_embedding = user_embedding * (1 - dones.float()).unsqueeze(dim=1)
                next_state = state + user_embedding * self.transition_rate + torch.randn_like(state).to(
                    self.device) * self.noise_rate
                # next_state = state - self.transition_rate * 2 * (state - user_embedding)
            else:
                user_embedding = user_embedding * (1 - dones.float()).unsqueeze(dim=1)
                # next_state = state - self.transition_rate * 2 * (state - user_embedding)
                next_state = state + user_embedding * self.transition_rate
        #current_state_rep = state[:, : len(state[0])]
        #current_index = state[:,-1]
        #next_state_rep = current_state_rep + user_embedding * self.transition_rate
        #next_index = current_index - 1
        #next_state = torch.concat((next_state_rep, next_index), dim=0)
        #next_state = state + user_embedding * self.transition_rate

        return next_state

    def check_dones(self, action, dones):
        dones_index = torch.zeros(len(dones)) + self.n_user - 1
        dones_index = dones_index.to(self.device)
        if_same = dones_index.eq(action)
        dones = dones|if_same
        return dones

    def buffer_clear(self):
        self.buffer.clear()

    def full_sort_predict(self, item_embedding):
        all_user_embedding = self.user_embedding[:-1] #最后一项是终止token
        score = torch.matmul(item_embedding, all_user_embedding.T)
        return score

    def get_pred_MLP(self, path):
        self.content_mapper.load_state_dict(torch.load(path))

    def get_ranked_rating(self, ratings, k):
        top_score, top_item_index = ratings.topk(k, dim=1, largest=True)
        return top_score, top_item_index

    def get_user_rating(self, uids, iids, uemb, iemb):
        out_rating = torch.zeros((len(uids), len(iids)), dtype=torch.float32).to(self.device)
        warm_rating = torch.matmul(uemb[uids], iemb[self.warm_item_ids].T)
        out_rating[:, self.warm_item_ids] = warm_rating
        cold_rating = torch.matmul(uemb[uids], iemb[self.cold_item_ids].T)
        out_rating[:, self.cold_item_ids] = cold_rating
        return out_rating

    def get_item_emb(self, item_content, cold_item_ids):
        # self.warm_item_ids = warm_item_ids
        self.cold_item_ids = cold_item_ids
        item_emb = self.item_embedding
        out_emb = copy.deepcopy(item_emb)
        out_emb[cold_item_ids],_ = self.infer(item_content)
        #out_emb[cold_item_ids], _ = self.infer_without_repeating(item_content[cold_item_ids])
        #out_emb[cold_item_ids], _ = self.beam_search_generate2(item_content[cold_item_ids])

        return out_emb

    def get_item_emb_step_by_step(self, item_content, warm_item_ids, cold_item_ids):
        self.warm_item_ids = warm_item_ids
        self.cold_item_ids = cold_item_ids
        item_emb = self.item_embedding
        cold_item_list,_ = self.infer_step_by_step(item_content[cold_item_ids])
        out_emb_list = []
        for cold_item_embedding in cold_item_list:
            out_emb = copy.deepcopy(item_emb)
            out_emb[cold_item_ids] = cold_item_embedding
            out_emb_list.append(out_emb)
        #out_emb[cold_item_ids], _ = self.infer_without_repeating(item_content[cold_item_ids])
        #out_emb[cold_item_ids], _ = self.beam_search_generate2(item_content[cold_item_ids])

        return out_emb_list

    def get_user_emb(self):
        return self.user_embedding[:-1]

    def infer2(self, content, item_embedding):
        action_list = None
        reward_list = None
        distance_list = None
        dones = torch.zeros(len(content),dtype=torch.bool).to(self.device)
        state_time = torch.zeros(len(content), dtype=torch.float32).to(self.device) + self.max_time
        state = self.content_mapper(content)
        length= 0
        pre_dones = 0
        for i in range(self.max_time):
            with torch.no_grad():
                index_state = torch.concat((state, state_time.unsqueeze(dim=1)),dim=1)
                action = self.actor(index_state, is_training= False)
                next_state = self.state_transition(state, action, dones, is_training = False)
                reward = torch.cosine_similarity(item_embedding, next_state) - torch.cosine_similarity(item_embedding, state)
                distance = torch.norm((item_embedding - next_state),p=2, dim=1, keepdim=True)
                if action_list == None:
                    action_list = action.unsqueeze(dim=1)
                    reward_list = reward.unsqueeze(dim=1)
                    distance_list = distance.unsqueeze(dim=1)
                else:
                    action_list = torch.cat([action_list,action.unsqueeze(dim=1)], dim=-1)
                    reward_list = torch.cat([reward_list,reward.unsqueeze(dim=1)], dim=-1)
                    distance_list = torch.cat([distance_list,distance.unsqueeze(dim=1)], dim=-1)
                dones = self.check_dones(action, dones)
            if i == self.max_time:
                now_dones = len(content)
            else:
                now_dones = (dones == True).sum()
            length += (now_dones - pre_dones) * (i + 1)
            pre_dones = now_dones
            state = next_state
            state_time = state_time - 1
        avg_length = length / len(content)

        return state,action_list,reward_list,distance_list.squeeze()

    def sample_from_negative_distance6(self, state, target_state, i, state_time, action_list):
        """
        Memory-optimized version: returns sparse indices instead of dense mask.
        This avoids storing [batch_size, n_user] tensors in buffer.
        """
        batch_size = len(state)
        device = self.device

        distance_vector = target_state - state
        norms = torch.norm(self.user_embedding, p=2, dim=-1, keepdim=True)
        norm_mat = self.user_embedding / norms
        sim = torch.matmul(distance_vector / torch.norm(distance_vector, p=2, dim=-1,keepdim=True), norm_mat.T).detach()

        state_score = torch.matmul(target_state, self.user_embedding[:-1].T).detach()

        _, topk_user = state_score.topk(self.k2, dim=1, largest=True)

        dones = torch.zeros(batch_size, dtype=torch.int64, device=device) + self.n_user - 1
        _, positive_sample = sim.topk(self.k, dim=1, largest=True)

        negative_sample = torch.randint(low=0, high=self.n_user - 1, size=(batch_size, self.negative_k), device=device)
        negative_sample = torch.concat((negative_sample, dones.unsqueeze(dim=-1)), dim=-1)

        # Build mask for action sampling (temporary, not stored)
        mask_pos = torch.zeros(batch_size, self.n_user, dtype=torch.bool, device=device)
        mask_neg = torch.zeros(batch_size, self.n_user, dtype=torch.bool, device=device)
        mask_user = torch.zeros(batch_size, self.n_user, dtype=torch.bool, device=device)

        mask_pos.scatter_(1, positive_sample, True)
        mask_neg.scatter_(1, negative_sample, True)
        mask_user.scatter_(1, topk_user, True)

        mask = mask_pos & mask_user
        empty_rows = ~mask.any(dim=-1)
        mask[empty_rows] = mask_pos[empty_rows]
        mask = mask | mask_neg

        index_state = torch.concat((state, state_time.unsqueeze(dim=1)), dim=1)
        sample_probs = self.target_actor.state_probs(index_state)

        _, max_index = sample_probs.topk(1, dim=-1)
        random_num = (torch.rand(max_index.size(), device=device) > 0.8)
        max_index = max_index * random_num

        mask_max = torch.zeros(batch_size, self.n_user, dtype=torch.bool, device=device)
        mask_max.scatter_(1, max_index, True)
        mask = mask & ~mask_max

        masked_probs = sample_probs * mask
        masked_probs = masked_probs / masked_probs.sum(dim=-1, keepdim=True)

        sampler = Categorical(masked_probs)
        action = sampler.sample()

        # Return sparse indices instead of dense mask (memory efficient for buffer storage)
        # These indices can reconstruct the mask later in optimize()
        mask_indices = (positive_sample.detach(), negative_sample.detach(),
                       topk_user.detach(), max_index.detach())

        return action, mask_indices

    def infer_step_by_step(self, content):
        action_list = None
        dones = torch.zeros(len(content),dtype=torch.bool).to(self.device)
        state = self.content_mapper(content)
        state_time = torch.zeros(len(content), dtype=torch.float32).to(self.device) + self.max_time
        length= 0
        pre_dones = 0
        embedding_list = []
        for i in range(self.max_time):
            with torch.no_grad():
                embedding_list.append(state)
                index_state = torch.concat((state, state_time.unsqueeze(dim=1)), dim=1)
                action = self.actor(index_state, is_training= False)
                state = self.state_transition(state, action, dones, is_training=False)
                if action_list == None:
                    action_list = action
                else:
                    action_list = torch.cat([action_list,action],dim=-1)
                dones = self.check_dones(action, dones)
            if i == self.max_time - 1:
                now_dones = len(content)
            else:
                now_dones = (dones == True).sum()
            length += (now_dones - pre_dones) * (i + 1)
            pre_dones = now_dones
        avg_length = length / len(content)

        return embedding_list,action_list


class USIMMLP(ColdItemStartModel):
    def __init__(self, 
                 model_name="usim-mlp",
                 dataset_config=None,
                 model_config=None, 
                 **kwargs):
        super(USIMMLP, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.content_dim = self.side_info_dim
        self.mlp_hidden_dim = self.model_config.get("mlp_hidden_dim", 100)
        # self.item_embedding_dim = self.model_config.get("backbone_emb_dim")
        self.dropout_rate = self.model_config.get("dropout_rate", 0.001)

    def _build(self):
        self.item_embedding_dim = self.all_items_emb.shape[1]
        self.fc1 = torch.nn.Linear(self.content_dim, self.mlp_hidden_dim)
        self.fc2 = torch.nn.Linear(self.mlp_hidden_dim, self.item_embedding_dim)
        self.dropout = torch.nn.Dropout(p=self.dropout_rate)
    
    def forward(self, content):
        score = F.relu(self.fc1(content))
        return self.fc2(score)

    def loss_forward(self, content):
        score = F.relu(self.dropout(self.fc1(content)))
        return self.fc2(score)

    def loss(self, item_embedding, content):
        content_emb = self.loss_forward(content)
        #loss = - torch.cosine_similarity(content_emb, item_embedding)
        loss = torch.norm((item_embedding - content_emb), p=2, dim=1, keepdim=True)
        return loss.mean()

    def get_item_emb(self, cold_item_content):
        # out_emb = copy.deepcopy(item_emb)
        # out_emb[cold_item_ids] = self.forward(item_content[cold_item_ids])
        # return out_emb
        return self.forward(cold_item_content)

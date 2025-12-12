from .base import ColdItemStartModel
from utils.criterion import bpr_criterion, mse_cold_items, l2_reg_norm

import torch
import torch.nn as nn
import torch.nn.functional as F


##########################################################################
# GAR: Generator-Adversarial Regularizer
# from https://github.com/johnnyjana730/GAR
class GAR(ColdItemStartModel):
    def __init__(self,
                model_name="gar",
                dataset_config=None,
                model_config=None,
                **kwargs):
        super(GAR, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.num_user = self.dataset_config.get('all_num_users')
        self.num_item = self.dataset_config.get('all_num_items')

        # GAR hyperparameters
        self.alpha = self.model_config.get('alpha', 0.05)  # similarity weight
        self.beta = self.model_config.get('beta', 0.1)     # negative sample weight
        self.g_lr = self.model_config.get('g_lr', 1e-3)
        self.d_lr = self.model_config.get('d_lr', 1e-3)
        self.g_drop = self.model_config.get('g_drop', 0.1)
        self.d_drop = self.model_config.get('d_drop', 0.5)
        self.g_layer = self.model_config.get('g_layer', [200, 200])
        self.d_layer = self.model_config.get('d_layer', [200, 200])
        self.g_act = self.model_config.get('g_act', 'tanh')
        self.d_act = self.model_config.get('d_act', 'tanh')
        self.d_steps = self.model_config.get('d_steps', 1)  # discriminator update steps
        self.g_steps = self.model_config.get('g_steps', 1)  # generator update steps

        # Placeholders for embeddings
        self.user_emb = None
        self.item_emb = None
        self.emb_dim = None

    def build(self):
        """Build Generator and Discriminator"""
        # Generator: content -> embedding (output should be emb_dim)
        self.generator = GARMLP(
            input_dim=self.dim_feat,
            hidden_dims=self.g_layer + [self.emb_dim],  # Add final layer to match emb_dim
            act=self.g_act,
            drop_rate=self.g_drop,
            bn_first=False
        )

        # Discriminator: (user_emb, item_emb) -> score
        self.d_user_mlp = GARMLP(
            input_dim=self.emb_dim,
            hidden_dims=self.d_layer,
            act=self.d_act,
            drop_rate=self.d_drop,
            bn_first=True
        )

        self.d_item_mlp = GARMLP(
            input_dim=self.emb_dim,
            hidden_dims=self.d_layer,
            act=self.d_act,
            drop_rate=self.d_drop,
            bn_first=True
        )

    def init_cold_items_feature(self, dataset):
        """Initialize cold items feature and build model"""
        self.all_items_feature = dataset.get_all_items_feature_tensor().to(self.device)
        self.cold_items = dataset.cold_item_list
        self.warm_items = dataset.warm_item_list
        self.dim_feat = self.side_info_dim

    def set_pretrained_embeddings(self, user_emb, item_emb):
        """Set pretrained user and item embeddings from backbone model"""
        self.user_emb = user_emb.to(self.device)  # shape: (num_user, emb_dim)
        self.item_emb = item_emb.to(self.device)  # shape: (num_item, emb_dim)
        self.emb_dim = user_emb.size(-1)
        self.build()

    def forward_generator(self, content):
        """
        Generate item embeddings from content features
        Args:
            content: (batch_size, content_dim)
        Returns:
            gen_emb: (batch_size, emb_dim)
        """
        gen_emb = self.generator(content)
        return gen_emb

    def forward_discriminator(self, user_emb, item_emb):
        """
        Discriminate user-item pairs
        Args:
            user_emb: (batch_size, emb_dim)
            item_emb: (batch_size, emb_dim)
        Returns:
            score: (batch_size,)
        """
        user_h = self.d_user_mlp(user_emb)
        item_h = self.d_item_mlp(item_emb)
        score = torch.sum(user_h * item_h, dim=-1)
        return score

    def discriminator_loss(self, user_emb, pos_item_emb, neg_item_emb, content):
        """
        Discriminator loss: distinguish real vs fake vs negative
        Args:
            user_emb: (batch_size, emb_dim)
            pos_item_emb: (batch_size, emb_dim) - real positive embeddings
            neg_item_emb: (batch_size, emb_dim) - real negative embeddings
            content: (batch_size, content_dim)
        Returns:
            d_loss: scalar
        """
        batch_size = user_emb.size(0)

        # Tile user embeddings to match [real, neg, fake]
        user_emb_tiled = user_emb.repeat(3, 1)  # (3*batch_size, emb_dim)

        # Generate fake embeddings
        with torch.no_grad():
            fake_item_emb = self.forward_generator(content)

        # Concatenate real, neg, fake embeddings
        item_emb_all = torch.cat([pos_item_emb, neg_item_emb, fake_item_emb], dim=0)  # (3*batch_size, emb_dim)

        # Get discriminator scores
        D_out = self.forward_discriminator(user_emb_tiled, item_emb_all)  # (3*batch_size,)
        D_out = D_out.view(3, batch_size).t()  # (batch_size, 3)

        real_logit = D_out[:, 0:1]  # (batch_size, 1)
        neg_logit = D_out[:, 1:2]   # (batch_size, 1)
        fake_logit = D_out[:, 2:3]  # (batch_size, 1)

        # D loss: real > (1-beta)*fake + beta*neg
        d_loss = F.binary_cross_entropy_with_logits(
            real_logit - (1 - self.beta) * fake_logit - self.beta * neg_logit,
            torch.ones_like(real_logit)
        )

        return d_loss

    def generator_loss(self, user_emb, pos_item_emb, content):
        """
        Generator loss: fool discriminator + similarity to real embeddings
        Args:
            user_emb: (batch_size, emb_dim)
            pos_item_emb: (batch_size, emb_dim) - real embeddings
            content: (batch_size, content_dim)
        Returns:
            g_loss: scalar
            sim_loss: scalar
        """
        # Generate fake embeddings
        fake_item_emb = self.forward_generator(content)

        # Fool discriminator
        g_out = self.forward_discriminator(user_emb, fake_item_emb)

        # Get real score for comparison
        with torch.no_grad():
            d_out = self.forward_discriminator(user_emb, pos_item_emb)

        # GAN loss: fool discriminator
        gan_loss = F.binary_cross_entropy_with_logits(
            g_out.unsqueeze(1) - d_out.unsqueeze(1),
            torch.ones_like(g_out.unsqueeze(1))
        )

        # Similarity loss: L1 distance to real embeddings
        sim_loss = torch.mean(torch.abs(fake_item_emb - pos_item_emb))

        # Combined generator loss
        g_loss = (1.0 - self.alpha) * gan_loss + self.alpha * sim_loss

        return g_loss, sim_loss

    def train_discriminator(self, user_emb, pos_item_emb, neg_item_emb, content):
        """
        Training step for discriminator
        Returns:
            d_loss: scalar tensor
        """
        d_loss = self.discriminator_loss(user_emb, pos_item_emb, neg_item_emb, content)
        return d_loss

    def train_generator(self, user_emb, pos_item_emb, content):
        """
        Training step for generator
        Returns:
            g_loss: scalar tensor
            sim_loss: scalar tensor
        """
        g_loss, sim_loss = self.generator_loss(user_emb, pos_item_emb, content)
        return g_loss, sim_loss

    def get_item_embeddings(self, content, item_emb):
        """
        Get transformed item embeddings (cold items use generator)
        Args:
            content: (num_item, content_dim) - all item features
            item_emb: (num_item, emb_dim) - pretrained embeddings
        Returns:
            out_emb: (num_item, emb_dim) - transformed embeddings
        """
        out_emb = item_emb.clone()

        # Generate embeddings for cold items
        with torch.no_grad():
            cold_item_features = content[self.cold_items]
            cold_item_emb = self.forward_generator(cold_item_features)
            out_emb[self.cold_items] = cold_item_emb

        # Transform all embeddings through discriminator's item MLP
        with torch.no_grad():
            out_emb = self.d_item_mlp(out_emb)

        return out_emb

    def get_user_embeddings(self, user_emb):
        """
        Transform user embeddings through discriminator's user MLP
        Args:
            user_emb: (num_user, emb_dim)
        Returns:
            trans_user_emb: (num_user, d_layer[-1])
        """
        with torch.no_grad():
            trans_user_emb = self.d_user_mlp(user_emb)
        return trans_user_emb

    def get_user_rating(self, user_ids, item_ids, user_emb, item_emb):
        """
        Get user ratings for items
        Args:
            user_ids: (batch_size,)
            item_ids: (num_items,)
            user_emb: (num_user, emb_dim)
            item_emb: (num_item, emb_dim)
        Returns:
            ratings: (batch_size, num_items)
        """
        user_batch_emb = user_emb[user_ids]  # (batch_size, emb_dim)
        item_batch_emb = item_emb[item_ids]  # (num_items, emb_dim)
        ratings = torch.matmul(user_batch_emb, item_batch_emb.t())  # (batch_size, num_items)
        return ratings


class GARMLP(nn.Module):
    """
    Multi-layer perceptron with batch normalization and dropout for GAR
    Matches the original TensorFlow implementation
    """
    def __init__(self, input_dim, hidden_dims, act='tanh', drop_rate=0.1, bn_first=True):
        super(GARMLP, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.act = act
        self.drop_rate = drop_rate
        self.bn_first = bn_first

        layers = []

        # First batch norm (optional)
        if bn_first:
            layers.append(nn.BatchNorm1d(input_dim))

        # First layer
        layers.append(nn.Linear(input_dim, hidden_dims[0]))

        # Hidden layers
        for i in range(1, len(hidden_dims)):
            # Activation
            if act == 'relu':
                layers.append(nn.LeakyReLU(negative_slope=0.01))
            # Batch normalization
            layers.append(nn.BatchNorm1d(hidden_dims[i-1]))
            # Activation (tanh after BN)
            if act == 'tanh':
                layers.append(nn.Tanh())
            # Dropout
            layers.append(nn.Dropout(p=drop_rate))
            # Linear layer
            layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


# from https://github.com/YuanchenBei/ColdRec/blob/main/model/GAR.py
class GARv2(ColdItemStartModel):
    def __init__(self,
                model_name="gar2",
                dataset_config=None,
                model_config=None,
                **kwargs):
        super(GARv2, self).__init__(model_name, dataset_config, model_config, **kwargs)

        self.latent_size = self.model_config.get('latent_dim', 64)
        self.alpha = float(self.model_config.get('alpha', 0.5))
        self.beta = float(self.model_config.get('beta', 0.1))  
        self.reg = float(self.model_config.get('l2_lambda', 1e-4))
        
    def build(self):
        self.generator = nn.Sequential(
            nn.Linear(self.content_dim, 2 * self.latent_size),
            nn.Tanh(),
            nn.Linear(2 * self.latent_size, self.latent_size),
            nn.Tanh(),
        )

    def _init_model(self, dataset, user_emb, item_emb):
        """Initialize cold items feature and build model"""
        self.all_items_feature = dataset.get_all_items_feature_tensor().to(self.device)
        self.cold_items = dataset.cold_item_list
        self.content_dim = self.side_info_dim
        self.user_embedding = user_emb  # pretrained user embeddings
        self.item_embedding = item_emb  # pretrained item embeddings
        
        self.build()
        
    def get_training_embs(self, uid, iid, nid):
        user_emb = self.user_embedding[uid]
        pos_item_emb = self.item_embedding[iid]
        neg_item_emb = self.item_embedding[nid]
        gen_emb = self.generator(self.all_items_feature[iid])

        return user_emb, pos_item_emb, neg_item_emb, gen_emb

    def forward(self):
        return self.user_embedding, self.item_embedding

    def generate_item_emb(self, gen_idx):
        return self.generator(self.all_items_feature[gen_idx])
    
    def get_user_cold_item_embedding(self):
        cold_items_emb = self.generator(self.all_items_feature[self.cold_items])
        return self.user_embedding, cold_items_emb
    
    def loss(self, users, pos_items, neg_items):
        user_rec_emb, pos_rec_emb, neg_rec_emb, gen_rec_emb = self.get_training_embs(users, pos_items, neg_items)
        gen_loss = (1 - self.alpha) * bpr_criterion(user_rec_emb, gen_rec_emb, pos_rec_emb) + self.alpha * mse_cold_items(gen_rec_emb, pos_rec_emb)

        rec_loss = (1 - self.beta) * bpr_criterion(user_rec_emb, pos_rec_emb, gen_rec_emb) + self.beta * bpr_criterion(user_rec_emb, pos_rec_emb, neg_rec_emb)
        batch_loss = gen_loss + rec_loss + l2_reg_norm(self.reg, user_rec_emb, pos_rec_emb, neg_rec_emb, gen_rec_emb)

        return batch_loss, rec_loss, gen_loss

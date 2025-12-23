from .base import BaseComponent, ColdItemStartModel

import torch
import torch.nn as nn
from torch.autograd import Variable
from sklearn.cluster import KMeans


class EncoderBlock(BaseComponent):
    def __init__(self, input_dim, output_dim):
        super(EncoderBlock, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, input, out=False):
        output = self.linear(input)
        return output


class Encoder(BaseComponent):
    def __init__(self, latent_dim, layer, z_size, si_dim):
        super(Encoder, self).__init__()
        self.size = latent_dim
        # layers = []
        # for i in range(layer):
        #     layers.append(EncoderBlock(input_dim=self.size, output_dim=64))
        #     self.size = latent_dim
        # self.inference = nn.Sequential(*layers)

        self.fc = nn.Sequential(nn.Linear(in_features=(z_size + si_dim), out_features=(latent_dim), bias=False),
                                nn.BatchNorm1d(num_features=latent_dim),
                                nn.Tanh())
        self.l_mu = nn.Linear(in_features= self.size, out_features=z_size)
        self.l_var = nn.Linear(in_features= self.size, out_features=z_size)

        self.l_mu_zgc = nn.Linear(in_features= si_dim, out_features=z_size)
        self.l_var_zgc = nn.Linear(in_features= si_dim, out_features=z_size)

    def forward(self, warm, side_information):
        # warm = self.inference(warm)
        
        mu_zgc = self.l_mu_zgc(side_information)
        logvar_zgc = self.l_var_zgc(side_information)

        warm = torch.cat((side_information, warm), 1)
        warm = self.fc(warm)
        mu = self.l_mu(warm)
        logvar = self.l_var(warm)
        return mu, logvar, mu_zgc, logvar_zgc


class DecoderBlock(BaseComponent):
    def __init__(self, input_dim, output_dim):
        super(EncoderBlock, self).__init__()

        self.linear = nn.Linear(input_dim, output_dim)
        # self.bn = nn.BatchNorm1d(num_features=dim_out, momentum=0.01, eps=0.001)

    def forward(self, input, out=False):
        output = self.linear(input)
        ten_out = output
        # output = self.bn(output)
        # warm = F.relu(warm, False)
        # output = torch.tanh(output)
        # if out=True return intermediate output for reconstruction error
        if out:
            return output, ten_out
        return output


class Decoder(BaseComponent):
    def __init__(self, z_size, latent_dim, layer, si_dim):
        super(Decoder, self).__init__()

        # start from B * z_size
        # concatenate one hot encoded class vector
        self.fc = nn.Sequential(nn.Linear(in_features=(z_size + si_dim), out_features=(latent_dim), bias=False),
                                nn.BatchNorm1d(num_features=latent_dim),
                                nn.Tanh())
        self.size = latent_dim
        layers = []
        for i in range(layer):
            layers.append(EncoderBlock(input_dim=self.size, output_dim=latent_dim))
            self.size = latent_dim

        self.geneator = nn.Sequential(*layers)

    def forward(self, z, side_information):
        z_cat = torch.cat((side_information, z), 1)
        rec_warm = self.fc(z_cat)
        rec_warm = self.geneator(rec_warm)
        return rec_warm


class GoRec(ColdItemStartModel):
    def __init__(self, 
                 model_name="gorec",
                 dataset_config=None,
                 model_config=None, 
                 **kwargs):
        super(GoRec, self).__init__(model_name, dataset_config, model_config, **kwargs)

        # latent space size
        # self.latent = self.model_config.get("latent_dim", 64)

    def _build(self):
        self.latent = self.all_items_emb.shape[1]
        # self.z_size = self.model_config.get("latent_dim", 64)
        self.z_size = self.all_items_emb.shape[1]
        self.encoder = Encoder(
            latent_dim=self.latent, 
            layer=self.model_config.get("encoder_layer", 0), 
            z_size=self.z_size, 
            si_dim=self.side_info_dim
        )
        # self.de_dim_layer = nn.Linear(in_features=si_dim, out_features=si_dim//2)
        # si_dim = si_dim//2
        self.decoder = Decoder(
            z_size=self.z_size, 
            latent_dim=self.latent, 
            layer=self.model_config.get("decoder_layer", 0), 
            si_dim=self.side_info_dim
        )
        self.dropout = nn.Dropout(p=self.model_config.get("dropout", 0.3))

    def forward(self, warm, side_information, gen_size=10):
        # side_information = self.de_dim_layer(side_information)
        # side_information = torch.tanh(side_information)
        side_information = torch.nn.functional.normalize(side_information)
        if self.training:
            original = warm

            # encode
            mu, log_variances, mu_zgc, log_variances_zgc = self.encoder(warm, side_information)

            # we need true variance not log
            variances = torch.exp(log_variances * 0.5)
            variances_zgc = torch.exp(log_variances_zgc * 0.5)

            # sample from gaussian
            sample_from_normal = Variable(torch.randn(len(warm), self.z_size).to(self.device), requires_grad=True)
            sample_from_normal_zgc = Variable(torch.randn(len(warm), self.z_size).to(self.device), requires_grad=True)

            # shift and scale using mean and variances
            z = sample_from_normal * variances + mu
            zgc = sample_from_normal_zgc * variances_zgc + mu_zgc

            # decode tensor
            side_information = self.dropout(side_information)
            rec_warm = self.decoder(z, side_information)

            return rec_warm, mu, log_variances, z, zgc, mu_zgc, log_variances_zgc
        else:
            if warm is None:
                # just sample and decode
                z = Variable(torch.randn(gen_size, self.z_size).to(self.device), requires_grad=False)
            
            else:
                mu, log_variances, _, _ = self.encoder(warm, side_information)
                # torch.save(mu, os.path.join(self.env.DATA_PATH, f'z_u{self.env.args.uni_coeff}_{self.env.args.dataset}.pt'))

                # _, _, mu, log_variances = self.encoder(warm, side_information)
                # we need true variance not log
                variances = torch.exp(log_variances * 0.5)

                # sample from gaussian
                sample_from_normal = Variable(torch.randn(len(warm), self.z_size).to(self.device), requires_grad=True)

                # shift and scale using mean and variances
                # z = sample_from_normal * variances + mu
                z =  mu

            # decode tensor
            rec_warm = self.decoder(z, side_information)
            return rec_warm

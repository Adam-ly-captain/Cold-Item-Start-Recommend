from .base import BaseTrainer
from utils.rand import torch_uniform

import tqdm
import torch
from torchvision.utils import save_image
import os


class GANTrainer(BaseTrainer):
    def __init__(self, models, **kwargs):
        super(GANTrainer, self).__init__(models, **kwargs)
        
        self.g_optimizer = self.optimizers[0]
        self.d_optimizer = self.optimizers[1]
        
        self.g_model = models[0]
        self.d_model = models[1]
        
        self.lambda_ = self.model_config.get("lambda", 10.0)
        self.d_iters = self.model_config.get("d_iters", 5)
        self.latent_dim = self.model_config.get("latent_dim", 20)
        
    def d_loss(self, z, y):
        z = z.flatten(start_dim=1, end_dim=-1)
        
        # 1. interpolation
        eps = torch.rand(y.size(0), 1, device=y.device)
        y_inter = eps * z.detach() + (1 - eps) * y.detach()
        y_inter.requires_grad_(True)

        # 2. Critic score
        d_real = self.d_model(z)
        d_fake = self.d_model(y)
        d_inter = self.d_model(y_inter)

        # 3. Gradient penalty: ∇x D(x)
        grad = torch.autograd.grad(
            outputs=d_inter,
            inputs=y_inter,
            grad_outputs=torch.ones_like(d_inter),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        grad_norm = grad.reshape(grad.size(0), -1).norm(2, dim=1)

        gp = ((grad_norm - 1) ** 2).mean()

        # 4. Final WGAN-GP loss
        d_loss = d_fake.mean() - d_real.mean() + self.lambda_ * gp

        return d_loss
        
    def g_loss(self, y):
        g_loss = - self.d_model(y).mean()
        return g_loss

    def fit(self):
        self.g_model.train()
        self.d_model.train()
        d_total_loss = 0
        g_total_loss = 0

        self.log(f"Starting training ...", mode='train')
        for epoch in range(self.g_model.current_epoch, self.num_epochs):
            g_epoch_loss = 0
            d_epoch_loss = 0
            for batch in tqdm.tqdm(self.train_loader, desc="Training"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                d_epoch_loss_tmp = 0
                for _ in range(self.d_iters):
                    self.d_optimizer.zero_grad()
                    
                    y = self.g_model(torch_uniform((data.shape[0], self.latent_dim), down=-1, up=1, device=self.device)).detach()
                    d_loss = self.d_loss(z=data, y=y)
                    
                    d_loss.backward()
                    # gradient clipping
                    if self.max_grad_norm:
                        torch.nn.utils.clip_grad_norm_(self.d_model.parameters(), max_norm=self.max_grad_norm)
                        
                    self.d_optimizer.step()
                    
                    d_epoch_loss_tmp += d_loss.item()
                
                d_epoch_loss += d_epoch_loss_tmp / self.d_iters
                    
                self.g_optimizer.zero_grad()
                
                y = self.g_model(torch_uniform((data.shape[0], self.latent_dim), down=-1, up=1, device=self.device))
                g_loss = self.g_loss(y)
                
                g_loss.backward()
                # gradient clipping
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.g_model.parameters(), max_norm=self.max_grad_norm)
                    
                self.g_optimizer.step()
                    
                g_epoch_loss += g_loss.item()

            self.log(f"Epoch {epoch + 1}/{self.num_epochs} - G_Loss: {g_epoch_loss / len(self.train_loader)} - D_Loss: {d_epoch_loss / len(self.train_loader)}", mode='train')
            d_total_loss += d_epoch_loss
            g_total_loss += g_epoch_loss
            
            self.g_model.current_epoch = epoch + 1
            self.d_model.current_epoch = epoch + 1
            self.overall_gradient_norm(log=True)
            
            if (epoch + 1) % self.eval_interval == 0:
                g_test_loss = self.test()
                self.log(f"Epoch {epoch + 1}/{self.num_epochs} - G Test Loss: {g_test_loss}", mode='test')
                self.g_model.save(model_alias_name='GAN-Generator')
                self.d_model.save(model_alias_name='GAN-Discriminator')

        return d_total_loss / self.num_epochs, g_total_loss / self.num_epochs
        
    def test(self):
        self.g_model.eval()
        self.d_model.eval()
        is_saved = False
        # d_total_loss = 0
        g_total_loss = 0
        with torch.no_grad():
            self.log(f"Starting testing ...", mode='test')
            for batch in tqdm.tqdm(self.test_loader, desc="Testing"):
                data, labels = batch
                data, labels = data.to(self.device), labels.to(self.device)

                y = self.g_model(torch_uniform((data.shape[0], self.latent_dim), down=-1, up=1, device=self.device))
                # d_loss = self.d_loss(z=data, y=y)  # gradient func can not be calculated
                g_loss = self.g_loss(y=y)
                # d_total_loss += d_loss.item()
                g_total_loss += g_loss.item()

                if not is_saved:
                    n = min(data.size(0), 5)
                    comparison = torch.cat([data[:n],
                                            y.view(-1, 28, 28)[:n]])
                    
                    save_path = self.g_model.model_config.get("rec_image_path", "./results/generated_images/")
                    if os.path.exists(save_path) is False:
                        os.makedirs(save_path, exist_ok=True)
                        
                    comparison = comparison.unsqueeze(1)
                    save_image(comparison.cpu(), f'{save_path}reconstruction_{self.g_model.current_epoch}.png', nrow=n)
                    is_saved = True
                    
        return g_total_loss / len(self.test_loader)

    def inference(self, num_images=10):
        self.g_model.eval()
        self.d_model.eval()
        with torch.no_grad():
            x_rec = self.g_model(torch_uniform((num_images, self.latent_dim), down=-1, up=1, device=self.device))
            save_path = self.g_model.model_config.get("rec_image_path", "./results/generated_images/")
            if os.path.exists(save_path) is False:
                os.makedirs(save_path, exist_ok=True)
                
            x_rec = x_rec.view(x_rec.size(0), 1, 28, 28)
            save_image(x_rec.cpu(), f'{save_path}inference_{self.g_model.current_epoch}.png', nrow=10)
            
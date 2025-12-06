import torch


def torch_uniform_like(input_tensor, down, up):
    return torch.rand_like(input_tensor, device=input_tensor.device) * (up - down) + down


def torch_uniform(shape, down, up, device="cuda"):
    return torch.rand(shape, device=device) * (up - down) + down


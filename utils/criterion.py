import torch
import torch.nn.functional as F


def get_criterion(criterion_name):
    """Returns the criterion function based on the given name."""
    criterions = {
        'bce': binary_cross_entropy_criterion,
        'ce': cross_entropy_criterion,
        'mse_seq': mse_seq,
        'mse_img': mse_pair_images,
        'mae': mae_criterion,
        'kl': kl_divergence_gaussian,
        'klv2': kl_divergence_gaussian_v2,
        'klmean': kl_div_batchmean,
        'bpr': bpr_criterion,
        'uniformity': uniformity,
        'l2': l2_regularization,
        'l2_distance': l2_distance,
        'info_nce': info_nce,
        'sim_info_nce': sim_info_nce
    }

    criterion_func = criterions.get(criterion_name.lower())
    if not criterion_func:
        raise ValueError(f"Criterion (loss function) '{criterion_name}' not recognized. Available options: {list(criterions.keys())}")

    return criterion_func


def bpr_criterion(users_emb, pos_emb, neg_emb):
    """
    Computes the Bayesian Personalized Ranking (BPR) loss.
    formula: -lnσ(x_uij) = -lnσ(ˆx_uij) = -lnσ(x_ui - x_uj)
    x_ui is item observed by user u, i.g. pos item, x_uj is unobserved item by user u, i.g. neg item
    Args:
        users_emb (torch.Tensor): The user embeddings of shape (batch_size, embedding_dim).
        pos_emb (torch.Tensor): The positive item embeddings of shape (batch_size, embedding_dim).
        neg_emb (torch.Tensor): The negative item embeddings of shape (batch_size, embedding_dim).
    """
    pos_scores = torch.mul(users_emb, pos_emb)
    pos_scores = torch.sum(pos_scores, dim=1)
    neg_scores = torch.mul(users_emb, neg_emb)
    neg_scores = torch.sum(neg_scores, dim=1)
    
    loss = torch.mean(torch.nn.functional.softplus(neg_scores - pos_scores))
    return loss


def binary_cross_entropy_criterion(output, target):
    """
    Computes the binary-cross-entropy loss between the output and target tensors.
    
    Args:
        output (torch.Tensor): The model output of shape (batch_size, x).
        target (torch.Tensor): The target tensor of shape (batch_size, y).

    Returns:
        torch.Tensor: The computed binary-cross-entropy loss.
    """
    # Reshape the output and target tensors
    output = output.view(output.size(0), -1)
    target = target.view(target.size(0), -1)

    # Compute the cross-entropy loss
    loss = torch.nn.functional.binary_cross_entropy(output, target)

    return loss


def cross_entropy_criterion(output, target, ignore_index=-100):
    """
    Computes the cross-entropy loss between the output and target tensors.
    
    Args:
        output (torch.Tensor): The model output of shape (batch_size, seq_length, vocab_size).
        target (torch.Tensor): The target tensor of shape (batch_size, seq_length).

    Returns:
        torch.Tensor: The computed cross-entropy loss.
    """
    # Reshape the output and target tensors
    output = output.view(-1, output.size(-1))
    target = target.view(-1)

    # Compute the cross-entropy loss
    loss = torch.nn.functional.cross_entropy(output, target, ignore_index=ignore_index)

    return loss


def mse_cold_items(rec_emb, src_emb):
    """
    Computes the mean squared error (MSE) loss between the recommended embeddings and target embeddings for cold items.

    Args:
        rec_emb (torch.Tensor): The reconstruction embeddings of shape (batch_size, embedding_dim).
        src_emb (torch.Tensor): The source embeddings of shape (batch_size, embedding_dim).
    Returns:
        torch.Tensor: The computed MSE loss.
    """
    loss = torch.nn.functional.mse_loss(rec_emb, src_emb)
    return loss


def mae_cold_items(rec_emb, src_emb):
    """
    Computes the mean absolute error (MAE) loss between the recommended embeddings and target embeddings for cold items.

    Args:
        rec_emb (torch.Tensor): The reconstruction embeddings of shape (batch_size, embedding_dim).
        src_emb (torch.Tensor): The source embeddings of shape (batch_size, embedding_dim).
    Returns:
        torch.Tensor: The computed MAE loss.
    """
    loss = torch.nn.functional.l1_loss(rec_emb, src_emb)
    return loss


def mse_seq(output, target):
    """
    Computes the mean squared error (MSE) loss between the output and target tensors of sequences.

    Args:
        output (torch.Tensor): The model output of shape (batch_size, seq_length, vocab_size).
        target (torch.Tensor): The target tensor of shape (batch_size, seq_length, vocab_size).

    Returns:
        torch.Tensor: The computed MSE loss.
    """
    # Reshape the output and target tensors
    output = output.view(-1, output.size(-1))
    target = target.view(-1, target.size(-1))

    # Compute the MSE loss
    loss = torch.nn.functional.mse_loss(output, target)

    return loss


def mse_pair_images(output, target):
    """
    Computes the mean squared error (MSE) loss between the output and target tensors of images.

    Args:
        output (torch.Tensor): The model output of shape (batch_size, feature_dim, feature_dim).
        target (torch.Tensor): The target tensor of shape (batch_size, feature_dim, feature_dim).

    Returns:
        torch.Tensor: The computed MSE loss.
    """
    # Reshape the output and target tensors
    output = output.view(output.size(0), -1)
    target = target.view(target.size(0), -1)

    # Compute the MSE loss
    loss = torch.nn.functional.mse_loss(output, target)

    return loss


def mae_criterion(output, target):
    """
    Computes the mean absolute error (MAE) loss between the output and target tensors.

    Args:
        output (torch.Tensor): The model output of shape (batch_size, seq_length, vocab_size).
        target (torch.Tensor): The target tensor of shape (batch_size, seq_length, vocab_size).

    Returns:
        torch.Tensor: The computed MAE loss.
    """
    # Reshape the output and target tensors
    output = output.view(-1, output.size(-1))
    target = target.view(-1, target.size(-1))

    # Compute the MAE loss
    loss = torch.nn.functional.l1_loss(output, target)

    return loss


def euclidean_distance(a, b):
    return torch.sqrt(torch.sum(torch.pow(a - b, exponent=2)))


def l2_distance(a, b):
    return torch.sum(torch.pow(a - b, exponent=2))


def l2_distance_mean(a, b):
    return torch.mean(torch.sum(torch.pow(a - b, exponent=2), dim=-1))


def kl_divergence_gaussian(q_mu, q_logvar, p_mu, p_logvar, device='cuda:0'):
    # kl(q||p), q_mu shape = (batch_size, latent_dim)
    q_var = q_logvar.exp().to(device)
    p_var = p_logvar.exp().to(device)
    mid_term = (q_var + torch.pow((q_mu - p_mu), exponent=2).to(device)) / p_var
    # mid_term = (q_var + (q_mu - p_mu) ** 2) / p_var
    batch_kl_loss = torch.sum((p_logvar - q_logvar + mid_term - 1), dim=-1) * 0.5

    return torch.mean(batch_kl_loss)


def kl_divergence_gaussian_v2(mu_q, logvar_q, mu_p, logvar_p):
    # KL(q||p) where q, p are diagonal Gaussian distributions
    # Add numerical stability by clamping logvar
    logvar_q = torch.clamp(logvar_q, min=-10, max=10)
    logvar_p = torch.clamp(logvar_p, min=-10, max=10)

    return 0.5 * torch.mean(
        torch.sum(
            logvar_p - logvar_q +
            (torch.exp(logvar_q) + (mu_q - mu_p) ** 2) / torch.exp(logvar_p) - 1,
            dim=1
        )
    )


def kl_div_batchmean(input_log_prob, target_prob, logits=False):
    # input_log_prob: log_softmax(logits)
    # target_prob: softmax(logits or one-hot)
    # input = log(Q), target = P
    if logits:
        input_log_prob = F.log_softmax(input_log_prob, dim=-1)
        target_prob = F.softmax(target_prob, dim=-1)

    # elementwise KL = P * (logP - logQ)
    kl = target_prob * (torch.log(target_prob) - input_log_prob)

    # batchmean = sum over all dims / batch size
    batch_size = input_log_prob.size(0)
    return kl.sum() / batch_size


# from https://github.com/HaoyueBai98/GoRec/blob/main/criterion.py
def uniformity(x):
    x = F.normalize(x, dim=-1)
    return torch.pdist(x, p=2).pow(2).mul(-2).exp().mean().log()


def l2_regularization(model):
    l2_loss = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad:
            l2_loss += (param ** 2).sum() / 2.0
    return l2_loss


def l2_reg_norm(reg, *args):
    emb_loss = 0
    for emb in args:
        emb_loss += torch.norm(emb, p=2) / emb.shape[0]
    return emb_loss * reg * 1 / 2


# from https://github.com/BestActionNow/CVAR/blob/main/model/warm.py
def wasserstein(mean1, log_v1, mean2, log_v2):
    p1 = torch.sum(torch.pow(mean1 - mean2, 2), 1)
    p2 = torch.sum(torch.pow(torch.sqrt(torch.exp(log_v1)) - torch.sqrt(torch.exp(log_v2)), 2), 1)
    return torch.mean(p1 + p2)


def info_nce(view1, view2, temperature):
    num_dims = len(view1.shape)
    view1, view2 = F.normalize(view1, dim=-1), F.normalize(view2, dim=-1)
    pos_score = (view1 * view2).sum(dim=-1)
    pos_score = torch.exp(pos_score / temperature)
    ttl_score = torch.matmul(view1, view2.transpose(num_dims - 2, num_dims - 1))
    ttl_score = torch.exp(ttl_score / temperature).sum(dim=-1)
    cl_loss   = - torch.log(pos_score / ttl_score)
    for _ in range(num_dims - 1):
        cl_loss = cl_loss.mean()
    return cl_loss


def sim_info_nce(user_emb, pos_items_emb, neg_items_emb, temperature):
    user_emb_norm = F.normalize(user_emb, dim=-1)
    pos_items_emb_norm = F.normalize(pos_items_emb, dim=-1)
    neg_items_emb_norm = F.normalize(neg_items_emb, dim=-1)
    pos_sim = (user_emb_norm * pos_items_emb_norm).sum(dim=-1)
    user_emb_unsqueezed = user_emb_norm.unsqueeze(1)
    neg_sim = (user_emb_unsqueezed * neg_items_emb_norm).sum(dim=-1)
    pos_scores = torch.exp(pos_sim / temperature)
    neg_scores = torch.exp(neg_sim / temperature).sum(dim=-1)
    cl_loss = - torch.log(pos_scores / (pos_scores + neg_scores))
    return torch.mean(cl_loss)

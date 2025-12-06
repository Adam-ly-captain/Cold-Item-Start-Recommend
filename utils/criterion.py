import torch


def get_criterion(criterion_name):
    """Returns the criterion function based on the given name."""
    criterions = {
        'bce': binary_cross_entropy_criterion,
        'ce': cross_entropy_criterion,
        'mse_seq': mse_seq,
        'mse_img': mse_pair_images,
        'mae': mae_criterion,
        'kl': kl_divergence_gaussian,
        'bpr': bpr_criterion
    }

    criterion_func = criterions.get(criterion_name.lower())
    if not criterion_func:
        raise ValueError(f"Criterion '{criterion_name}' not recognized. Available options: {list(criterions.keys())}")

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


def kl_divergence_gaussian(q_mu, q_logvar, p_mu, p_logvar, device='cpu'):
    # kl(q||p), q_mu size = (batch_size, latent_dim)
    q_var = q_logvar.exp().to(device)
    p_var = p_logvar.exp().to(device)
    mid_term = (q_var + torch.pow((q_mu - p_mu), exponent=2).to(device)) / p_var
    # mid_term = (q_var + (q_mu - p_mu) ** 2) / p_var
    batch_kl_loss = torch.sum((p_logvar - q_logvar + mid_term - 1), dim=-1) * 0.5

    return torch.mean(batch_kl_loss)

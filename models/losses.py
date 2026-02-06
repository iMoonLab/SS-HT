import torch
import torch.nn as nn
import torch.nn.functional as F


class SCELoss(nn.Module):
    """Squared Cosine Embedding Loss for self-supervised learning.

    This loss function measures the dissimilarity between normalized feature vectors
    using a powered cosine distance. It is particularly useful for contrastive
    learning tasks where we want to maximize similarity between positive pairs.

    Args:
        alpha: Power exponent for the loss function (default: 3). Higher values
               penalize dissimilar pairs more aggressively.

    Forward Args:
        x: First set of feature vectors [batch_size, feature_dim]
        y: Second set of feature vectors [batch_size, feature_dim]

    Returns:
        loss: Computed SCELoss value
    """
    def __init__(self, alpha: float = 3):
        super().__init__()
        self.alpha = alpha

    def forward(self, x, y):
        x = F.normalize(x, p=2, dim=-1)
        y = F.normalize(y, p=2, dim=-1)
        loss = (1 - (x * y).sum(dim=-1)).pow_(self.alpha)
        loss = loss.mean()
        return loss


def sim(z1: torch.Tensor, z2: torch.Tensor):
    """Compute cosine similarity matrix between two sets of feature vectors.

    Args:
        z1: First set of features [n, dim]
        z2: Second set of features [m, dim]

    Returns:
        Tensor: Cosine similarity matrix of shape [n, m]
    """
    z1 = F.normalize(z1)
    z2 = F.normalize(z2)
    sim = torch.mm(z1, z2.t())
    return sim


def semi_loss(z1: torch.Tensor, z2: torch.Tensor, T, op_sim, use_sim):
    """Compute the semi-supervised contrastive loss between two views.

    Args:
        z1: Features from first augmented view [batch_size, dim]
        z2: Features from second augmented view [batch_size, dim]
        T: Temperature parameter for the loss
        op_sim: Optional similarity weighting factor
        use_sim: Whether to use similarity weighting

    Returns:
        Tensor: Contrastive loss value
    """
    f = lambda x: torch.exp(x / T)
    sim1_1 = sim(z1, z1)
    sim1_2 = sim(z1, z2)
    refl_sim = f(sim1_1)
    between_sim = f(sim1_2)
    if use_sim:
        loss = -op_sim * torch.log(between_sim.diag() / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))
    else:
        loss = -torch.log(between_sim.diag() / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))
    return loss


def contrastive_loss(x1, x2, op_sim, use_sim=True):
    """Symmetric contrastive loss for self-supervised learning.

    Computes the contrastive loss in both directions and returns the average,
    ensuring symmetric treatment of the two augmented views.

    Args:
        x1: Features from first augmentation [batch_size, dim]
        x2: Features from second augmentation [batch_size, dim]
        op_sim: Optional similarity scaling factor
        use_sim: Whether to apply similarity weighting (default: True)

    Returns:
        Tensor: Mean contrastive loss
    """
    T = 0.5
    l1 = semi_loss(x1, x2, T, op_sim, use_sim)
    l2 = semi_loss(x2, x1, T, op_sim, use_sim)
    ret = (l1 + l2) * 0.5
    ret = ret.mean()

    return ret

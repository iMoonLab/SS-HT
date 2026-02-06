import logging
from tqdm import tqdm
from torch import optim as optim


def pretrain(model, feat, hg, hg1, hg2, optimizer, max_epoch, device, topo_sim, cl, attr, use_sim):
    """Main pre-train loop for self-supervised learning on hypergraphs.

    Coordinates the dual-task train process with attribute reconstruction
    and contrastive learning, handling the train loop and loss aggregation.

    Args:
        model: PreModel instance to train
        feat: Node features tensor
        hg: Original hypergraph structure
        hg1, hg2: Augmented hypergraph views for contrastive learning
        optimizer: Configured optimizer instance
        max_epoch: Maximum number of train epochs
        device: Computation device (CPU/GPU)
        topo_sim: Topological similarity weights for contrastive loss
        cl: Weight for contrastive learning loss
        attr: Weight for attribute reconstruction loss
        use_sim: Whether to use similarity weighting in contrastive loss

    Returns:
        model: Trained model instance
    """
    logging.info("start train..")
    hg = hg.to(device)
    x = feat.to(device)

    epoch_iter = tqdm(range(max_epoch))
    for epoch in epoch_iter:

        model.train()
        if cl:
            loss_cl = model.forward_cl(x, hg1, hg2, topo_sim, use_sim)
        else:
            loss_cl = 0
        if attr:
            loss_attr, _ = model.forward_attr(x, hg)
        else:
            loss_attr = 0
        loss = loss_attr * attr + loss_cl * cl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_iter.set_description(f"# Epoch {epoch}: train_loss: {loss.item():.4f}")
    return model


def create_optimizer(opt, model, lr, weight_decay, get_num_layer=None, get_layer_scale=None):
    """Factory function for creating optimizers with consistent configuration.

    Supports Adam, AdamW, SGD, and other common optimizers used in deep learning.
    Provides uniform interface for optimizer configuration across different experiments.

    Args:
        opt: Optimizer type name ('adam', 'adamw', 'adadelta', 'radam', 'sgd'.)
        model: Model whose parameters to optimize
        lr: Learning rate
        weight_decay: Weight decay (L2 regularization) factor
        get_num_layer: Optional layer-wise learning rate scaling function
        get_layer_scale: Optional layer scaling factors

    Returns:
        Optimizer: Configured optimizer instance
    """
    opt_lower = opt.lower()
    parameters = model.parameters()
    opt_args = dict(lr=lr, weight_decay=weight_decay)
    opt_split = opt_lower.split("_")
    opt_lower = opt_split[-1]
    if opt_lower == "adam":
        optimizer = optim.Adam(parameters, **opt_args)
    elif opt_lower == "adamw":
        optimizer = optim.AdamW(parameters, **opt_args)
    elif opt_lower == "adadelta":
        optimizer = optim.Adadelta(parameters, **opt_args)
    elif opt_lower == "radam":
        optimizer = optim.RAdam(parameters, **opt_args)
    elif opt_lower == "sgd":
        opt_args["momentum"] = 0.9
        return optim.SGD(parameters, **opt_args)
    else:
        assert False and "Invalid optimizer"

    return optimizer

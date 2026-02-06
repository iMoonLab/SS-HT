import torch
from tqdm import tqdm
from copy import deepcopy
import torch.nn.functional as F
from models.modules import LogisticRegression
from .trainer import create_optimizer


def node_classification_evaluation(i, model, x, hg, num_classes,
                                   lr_f, weight_decay_f, max_epoch, device,
                                   train_mask, val_mask, test_mask, labels, linear_prob=True, mute=False):
    """Linear probing evaluation for transductive node classification.

    Standard evaluation protocol for self-supervised representations. Trains a
    linear classifier on frozen features with early stopping based on validation
    performance, then reports test accuracy.

    Args:
        i: Run identifier for experiment tracking
        model: Pre-trained model with embed() method
        x: Node features [N, D]
        hg: Hypergraph structure
        num_classes: Number of classes
        lr_f: Linear classifier learning rate
        weight_decay_f: Weight decay for L2 regularization
        max_epoch: Max training epochs
        device: Computation device
        train_mask, val_mask, test_mask: Boolean masks for data splits
        labels: Node labels [N]
        linear_prob: Use linear probing (currently only True supported)
        mute: Suppress verbose output if True

    Returns:
        tuple: (final epoch test accuracy, early stopping test accuracy)
    """
    model.eval()
    with torch.no_grad():
        x = model.embed(x, hg)
    best_val_acc = 0
    best_val_epoch = 0
    best_model = None

    classifier = LogisticRegression(x.shape[1], num_classes)
    num_finetune_params = [p.numel() for p in classifier.parameters() if p.requires_grad]
    print(f"num parameters for finetuning: {sum(num_finetune_params)}")
    classifier.to(device)
    optimizer_f = create_optimizer("adam", classifier, lr_f, weight_decay_f)

    epoch_iter = tqdm(range(max_epoch))
    for epoch in epoch_iter:
        classifier.train()
        out = classifier(x[train_mask], hg)
        loss = F.cross_entropy(out, labels[train_mask])
        optimizer_f.zero_grad()
        loss.backward()
        optimizer_f.step()

        with torch.no_grad():
            classifier.eval()
            pred = classifier(x, hg)
            val_acc = accuracy(pred[val_mask], labels[val_mask])
            val_loss = F.cross_entropy(pred[val_mask], labels[val_mask])
            test_acc = accuracy(pred[test_mask], labels[test_mask])
            test_loss = F.cross_entropy(pred[test_mask], labels[test_mask])

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_val_epoch = epoch
            best_model = deepcopy(classifier)
        epoch_iter.set_description(f"# Epoch: {epoch}, train_loss:{loss.item(): .4f}, val_loss:{val_loss.item(): .4f}, "
                                   f"val_acc:{val_acc}, test_loss:{test_loss.item(): .4f}, test_acc:{test_acc: .4f}")

    best_model.eval()
    with torch.no_grad():
        pred = best_model(x, hg)
        estp_test_acc = accuracy(pred[test_mask], labels[test_mask])
    print(f"--- TestAcc: {test_acc:.4f}, early-stopping-TestAcc: {estp_test_acc:.4f}, "
          f"Best ValAcc: {best_val_acc:.4f} in epoch {best_val_epoch} --- ")
    return test_acc, estp_test_acc


def accuracy(y_pred, y_true):
    """Compute classification accuracy from predictions and ground truth.

    Args:
        y_pred: Model predictions [batch_size, num_classes]
        y_true: Ground truth labels [batch_size]

    Returns:
        float: Classification accuracy between 0 and 1
    """
    y_true = y_true.squeeze().long()
    preds = y_pred.max(1)[1].type_as(y_true)
    correct = preds.eq(y_true).double()
    correct = correct.sum().item()
    return correct / len(y_true)
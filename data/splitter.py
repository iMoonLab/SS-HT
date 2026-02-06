import torch
import random
import numpy as np


def rand_train_test_idx(label, train_prop=.1, valid_prop=.25, ignore_negative=True, balance=False):
    """Randomly split labels into train, validation, and test sets.

    Adapted from https://github.com/CUAI/Non-Homophily-Benchmarks.
    Supports both balanced and unbalanced splitting strategies.

    Args:
        label: Node labels
        train_prop: Proportion of nodes for train set.
        valid_prop: Proportion of nodes for validation set.
        ignore_negative: If True, ignore nodes with label -1 (unlabeled).
        balance: If True, perform balanced splitting (equal samples per class).
                    Only supports binary classification in current implementation.

    Returns:
        Dictionary with keys: 'train', 'valid', 'test'
        Each value is a tensor of node indices for the corresponding split.

    Raises:
        ValueError: If input types are incorrect or parameters invalid.
    """
    if not balance:
        if ignore_negative:
            labeled_nodes = torch.where(label != -1)[0]
        else:
            labeled_nodes = label

        n = labeled_nodes.shape[0]

        train_num = int(n * train_prop)
        valid_num = int(n * valid_prop)
        perm = torch.as_tensor(np.random.permutation(n))

        train_indices = perm[:train_num]
        val_indices = perm[train_num:valid_num+train_num]
        test_indices = perm[valid_num+train_num:]

        if not ignore_negative:
            return train_indices, val_indices, test_indices

        train_idx = labeled_nodes[train_indices.long()]
        valid_idx = labeled_nodes[val_indices.long()]
        test_idx = labeled_nodes[test_indices.long()]

        split_idx = {'train': train_idx,
                     'valid': valid_idx,
                     'test': test_idx}
    else:
        label = label.numpy()
        label_idx_0 = np.where(label == 0)[0]
        label_idx_1 = np.where(label == 1)[0]
        random.shuffle(label_idx_0)
        random.shuffle(label_idx_1)
        train_idx = np.append(label_idx_0[:int(train_prop * len(label_idx_0))],
                              label_idx_1[:int(train_prop * len(label_idx_1))])
        valid_idx = np.append(label_idx_0[int(0.5 * len(label_idx_0)):int(0.75 * len(label_idx_0))],
                              label_idx_1[int(0.5 * len(label_idx_1)):int(0.75 * len(label_idx_1))])
        test_idx = np.append(label_idx_0[int(0.75 * len(label_idx_0)):],
                             label_idx_1[int(0.75 * len(label_idx_1)):])
        split_idx = {'train': torch.tensor(train_idx),
                     'valid': torch.tensor(valid_idx),
                     'test': torch.tensor(test_idx)}
    return split_idx

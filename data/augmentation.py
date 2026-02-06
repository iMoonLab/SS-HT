import copy
import torch
import numpy as np


def find_first_two_indices(tensor, aug_ratio):
    """Select indices for edge perturbation based on hyperedge grouping.

    Groups indices by hyperedge ID, then randomly selects a proportion of nodes
    from each hyperedge for removal. Only processes hyperedges with more than
    2 nodes to avoid destroying small structures.

    Args:
        tensor: Edge index tensor, typically edge_index[1] from hypergraph.
                Contains hyperedge IDs for each connection.
        aug_ratio: Augmentation ratio, controls the proportion of nodes to remove
                    from each hyperedge (0.0 to 1.0).

    Returns:
        List of indices to be removed from the edge index.
    """
    indices_dict = {}
    result = []

    for idx, element in enumerate(tensor):
        if element.item() not in indices_dict:
            indices_dict[element.item()] = [idx]
        else:
            indices_dict[element.item()].append(idx)

    for indices in indices_dict.values():
        edge_len = len(indices)
        if edge_len > 2:
            sample_nodes = np.random.permutation(edge_len)
            result.extend(indices[idx] for idx in sample_nodes[:int(aug_ratio * edge_len)])

    return result


def permute_edges(index, aug_ratio):
    """Create an augmented hypergraph view by perturbing edges.

    Randomly removes nodes from hyperedges based on the augmentation ratio,
    then reconstructs the hypergraph structure. Ensures no duplicate hyperedges
    are created by adding random nodes if necessary.

    Args:
        index: Edge index tensor representing hypergraph structure.
                Shape: (2, num_edges) where index[0] = node indices,
                        index[1] = hyperedge indices.
        aug_ratio: Augmentation ratio controlling the perturbation intensity.

    Returns:
        Dictionary representing the augmented hypergraph structure.
        Keys are hyperedge indices, values are lists of node indices in each hyperedge.
       """
    add_e = False
    edge_index = copy.deepcopy(index)
    node_num = int(edge_index[0].max() + 1)
    remove_index = find_first_two_indices(edge_index[1], aug_ratio)
    keep_index = [idx for idx, value in enumerate(edge_index[1]) if idx not in remove_index]
    edge_after_remove1 = edge_index[:, keep_index]
    if add_e:
        permute_num = int(len(remove_index))
        idx_add_1 = np.random.choice(node_num, permute_num)
        idx_add = np.stack((idx_add_1, edge_index[1][remove_index].cpu()), axis=0)
        edge_index = torch.tensor(np.concatenate((edge_after_remove1.cpu(), idx_add), axis=1))
    else:
        edge_index = edge_after_remove1

    # avoid hypergraph duplication
    indices_dict = {}
    for i in range(edge_index.max() + 1):
        node_indices = list(set(edge_index[0][edge_index[1] == i].tolist()))
        while node_indices in list(indices_dict.values()):
            add = np.random.choice(node_num, 1)
            node_indices = list(set(node_indices) | set(add))
        indices_dict[i] = node_indices

    return indices_dict

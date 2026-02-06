import torch
import numpy as np
from dhg import Graph, Hypergraph
from torch_geometric.data import Data


def load_dataset(dataset: str = 'cora') -> Data:
    """Load and preprocess hypergraph dataset from DHG library.

    This function reads citation datasets from the DHG (Deep HyperGraph) library
    and converts them to a unified format suitable for hypergraph neural networks.

    Args:
        dataset: Name of the dataset. Supported values:
                'Cora', 'Citeseer', 'CC-Cora', 'yelp3k', 'tencent2k',
                'CC-Citeseer', 'CA-Cora', 'news20', 'DBLP-Conf',
                'DBLP-Paper', 'DBLP-Term', 'IMDB-Actor', 'IMDB-Director'

    Returns:
        Data: A PyTorch Geometric Data object containing:
            - x: Node feature matrix
            - edge_index: Edge index tensor in V|E;E|V format
            - y: Node labels
            - Additional hypergraph attributes

    Raises:
        ValueError: If the dataset name is not supported
    """
    print(f'Loading hypergraph dataset from dhg: {dataset}')
    from dhg.data import Cora, Citeseer, CoauthorshipCora, News20, \
        CocitationCora, CocitationCiteseer, Tencent2k, Yelp3k, DBLP4k, IMDB4k
    if dataset == 'Cora':
        data = Cora()
        G = Graph(data["num_vertices"], data["edge_list"])
        hypergraph = Hypergraph._e_list_from_graph_kHop(G, 1)
    if dataset == 'Citeseer':
        data = Citeseer()
        G = Graph(data["num_vertices"], data["edge_list"])
        hypergraph = Hypergraph._e_list_from_graph_kHop(G, 1)
    if dataset == 'CC-Cora':
        data = CocitationCora()
        hypergraph = data["edge_list"]
    if dataset == 'yelp3k':
        data = Yelp3k()
        hypergraph = data["edge_list"]
    if dataset == 'tencent2k':
        data = Tencent2k()
        hypergraph = data["edge_list"]
    if dataset == 'CC-Citeseer':
        data = CocitationCiteseer()
        hypergraph = data["edge_list"]
    if dataset == 'CA-Cora':
        data = CoauthorshipCora()
        hypergraph = data["edge_list"]
    if dataset == 'news20':
        data = News20()
        hypergraph = data["edge_list"]
    if dataset == 'DBLP-Conf':
        data = DBLP4k()
        hypergraph = data["edge_by_conf"]
    if dataset == 'DBLP-Paper':
        data = DBLP4k()
        hypergraph = data["edge_by_paper"]
    if dataset == 'DBLP-Term':
        data = DBLP4k()
        hypergraph = data["edge_by_term"]
    if dataset == 'IMDB-Actor':
        data = IMDB4k()
        hypergraph = data["edge_by_actor"]
    if dataset == 'IMDB-Director':
        data = IMDB4k()
        hypergraph = data["edge_by_director"]


    features = data["features"]
    labels = data["labels"]
    num_nodes, feature_dim = features.shape
    assert num_nodes == len(labels)
    print(f'number of nodes:{num_nodes}, feature dimension: {feature_dim}')
    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)
    print(f'number of hyperedges: {len(hypergraph)}')

    edge_idx = num_nodes
    node_list = []
    edge_list = []
    hyperedge_list = []
    for he in hypergraph:
        cur_he = he
        hyperedge_list.append(list(cur_he))
        cur_size = len(cur_he)
        node_list += list(cur_he)
        edge_list += [edge_idx] * cur_size
        edge_idx += 1

    edge_index = np.array([node_list + edge_list,
                           edge_list + node_list], dtype=np.int32)
    edge_index = torch.LongTensor(edge_index)

    data = Data(x=features,
                edge_index=edge_index,
                y=labels)
    num_class = len(np.unique(labels.numpy()))
    data.num_nodes = num_nodes
    data.num_class = num_class
    data.num_hyperedges = len(hypergraph)
    data.hyperedges = hyperedge_list
    data.edge = hypergraph
    data = ExtractV2E(data)
    data = Add_Self_Loops(data)
    cidx = data.edge_index[1].min()
    data.edge_index[1] -= cidx

    return data


def ExtractV2E(data: Data) -> Data:
    """Extract vertex-to-edge relationships from the edge index.

    Processes the edge_index to separate vertex-to-edge (V2E) connections.
    The input edge_index is assumed to be in [V|E;E|V] format, where
    the first half contains V->E connections and the second half E->V.

    Args:
        data: Graph data object with edge_index attribute

    Returns:
        Data: Updated graph data with only V->E connections in edge_index

    Raises:
        ValueError: If hyperedge count does not match the edge index structure
    """
    edge_index = data.edge_index
    _, sorted_idx = torch.sort(edge_index[0])
    edge_index = edge_index[:, sorted_idx].type(torch.LongTensor)
    num_nodes = data.num_nodes
    num_hyperedges = data.num_hyperedges
    if not ((data.num_nodes+data.num_hyperedges-1) == data.edge_index[0].max().item()):
        raise ValueError('num_hyperedges does not match!')
    # cidx: [V...|cidx E...]
    cidx = torch.where(edge_index[0] == num_nodes)[0].min()
    data.edge_index = edge_index[:, :cidx].type(torch.LongTensor)
    data.totedges = num_hyperedges
    return data


def Add_Self_Loops(data: Data) -> Data:
    """Add self-loop hyperedges to the hypergraph structure.

    Ensures each node in the hypergraph has at least one self-loop connection.
    This prevents isolated nodes and improves message passing in hypergraph
    neural networks.

    Args:
        data: Graph data object with edge_index and num_nodes attributes

    Returns:
        Data: Graph data with self-loop hyperedges added
    """
    edge_index = data.edge_index
    data.num_ori_edge = edge_index.shape[1]
    num_nodes = data.num_nodes
    num_hyperedges = edge_index[1].max() + 1 - num_nodes

    if not ((data.num_nodes + data.num_hyperedges - 1) == data.edge_index[1].max().item()):
        print('num_hyperedges seems not match! 2')
    skip_node_lst = []   
    new_edge_idx = edge_index[1].max() + 1
    new_edges = torch.zeros(
        (2, num_nodes - len(skip_node_lst)), dtype=edge_index.dtype)
    tmp_count = 0
    for i in range(num_nodes):
        if i not in skip_node_lst:
            new_edges[0][tmp_count] = i
            new_edges[1][tmp_count] = new_edge_idx
            new_edge_idx += 1
            tmp_count += 1

    data.totedges = num_hyperedges + num_nodes - len(skip_node_lst)
    edge_index = torch.cat((edge_index, new_edges), dim=1)
    data.edge_index = edge_index.type(torch.LongTensor)
    return data

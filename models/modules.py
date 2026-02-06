import torch
import torch.nn as nn
from itertools import chain
import torch.nn.functional as F
from dhg.models import HGNN, HGNNP, GAT, GCN
from .losses import contrastive_loss, SCELoss


class PreModel(nn.Module):
    """Self-supervised hypergraph neural network for pre-train.

    This model implements a dual-task self-supervised learning framework with:
    1. Masked attribute prediction (reconstruction task)
    2. Hyperedge structure contrastive learning (structural task)

    The model uses a encoder-decoder architecture with hypergraph neural networks
    and supports various augmentation strategies for robust representation learning.

    Args:
        in_dim: Input feature dimension
        hid_dim: Hidden representation dimension
        edge_dim: Hyperedge feature dimension
        feat_drop: Feature dropout rate
        use_bn: Whether to use batch normalization
        mask_rate: Masking rate for attribute prediction task
        encoder_type: Type of encoder architecture ('hgnn', 'gat', etc.)
        decoder_type: Type of decoder architecture
        loss_fn: Loss function type ('sce' or 'mse')
        drop_edge_rate: Edge dropout rate for augmentation
        replace_rate: Feature replacement rate for masking
        alpha_l: Loss weighting factor
    """
    def __init__(
            self,
            in_dim: int,
            hid_dim: int,
            edge_dim: int,
            feat_drop: float,
            use_bn: bool = False,
            mask_rate: float = 0.5,
            encoder_type: str = "hgnn",
            decoder_type: str = "hgnn",
            loss_fn: str = "sce",
            drop_edge_rate: float = 0.0,
            replace_rate: float = 0.1,
            alpha_l: float = 2,
         ):
        super(PreModel, self).__init__()
        self._mask_rate = mask_rate
        self._encoder_type = encoder_type
        self._decoder_type = decoder_type
        self._drop_edge_rate = drop_edge_rate
        self._output_hidden_size = hid_dim
        self._replace_rate = replace_rate
        self._mask_token_rate = 1 - self._replace_rate
        # iso_head & sim_proj did not used in project
        self.iso_head = nn.Sequential(nn.Linear(hid_dim*2, hid_dim*2),
                                      nn.Linear(hid_dim*2, 1),
                                      nn.ReLU(inplace=True),
                                      nn.Sigmoid()
                                      )
        self.sim_proj = nn.Sequential(nn.Linear(edge_dim, 64),
                                      nn.Linear(64, edge_dim),
                                      nn.ReLU(inplace=True),
                                      nn.Sigmoid()
                                      )

        # build encoder
        self.encoder = setup_module(
            m_type=encoder_type,
            in_dim=in_dim,
            hid_dim=hid_dim,
            out_dim=hid_dim,
            use_bn=use_bn,
            dropout=feat_drop,
        )
        # build decoder
        self.decoder = setup_module(
            m_type=decoder_type,
            in_dim=hid_dim,
            hid_dim=hid_dim,
            out_dim=in_dim,
            use_bn=use_bn,
            dropout=feat_drop,
        )
        
        self.enc_mask_token = nn.Parameter(torch.zeros(1, in_dim))
        self.encoder_to_decoder = nn.Linear(hid_dim, hid_dim, bias=False)
        self.fc1_n = nn.Linear(hid_dim, hid_dim)
        self.fc2_n = nn.Linear(hid_dim, hid_dim)
        self.fc1_e = nn.Linear(hid_dim, hid_dim)
        self.fc2_e = nn.Linear(hid_dim, hid_dim)

        #loss function
        self.criterion = self.setup_loss_fn(loss_fn)

    @property
    def output_hidden_dim(self):
        return self._output_hidden_size
    
    def node_projection(self, z):
        return self.fc2_n(F.elu(self.fc1_n(z)))
    
    def edge_projection(self, z):
        return self.fc2_e(F.elu(self.fc1_e(z)))

    # loss func
    def setup_loss_fn(self, loss_fn):
        if loss_fn == "mse":
            criterion = nn.MSELoss()
        elif loss_fn == "sce":
            criterion = SCELoss()
        else:
            raise NotImplementedError
        return criterion
    
    def encoding_mask_noise(self, x, hg, mask_rate):
        num_nodes = len(x)
        perm = torch.randperm(num_nodes, device=x.device)
        # random masking
        num_mask_nodes = int(mask_rate * num_nodes)
        mask_nodes = perm[: num_mask_nodes]
        keep_nodes = perm[num_mask_nodes:]

        if self._replace_rate > 0:
            num_noise_nodes = int(self._replace_rate * num_mask_nodes)
            perm_mask = torch.randperm(num_mask_nodes, device=x.device)
            token_nodes = mask_nodes[perm_mask[: int(self._mask_token_rate * num_mask_nodes)]]
            noise_nodes = mask_nodes[perm_mask[-int(self._replace_rate * num_mask_nodes):]]
            noise_to_be_chosen = torch.randperm(num_nodes, device=x.device)[:num_noise_nodes]
            out_x = x.clone()
            out_x[token_nodes] = 0.0
            out_x[noise_nodes] = x[noise_to_be_chosen]
        else:
            out_x = x.clone()
            token_nodes = mask_nodes
            out_x[mask_nodes] = 0.0

        out_x[token_nodes] += self.enc_mask_token
        use_hg = hg.clone()
        return use_hg, out_x, (mask_nodes, keep_nodes)

    def forward_attr(self, x, hg):

        loss = self.mask_attr_prediction(x, hg)
        loss_item = {"loss": loss.item()}
        return loss, loss_item
    
    def mask_attr_prediction(self, x, hg):
        use_hg, use_x, (mask_nodes, keep_nodes) = self.encoding_mask_noise(x, hg, self._mask_rate)
        enc_rep = self.encoder(use_x, use_hg)
        # ---- attribute reconstruction ----
        rep = self.encoder_to_decoder(enc_rep)
        # ---- re-mask ----
        rep[mask_nodes] = 0
        recon = self.decoder(rep, use_hg)
        x_init = x[mask_nodes]
        x_rec = recon[mask_nodes]
        loss = self.criterion(x_rec, x_init)
        return loss

    def forward_cl(self, x, hg1, hg2, op_sim, use_sim):
        loss = self.hyperedge_structure_loss(x, hg1, hg2, op_sim, use_sim)
        return loss
        
    def hyperedge_structure_loss(self, x, hg1, hg2, op_sim, use_sim):
        x1 = drop_features(x, 0.4)
        x_aug1 = self.encoder(x1, hg1)
        xe_aug1 = self.edge_projection(hg1.v2e(x_aug1))
        x2 = drop_features(x, 0.4)
        x_aug2 = self.encoder(x2, hg2)
        xe_aug2 = self.edge_projection(hg2.v2e(x_aug2))
        loss = contrastive_loss(xe_aug1, xe_aug2, op_sim, use_sim)
        return loss

    def embed(self, x, hg):
        rep = self.encoder(x, hg)
        return rep

    @property
    def enc_params(self):
        return self.encoder.parameters()
    
    @property
    def dec_params(self):
        return chain(*[self.encoder_to_decoder.parameters(), self.decoder.parameters()])


class LogisticRegression(nn.Module):
    """Simple logistic regression classifier for downstream evaluation.

     This classifier is used for linear probing evaluation after pre-train
     to assess the quality of learned representations.

     Args:
         num_dim: Input feature dimension
         num_class: Number of output classes

     Forward Args:
         x: Input features [batch_size, num_dim]
         hg: Hypergraph structure (unused, for interface consistency)
         *args: Additional arguments (ignored)

     Returns:
         Tensor: Class logits [batch_size, num_class]
     """
    def __init__(self, num_dim, num_class):
        super().__init__()
        self.linear = nn.Linear(num_dim, num_class)
        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, x, hg, *args):
        logits = self.linear(x)
        return logits


def setup_module(m_type, in_dim, hid_dim, out_dim, use_bn, dropout) -> nn.Module:
    """Factory function for creating various graph neural network modules.

    Supports multiple GNN architectures including HGNN, GAT, GCN, and their
    variants, as well as simple MLP and linear baselines.

    Args:
        m_type: Model type identifier. Supported values:
                'hgnn', 'gat', 'gcn', 'hgnnp', 'mlp', 'linear'
        in_dim: Input feature dimension
        hid_dim: Hidden layer dimension
        out_dim: Output feature dimension
        use_bn: Whether to use batch normalization
        dropout: Dropout rate for regularization

    Returns:
        nn.Module: Configured neural network module

    Raises:
        NotImplementedError: If provided m_type is not supported
    """
    if m_type == "hgnn":
        mod = HGNN(
            in_channels=in_dim,
            hid_channels=hid_dim,
            num_classes=out_dim,
            use_bn=use_bn,
            drop_rate=dropout,
        )
    elif m_type == "gat":
        mod = GAT(
            in_channels=in_dim,
            hid_channels=hid_dim,
            num_classes=out_dim,
            num_heads=1,
            use_bn=use_bn,
            drop_rate=dropout,
        )
    elif m_type == "gcn":
        mod = GCN(
            in_channels=in_dim,
            hid_channels=hid_dim,
            num_classes=out_dim,
            use_bn=use_bn,
            drop_rate=dropout,
        )
    elif m_type == "hgnnp":
        mod = HGNNP(
            in_channels=in_dim,
            hid_channels=hid_dim,
            num_classes=out_dim,
            use_bn=use_bn,
            drop_rate=dropout,
        )
    elif m_type == "mlp":
        mod = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.PReLU(),
            nn.Dropout(0.2),
            nn.Linear(hid_dim, out_dim)
        )
    elif m_type == "linear":
        mod = nn.Linear(in_dim, out_dim)
    else:
        raise NotImplementedError
    return mod


def drop_features(x, p):
    """Randomly mask features with probability p for data augmentation.

    Args:
        x: Input feature tensor of shape [num_nodes, feature_dim]
        p: Probability of masking each feature dimension

    Returns:
        Tensor: Feature tensor with randomly masked dimensions
    """
    drop_mask = torch.empty((x.size(1), ), dtype=torch.float32, device=x.device).uniform_(0, 1) < p
    x = x.clone()
    x[:, drop_mask] = 0
    return x

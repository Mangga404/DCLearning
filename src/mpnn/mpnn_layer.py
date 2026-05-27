import torch
from torch import nn
from torch_geometric.nn import MessagePassing

class MPNNLayer(MessagePassing):
    def __init__(self, emb_dim: int, edge_dim: int, dropout: float , aggr="mean"):
        super().__init__(aggr=aggr)

        self.mlp_msg = nn.Sequential(
            nn.Linear(2 * emb_dim + edge_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim)
        )

        self.mlp_upd = nn.Sequential(
            nn.Linear(2 * emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim)
        )

    def forward(self, h, edge_index, edge_attr):
        return self.propagate(edge_index, h=h, edge_attr=edge_attr)

    def message(self, h_i, h_j, edge_attr):
        return self.mlp_msg(torch.cat([h_i, h_j, edge_attr], dim=-1))

    def update(self, aggr_out, h):
        return self.mlp_upd(torch.cat([h, aggr_out], dim=-1))

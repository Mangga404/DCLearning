import torch
from torch import nn
from torch.nn import Embedding, Linear
from torch_geometric.nn import global_mean_pool

from .mpnn_layer import MPNNLayer


class MPNNModel(nn.Module):
    def __init__(
            self,
            num_layers: int,
            emb_dim: int,
            # dim_atoms 和 dim_bond 对应你 get_features 函数返回的张量长度
            dim_atoms: int,
            dim_bond: int,
            dropout: float
    ):
        super().__init__()

        # --- 1. 删除 Embedding 层，直接处理 One-Hot 拼接向量 ---
        # 增加 LayerNorm 和 Dropout 是防止“硬背”One-Hot 组合的关键
        self.lin_in_atoms = nn.Sequential(
            Linear(dim_atoms, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.lin_in_bonds = nn.Sequential(
            Linear(dim_bond, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # --- 2. 减少层数（针对 5000 条数据，建议 3 层） ---
        self.convs = nn.ModuleList([
            MPNNLayer(emb_dim=emb_dim, edge_dim=emb_dim, dropout=dropout, aggr="mean")
            for _ in range(num_layers)
        ])

        # --- 3. 增强输出端（Readout）的鲁棒性 ---
        self.post_pooling = nn.Sequential(
            Linear(emb_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.head_ox = Linear(emb_dim, 1)
        self.head_red = Linear(emb_dim, 1)

    def forward(self, data):
        # 直接使用 data.x (已经是拼接好的 one-hot + mass)
        h = self.lin_in_atoms(data.x.float())

        # 直接使用 data.edge_attr
        edge_attr = self.lin_in_bonds(data.edge_attr.float())

        for conv in self.convs:
            # 使用残差连接
            h = h + conv(h, data.edge_index, edge_attr)

        g = global_mean_pool(h, data.batch)
        g = self.post_pooling(g)

        dg_ox = self.head_ox(g)
        dg_red = self.head_red(g)

        return torch.cat([dg_ox, dg_red], dim=1)


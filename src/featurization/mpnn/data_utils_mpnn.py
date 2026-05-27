import random
import os
import numpy as np
import torch
import logging
from torch.utils.data import Dataset
from torch_geometric.data import Data
from rdkit import Chem
from typing import Optional
import pandas as pd
from src.featurization.mpnn.features import get_atom_features, get_bond_features
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ======================
# Reproducibility
# ======================

def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======================
# Core: SMILES → PyG Data
# ======================

def smi_to_pyg(smi: str) -> Optional[Data]:
    """
    Convert solute SMILES into PyG Data (gas-phase graph only).
    No labels here.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None

    mol = Chem.AddHs(mol)

    # ---------- Atom features ----------
    atom_features = [get_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.stack(atom_features, dim=0)

    # ---------- Bond features ----------
    edge_index = []
    bond_features = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = get_bond_features(bond)

        edge_index.append((i, j))
        bond_features.append(bf)
        edge_index.append((j, i))
        bond_features.append(bf)

    if len(edge_index) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 4), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.stack(bond_features, dim=0)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        smiles=smi
    )
    return data


# ======================
# Dataset
# ======================

class GasPhaseDataset(Dataset):
    """
    Gas-phase dataset for MPNN with Caching support.
    """

    def __init__(self, csv_path: str, use_cache: bool = True):
        self.data_list = []

        # 1. 定义缓存文件路径：将 .csv 替换为 _mpnn_processed.pt
        root_dir = os.path.dirname(csv_path)
        base_name = os.path.basename(csv_path).replace('.csv', '')
        processed_path = os.path.join(root_dir, f"{base_name}_mpnn_processed.pt")

        # 2. 尝试加载缓存
        if use_cache and os.path.exists(processed_path):
            logger.info(f"Loading cached MPNN features from {processed_path}")
            self.data_list = torch.load(processed_path)
        else:
            # 3. 如果没有缓存，重新计算
            logger.info(f"Processing MPNN features from {csv_path}...")
            df = pd.read_csv(csv_path)

            current_index = 0
            for _, row in df.iterrows():
                smi = row.iloc[0]  # solute smiles

                # 调用转换函数
                data = smi_to_pyg(smi)

                if data is None:
                    continue

                data.index = torch.tensor(current_index, dtype=torch.long)
                # data.smiles = smi # 视情况保留，PyG保存字符串有时会增加体积

                self.data_list.append(data)
                current_index += 1

            # 4. 保存缓存
            if use_cache:
                logger.info(f"Saving MPNN features to {processed_path}")
                torch.save(self.data_list, processed_path)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

import os
import torch
import numpy as np
import pandas as pd
import logging
from torch.utils.data import Dataset
from torch_geometric.data import Batch

# 导入特征提取函数
from src.featurization.mpnn.data_utils_mpnn import smi_to_pyg
from src.featurization.transolv.data_utils import featurize_mol, compute_solvent_descriptors, MolFromSmiles, Chem

logger = logging.getLogger(__name__)


class JointRedoxDataset(Dataset):
    def __init__(self, csv_path, num='all', use_cache=True):
        self.combined_data = []

        # 1. 构建缓存路径
        # 命名规则: filename_num_joint_processed.pt
        root_dir = os.path.dirname(csv_path)
        base_name = os.path.basename(csv_path).replace('.csv', '')
        num_suffix = str(num) if num != 'all' else 'all'
        processed_path = os.path.join(root_dir, f"{base_name}_{num_suffix}_joint_processed.pt")

        # 2. 检查缓存
        if use_cache and os.path.exists(processed_path):
            logger.info(f"Loading cached JOINT features from {processed_path}...")
            self.combined_data = torch.load(processed_path, weights_only=False)
        else:
            logger.info(f"Processing JOINT features from {csv_path} (num={num})...")

            df = pd.read_csv(csv_path)
            if num != 'all':
                df = df.iloc[:int(num)]

            for i, row in df.iterrows():
                smi = row.iloc[0]  # 溶质 SMILES
                sol_smi = row.iloc[1]  # 溶剂 SMILES
                target = row.iloc[2:4]  # E_ox, E_red

                # --- MPNN 特征 ---
                data_mpnn = smi_to_pyg(smi)

                # --- Transolv 特征 ---
                mol = MolFromSmiles(smi)
                if mol is None or data_mpnn is None:
                    continue

                try:
                    from rdkit.Chem import AllChem
                    mol_h = Chem.AddHs(mol)
                    # 降低 maxAttempts 可以加速，但可能导致失败率略微上升
                    if AllChem.EmbedMolecule(mol_h, maxAttempts=200) == -1:
                        AllChem.Compute2DCoords(mol)
                    else:
                        AllChem.UFFOptimizeMolecule(mol_h)
                    mol = Chem.RemoveHs(mol_h)
                except:
                    AllChem.Compute2DCoords(mol)

                afm, adj, dist, path, sp3 = featurize_mol(mol, False, True, True)
                sol_desc = np.array(compute_solvent_descriptors(sol_smi), dtype=np.float32)
                # 广播溶剂特征
                afm = np.concatenate([afm, np.tile(sol_desc, (afm.shape[0], 1))], axis=1)

                # 打包单个样本
                sample = {
                    'mpnn_data': data_mpnn,
                    'transolv_feat': {
                        'nodes': afm,
                        'adj': adj,
                        'dist': dist,
                        'path': path,
                        'sp3': sp3
                    },
                    'target': torch.tensor(target.values.astype(np.float32)),
                    'index': i
                }
                self.combined_data.append(sample)

            # 3. 保存缓存
            if use_cache and len(self.combined_data) > 0:
                logger.info(f"Saving JOINT features to {processed_path}")
                torch.save(self.combined_data, processed_path)

    def __len__(self):
        return len(self.combined_data)

    def __getitem__(self, idx):
        return self.combined_data[idx]


# Collate 函数保持不变
def joint_collate_fn(batch):
    from torch_geometric.data import Batch
    import torch
    import numpy as np
    from src.featurization.transolv.data_utils import pad_array

    # 1. 处理 MPNN 数据 (PyG 对象)
    mpnn_batch = Batch.from_data_list([item['mpnn_data'] for item in batch])

    # 2. 处理 Transolv 数据 (字典 + Padding)
    max_nodes = max([item['transolv_feat']['nodes'].shape[0] for item in batch])

    def to_padded_tensor(key, is_node_feat=False):
        arr_list = [item['transolv_feat'][key] for item in batch]
        if is_node_feat:
            padded = [pad_array(a, (max_nodes, a.shape[1])) for a in arr_list]
        else:
            padded = [pad_array(a, (max_nodes, max_nodes)) for a in arr_list]
        # 必须转成 torch.tensor，否则原生 DataLoader 也会报错
        return torch.from_numpy(np.stack(padded)).float()

    t_feat = {
        'nodes': to_padded_tensor('nodes', True),
        'adj': to_padded_tensor('adj'),
        'dist': to_padded_tensor('dist'),
        'path': to_padded_tensor('path'),
        'sp3': to_padded_tensor('sp3')
    }

    # 3. 处理标签和索引
    y_true = torch.stack([item['target'] for item in batch])
    indices = torch.tensor([item['index'] for item in batch])


    return mpnn_batch, t_feat, y_true, indices
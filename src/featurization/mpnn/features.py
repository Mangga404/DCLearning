import torch
import numpy as np
from rdkit import Chem


ELEMENT_LIST = ['C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I', 'Others']

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC
]
RING_SIZES = [3, 4, 5, 6, 7, 8]  # 常见的环尺寸


def one_hot_encode(x, permitted_list):
    """
    将输入 x 转换为独热编码列表。如果 x 不在许可列表中，则归为最后一项或全零。
    """
    if x not in permitted_list:
        x = permitted_list[-1]
    binary_encoding = [int(x == item) for item in permitted_list]
    return binary_encoding


def get_atom_features(atom, use_chirality=True) -> torch.Tensor:
    """
    将 RDKit 原子对象转换为独热编码拼接的 PyTorch 张量。
    """
    # 1. 原子类型独热编码
    atom_type = one_hot_encode(atom.GetSymbol(), ELEMENT_LIST)

    # 2. 度 (连接数) 独热编码 (0-5+)
    degree = one_hot_encode(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5])

    # 3. 形式电荷
    formal_charge = one_hot_encode(atom.GetFormalCharge(), [-1, -2, 1, 2, 0])

    # 4. 杂化类型
    hybridization = one_hot_encode(
        atom.GetHybridization(),
        [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
         Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
         Chem.rdchem.HybridizationType.SP3D2]
    )

    # 5. 环尺寸独热编码
    ring_size_enc = [int(atom.IsInRingSize(s)) for s in RING_SIZES]

    # 6. 布尔特征 (可以直接用 0/1)
    is_aromatic = [int(atom.GetIsAromatic())]
    is_in_ring = [int(atom.IsInRing())]



    # 拼接所有特征
    features = (
            atom_type +
            degree +
            formal_charge +
            hybridization +
            ring_size_enc +
            is_aromatic +
            is_in_ring
    )

    return torch.tensor(features, dtype=torch.float)


def get_bond_features(bond, use_stereochemistry=True) -> torch.Tensor:
    """
    将 RDKit 键对象转换为独热编码拼接的 PyTorch 张量。
    """
    # 1. 键类型独热编码
    bond_type = one_hot_encode(bond.GetBondType(), BOND_TYPES)

    # 2. 是否共轭
    is_conjugated = [int(bond.GetIsConjugated())]

    # 3. 是否在环内
    is_in_ring = [int(bond.IsInRing())]

    # 4. 环尺寸独热编码
    ring_size_enc = [int(bond.IsInRingSize(s)) for s in RING_SIZES]

    # 5. 立体化学独热编码
    if use_stereochemistry:
        stereo = one_hot_encode(
            bond.GetStereo(),
            [Chem.rdchem.BondStereo.STEREONONE, Chem.rdchem.BondStereo.STEREOANY,
             Chem.rdchem.BondStereo.STEREOZ, Chem.rdchem.BondStereo.STEREOE]
        )
    else:
        stereo = []

    features = bond_type + is_conjugated + is_in_ring + ring_size_enc + stereo

    return torch.tensor(features, dtype=torch.float)

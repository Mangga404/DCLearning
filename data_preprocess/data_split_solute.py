import pandas as pd
import os
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# settings-----------------------------------------------------
root_dir = '../data/ring'
data_name = 'ML_Database_Final_Calculated.csv'
save_train_name = 'ring_train_2w.csv'
save_test_name = 'ring_test_2w.csv'

# 划分比例
solute_ratio = 0.85
# 阈值：如果一个骨架下的溶质数少于或等于这个值，全部放进训练集
min_solutes_per_scaffold = 2

# processing---------------------------------------------------
data_path = os.path.join(root_dir, data_name)
save_train_path = os.path.join(root_dir, save_train_name)
save_test_path = os.path.join(root_dir, save_test_name)

data = pd.read_csv(data_path)

# 1. 提取所有唯一溶质及其骨架
all_solutes = data.iloc[:, 0].unique()
print(f"检测到总溶质数量: {len(all_solutes)}")


def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return "Unknown"


print("正在提取分子骨架...")
scaffold_data = []
for s in all_solutes:
    scaffold_data.append({'solute': s, 'scaffold': get_scaffold(s)})

solute_df = pd.DataFrame(scaffold_data)

# 2. 核心逻辑：确保测试集骨架 100% 被覆盖
train_solute_list = []
test_solute_list = []

np.random.seed(42)

# 按骨架分组处理
for scaf, group in solute_df.groupby('scaffold'):
    group_solutes = group['solute'].values
    np.random.shuffle(group_solutes)
    n_group = len(group_solutes)

    # 如果该骨架太稀少（小于等于阈值），全部给训练集
    if n_group <= min_solutes_per_scaffold:
        train_solute_list.extend(group_solutes)
    else:
        # 如果数量足够，进行划分
        # 至少保证有 1 个进入测试集，同时至少有 (n_group - 1) 个留在训练集
        # 这里计算测试集数量，最少为1，最多不超过 (1 - ratio)
        n_test = max(1, int(n_group * (1 - solute_ratio)))
        # 兜底：确保训练集至少有一个该骨架的分子
        if n_test >= n_group:
            n_test = n_group - 1

        test_solute_list.extend(group_solutes[:n_test])
        train_solute_list.extend(group_solutes[n_test:])

print(f"划分结果：训练集溶质 {len(train_solute_list)} 种，测试集溶质 {len(test_solute_list)} 种")

# 3. 根据溶质所属，划分原始数据行
train_data = data[data.iloc[:, 0].isin(train_solute_list)].copy()
test_data = data[data.iloc[:, 0].isin(test_solute_list)].copy()

# 4. 验证覆盖率和 LSO
overlap = set(train_data.iloc[:, 0]) & set(test_data.iloc[:, 0])
train_scafs = set(solute_df[solute_df['solute'].isin(train_solute_list)]['scaffold'])
test_scafs = set(solute_df[solute_df['solute'].isin(test_solute_list)]['scaffold'])

print("-" * 30)
if not overlap:
    print("✅ 验证成功：满足 Leave-Solute-Out (LSO) 要求！")

    # 检查覆盖率
    unseen_scaffolds = test_scafs - train_scafs
    if not unseen_scaffolds:
        print("✅ 验证成功：测试集 100% 的骨架类型在训练集中都已出现过！")
    else:
        print(f"❌ 错误：仍有 {len(unseen_scaffolds)} 个测试集骨架未在训练集中出现！")
else:
    print(f"❌ 警告：发现 {len(overlap)} 个重叠溶质！")

# 保存
print(f"训练集行数: {len(train_data)} | 测试集行数: {len(test_data)}")
train_data.to_csv(save_train_path, index=False)
test_data.to_csv(save_test_path, index=False)
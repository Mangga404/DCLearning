import pandas as pd

# 1. 加载数据集
df = pd.read_csv('../data/ring/ReSolvedData.csv')

# 2. 定义溶剂名称到 SMILES 的映射关系
# 这里我使用了常见的溶剂 SMILES，请根据你的研究背景确认是否准确
solvent_map = {
    'RP_ACN': 'CC#N',      # 乙腈
    'RP_H2O': 'O',         # 水
    'RP_DMSO': 'CS(=O)C',  # 二甲基亚砜
    'RP_DMF': 'CN(C)C=O',  # 二甲基甲酰胺
    'RP_THF': 'C1CCOC1'    # 四氢呋喃
}

# 3. 使用 melt 函数将多列还原电位转换成一列
# id_vars 保留原来的溶质 smiles，value_vars 是需要展开的五列还原电位
new_df = pd.melt(
    df,
    id_vars=['smiles'],
    value_vars=list(solvent_map.keys()),
    var_name='solvent_smiles',
    value_name='reduction_potential'
)

# 4. 将第一列表头改为 'solute_smiles' (可选，为了区分)
new_df.columns = ['solute_smiles', 'solvent_smiles', 'reduction_potential']

# 5. 将溶剂列的名称（如 RP_ACN）替换为对应的 SMILES
new_df['solvent_smiles'] = new_df['solvent_smiles'].map(solvent_map)

# 6. 保存新数据集
new_df.to_csv('../data/ring/ReSolved_LongFormat.csv', index=False)

print("转换完成！前5行预览：")
print(new_df.head())
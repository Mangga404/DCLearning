import pandas as pd
import os
import numpy as np

# settings-----------------------------------------------------
root_dir = '../data/ring'
data_name = 'ML_Database_Final_Calculated.csv'
save_train_name = 'ring_train_2w.csv'
save_test_name = 'ring_test_2w.csv'

# 初始划分比例（虽然最后会按数量重新分配，但这里决定了初始的切割点）
split_ratio = 0.8

# processing---------------------------------------------------
data_path = os.path.join(root_dir, data_name)
save_train_path = os.path.join(root_dir, save_train_name)
save_test_path = os.path.join(root_dir, save_test_name)

data = pd.read_csv(data_path)

# 1. 获取第二列的所有唯一值
unique_features = data.iloc[:, 1].unique()
np.random.shuffle(unique_features) # 可选：打乱特征顺序以增加随机性

# 2. 划分特征池
split_idx = int(len(unique_features) * split_ratio)
features_group_a = unique_features[:split_idx]
features_group_b = unique_features[split_idx:]

# 3. 根据特征池所属，将原始数据行归类
set_a = data[data.iloc[:, 1].isin(features_group_a)].copy()
set_b = data[data.iloc[:, 1].isin(features_group_b)].copy()

# 4. 判定：哪个数量多哪个做训练集
if len(set_a) >= len(set_b):
    train_data = set_a
    test_data = set_b
    print(f"Group A 样本数 ({len(set_a)}) 更多，设为训练集")
else:
    train_data = set_b
    test_data = set_a
    print(f"Group B 样本数 ({len(set_b)}) 更多，设为训练集")

# 5. 最终验证（检查交集）
common_features = set(train_data.iloc[:, 1]) & set(test_data.iloc[:, 1])
if not common_features:
    print("验证通过：训练集与测试集的第二列完全无交集！")
else:
    print(f"警告：发现 {len(common_features)} 个重复特征，请检查代码逻辑。")

# 保存文件
train_data.to_csv(save_train_path, index=False)
test_data.to_csv(save_test_path, index=False)

print("-" * 30)
print(f"最终训练集: {len(train_data)} | 最终测试集: {len(test_data)}")
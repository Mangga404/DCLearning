import pandas as pd
import os
import networkx as nx

# settings-----------------------------------------------------
root_dir = '../data/ring'
data_name = 'ReSolved_LongFormat.csv'
save_train_name = 'ring_train_2w.csv'
save_test_name = 'ring_test_2w.csv'

# 期望的划分比例（尽量接近这个比例，但由于必须 LBO，不一定精确）
target_ratio = 0.8

# processing---------------------------------------------------
data_path = os.path.join(root_dir, data_name)
save_train_path = os.path.join(root_dir, save_train_name)
save_test_path = os.path.join(root_dir, save_test_name)

data = pd.read_csv(data_path)

# 1. 使用 NetworkX 构建关联图
# 为了区分第一列和第二列相同的值，我们在值前面加前缀
G = nx.Graph()

for idx, row in data.iterrows():
    u = f"c1_{row.iloc[0]}"
    v = f"c2_{row.iloc[1]}"
    G.add_edge(u, v, row_idx=idx)

# 2. 找到所有独立且不相关的连通分量 (Connected Components)
# 每个 component 就是一个“绝对隔离”的数据簇
components = list(nx.connected_components(G))

# 3. 统计每个独立簇包含的原始数据行索引
cluster_indices = []
for comp in components:
    indices = []
    # 遍历该簇中的边（即原始数据的行）
    subgraph = G.subgraph(comp)
    for _, _, edge_data in subgraph.edges(data=True):
        indices.append(edge_data['row_idx'])
    if indices:
        cluster_indices.append(indices)

# 按每个簇包含的行数从大到小排序
cluster_indices.sort(key=len, reverse=True)

# 4. 贪心划分：将小岛分到两个集合中，尝试接近 target_ratio
total_rows = len(data)
set_a_indices = []
current_count = 0

for indices in cluster_indices:
    # 如果加上这个簇还没超过目标比例，就放进集合 A
    if (current_count + len(indices)) / total_rows <= target_ratio:
        set_a_indices.extend(indices)
        current_count += len(indices)
    else:
        # 剩下的放进集合 B
        continue

# 剩下的索引全部归入 set_b
all_indices = set(range(len(data)))
set_b_indices = list(all_indices - set(set_a_indices))

# 容错处理：如果其中一个集合为空（说明所有数据都连在一起了）
if not set_a_indices or not set_b_indices:
    print("⚠️ 警告：数据关联性极强，所有数据构成了一个单一连通块，无法实现完全隔离划分！")
    # 强制将第一个簇分给 B，其余给 A
    set_b_indices = cluster_indices[0]
    set_a_indices = [idx for cluster in cluster_indices[1:] for idx in cluster]

# 5. 最终判定：哪个多哪个做训练集
set_a = data.iloc[set_a_indices].copy()
set_b = data.iloc[set_b_indices].copy()

if len(set_a) >= len(set_b):
    train_data, test_data = set_a, set_b
    print(f"集合 A 规模较大 ({len(set_a)})，设为训练集")
else:
    train_data, test_data = set_b, set_a
    print(f"集合 B 规模较大 ({len(set_b)})，设为训练集")

# 6. 验证 Leave-Both-Out
c1_leak = set(train_data.iloc[:, 0]) & set(test_data.iloc[:, 0])
c2_leak = set(train_data.iloc[:, 1]) & set(test_data.iloc[:, 1])

print("-" * 30)
if not c1_leak and not c2_leak:
    print("✅ 验证成功：Leave-Both-Out 达成！两集之间第一列和第二列均无交集。")
else:
    print(f"❌ 失败：仍存在交集！第一列冲突: {len(c1_leak)}, 第二列冲突: {len(c2_leak)}")

# 保存
train_data.to_csv(save_train_path, index=False)
test_data.to_csv(save_test_path, index=False)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# =========================
# 路径设置
# =========================
save_dir = "../data/result"
os.makedirs(save_dir, exist_ok=True)

# =========================
# 读取数据
# =========================
df = pd.read_csv("../data/ring/ML_Database_Final_Calculated.csv")

solute_col = "Solute SMILES"
solvent_col = "Solvent SMILES"

# =========================
# 统计
# =========================
solute_counts = df[solute_col].value_counts()
solvent_counts = df[solvent_col].value_counts()
pair_counts = df.groupby([solute_col, solvent_col]).size()

# =========================
# 保存统计信息
# =========================
with open(os.path.join(save_dir, "dataset_statistics.txt"), "w") as f:
    f.write("===== Solute count statistics =====\n")
    f.write(str(solute_counts.describe()))
    f.write("\nMean: {}\n".format(solute_counts.mean()))
    f.write("Median: {}\n".format(solute_counts.median()))
    f.write("Max: {}\n".format(solute_counts.max()))
    f.write("Min: {}\n\n".format(solute_counts.min()))

    f.write("===== Solvent count statistics =====\n")
    f.write(str(solvent_counts.describe()))
    f.write("\nMean: {}\n".format(solvent_counts.mean()))
    f.write("Median: {}\n\n".format(solvent_counts.median()))

    f.write("===== Pair count statistics =====\n")
    f.write(str(pair_counts.describe()))
    f.write("\n\n")

    top_10_percent = int(len(solute_counts) * 0.1)
    top_sum = solute_counts[:top_10_percent].sum()
    total = solute_counts.sum()
    f.write("Top 10% solutes contribute: {}\n".format(top_sum / total))

# 保存分布表
solute_counts.to_csv(os.path.join(save_dir, "solute_counts.csv"))
solvent_counts.to_csv(os.path.join(save_dir, "solvent_counts.csv"))
pair_counts.to_csv(os.path.join(save_dir, "pair_counts.csv"))

# =========================
# 画图
# =========================

# 1 Solute histogram
plt.figure()
plt.hist(solute_counts.values, bins=50)
plt.title("Solute Frequency Histogram")
plt.xlabel("Occurrences")
plt.ylabel("Count")
plt.savefig(os.path.join(save_dir, "solute_histogram.png"), dpi=300)
plt.close()

# 2 Solvent histogram
plt.figure()
plt.hist(solvent_counts.values, bins=50)
plt.title("Solvent Frequency Histogram")
plt.xlabel("Occurrences")
plt.ylabel("Count")
plt.savefig(os.path.join(save_dir, "solvent_histogram.png"), dpi=300)
plt.close()

# 3 Solute log-log
sorted_counts = np.sort(solute_counts.values)[::-1]

plt.figure()
plt.plot(sorted_counts)
plt.xscale("log")
plt.yscale("log")
plt.title("Solute Frequency Log-Log Plot")
plt.xlabel("Rank")
plt.ylabel("Frequency")
plt.savefig(os.path.join(save_dir, "solute_loglog.png"), dpi=300)
plt.close()

# 4 Solvent log-log
sorted_counts_solvent = np.sort(solvent_counts.values)[::-1]

plt.figure()
plt.plot(sorted_counts_solvent)
plt.xscale("log")
plt.yscale("log")
plt.title("Solvent Frequency Log-Log Plot")
plt.xlabel("Rank")
plt.ylabel("Frequency")
plt.savefig(os.path.join(save_dir, "solvent_loglog.png"), dpi=300)
plt.close()

pivot = df.pivot_table(index=solute_col, columns=solvent_col, aggfunc='size', fill_value=0)

plt.figure(figsize=(8,6))
plt.imshow(pivot, aspect='auto')
plt.xlabel("Solvent")
plt.ylabel("Solute")
plt.title("Solute-Solvent Matrix Sparsity")
plt.colorbar()
plt.savefig(os.path.join(save_dir, "solute_solvent_matrix.png"), dpi=300)
plt.close()
print("All statistics and figures saved to:", save_dir)
import pandas as pd


def analyze_redox_outliers(predict_file, test_data_file):
    try:
        # 1. 读取预测结果
        # 假设 predict.csv 的行顺序与 test 文件的行顺序严格一致
        df_pred = pd.read_csv(predict_file)

        # 2. 筛选误差大于 1 的行
        # 计算绝对误差 |True_Ox - Pred_Ox| > 1
        mask = (df_pred['True_Ox'] - df_pred['Pred_Ox']).abs() > 1
        outlier_indices = df_pred.index[mask].tolist()

        if not outlier_indices:
            print("没有发现误差大于 1 的行。")
            return

        # 3. 读取原始测试数据获取 SMILES
        # 根据你的描述，SMILES 在第一列
        df_test = pd.read_csv(test_data_file)

        # 4. 提取并输出对应的 Solute SMILES
        print(f"找到 {len(outlier_indices)} 个预测偏差较大的溶质：\n")
        print("Index | Solute SMILES")
        print("-" * 30)

        for idx in outlier_indices:
            # 使用 iloc 根据行号定位，并取第一列 (index 0)
            smiles = df_test.iloc[idx, 0]
            print(f"{idx:<6} | {smiles}")

    except FileNotFoundError as e:
        print(f"错误：找不到文件 - {e.filename}")
    except Exception as e:
        print(f"运行出错：{e}")


# 执行脚本
predict_path = '../results_right_ring1/predict.csv'
test_path = '../data/ring/ring_test_2w.csv'

analyze_redox_outliers(predict_path, test_path)
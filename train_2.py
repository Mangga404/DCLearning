import time
import os
import copy
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader

# ==============================================================================
# 关键修改：导入联合数据集和 Collate Function
# ==============================================================================
from src.featurization.joint_dataset import JointRedoxDataset, joint_collate_fn

from src.mpnn.mpnn_model import MPNNModel
from src.transformer import make_model
from src.utils import setup_logger, dict_to_markdown, set_seed
from config import args, model_params

# 设置环境变量
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

# ==============================================================================
# 配置与初始化
# ==============================================================================
set_seed(args['seed'])
device = torch.device(f"cuda:{args['gpu']}" if torch.cuda.is_available() else "cpu")

save_dir = args['save_dir']
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 定义保存路径 (需要同时保存两个模型)
model_path_trans = os.path.join(save_dir, 'transolv_best.pt')
model_path_mpnn = os.path.join(save_dir, 'mpnn_best.pt')
model_path_coupling = os.path.join(save_dir, 'coupling_best.pt')
loss_path = os.path.join(save_dir, 'train_loss.csv')
loss_img = os.path.join(save_dir, 'loss.png')
pred_path = os.path.join(save_dir, 'predict.csv')

F_CONST = 23.06  # 物理常数 (kcal/mol -> V), 请根据你的单位调整


# ==============================================================================
# 辅助函数：Evaluation (重写以适配 Joint Loader)
# ==============================================================================
def evaluate(mpnn_model, transolv_model, coupling_layer,loader, device):
    """
    在测试集上评估，返回 Loss, MAE, RMSE, 以及真实值和预测值
    """
    mpnn_model.eval()
    transolv_model.eval()
    coupling_layer.eval()

    preds = []
    trues = []
    indices = []

    total_mae = 0

    with torch.no_grad():
        for mpnn_batch, trans_batch, E_true, idx in loader:
            # 1. MPNN 前向 (Gas)
            mpnn_batch = mpnn_batch.to(device)
            dg_gas = mpnn_model(mpnn_batch)  # (B, 2)

            # 2. Transolv 前向 (Solvation)
            nodes = trans_batch['nodes'].to(device)
            adj = trans_batch['adj'].to(device)
            dist = trans_batch['dist'].to(device)
            path = trans_batch['path'].to(device)
            mask = (torch.sum(torch.abs(nodes), dim=-1) != 0).to(device)

            dg_sol = transolv_model(nodes, mask, adj, dist, None, path)  # (B, 3)

            # 3. 消融实验修改：拼接并经过全连接层
            combined_features = torch.cat([dg_gas, dg_sol], dim=1)  # 形状 (B, 5)
            E_pred = coupling_layer(combined_features)  # 形状 (B, 2)

            E_true = E_true.to(device)

            # 记录
            preds.append(E_pred.cpu())
            trues.append(E_true.cpu())
            indices.append(idx)

            total_mae += F.l1_loss(E_pred, E_true).item() * E_true.size(0)

    # 汇总
    preds = torch.cat(preds, dim=0)
    trues = torch.cat(trues, dim=0)
    indices = torch.cat(indices, dim=0)

    # ===== 分任务指标 =====
    mae_ox = F.l1_loss(preds[:, 0], trues[:, 0]).item()
    mae_red = F.l1_loss(preds[:, 1], trues[:, 1]).item()

    rmse_ox = torch.sqrt(F.mse_loss(preds[:, 0], trues[:, 0])).item()
    rmse_red = torch.sqrt(F.mse_loss(preds[:, 1], trues[:, 1])).item()
    avg_mae = total_mae / len(loader.dataset)
    rmse_val = torch.sqrt(F.mse_loss(preds, trues))

    return {
        'avg_mae':avg_mae,
        'mae_ox': mae_ox,
        'mae_red': mae_red,
        'rmse_ox': rmse_ox,
        'rmse_red': rmse_red,
        'y_true': trues,
        'y_pred': preds
    }


def plot_parity(y_true, y_pred, title, save_path):
    plt.figure(figsize=(5,5))
    plt.scatter(y_true, y_pred, alpha=0.6)
    lims = [
        min(y_true.min(), y_pred.min()),
        max(y_true.max(), y_pred.max())
    ]
    plt.plot(lims, lims, 'k--')
    plt.xlabel('True (V)')
    plt.ylabel('Predicted (V)')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ==============================================================================
# 主程序
# ==============================================================================
if __name__ == '__main__':

    logger = setup_logger(f"{args['model']}", args['save_dir'])
    logger.info('-' * 60)
    logger.info('Starting Joint Physics-Constrained Training...')
    logger.info('The args are:\n' + f'{dict_to_markdown(args, max_str_len=120)}')

    # 1. 加载数据 (使用 JointRedoxDataset)
    # ----------------------------------------------------
    logger.info("Loading Joint Datasets...")
    train_dataset = JointRedoxDataset(csv_path=args['train_data_path'], num=args['train_num'])
    test_dataset = JointRedoxDataset(csv_path=args['test_data_path'], num=args['test_num'])
    sample_mpnn_data = train_dataset[0]['mpnn_data']
    actual_atom_in_dim = sample_mpnn_data.x.shape[1]  # 应该是 100+
    actual_bond_in_dim = sample_mpnn_data.edge_attr.shape[1]  # 应该是 10-20 左右
    logger.info(f"Detected MPNN Atom Input Dim: {actual_atom_in_dim}")
    logger.info(f"Detected MPNN Bond Input Dim: {actual_bond_in_dim}")

    # 注意：使用 torch的 DataLoader，并传入 joint_collate_fn
    train_loader = DataLoader(train_dataset, batch_size=args['batch_size'], shuffle=True, collate_fn=joint_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args['batch_size'], shuffle=False, collate_fn=joint_collate_fn)

    sample_node_feat = train_dataset[0]['transolv_feat']['nodes']
    actual_d_atom = sample_node_feat.shape[1]
    print(f"Detected actual d_atom: {actual_d_atom}")

    logger.info(f'Train samples: {len(train_dataset)} | Test samples: {len(test_dataset)}')

    # 2. 初始化模型
    # ----------------------------------------------------
    # MPNN
    mpnn = MPNNModel(
        num_layers=3,
        emb_dim=128,
        atom_in_dim=actual_atom_in_dim,  # 使用动态维度
        bond_in_dim=actual_bond_in_dim  # 使用动态维度
    ).to(device)

    # Transolv
    transolv = make_model(**model_params).to(device)

    # 加载预训练权重 (Transolv Only)
    if args['pretrained']:
        pretrained_name = args['pretained_path']
        logger.info(f"Loading pretrained Transolv weights from {pretrained_name}")
        pretrained_state_dict = torch.load(pretrained_name)
        model_state_dict = transolv.state_dict()
        for name, param in pretrained_state_dict.items():
            if 'generator' in name: continue
            if isinstance(param, torch.nn.Parameter): param = param.data
            model_state_dict[name].copy_(param)
    # 新增：消融实验耦合层 (5 -> 2)
    # 输入维度 5: [dg_gas_ox, dg_gas_red, dg_sol_ox, dg_sol_red, dg_sol_neutral]
    coupling_layer = torch.nn.Linear(5, 2).to(device)
    # 统计参数
    total_params = sum(p.numel() for p in transolv.parameters()) + sum(p.numel() for p in mpnn.parameters())
    logger.info(f'Total trainable parameters (Joint): {total_params / 1e6:.2f}M')

    # 3. 优化器 (需要把 coupling_layer 的参数也传进去)
    # ----------------------------------------------------
    all_params = list(mpnn.parameters()) + list(transolv.parameters()) + list(coupling_layer.parameters())
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, all_params), lr=args['lr'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args['step_size'], gamma=args['gamma'])

    # 4. 训练循环
    # ----------------------------------------------------
    start_time = time.time()
    history = {'train_loss': [], 'val_loss_ox': [],'val_loss_red': []}
    best_val_loss = 1e9
    es = 0

    logger.info('Start training loop...')

    for epoch in range(args['epochs']):
        mpnn.train()
        transolv.train()
        train_epoch_loss = 0.0
        current_lr = optimizer.param_groups[0]['lr']

        for batch_idx, (mpnn_batch, trans_batch, E_true, _) in enumerate(train_loader):
            optimizer.zero_grad()

            # --- A. MPNN Forward ---
            mpnn_batch = mpnn_batch.to(device)
            dg_gas = mpnn(mpnn_batch)  # (B, 2)

            # --- B. Transolv Forward ---
            nodes = trans_batch['nodes'].to(device)
            adj = trans_batch['adj'].to(device)
            dist = trans_batch['dist'].to(device)
            path = trans_batch['path'].to(device)
            mask = (torch.sum(torch.abs(nodes), dim=-1) != 0).to(device)

            # Noise Injection (保留你原有的噪声逻辑)
            if args['noise']:
                sp3_mask = trans_batch['sp3'].to(device)
                torch.manual_seed(epoch)
                noise = torch.randn_like(dist) * args['noise_std'] * sp3_mask
                dist = dist + noise

            dg_sol = transolv(nodes, mask, adj, dist, None, path)  # (B, 3)
            '''
            if torch.isnan(dg_sol).any():
                print("dg_sol nan")
                print("mask sum:", mask.sum(dim=1))
                break
            '''
            if torch.isnan(dist).any():
                print("dist nan detected")
                break

            if torch.isinf(dist).any():
                print("dist inf detected")
                break
            # print(f"dg_gas shape: {dg_gas.shape}, dg_sol shape: {dg_sol.shape}")

            # --- C. 消融实验：全连接耦合 (替代原有的物理公式) ---
            # 原物理公式：
            # E_ox_pred = (dg_gas[:, 0] + (dg_sol[:, 0] - dg_sol[:, 2])) / (-F_CONST)

            combined_features = torch.cat([dg_gas, dg_sol], dim=1)  # (B, 5)
            E_pred = coupling_layer(combined_features)  # (B, 2)

            # --- D. Loss & Backprop ---
            loss = F.mse_loss(E_pred, E_true.to(device))
            '''
            # === 调试：定位 NaN 源头 ===
            if torch.isnan(dg_gas).any():
                print("发现 MPNN 输出 NaN！检查输入数据或聚合方式。")
            if torch.isnan(dg_sol).any():
                print("发现 Transolv 输出 NaN！极有可能是 SMILES 中包含 '.' 导致距离矩阵异常。")
            '''
            loss.backward()

            torch.nn.utils.clip_grad_norm_(mpnn.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(transolv.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(coupling_layer.parameters(), max_norm=1.0)
            optimizer.step()

            train_epoch_loss += loss.item()

        avg_train_loss = train_epoch_loss / len(train_loader)

        # --- Validation ---
        metrics = evaluate(mpnn, transolv, coupling_layer,test_loader, device)
        scheduler.step()
        history['train_loss'].append(avg_train_loss)
        history['val_loss_ox'].append(metrics["mae_ox"])
        history['val_loss_red'].append(metrics["mae_red"])

        logger.info(f'Epoch: {epoch + 1:03d}/{args["epochs"]:03d} | '
                    f'Train Loss: {avg_train_loss:.6f} | '
                    f'MAE(ox): {metrics["mae_ox"]:.6f} | '
                    f'MAE(red): {metrics["mae_red"]:.6f} | '
                    f'LR: {current_lr:.8f}')

        # Early Stopping & Saving
        if metrics["avg_mae"] < best_val_loss:
            best_val_loss = metrics["avg_mae"]
            # 同时保存两个模型
            torch.save(transolv.state_dict(), model_path_trans)
            torch.save(mpnn.state_dict(), model_path_mpnn)
            torch.save(coupling_layer.state_dict(), model_path_coupling)
            es = 0
            logger.info(">>> Best model saved.")
        else:
            es += 1
            if es > args['es_patience']:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

    end_time = time.time()
    logger.info(f"Training finished in {(end_time - start_time) / 60:.2f} min")

    # 5. 最终测试与结果保存
    # ----------------------------------------------------
    # 加载最佳权重
    mpnn.load_state_dict(torch.load(model_path_mpnn))
    transolv.load_state_dict(torch.load(model_path_trans))
    metrics = evaluate(mpnn, transolv, coupling_layer,test_loader, device)
    y_true = metrics['y_true'].numpy()
    y_pred = metrics['y_pred'].numpy()

    # R2
    r2_ox = r2_score(y_true[:, 0], y_pred[:, 0])
    r2_red = r2_score(y_true[:, 1], y_pred[:, 1])

    # |ΔE| ratio
    ratio_ox_01 = (np.abs(y_true[:, 0] - y_pred[:, 0]) < 0.1).mean()
    ratio_red_01 = (np.abs(y_true[:, 1] - y_pred[:, 1]) < 0.1).mean()

    logger.info(
        f"\nFinal Test Results:\n"
        f"Ox  | MAE {metrics['mae_ox']:.4f} | RMSE {metrics['rmse_ox']:.4f} | R2 {r2_ox:.4f}\n"
        f"Red | MAE {metrics['mae_red']:.4f} | RMSE {metrics['rmse_red']:.4f} | R2 {r2_red:.4f}\n"
    )

    # 保存 CSV
    df_loss = pd.DataFrame(history)
    df_loss.to_csv(loss_path, index=False)

    # 简单的预测结果 CSV (只保存前几列作为示例，因为 SMILES 在 JointDataset 里可能没有直接传递回来，
    # 如果需要 SMILES，需要在 joint_dataset.py 的 __getitem__ 里把 SMILES 字符串也传出来)
    pred_df = pd.DataFrame(y_true, columns=['True_Ox', 'True_Red'])
    pred_df['Pred_Ox'] = y_pred[:, 0]
    pred_df['Pred_Red'] = y_pred[:, 1]
    pred_df.to_csv(pred_path, index=False)

    # 绘图
    plot_parity(
        y_true[:, 0], y_pred[:, 0],
        "Oxidation Potential",
        os.path.join(save_dir, "parity_ox.png")
    )

    plot_parity(
        y_true[:, 1], y_pred[:, 1],
        "Reduction Potential",
        os.path.join(save_dir, "parity_red.png")
    )
    plt.figure()
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss_ox'], label='Val_ox')
    plt.plot(history['val_loss_red'], label='Val_red')
    plt.legend()
    plt.savefig(loss_img)
    plt.show()

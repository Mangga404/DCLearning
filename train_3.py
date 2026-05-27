import time
import os
import copy
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader

# ==============================================================================
# 导入自定义模块
# ==============================================================================
from src.featurization.joint_dataset import JointRedoxDataset, joint_collate_fn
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

# 保存路径：仅保存 Transolv 和新增的线性层
model_path_trans = os.path.join(save_dir, 'transolv_only_best.pt')
model_path_fc = os.path.join(save_dir, 'fc_head_best.pt')
loss_path = os.path.join(save_dir, 'train_loss_ablation.csv')
loss_img = os.path.join(save_dir, 'loss_ablation.png')
pred_path = os.path.join(save_dir, 'predict_ablation.csv')


# ==============================================================================
# 辅助函数：Evaluation (仅使用 Transolv)
# ==============================================================================
def evaluate(transolv_model, fc_layer, loader, device):
    transolv_model.eval()
    fc_layer.eval()

    preds = []
    trues = []
    total_mae = 0

    with torch.no_grad():
        for _, trans_batch, E_true, idx in loader:
            # 1. Transolv 前向
            nodes = trans_batch['nodes'].to(device)
            adj = trans_batch['adj'].to(device)
            dist = trans_batch['dist'].to(device)
            path = trans_batch['path'].to(device)
            mask = (torch.sum(torch.abs(nodes), dim=-1) != 0).to(device)

            # dg_sol 形状为 (B, 3) -> [sol_ox, sol_red, sol_neutral]
            dg_sol = transolv_model(nodes, mask, adj, dist, None, path)

            # 2. 消融实验：3 -> 2 映射
            E_pred = fc_layer(dg_sol)  # (B, 2)
            E_true = E_true.to(device)

            preds.append(E_pred.cpu())
            trues.append(E_true.cpu())
            total_mae += F.l1_loss(E_pred, E_true).item() * E_true.size(0)

    preds = torch.cat(preds, dim=0)
    trues = torch.cat(trues, dim=0)

    mae_ox = F.l1_loss(preds[:, 0], trues[:, 0]).item()
    mae_red = F.l1_loss(preds[:, 1], trues[:, 1]).item()
    rmse_ox = torch.sqrt(F.mse_loss(preds[:, 0], trues[:, 0])).item()
    rmse_red = torch.sqrt(F.mse_loss(preds[:, 1], trues[:, 1])).item()
    avg_mae = total_mae / len(loader.dataset)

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
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, alpha=0.6, color='coral')
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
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

    logger = setup_logger("Ablation_TransolvOnly", args['save_dir'])
    logger.info('Starting Ablation Study: Transolv + 3x2 FC Layer (No MPNN)')

    # 1. 加载数据
    train_dataset = JointRedoxDataset(csv_path=args['train_data_path'], num=args['train_num'])
    test_dataset = JointRedoxDataset(csv_path=args['test_data_path'], num=args['test_num'])
    train_loader = DataLoader(train_dataset, batch_size=args['batch_size'], shuffle=True, collate_fn=joint_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args['batch_size'], shuffle=False, collate_fn=joint_collate_fn)

    # 2. 初始化模型
    # Transolv
    transolv = make_model(**model_params).to(device)

    # 消融实验核心：3 -> 2 的全连接层
    fc_head = nn.Linear(3, 2).to(device)

    # 统计参数
    total_params = sum(p.numel() for p in transolv.parameters()) + sum(p.numel() for p in fc_head.parameters())
    logger.info(f'Total trainable parameters (Ablation): {total_params / 1e6:.2f}M')

    # 3. 优化器
    optimizer = torch.optim.Adam(
        list(transolv.parameters()) + list(fc_head.parameters()),
        lr=args['lr']
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args['step_size'], gamma=args['gamma'])

    # 4. 训练循环
    start_time = time.time()
    history = {'train_loss': [], 'val_mae_ox': [], 'val_mae_red': []}
    best_val_loss = 1e9
    es = 0

    for epoch in range(args['epochs']):
        transolv.train()
        fc_head.train()
        train_epoch_loss = 0.0

        for batch_idx, (_, trans_batch, E_true, _) in enumerate(train_loader):
            optimizer.zero_grad()

            # Transolv 前向
            nodes = trans_batch['nodes'].to(device)
            adj = trans_batch['adj'].to(device)
            dist = trans_batch['dist'].to(device)
            path = trans_batch['path'].to(device)
            mask = (torch.sum(torch.abs(nodes), dim=-1) != 0).to(device)

            # 注入噪声逻辑
            if args['noise']:
                sp3_mask = trans_batch['sp3'].to(device)
                noise = torch.randn_like(dist) * args['noise_std'] * sp3_mask
                dist = dist + noise

            dg_sol = transolv(nodes, mask, adj, dist, None, path)

            # --- 关键：仅使用 Transolv 输出进行线性映射 ---
            E_pred = fc_head(dg_sol)

            loss = F.mse_loss(E_pred, E_true.to(device))
            loss.backward()

            torch.nn.utils.clip_grad_norm_(transolv.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(fc_head.parameters(), max_norm=1.0)
            optimizer.step()

            train_epoch_loss += loss.item()

        avg_train_loss = train_epoch_loss / len(train_loader)
        metrics = evaluate(transolv, fc_head, test_loader, device)
        scheduler.step()

        history['train_loss'].append(avg_train_loss)
        history['val_mae_ox'].append(metrics["mae_ox"])
        history['val_mae_red'].append(metrics["mae_red"])

        logger.info(f'Epoch: {epoch + 1:03d} | Train Loss: {avg_train_loss:.6f} | '
                    f'MAE(ox): {metrics["mae_ox"]:.4f} | MAE(red): {metrics["mae_red"]:.4f}')

        # 保存最优模型
        if metrics["avg_mae"] < best_val_loss:
            best_val_loss = metrics["avg_mae"]
            torch.save(transolv.state_dict(), model_path_trans)
            torch.save(fc_head.state_dict(), model_path_fc)
            logger.info(">>> Best ablation model saved.")
            es = 0
        else:
            es += 1
            if es > args['es_patience']:
                break

    # 5. 最终测试
    transolv.load_state_dict(torch.load(model_path_trans))
    fc_head.load_state_dict(torch.load(model_path_fc))

    final_metrics = evaluate(transolv, fc_head, test_loader, device)
    y_true = final_metrics['y_true'].numpy()
    y_pred = final_metrics['y_pred'].numpy()
    # R2
    r2_ox = r2_score(y_true[:, 0], y_pred[:, 0])
    r2_red = r2_score(y_true[:, 1], y_pred[:, 1])

    logger.info(f"\nFinal Ablation Test Results (Transolv Only):\n"
                f"Ox  | MAE {final_metrics['mae_ox']:.4f} | RMSE {final_metrics['rmse_ox']:.4f} | R2 {r2_ox:.4f}\n"
        f"Red | MAE {final_metrics['mae_red']:.4f} | RMSE {final_metrics['rmse_red']:.4f} | R2 {r2_red:.4f}\n")

    # 保存结果与绘图
    pd.DataFrame(history).to_csv(loss_path, index=False)
    plot_parity(y_true[:, 0], y_pred[:, 0], "Ox (Ablation: Transolv Only)",
                os.path.join(save_dir, "parity_ox_ablation.png"))
    plot_parity(y_true[:, 1], y_pred[:, 1], "Red (Ablation: Transolv Only)",
                os.path.join(save_dir, "parity_red_ablation.png"))

    plt.figure()
    plt.plot(history['train_loss'], label='Train Loss')
    plt.legend()
    plt.savefig(loss_img)
import math
import torch
import numpy as np
import random
import pandas as pd
import torch.nn.functional as F
from torch.nn.init import _calculate_fan_in_and_fan_out, _no_grad_normal_, _no_grad_uniform_
import os
import logging
import sys
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


def rmse(preds, labels):
    return torch.sqrt(torch.mean((preds - labels) ** 2))

def dict_to_markdown(d, max_str_len=120):
    # convert list into its str representation
    # d = {k: v.__repr__() if isinstance(v, list) else v for k, v in d.items()}
    # truncate string that is longer than max_str_len
    if max_str_len is not None:
        d = {k: v[-max_str_len:] if isinstance(v, str) else v for k, v in d.items()}
    return pd.DataFrame(d, index=[0]).transpose().to_markdown()


def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def test(
        mpnn,
        transolv,
        loader,  # 注意：这里传入的是联合 DataLoader
        device,
        F_const=23.06
):
    """
    使用联合 Dataset 进行测试
    """
    mpnn.eval()
    transolv.eval()

    E_pred_ls = []
    E_true_ls = []
    index_ls = []
    total_loss = 0

    with torch.no_grad():
        for mpnn_batch, trans_batch, E_true, indices in loader:
            # 1. 准备数据
            mpnn_batch = mpnn_batch.to(device)
            E_true = E_true.to(device)

            nodes = trans_batch['nodes'].to(device)
            adj = trans_batch['adj'].to(device)
            dist = trans_batch['dist'].to(device)
            path = trans_batch['path'].to(device)
            # 根据 nodes 自动生成 mask
            mask = (torch.sum(torch.abs(nodes), dim=-1) != 0).to(device)

            # 2. 前向传播
            # MPNN 输出：(B, 2) -> [dg_gas_ox, dg_gas_red]
            dg_gas = mpnn(mpnn_batch)

            # Transolv 输出：(B, 3) -> [dg_sol_ox, dg_sol_red, dg_sol_N]
            dg_sol = transolv(nodes, mask, adj, dist, None, path)

            # 3. 物理公式组合 (Born-Haber Cycle)
            # E_ox = (dG_gas_ox + (dG_sol_ox - dG_sol_N)) / -F
            E_ox_pred = (dg_gas[:, 0] + (dg_sol[:, 0] - dg_sol[:, 2])) / (-F_const)
            # E_red = (dG_gas_red + (dg_sol_red - dG_sol_N)) / -F
            E_red_pred = (dg_gas[:, 1] + (dg_sol[:, 1] - dg_sol[:, 2])) / (-F_const)

            E_pred = torch.stack([E_ox_pred, E_red_pred], dim=1)

            # 4. 统计结果
            E_pred_ls.append(E_pred.cpu())
            E_true_ls.append(E_true.cpu())
            index_ls.append(indices.cpu())

            # 计算 Batch Loss (MAE)
            batch_mae = F.l1_loss(E_pred, E_true)
            total_loss += batch_mae.item() * E_true.size(0)

    # 5. 汇总数据
    E_pred_all = torch.cat(E_pred_ls, dim=0)
    E_true_all = torch.cat(E_true_ls, dim=0)
    index_all = torch.cat(index_ls, dim=0)

    avg_loss = total_loss / len(index_all)
    mae = F.l1_loss(E_pred_all, E_true_all)
    rmse = torch.sqrt(F.mse_loss(E_pred_all, E_true_all))

    return avg_loss, mae, rmse, E_true_all, E_pred_all, index_all




def earily_stop(val_acc_history, tasks, early_stop_step_single,
                early_stop_step_multi, required_progress):
    """
    Stop the training if there is no non-trivial progress in k steps
    @param val_acc_history: a list contains all the historical validation acc
    @param required_progress: the next acc should be higher than the previous by
        at least required_progress amount to be non-trivial
    @param t: number of training steps
    @return: a boolean indicates if the model should earily stop
    """
    # TODO: add your code here
    if len(tasks) == 1:
        t = early_stop_step_single
    else:
        t = early_stop_step_multi

    if len(val_acc_history)>t:
        if val_acc_history[-1] - val_acc_history[-1-t] < required_progress:
            return True
    return False


def xavier_normal_small_init_(tensor, gain=1.):
    # type: (Tensor, float) -> Tensor
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * math.sqrt(2.0 / float(fan_in + 4*fan_out))

    return _no_grad_normal_(tensor, 0., std)


def xavier_uniform_small_init_(tensor, gain=1.):
    # type: (Tensor, float) -> Tensor
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * math.sqrt(2.0 / float(fan_in + 4*fan_out))
    a = math.sqrt(3.0) * std  # Calculate uniform bounds from standard deviation

    return _no_grad_uniform_(tensor, -a, a)



def setup_logger(name, save_dir, filename="training_log.txt"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    ch = logging.StreamHandler(stream=sys.stdout)
    ch.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s %(name)s %(levelname)s: %(message)s")
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if save_dir:
        fh = logging.FileHandler(os.path.join(save_dir, filename))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        logger.propagate = False

    return logger



class L2Loss(torch.nn.Module):
    def __init__(self):
        super(L2Loss, self).__init__()

    def forward(self, y_pred, y_true):
        squared_errors = (y_pred - y_true) ** 2
        return torch.mean(squared_errors)

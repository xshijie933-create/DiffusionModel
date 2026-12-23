#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练条件扩散残差模型（v/ε prediction、Min-SNR、EMA 与采样验证）。

流程衔接（同目录）：
    step2acc_residual.py → residual_norm(r0) + valid_mask（无效点 NaN）
    step3noised.py       → 提供 make_alphas_cumprod 调度；训练时按相同公式在 torch 现采
    step4denoise_unet.py → 本脚本训练的网络：model_output = net(r_t, t, cond)
    损失：Min-SNR 加权掩码 MSE；t、ε 每个 batch 现场采样，
          每轮 epoch 噪声都不同（等价无限增广，禁止读 step3noised 的离线缓存）。

冻结约定：基线 ResUNet 不参与本训练（其信息已在 r0 中），
          优化器只接收去噪网络参数。

输出（--output-dir 非空则拒绝，遵循不覆盖已有结果）：
    DiffusionBestModel.pth : 最优采样残差 RMSE 的 EMA 权重、验证 α 与完整配置
    DiffusionLoss.npz      : train/val 损失曲线与 lr
    DiffusionReport.json   : 数据路径/样本划分/超参/设备/版本

用法（服务器 venv 内）：
    python step5diffusion.py --train-residuals /path/residual/train \
        --valid-residuals /path/residual/valid --device npu:0
    # DDP 双卡（需先配 HCCL 环境与 ASCEND_RT_VISIBLE_DEVICES=卡0,卡1）：
    python step5diffusion.py --device npu --world-size 2 \
        --train-residuals /path/residual/train --output-dir /path/diffusion_run_ddp
    # 无独立验证集时：按目标年月分组，用 --val-fraction 划出验证集（固定 seed）
"""
import os

# ==== 限制科学计算库线程数（必须在 import numpy 之前设置才生效）====
NUM_THREADS = 8
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = str(NUM_THREADS)

import argparse
import csv
import json
import random
import hashlib
from collections import OrderedDict
from contextlib import contextmanager
import time
from pathlib import Path

# Support direct execution without shadowing the standard-library code module.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "MODEL.model"


import numpy as np
import torch
from MODEL.model.checkpoints import load_checkpoint, save_checkpoint
import torch.nn as nn
import torch.utils.data as td
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler

# CANN environment must be loaded by the launcher before Python starts.
# Respect the operator's cache configuration; 500001 is not a cache-specific error.
try:
    import torch_npu  # noqa: F401  NPU 后端注册，无 NPU 环境可缺省
except ImportError:
    pass

from MODEL.model.data_checks import (
    target_groups, grouped_split, check_disjoint, check_baseline_provenance,
)
from MODEL.model.conditioning import build_condition
from MODEL.model_1.step4denoise_unet import DenoiseUNet
from MODEL.model_1.step3noised import make_alphas_cumprod
from MODEL.residual_checks import check_files_scale, check_scale, fit_training_scale

from MODEL.model_1.run_paths import DIFFUSION_ROOT, resolve_baseline_checkpoint

DEFAULT_RESIDUAL_DIR = str(DIFFUSION_ROOT / "residual")
DEFAULT_OUTPUT_DIR = str(DIFFUSION_ROOT / "diffusion_run")
MAX_NPU_CARDS = 2                 # 项目资源上限：最多使用 2 张 NPU


def resolve_world_size(args):
    """DDP 进程数（=卡数）：--world-size 显式优先；0=auto 取 min(可见卡, 2)。"""
    if args.world_size > 0:
        return args.world_size
    if args.device in ("auto", "npu") \
            and hasattr(torch, "npu") and torch.npu.is_available():
        return min(torch.npu.device_count(), MAX_NPU_CARDS)
    return 1


def setup_seed(seed):
    """固定 torch/cpu 随机种子并开启确定性算法（与 Step4/5 惯例一致）。"""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def pick_device(name):
    """auto：npu > cuda > cpu；显式设备名原样返回并做可用性校验。"""
    if name == "auto":
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu:0"
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"
    if name.startswith("npu") and not (hasattr(torch, "npu") and torch.npu.is_available()):
        raise RuntimeError("请求 NPU 但当前环境不可用")
    return name


def unwrap_model(model):
    return model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model


def init_ema(model):
    return {name: value.detach().clone() for name, value in unwrap_model(model).named_parameters()}


@torch.no_grad()
def update_ema(model, shadow, decay):
    for name, value in unwrap_model(model).named_parameters():
        shadow[name].mul_(decay).add_(value.detach(), alpha=1.0 - decay)


def ema_model_state(model, shadow):
    state = {name: value.detach().clone()
             for name, value in unwrap_model(model).state_dict().items()}
    for name, value in shadow.items():
        state[name] = value.detach().clone()
    return state


@contextmanager
def ema_parameters(model, shadow):
    module = unwrap_model(model)
    try:
        with torch.no_grad():
            for name, value in module.named_parameters():
                value.data, shadow[name] = shadow[name], value.data
        yield module
    finally:
        with torch.no_grad():
            for name, value in module.named_parameters():
                value.data, shadow[name] = shadow[name], value.data


def diffusion_target(r0, eps, t, acum, prediction_type):
    if prediction_type == "epsilon":
        return eps
    if prediction_type != "v":
        raise ValueError("prediction_type must be epsilon or v")
    ab = acum[t].reshape(-1, 1, 1, 1)
    return torch.sqrt(ab) * eps - torch.sqrt(1.0 - ab) * r0


def output_to_epsilon(output, x_t, t, acum, prediction_type):
    if prediction_type == "epsilon":
        return output
    if prediction_type != "v":
        raise ValueError("prediction_type must be epsilon or v")
    ab = acum[t].reshape(-1, 1, 1, 1)
    return torch.sqrt(ab) * output + torch.sqrt(1.0 - ab) * x_t


def min_snr_weights(t, acum, gamma, prediction_type):
    if gamma is None:
        return None
    ab = acum[t]
    snr = ab / (1.0 - ab).clamp(min=1e-12)
    clipped = torch.minimum(snr, torch.full_like(snr, gamma))
    return clipped / (snr if prediction_type == "epsilon" else snr + 1.0)


class ResidualDataset(td.Dataset):
    """从残差 .npz（单文件或批量）读取 r0、基线条件 cond 与 valid_mask。

    - 顶层类：DataLoader worker（含 Windows spawn）可 pickle，同 Step5 惯例；
    - 批量文件 residual_norm [N,H,W] 每 worker 惰性打开一次并缓存；
    - 条件通道：cond = prediction / s_r（与 r0 同一尺度空间）；
    - 无效点处理：r0 在 mask 外置 0；条件在 keep_cond_bbox=True 时保留整个 bbox 的环流，
      False 时在 mask 外同样置 0（旧行为）；网络输入恒为有限值；
    - t 与 ε 不在这里采样——交由训练循环每 batch 现采（保证每轮不同）。
    """

    def __init__(self, paths, cache_bytes=64 * 1024 * 1024, normalization_scale=None,
                 condition_norm=None, baseline_norm=None, keep_cond_bbox=False,
                 include_mask=False, include_coordinates=False,
                 include_metadata=False):
        self.normalization_scale = (check_scale(normalization_scale)
                                    if normalization_scale is not None else None)
        # 环流条件归一化统计 (mean[8], std[8])；None 表示退回 1 通道基线条件
        self.condition_norm = condition_norm
        self.baseline_norm = baseline_norm
        self.include_mask = bool(include_mask)
        self.include_coordinates = bool(include_coordinates)
        self.include_metadata = bool(include_metadata)
        # True=条件保留整个 bbox（仅 loss/更新限 EC）；False=条件在无效点置 0（旧行为）
        self.keep_cond_bbox = bool(keep_cond_bbox)
        self.paths = [str(p) for p in paths]
        self.items = []          # (path, 批量内局部索引)
        self._cache = OrderedDict()
        self.cache_bytes = cache_bytes
        self._cache_size = 0
        for p in self.paths:
            with np.load(p, allow_pickle=False) as data:
                key = "residual_norm" if "residual_norm" in data.files else "residual"
                if key not in data.files:
                    raise KeyError("残差文件需含 residual_norm 或 residual：%s" % p)
                if "prediction" not in data.files:
                    raise KeyError("残差文件缺少 prediction（基线条件），请用新版 "
                                   "step2acc_residual.py 重新生成：%s" % p)
                shape = data[key].shape
                if len(shape) not in (2, 3) or any(size <= 0 for size in shape):
                    raise ValueError(f"{p}: expected nonempty [H,W] or [N,H,W]")
                n = 1 if len(shape) == 2 else int(shape[0])
            self.items.extend((p, j) for j in range(n))

    def __len__(self):
        return len(self.items)

    def _arrays(self, path):
        """取一个文件的 (r0, cond, mask) 全量数组（float32），每 worker 缓存一份。"""
        if path not in self._cache:
            with np.load(path, allow_pickle=False) as data:
                if "residual_scale" not in data.files:
                    raise KeyError("残差文件缺少 residual_scale：%s" % path)
                scale = check_scale(data["residual_scale"], source=path)
                target_scale = self.normalization_scale or scale
                if self.normalization_scale is not None and "residual" in data.files:
                    r0 = (data["residual"].astype(np.float64) / target_scale).astype(np.float32)
                elif "residual_norm" in data.files:
                    r0 = data["residual_norm"].astype(np.float32)
                    r0 = r0 * (scale / target_scale)
                else:
                    r0 = (data["residual"].astype(np.float32) / target_scale).astype(np.float32)
                if "valid_mask" not in data.files:
                    raise KeyError("残差文件缺少 valid_mask：%s" % path)
                prediction = data["prediction"].astype(np.float32)
                mask = data["valid_mask"].astype(np.float32)
                if r0.ndim == 2:               # [lat,lon] → [1,lat,lon] 统一批维
                    r0, mask = r0[None], mask[None]
                if prediction.ndim == 2:
                    prediction = prediction[None]
                context = (data["prediction_context"].astype(np.float32)
                           if "prediction_context" in data.files else prediction)
                circulation = (data["condition_input"].astype(np.float32)
                               if "condition_input" in data.files else None)
                latitude = data["latitude"] if "latitude" in data.files else None
                longitude = data["longitude"] if "longitude" in data.files else None
                metadata = {key: data[key] for key in ("target_month", "lead_months")
                            if key in data.files}
                cond = build_condition(
                    prediction, mask > 0, target_scale,
                    prediction_context=context, circulation=circulation,
                    circulation_norm=self.condition_norm, baseline_norm=self.baseline_norm,
                    latitude=latitude, longitude=longitude,
                    include_mask=self.include_mask,
                    include_coordinates=self.include_coordinates,
                    metadata=metadata, include_metadata=self.include_metadata,
                    keep_context=self.keep_cond_bbox)
                if r0.shape != mask.shape or cond.shape[0] != r0.shape[0] \
                        or cond.shape[-2:] != r0.shape[-2:]:
                    raise ValueError(f"{path}: residual/prediction/mask shapes differ")
                m_bool = mask > 0
                cond_valid = np.where(m_bool[:, None], cond, 0.0)
                if not np.isin(mask, [0, 1]).all() or not (
                        np.isfinite(r0[m_bool]).all() and np.isfinite(cond_valid).all()):
                    raise ValueError(f"{path}: nonfinite values in valid residual/condition/mask")
                arrays = (r0, cond, mask)
                size = sum(a.nbytes for a in arrays)
                if size > self.cache_bytes:
                    return arrays
                while self._cache and self._cache_size + size > self.cache_bytes:
                    _, old = self._cache.popitem(last=False)
                    self._cache_size -= sum(a.nbytes for a in old)
                self._cache[path] = arrays
                self._cache_size += size
        self._cache.move_to_end(path)
        return self._cache[path]

    def __getitem__(self, index):
        path, j = self.items[index]
        r0, cond, mask = self._arrays(path)
        m = mask[j] > 0
        field = np.where(m, np.nan_to_num(r0[j], nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        # cond[j] 已是 [C,H,W]；先保证有限值
        cond_finite = np.nan_to_num(cond[j], nan=0.0, posinf=0.0, neginf=0.0)
        if self.keep_cond_bbox:
            # bbox_context：环流条件保留整个 bbox（残差/损失仍限 EC 有效点）
            cond_field = cond_finite
        else:
            # zero_invalid：条件在无效点也置 0（旧行为）
            cond_field = np.where(m[None], cond_finite, 0.0)
        return (torch.from_numpy(np.ascontiguousarray(field[None], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(cond_field, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(m[None].astype(np.float32))))


def fit_condition_norm(paths):
    """在训练残差上拟合 condition_input 的逐通道均值/标准差（仅有限值）。

    返回 (mean[8], std[8])；所有残差均无 condition_input 时返回 None（退回 1 通道）。
    只在训练子集上计算，验证/测试复用，防止统计信息泄漏。
    """
    sums = np.zeros(8, dtype=np.float64)
    sumsq = np.zeros(8, dtype=np.float64)
    counts = np.zeros(8, dtype=np.float64)
    found = False
    for p in paths:
        with np.load(str(p), allow_pickle=False) as data:
            if "condition_input" not in data.files:
                continue
            x = data["condition_input"].astype(np.float64)     # [8,H,W]
            if x.shape[0] != 8:
                raise ValueError(f"{p}: condition_input must have 8 channels")
            valid = np.isfinite(x)
            sums += np.where(valid, x, 0.0).sum(axis=(1, 2))
            sumsq += np.where(valid, x * x, 0.0).sum(axis=(1, 2))
            counts += valid.sum(axis=(1, 2))
            found = True
    if not found:
        return None
    if (counts <= 0).any():
        raise ValueError("condition_input channel has no finite values")
    mean = sums / counts
    std = np.sqrt(np.maximum(sumsq / counts - mean ** 2, 0.0)).clip(min=1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def fit_baseline_norm(items):
    """Fit baseline mean/std from training items only, including finite context pixels."""
    selected = {}
    for path, index in items:
        selected.setdefault(str(path), []).append(int(index))
    total = total_sq = 0.0
    count = 0
    for path, indices in selected.items():
        with np.load(path, allow_pickle=False) as data:
            key = "prediction_context" if "prediction_context" in data.files else "prediction"
            values = data[key].astype(np.float64)
            if values.ndim == 2:
                values = values[None]
            for index in indices:
                finite = values[index][np.isfinite(values[index])]
                total += float(finite.sum())
                total_sq += float(np.square(finite).sum())
                count += int(finite.size)
    if not count:
        raise ValueError("Training subset has no finite baseline condition values")
    mean = total / count
    std = max(float(np.sqrt(max(total_sq / count - mean * mean, 0.0))), 1e-6)
    return {"mean": mean, "std": std}


def collect_residual_paths(input_path):
    """残差输入解析：单文件 → [文件]；目录 → 排序的 *.npz（排除统计 json）。"""
    input_path = Path(input_path)
    if input_path.is_dir():
        files = sorted(p for p in input_path.glob("*.npz"))
        if not files:
            raise FileNotFoundError("残差目录中没有 .npz：%s" % input_path)
        return files
    if not input_path.is_file():
        raise FileNotFoundError("残差输入不存在：%s" % input_path)
    return [input_path]


def find_test_residuals(paths):
    """泄漏哨兵：按文件名/input_file/source_file/noised_from/split 识别测试集残差。"""
    hits = []
    for p in paths:
        reason = None
        if "Exp3Outcome" in p.name:
            reason = "文件名含 Exp3Outcome"
        else:
            with np.load(str(p), allow_pickle=False) as data:
                for key in ("input_file", "source_file", "noised_from"):
                    if key in data.files and "Exp3Outcome" in str(np.asarray(data[key])):
                        reason = "%s 指向 Exp3Outcome" % key
                        break
                if reason is None and "split" in data.files:
                    values = {str(v).lower() for v in np.asarray(data["split"]).reshape(-1)}
                    if "test" in values:
                        reason = "split=test"
        if reason:
            hits.append((p.name, reason))
    return hits


def forward_q(r0, t, acum, device, gen=None, mask=None):
    """torch 版前向加噪 q(r_t|r0)，公式与 step3noised.py 完全一致。

    gen 给定（如验证集固定种子发生器）时噪声可复现；CPU 采样后搬运到设备，
    小体积传输换取跨后端（cpu/cuda/npu）的确定性。
    """
    b = r0.shape[0]
    eps = torch.randn(r0.shape, generator=gen).to(device)
    if mask is not None:
        valid = mask.bool()
        r0 = torch.where(valid, r0, torch.zeros_like(r0))
        eps = torch.where(valid, eps, torch.zeros_like(eps))
    ab = acum.index_select(0, t.to(device=acum.device, dtype=torch.long)).reshape(
        b, 1, 1, 1)
    r_t = torch.sqrt(ab) * r0 + torch.sqrt(1.0 - ab) * eps
    return r_t, eps


def masked_mse(eps_pred, eps, mask, sample_weights=None):
    """有效格点上的 ε 预测 MSE；mask 为 [B,1,H,W] 的 0/1。

    整批无有效点时返回带计算图的 0（分母 clamp 而非提前 return），
    保证 DDP 下每个 rank 都会执行 backward——跳过某张卡的梯度
    all-reduce 会让另一张卡在集合通信上死锁。
    """
    weights = (torch.ones((mask.shape[0], 1, 1, 1), device=mask.device)
               if sample_weights is None else sample_weights.reshape(-1, 1, 1, 1))
    denom = (mask * weights).sum() * eps.shape[1]
    loss = ((eps_pred - eps) ** 2 * mask * weights).sum() / denom.clamp(min=1.0)
    return loss, float(denom.detach())


class ValidationDataset(td.Dataset):
    """Stable per-sample seeds independent of batch size and rank partitioning."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        source, local = self.dataset, index
        while isinstance(source, td.Subset):
            local = source.indices[local]
            source = source.dataset
        path, item = source.items[local]
        identity = str(Path(path).resolve()) + ":" + str(item)
        seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little") % (2**63 - 1)
        return (*self.dataset[index], seed)


def evaluate(net, loader, acum, device, args):
    # DDP forward can broadcast buffers. Evaluate the module directly because
    # unpadded rank shards can have unequal lengths (including zero samples).
    model = net.module if isinstance(net, nn.parallel.DistributedDataParallel) else net
    model.eval()
    total, weight_sum, offset = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in loader:
            r0, cond, mask = batch[:3]
            ids = batch[3] if len(batch) == 4 else range(offset, offset + len(r0))
            offset += len(r0)
            for i, identity in enumerate(ids):
                gen = torch.Generator().manual_seed((args.seed + int(identity)) % (2**63 - 1))
                r, c, m = (x[i:i + 1].to(device) for x in (r0, cond, mask))
                t = torch.randint(0, args.timesteps, (1,), generator=gen).to(device)
                r_t, eps = forward_q(r, t, acum, device, gen, mask=m)
                output = model(r_t, t, cond=c, valid_mask=m[:, 0].bool())
                target = diffusion_target(r, eps, t, acum, args.prediction_type)
                weights = min_snr_weights(t, acum, args.min_snr_gamma,
                                          args.prediction_type)
                loss, w = masked_mse(output, target, m, weights)
                if w:
                    total += float(loss) * w
                    weight_sum += w
    if dist.is_available() and dist.is_initialized():
        pair = torch.tensor([total, weight_sum], device=device, dtype=torch.float32)
        dist.all_reduce(pair)
        total, weight_sum = float(pair[0]), float(pair[1])
    if weight_sum == 0:
        raise ValueError("Validation set contains no valid pixels")
    return total / weight_sum


@torch.no_grad()
def evaluate_sampled_residual(net, loader, acum, device, args):
    """Fast deterministic DDIM validation and validation-only residual shrinkage.

    The returned RMSE is in normalized-residual units.  Multiplying it by the
    checkpoint residual scale gives the corrected precipitation RMSE whenever
    the validation target is exactly observation minus baseline.
    """
    model = unwrap_model(net)
    model.eval()
    steps = np.unique(np.linspace(0, args.timesteps - 1,
                                  min(args.selection_steps, args.timesteps),
                                  dtype=np.int64))[::-1]
    truth_sq = cross = energy = count = 0.0
    used = 0
    for batch in loader:
        r0, cond, mask = batch[:3]
        identities = batch[3] if len(batch) == 4 else range(used, used + len(r0))
        for index, identity in enumerate(identities):
            if args.selection_max_samples > 0 and used >= args.selection_max_samples:
                break
            r = r0[index:index + 1].to(device)
            c = cond[index:index + 1].to(device)
            m = mask[index:index + 1].to(device).bool()
            samples = []
            for member in range(args.selection_samples):
                seed = (args.seed + int(identity) + member * 1000003) % (2**63 - 1)
                gen = torch.Generator().manual_seed(seed)
                x = torch.randn(r.shape, generator=gen).to(device)
                x = torch.where(m, x, torch.zeros_like(x))
                for pos, t_idx in enumerate(steps):
                    t = torch.full((1,), int(t_idx), device=device, dtype=torch.long)
                    output = model(x, t, cond=c, valid_mask=m[:, 0])
                    eps = output_to_epsilon(output, x, t, acum, args.prediction_type)
                    ab_t = acum[int(t_idx)]
                    x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
                    if args.selection_clip_x0 is not None:
                        x0 = x0.clamp(-args.selection_clip_x0, args.selection_clip_x0)
                    if pos + 1 < len(steps):
                        ab_prev = acum[int(steps[pos + 1])]
                        x = torch.sqrt(ab_prev) * x0 + torch.sqrt(1.0 - ab_prev) * eps
                        x = torch.where(m, x, torch.zeros_like(x))
                    else:
                        x = x0
                samples.append(x)
            estimate = torch.stack(samples).mean(0)
            valid = m.expand_as(r)
            rv, ev = r[valid].double(), estimate[valid].double()
            truth_sq += float(torch.sum(rv * rv))
            cross += float(torch.sum(rv * ev))
            energy += float(torch.sum(ev * ev))
            count += float(rv.numel())
            used += 1
        if args.selection_max_samples > 0 and used >= args.selection_max_samples:
            break
    totals = torch.tensor([truth_sq, cross, energy, count], device=device,
                          dtype=torch.float32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(totals)
    truth_sq, cross, energy, count = (float(value) for value in totals)
    if count <= 0:
        raise ValueError("Sampled validation contains no valid pixels")
    raw_alpha = cross / energy if energy > 0 else 0.0
    alpha = float(np.clip(raw_alpha, args.residual_weight_min,
                          args.residual_weight_max))
    mse = max((truth_sq - 2.0 * alpha * cross + alpha * alpha * energy) / count, 0.0)
    baseline_rmse = float(np.sqrt(truth_sq / count))
    return float(np.sqrt(mse)), alpha, baseline_rmse


def train(rank, world_size, args):
    """训练入口：spawn 模式下 rank 即绑定的 NPU 卡号；world_size=1 时等价原单卡路径。"""
    t0 = time.time()
    dist_on = world_size > 1
    log = (rank == 0)                   # 仅 rank0 打印/写产物，避免双份日志
    if dist_on:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(args.master_port))
        # HCCL socket 端口区间须为 port1-port2；修正外部带脏的非法值（如 auto/200，规避 EI0001）
        _hccl_range = os.environ.get("HCCL_NPU_SOCKET_PORT_RANGE", "").strip()
        if _hccl_range and _hccl_range != "auto":
            _parts = _hccl_range.split("-")
            _valid = (len(_parts) == 2
                      and all(p.isdigit() and 0 < int(p) <= 65535 for p in _parts)
                      and int(_parts[0]) <= int(_parts[1]))
            if not _valid:
                os.environ["HCCL_NPU_SOCKET_PORT_RANGE"] = "20000-60000"
        torch.npu.set_device(rank)
        device = torch.device("npu", rank)
        device_name = "npu:%d" % rank
        dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    else:
        device_name = pick_device(args.device)
        device = torch.device(device_name)
        if device_name.startswith("npu"):
            torch.npu.set_device(device)
    torch.set_num_threads(NUM_THREADS)
    setup_seed(args.seed + rank)        # 每卡独立的噪声流；数据划分仍全局一致

    # ==== 数据：训练残差；无独立验证集时按目标年月分组 ====
    train_paths = collect_residual_paths(args.train_residuals)
    # 训练跟随实际生成残差的权重，防止运行间隔内出现更新的 ResUNet。
    baseline_checkpoint = resolve_baseline_checkpoint(args.baseline_checkpoint, residual_path=train_paths[0])
    check_baseline_provenance(train_paths, baseline_checkpoint)
    with np.load(train_paths[0], allow_pickle=False) as example:
        scheme_d = example.get("loss_region", np.asarray("")).item() == "east_china"
    if scheme_d:
        if args.valid_residuals is None:
            args.valid_residuals = DIFFUSION_ROOT / "residual" / "valid"
        if args.base_channels != 64 or args.disable_circulation_cond:
            raise ValueError("D1 使用 64 基础通道与 8 个 NMME 条件通道")
        args.bbox_context_cond = True
        args.mask_channel = False
        args.spatial_condition = False
        args.metadata_condition = False
    if log:
        print("发现训练残差文件 %d 个；基线权重来源已核验：%s"
              % (len(train_paths), baseline_checkpoint), flush=True)
        print("正在校验尺度和数据划分……",
              flush=True)
    residual_scale = check_files_scale(train_paths)
    hits = find_test_residuals(train_paths)
    if hits:
        msg = ("训练残差中疑似含测试集数据（泄漏风险）："
               + ", ".join("%s（%s）" % (n, r) for n, r in hits[:5]))
        if args.allow_test_residuals:
            if log:
                print("警告：" + msg + "；已显式 --allow-test-residuals，仅限冒烟测试。", flush=True)
        else:
            raise RuntimeError(msg + "。请把 --train-residuals 指向训练年份残差目录；"
                                     "冒烟测试可加 --allow-test-residuals 跳过检查")
    if args.valid_residuals is not None:
        # 条件统计只由训练残差拟合，验证集复用同一组
        if log:
            print("正在拟合训练集条件归一化统计……", flush=True)
        cond_norm = (None if args.disable_circulation_cond
                     else fit_condition_norm(train_paths))
        train_index = ResidualDataset(train_paths).items
        if log:
            print("正在拟合训练集基线归一化统计……", flush=True)
        baseline_norm = fit_baseline_norm(train_index)
        train_ds = ResidualDataset(train_paths, int(args.cache_mb * 1024**2),
                                   condition_norm=cond_norm,
                                   baseline_norm=baseline_norm,
                                   keep_cond_bbox=args.bbox_context_cond,
                                   include_mask=args.mask_channel,
                                   include_coordinates=args.spatial_condition,
                                   include_metadata=args.metadata_condition)
        valid_paths = collect_residual_paths(args.valid_residuals)
        check_baseline_provenance(valid_paths, baseline_checkpoint)
        if log:
            print("发现验证残差文件 %d 个，正在完成数据校验……" % len(valid_paths),
                  flush=True)
        check_files_scale(valid_paths, residual_scale)
        check_disjoint(train_paths, valid_paths)
        valid_hits = find_test_residuals(valid_paths)
        if valid_hits and not args.allow_test_residuals:
            raise ValueError("Validation residuals contain test data: " + str(valid_hits[:5]))
        valid_ds = ResidualDataset(valid_paths, int(args.cache_mb * 1024**2),
                                   condition_norm=cond_norm,
                                   baseline_norm=baseline_norm,
                                   keep_cond_bbox=args.bbox_context_cond,
                                   include_mask=args.mask_channel,
                                   include_coordinates=args.spatial_condition,
                                   include_metadata=args.metadata_condition)
        split_note = "显式验证残差集"
    else:
        full = ResidualDataset(train_paths, int(args.cache_mb * 1024**2),
                               keep_cond_bbox=args.bbox_context_cond,
                               include_mask=args.mask_channel,
                               include_coordinates=args.spatial_condition,
                               include_metadata=args.metadata_condition)
        train_indices, valid_indices = grouped_split(
            target_groups(train_paths), args.val_fraction, args.seed)
        residual_scale = fit_training_scale(full.items[i] for i in train_indices)
        full.normalization_scale = residual_scale
        baseline_norm = fit_baseline_norm(full.items[i] for i in train_indices)
        full.baseline_norm = baseline_norm
        # 条件统计同样只用训练子集拟合；清空缓存使已缓存的 1 通道条件失效
        cond_norm = (None if args.disable_circulation_cond else fit_condition_norm(
            sorted({p for p, _ in (full.items[i] for i in train_indices)})))
        full.condition_norm = cond_norm
        full._cache.clear()
        full._cache_size = 0
        train_ds = td.Subset(full, train_indices)
        valid_ds = td.Subset(full, valid_indices)
        split_note = "Grouped by target year/month; val_fraction=%.2f" % args.val_fraction
    if not len(train_ds) or not len(valid_ds):
        raise ValueError("Training and validation must both contain samples")
    valid_ds = ValidationDataset(valid_ds)
    # DDP：训练按 rank 分片且每 epoch 换序；验证静态分片后 all_reduce 合并
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank,
                                       shuffle=True) if dist_on else None
    valid_sampler = list(range(rank, len(valid_ds), world_size)) if dist_on else None
    train_loader = td.DataLoader(train_ds, batch_size=args.batch_size,
                                 shuffle=(train_sampler is None), sampler=train_sampler,
                                 num_workers=args.num_workers, drop_last=False)
    valid_loader = td.DataLoader(valid_ds, batch_size=args.batch_size,
                                 shuffle=False, sampler=valid_sampler,
                                 num_workers=args.num_workers, drop_last=False)
    if log:
        print("训练样本：%d | 验证样本：%d | 设备：%s×%d | %s"
              % (len(train_ds), len(valid_ds), device_name, world_size, split_note),
              flush=True)

    # ==== 调度与网络 ====
    acum = torch.from_numpy(
        make_alphas_cumprod(args.timesteps, args.beta_start, args.beta_end, args.schedule)
    ).to(device, dtype=torch.float32)
    # 条件通道顺序由 build_condition 固定：可选的 8 个环流通道、ResUNet 基线场、
    # 可选 mask、坐标和元数据。DenoiseUNet 会在入口把它们与 1 通道 r_t 拼接，
    # 而不是为条件场建立独立编码器。
    cond_channels = ((8 if cond_norm is not None else 0) + 1
                     + int(args.mask_channel) + 4 * int(args.spatial_condition)
                     + 3 * int(args.metadata_condition))
    net = DenoiseUNet(in_channels=1, out_channels=1,
                      base_channels=args.base_channels, time_dim=args.time_dim,
                      cond_channels=cond_channels,
                      mask_condition=not args.bbox_context_cond,
                      use_attention=args.attention,
                      time_film=args.time_film).to(device)
    if dist_on:
        net = nn.parallel.DistributedDataParallel(net, device_ids=[rank])
    # 冻结约定：优化器只接收去噪网络参数
    # Materialize once: AdamW consumes a parameters() iterator at construction.
    params = list(net.module.parameters() if dist_on else net.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    ema = init_ema(net)

    output_dir = Path(args.output_dir).expanduser().resolve()   # 非空检查已在启动器完成
    training_log_path = output_dir / "training_log.csv"
    if log:
        with training_log_path.open("x", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow([
                "epoch", "train_loss", "valid_loss", "selection_score",
                "residual_weight", "elapsed_seconds",
            ])
        print("实时轮次日志：%s" % training_log_path, flush=True)

    best_path = output_dir / "DiffusionBestModel.pth"
    best_val = float("inf")
    best_epoch = None
    history_train, history_val = [], []
    history_selection = []
    residual_weight = 1.0
    start_epoch = 0

    # ==== 断点续训：加载权重与轮次（旧 checkpoint 无优化器状态时热重启）====
    if args.resume is not None:
        ck = load_checkpoint(args.resume, args.trust_legacy_checkpoint)
        saved_baseline_checkpoint = ck.get("baseline_checkpoint")
        if saved_baseline_checkpoint is None:
            raise ValueError(
                "Resume checkpoint lacks baseline_checkpoint provenance; "
                "start a new Step5 run with residuals from the selected baseline"
            )
        if (Path(saved_baseline_checkpoint).expanduser().resolve()
                != baseline_checkpoint):
            raise ValueError("Resume checkpoint was trained from a different baseline")
        if "residual_scale" in ck:
            check_scale(ck["residual_scale"], residual_scale, str(args.resume))
        expected_acum = acum.cpu().numpy()
        saved_acum = np.asarray(ck["alphas_cumprod"])
        if saved_acum.shape != expected_acum.shape or not np.allclose(
                saved_acum, expected_acum, rtol=1e-6, atol=0):
            raise ValueError("Resume noise schedule differs from the checkpoint")
        if int(ck.get("cond_channels", 1)) != cond_channels:
            raise ValueError("Resume checkpoint cond_channels=%s != current %d"
                             % (ck.get("cond_channels", 1), cond_channels))
        if bool(ck.get("mask_condition", True)) != (not args.bbox_context_cond):
            raise ValueError("Resume checkpoint 条件掩膜策略不一致：ckpt mask_condition=%s，"
                             "当前 --bbox-context-cond=%s"
                             % (ck.get("mask_condition", True), args.bbox_context_cond))
        saved_cfg = dict(ck.get("config", {}) or {})
        if saved_cfg.get("prediction_type", "epsilon") != args.prediction_type:
            raise ValueError("Resume checkpoint prediction_type differs from current run")
        if bool(saved_cfg.get("mask_channel", False)) != bool(args.mask_channel) \
                or bool(saved_cfg.get("spatial_condition", False)) != bool(args.spatial_condition) \
                or bool(saved_cfg.get("metadata_condition", False)) != bool(args.metadata_condition) \
                or bool(saved_cfg.get("attention", False)) != bool(args.attention) \
                or bool(saved_cfg.get("time_film", False)) != bool(args.time_film):
            raise ValueError("Resume checkpoint condition channel policy differs")
        saved_norm = ck.get("condition_norm")
        if (saved_norm is None) != (cond_norm is None):
            raise ValueError("Resume checkpoint conditioning differs from current data")
        if cond_norm is not None and not (
                np.allclose(np.asarray(saved_norm["mean"]), cond_norm[0], rtol=1e-5)
                and np.allclose(np.asarray(saved_norm["std"]), cond_norm[1], rtol=1e-5)):
            raise ValueError("Resume checkpoint condition normalization differs")
        saved_baseline = ck.get("baseline_condition_norm")
        if saved_baseline is None:
            raise ValueError("Resume checkpoint lacks baseline condition normalization")
        if not (
                np.isclose(float(saved_baseline["mean"]), float(baseline_norm["mean"]), rtol=1e-5)
                and np.isclose(float(saved_baseline["std"]), float(baseline_norm["std"]), rtol=1e-5)):
            raise ValueError("Resume checkpoint baseline normalization differs")
        raw_state = ck.get("raw_model_state_dict", ck["model_state_dict"])
        unwrap_model(net).load_state_dict(raw_state)
        if "ema_state_dict" in ck:
            ema = {name: value.to(device) for name, value in ck["ema_state_dict"].items()}
        else:
            ema = {name: ck["model_state_dict"][name].to(device)
                   for name, _ in unwrap_model(net).named_parameters()}
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        elif log:
            print("注：旧 checkpoint 未含优化器状态，Adam 将从头热重启")
        start_epoch = int(ck.get("epoch", 0))
        if start_epoch >= args.epochs:
            raise ValueError("--epochs must exceed the resumed epoch")
        # A last-state checkpoint travels with its sibling best checkpoint.
        best_ck = ck
        if ck.get("checkpoint_kind") == "last":
            best_source = Path(args.resume).with_name("DiffusionBestModel.pth")
            best_ck = load_checkpoint(best_source, args.trust_legacy_checkpoint)
        check_scale(best_ck.get("residual_scale", residual_scale), residual_scale)
        if not np.allclose(np.asarray(best_ck["alphas_cumprod"]), expected_acum,
                           rtol=1e-6, atol=0):
            raise ValueError("Best checkpoint noise schedule differs")
        best_val = float(best_ck.get("selection_score", best_ck.get("val_loss", float("inf"))))
        best_epoch = int(best_ck.get("epoch", 0))
        residual_weight = float(best_ck.get("residual_weight", 1.0))
        history_train = list(ck.get("history_train", []))
        history_val = list(ck.get("history_val", []))
        history_selection = list(ck.get("history_selection", []))
        if log:
            print("断点续训：从 epoch %d 续跑（best val=%.6f），目标至 %d"
                  % (start_epoch, best_val, args.epochs), flush=True)

        if log:
            save_checkpoint(best_ck, best_path)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        # ==== 训练：t、ε 每 batch 现采（每 epoch 噪声都不同）====
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)          # 每轮重洗各卡分片顺序
        net.train()
        epoch_loss, epoch_weight, n_batch = 0.0, 0.0, len(train_loader)
        if log:
            print("epoch %03d/%03d 开始 | batches=%d" %
                  (epoch, args.epochs, n_batch), flush=True)
        for batch_index, (r0, cond, mask) in enumerate(train_loader, 1):
            r0, cond, mask = r0.to(device), cond.to(device), mask.to(device)
            # CPU 生成 t 再搬运：部分 torch_npu 版本 NPU 侧 randint 不受支持
            t = torch.randint(0, args.timesteps, (r0.shape[0],)).to(device)
            r_t, eps = forward_q(r0, t, acum, device, mask=mask)
            optimizer.zero_grad(set_to_none=True)
            output = net(r_t, t, cond=cond, valid_mask=mask[:, 0].bool())
            target = diffusion_target(r0, eps, t, acum, args.prediction_type)
            weights = min_snr_weights(t, acum, args.min_snr_gamma,
                                      args.prediction_type)
            loss, w = masked_mse(output, target, mask, weights)
            # 无论本 rank 是否有有效格点都必须 backward（DDP 梯度同步是集合操作）；
            # 全无效批时 loss 是带图的 0，backward 得到零梯度，安全
            global_weight = torch.tensor(w, device=device)
            if dist_on:
                dist.all_reduce(global_weight)
            backward_loss = loss * (world_size * w / global_weight.clamp(min=1))
            backward_loss.backward()
            nn.utils.clip_grad_norm_(params, args.grad_clip)
            if float(global_weight) > 0:
                optimizer.step()
                update_ema(net, ema, args.ema_decay)
            if w > 0.0:
                epoch_loss += float(loss.detach()) * w
                epoch_weight += w
            if log and args.print_every and (
                    batch_index == 1 or batch_index % args.print_every == 0
                    or batch_index == n_batch):
                print("  epoch %d [%d/%d] loss=%.6f"
                      % (epoch, batch_index, n_batch, float(loss.detach())), flush=True)
        if dist_on:
            totals = torch.tensor([epoch_loss, epoch_weight], device=device)
            dist.all_reduce(totals)
            epoch_loss, epoch_weight = float(totals[0]), float(totals[1])
        if epoch_weight == 0:
            raise ValueError("Training set contains no valid pixels")
        train_mean = epoch_loss / epoch_weight

        sampled_score = None
        with ema_parameters(net, ema):
            val_mean = evaluate(net, valid_loader, acum, device, args)
            if args.selection_metric == "sampled-rmse" \
                    and (epoch % args.selection_every == 0 or epoch == args.epochs):
                sampled_score, residual_weight, baseline_score = evaluate_sampled_residual(
                    net, valid_loader, acum, device, args)
        if not log:
            continue                           # 非 rank0 只参与计算，不记录不保存
        history_train.append(train_mean)
        history_val.append(val_mean)
        history_selection.append(np.nan if sampled_score is None else sampled_score)
        selection_score = (val_mean if args.selection_metric == "diffusion-loss"
                           else sampled_score)
        extra = ("" if sampled_score is None else
                 " | sampled %.6f (baseline %.6f, alpha %.4f)"
                 % (sampled_score, baseline_score, residual_weight))
        elapsed = time.time() - t0
        print(("epoch %03d/%03d 完成 | train %.6f | valid %.6f%s | 累计 %.1fs")
              % (epoch, args.epochs, train_mean, val_mean, extra, elapsed), flush=True)
        with training_log_path.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow([
                epoch, train_mean, val_mean,
                "" if selection_score is None else selection_score,
                residual_weight, elapsed,
            ])
        improved = selection_score is not None and selection_score < best_val
        if improved:
            best_val, best_epoch = selection_score, epoch
        state = {"model_state_dict": ema_model_state(net, ema),
                 "raw_model_state_dict": unwrap_model(net).state_dict(),
                 "ema_state_dict": ema,
                 "ema_decay": args.ema_decay,
                 "optimizer_state_dict": optimizer.state_dict(),
                 "epoch": epoch, "val_loss": val_mean,
                 "history_train": list(history_train), "history_val": list(history_val),
                 "history_selection": list(history_selection),
                 "selection_metric": args.selection_metric,
                 "selection_score": selection_score,
                 "residual_weight": residual_weight,
                 "alphas_cumprod": acum.detach().cpu(),
                 "residual_scale": residual_scale,
                 "cond_channels": cond_channels,
                 "normalization_policy": ("training_subset_rms_v1" if args.valid_residuals is None
                                          else "input_scale_v1"),
                 "mask_policy": ("bbox_context_v2" if args.bbox_context_cond
                                 else "zero_invalid_v1"),
                 "baseline_checkpoint": str(baseline_checkpoint),
                 "mask_condition": bool(not args.bbox_context_cond), "config": vars(args),
                 "validation_policy": "sample_seed_v2", "checkpoint_kind": "best"}
        if cond_norm is not None:
            state["condition_norm"] = {"mean": cond_norm[0], "std": cond_norm[1]}
        state["baseline_condition_norm"] = baseline_norm
        if improved:
            save_checkpoint(state, best_path)
            print("  * Saved best validation checkpoint: %s" % best_path.name)
        state["checkpoint_kind"] = "last"
        save_checkpoint(state, output_dir / "DiffusionLastModel.pth")

    # ==== 收尾产物（仅 rank0）====
    if log:
        np.savez(output_dir / "DiffusionLoss.npz",
                 lr=np.asarray([args.lr]),
                 loss_train=np.asarray(history_train), loss_valid=np.asarray(history_val),
                 selection_score=np.asarray(history_selection))
        report = {
            "train_residuals": [str(p) for p in train_paths],
            "valid_residuals": str(args.valid_residuals) if args.valid_residuals else None,
            "split": split_note,
            "train_samples": len(train_ds), "valid_samples": len(valid_ds),
            "best_selection_score": best_val,
            "selection_metric": args.selection_metric,
            "residual_weight": residual_weight,
            "ema_decay": args.ema_decay,
            "residual_scale": residual_scale,
            "baseline_checkpoint": str(baseline_checkpoint),
            "mask_policy": ("bbox_context_v2" if args.bbox_context_cond
                            else "zero_invalid_v1"),
            "best_epoch": best_epoch,
            "device": device_name, "world_size": world_size, "seed": args.seed,
            "cond_channels": cond_channels,
            "schedule": {"timesteps": args.timesteps, "type": args.schedule,
                         "beta_start": args.beta_start, "beta_end": args.beta_end},
            "net": {"base_channels": args.base_channels, "time_dim": args.time_dim,
                    "cond_channels": cond_channels,
                    "prediction_type": args.prediction_type},
            "torch_version": str(torch.__version__), "numpy_version": np.__version__,
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        with (output_dir / "DiffusionReport.json").open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print("训练完成。最优 %s=%.6f；产物目录：%s"
              % (args.selection_metric, best_val, output_dir))
    if dist_on:
        dist.barrier()
        dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-residuals", type=Path,
                        default=Path(DEFAULT_RESIDUAL_DIR, "train"),
                        help="训练残差 .npz 文件或目录（必须是训练年份基线预测的残差，"
                             "如 V2/residual/train）")
    parser.add_argument("--baseline-checkpoint", type=Path, default=None,
                        help="残差必须来源于此冻结权重；缺省沿用训练残差记录的 checkpoint_file")
    parser.add_argument("--valid-residuals", type=Path, default=None,
                        help="独立验证残差；缺省时按目标年月分组划分，比例为 --val-fraction")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cache-mb", type=float, default=64, help="Maximum cached array MB per dataset per worker")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--timesteps", type=int, default=1000,
                        help="扩散总步数 T（推理采样必须一致）")
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=0.02)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--time-dim", type=int, default=256)
    parser.add_argument("--attention", action=argparse.BooleanOptionalAction, default=True,
                        help="在瓶颈分辨率启用空间自注意力")
    parser.add_argument("--time-film", action=argparse.BooleanOptionalAction, default=True,
                        help="用 FiLM scale/shift 注入时间嵌入")
    parser.add_argument("--prediction-type", choices=("epsilon", "v"), default="v",
                        help="扩散预测目标；v 在高低信噪比间通常更平衡")
    parser.add_argument("--min-snr-gamma", type=float, default=5.0,
                        help="Min-SNR 损失截断 gamma；0 关闭")
    parser.add_argument("--ema-decay", type=float, default=0.9999,
                        help="参数指数滑动平均衰减；验证和采样使用 EMA 权重")
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--device", default="auto", help="auto, cpu, npu:0, cuda:0, ...")
    parser.add_argument("--world-size", type=int, default=0,
                        help="DDP 进程数（=NPU 卡数）；0=自动取 min(可见卡数, 2)")
    parser.add_argument("--master-port", type=int, default=29517,
                        help="单机 hccl 会合端口；多任务并发时各自换端口")
    parser.add_argument("--disable-circulation-cond", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="忽略 condition_input，退回 1 通道基线条件（消融对照实验用）")
    parser.add_argument("--bbox-context-cond", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="环流条件保留整个 bbox（仅残差/损失限 EC），让模型看到边界上下文；"
                             "默认关闭=旧行为(条件在无效点清零)；开启需配套重训")
    parser.add_argument("--mask-channel", action=argparse.BooleanOptionalAction, default=True,
                        help="把有效区域掩膜作为显式条件通道")
    parser.add_argument("--spatial-condition", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="加入 sin/cos 经纬度四个空间条件通道（裁剪数据需新版 step2）")
    parser.add_argument("--metadata-condition", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="加入目标月份 sin/cos 与预报时效通道；旧数据缺失时填0")
    parser.add_argument("--selection-metric", choices=("sampled-rmse", "diffusion-loss"),
                        default="sampled-rmse",
                        help="最优 checkpoint 选择指标；sampled-rmse 用快速 DDIM 验证最终残差")
    parser.add_argument("--selection-every", type=int, default=5,
                        help="每多少 epoch 执行一次采样验证；最后一轮总会执行")
    parser.add_argument("--selection-steps", type=int, default=25,
                        help="采样验证的 DDIM 步数")
    parser.add_argument("--selection-samples", type=int, default=2,
                        help="每个验证样本的确定性采样成员数")
    parser.add_argument("--selection-max-samples", type=int, default=16,
                        help="每个进程最多用于采样验证的样本数；<=0 使用全部")
    parser.add_argument("--selection-clip-x0", type=float, default=10.0,
                        help="采样验证中缩放残差 x0 的裁剪幅度；<=0 关闭")
    parser.add_argument("--residual-weight-min", type=float, default=0.0,
                        help="验证集拟合残差回加系数 alpha 的下界")
    parser.add_argument("--residual-weight-max", type=float, default=1.5,
                        help="验证集拟合残差回加系数 alpha 的上界")
    parser.add_argument("--resume", type=Path, default=None,
                        help="断点续训的 checkpoint（DiffusionBestModel.pth）：加载权重/轮次续跑；"
                             "建议 --output-dir 指向新空目录，避免与非空目录检查冲突")
    parser.add_argument("--allow-test-residuals", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="显式允许测试残差进入训练（仅限冒烟测试；默认拒绝数据泄漏）")
    parser.add_argument("--print-every", type=int, default=5,
                        help="每多少个 batch 实时打印一次；默认 5，0 表示只打印轮次")
    parser.add_argument("--trust-legacy-checkpoint", action="store_true",
                        help="Allow pickle objects only in a trusted legacy checkpoint")
    args = parser.parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0 or args.num_workers < 0:
        parser.error("epochs/batch-size 必须为正，num-workers 非负")
    if args.world_size < 0:
        parser.error("--world-size 需为 0（自动）或正整数")
    if args.world_size > 1 and args.device.startswith("cpu"):
        parser.error("CPU 不支持多卡 DDP，请去掉 --world-size 或改用 npu")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    if args.bbox_context_cond and args.disable_circulation_cond:
        parser.error("--bbox-context-cond 需要环流条件，不能与 --disable-circulation-cond 同用")
    if args.base_channels <= 0 or args.time_dim < 2 or args.time_dim % 2:
        parser.error("base-channels must be positive; time-dim must be even and >=2")
    if not np.isfinite(args.cache_mb) or args.cache_mb < 0:
        parser.error("--cache-mb must be finite and nonnegative")
    if not 0 < args.ema_decay < 1:
        parser.error("--ema-decay must be between 0 and 1")
    if not np.isfinite(args.min_snr_gamma) or args.min_snr_gamma < 0:
        parser.error("--min-snr-gamma must be finite and nonnegative")
    if args.min_snr_gamma == 0:
        args.min_snr_gamma = None
    if args.selection_every <= 0 or args.selection_steps <= 0 or args.selection_samples <= 0:
        parser.error("selection-every/steps/samples must be positive")
    if args.selection_clip_x0 is not None and args.selection_clip_x0 <= 0:
        args.selection_clip_x0 = None
    if (not np.isfinite(args.residual_weight_min)
            or not np.isfinite(args.residual_weight_max)
            or args.residual_weight_min > args.residual_weight_max):
        parser.error("invalid residual-weight bounds")
    if not all(np.isfinite(v) and v > 0 for v in (args.lr, args.grad_clip)):
        parser.error("lr and grad-clip must be finite and positive")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if args.world_size > MAX_NPU_CARDS:
        parser.error("world-size exceeds available project card limit")
    if args.world_size > 1 and args.device not in ("auto", "npu"):
        parser.error("Multi-card training requires --device npu or auto")
    return args


def main():
    """启动器：校验输出目录 → 多卡走 mp.spawn（NPU 必须 spawn 而非 fork）。"""
    args = parse_args()
    world_size = resolve_world_size(args)
    if world_size > 1 and (not hasattr(torch, "npu") or
                           not torch.npu.is_available() or torch.npu.device_count() < world_size):
        raise RuntimeError("Not enough visible NPU devices for requested world-size")
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("输出目录非空，请更换 --output-dir：%s" % output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        print("DDP 双卡训练：world_size=%d，有效 batch=%d"
              % (world_size, args.batch_size * world_size))
        mp.set_start_method("spawn", force=True)   # fork 会继承已初始化的 ACL 上下文
        mp.spawn(train, args=(world_size, args), nprocs=world_size, join=True)
    else:
        train(0, 1, args)


if __name__ == "__main__":
    from MODEL.model.console import prepare_console
    prepare_console()
    main()

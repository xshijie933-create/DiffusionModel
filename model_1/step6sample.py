#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""反向采样（DDPM 祖先采样）：以基线预测为条件，从纯高斯噪声生成缩放残差样本。

流程衔接（同目录）：
    step5diffusion.py    → DiffusionBestModel.pth（权重 + alphas_cumprod + config）
    step2acc_residual.py → 残差 .npz（prediction/valid_mask/residual_scale/observation）
    本脚本               → r_T~N(0,I) 逐步去噪得 r0_hat（K 条独立链）；
                           订正降水 = prediction + s_r ×
                           [α_mean × mean(r0_hat) +
                            α_spread × (r0_hat - mean(r0_hat))]，负值截断为 0；
                           α_mean 由 Step5 在验证集拟合并写入 checkpoint；
                           α_spread 可在 Step6 独立指定，缺省等于 α_mean 以兼容旧口径。

调度表直接读 checkpoint 内保存的 alphas_cumprod，保证与训练严格一致。
无效格点全程强制为 0（含初始噪声与每步反向噪声），不进统计。

输出（与输入同名 .npz，默认不覆盖）：
    r0_samples        [n,K,H,W] float32 采出的缩放残差（无效点 NaN）
    corrected_members [n,K,H,W] float32 各成员订正降水(mm/month)
    corrected_mean    [n,H,W]   float32 集合平均订正
    透传 prediction/observation/valid_mask/residual_scale 与元数据
    stats_json：与观测的 RMSE 对比（baseline / ensemble_mean / member_avg）

用法（服务器 venv + CANN 环境）：
    python step6sample.py --input .../residual/valid --output-dir .../sampled \\
        --num-samples 4 --device npu:0
省略 --checkpoint 时自动读取 Step5 后台训练记录的最新运行目录。
默认处理输入目录中的全部文件及每个文件内的全部样本。一条链 = T 次前向
（默认 1000 次）；调试估时时可显式指定 --max-samples 限制样本数。
"""
import os

# ==== 限制科学计算库线程数（必须在 import numpy 之前设置才生效）====
NUM_THREADS = 8
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = str(NUM_THREADS)

import argparse
import json
import time
from pathlib import Path

# Support direct execution without shadowing the standard-library code module.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "MODEL.model"


import numpy as np
import torch
from MODEL.model.checkpoints import load_checkpoint

# CANN environment must be loaded by the launcher before Python starts.
# Respect the operator's cache configuration; 500001 is not a cache-specific error.
try:
    import torch_npu  # noqa: F401  NPU 后端注册，无 NPU 环境可缺省
except ImportError:
    pass

from MODEL.model.data_checks import (
    sliced_metadata, member_rmse_mean, check_baseline_provenance,
)
from MODEL.model.conditioning import build_condition
from MODEL.model_1.step4denoise_unet import DenoiseUNet
from MODEL.residual_checks import check_files_scale, check_scale

from MODEL.model_1.run_paths import DIFFUSION_ROOT, resolve_diffusion_checkpoint

DEFAULT_RESIDUAL_DIR = str(DIFFUSION_ROOT / "residual" / "valid")
DEFAULT_SAMPLED_DIR = str(DIFFUSION_ROOT / "sampled")
DEFAULT_MAX_SAMPLES = 0  # <= 0 表示处理到文件末尾，即默认全量采样

METADATA_KEYS = ("input_file", "key_obs", "key_pred", "obs_source", "split",
                 "target_year", "target_month", "init_year", "init_month",
                 "lead_months", "model", "member", "source_file",
                 "target_region", "target_shape", "checkpoint_file",
                 "loss_region", "checkpoint_sha256", "normalization_sha256",
                 "normalization_file")


def sample_bounds(n, sample_start=0, max_samples=DEFAULT_MAX_SAMPLES):
    """返回单个输入文件要处理的 [start, end)；默认覆盖全部样本。"""
    start = max(0, int(sample_start))
    end = n if max_samples <= 0 else min(n, start + int(max_samples))
    return start, end


def completed_output_matches(out_path, in_path, args):
    """确认已有输出完整覆盖本次请求，防止旧的部分采样被错误跳过。"""
    try:
        with np.load(in_path, allow_pickle=False) as source:
            prediction = source["prediction"]
            n = 1 if prediction.ndim == 2 else int(prediction.shape[0])
        start, end = sample_bounds(n, args.sample_start, args.max_samples)
        expected = np.arange(start, end, dtype=np.int64)
        with np.load(out_path, allow_pickle=False) as done:
            required = {"r0_samples", "corrected_members", "corrected_mean",
                        "sample_indices", "stats_json", "checkpoint",
                        "residual_weight", "alpha_spread"}
            if not required.issubset(done.files):
                return False
            indices = np.asarray(done["sample_indices"], dtype=np.int64)
            stats = json.loads(str(done["stats_json"].item()))
            saved_checkpoint = Path(str(done["checkpoint"].item())).resolve()
            saved_mean_weight = float(np.asarray(done["residual_weight"]).item())
            saved_spread_weight = float(np.asarray(done["alpha_spread"]).item())
        return (np.array_equal(indices, expected)
                and int(stats.get("samples_used", -1)) == expected.size
                and int(stats.get("num_samples", -1)) == int(args.num_samples)
                and np.isclose(saved_mean_weight, float(args.residual_weight),
                               rtol=0.0, atol=1e-12)
                and np.isclose(saved_spread_weight, float(args.alpha_spread),
                               rtol=0.0, atol=1e-12)
                and saved_checkpoint == Path(args.checkpoint).resolve())
    except (OSError, ValueError, KeyError, TypeError, EOFError, json.JSONDecodeError):
        return False


def pick_device(name):
    """auto：npu > cuda > cpu；显式设备名做可用性校验。"""
    if name == "auto":
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu:0"
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"
    if name.startswith("npu") and not (hasattr(torch, "npu") and torch.npu.is_available()):
        raise RuntimeError("请求 NPU 但当前环境不可用")
    return name


def load_model(ckpt_path, device, trust_legacy=False):
    """按 checkpoint 中保存的 config 重建条件去噪网，并取出训练时的 ᾱ 表。"""
    ck = load_checkpoint(ckpt_path, trust_legacy)
    cfg = ck.get("config", {}) or {}
    if hasattr(cfg, "__dict__"):
        cfg = vars(cfg)
    cfg = dict(cfg)
    if "residual_scale" in ck:
        cfg["residual_scale"] = check_scale(ck["residual_scale"], source=str(ckpt_path))
    else:
        print("提示：旧 checkpoint 未记录训练残差尺度；只能校验输入文件之间尺度一致，请确认使用训练集 scale-json")
    cfg["normalization_policy"] = ck.get("normalization_policy", "input_scale_v1")
    cfg["prediction_type"] = cfg.get("prediction_type", "epsilon")
    cfg["mask_channel"] = bool(cfg.get("mask_channel", False))
    cfg["spatial_condition"] = bool(cfg.get("spatial_condition", False))
    cfg["metadata_condition"] = bool(cfg.get("metadata_condition", False))
    cfg["residual_weight"] = float(ck.get("residual_weight", 1.0))
    cfg["baseline_checkpoint"] = ck.get("baseline_checkpoint")
    if cfg["prediction_type"] not in ("epsilon", "v"):
        raise ValueError("Invalid checkpoint prediction_type")
    if not np.isfinite(cfg["residual_weight"]) or cfg["residual_weight"] < 0:
        raise ValueError("Invalid checkpoint residual_weight")
    net = DenoiseUNet(in_channels=1, out_channels=1,
                      base_channels=int(cfg.get("base_channels", 64)),
                      time_dim=int(cfg.get("time_dim", 256)),
                      cond_channels=int(ck.get("cond_channels", 1)),
                      mask_condition=bool(ck.get("mask_condition", True)),
                      use_attention=bool(cfg.get("attention", False)),
                      time_film=bool(cfg.get("time_film", False)))
    net.load_state_dict(ck["model_state_dict"], strict=True)
    net.to(device)
    net.eval()
    cond_norm = ck.get("condition_norm")
    if cond_norm is not None:
        cond_norm = (np.asarray(cond_norm["mean"], dtype=np.float32),
                     np.asarray(cond_norm["std"], dtype=np.float32))
    baseline_norm = ck.get("baseline_condition_norm")
    acum = np.asarray(ck["alphas_cumprod"], dtype=np.float64)
    if acum.ndim != 1 or not acum.size or not np.isfinite(acum).all() or not (
            (acum > 0).all() and (acum < 1).all() and (np.diff(acum) < 0).all()):
        raise ValueError("Invalid checkpoint alphas_cumprod")
    ab32 = acum.astype(np.float32)
    if (ab32 <= 0).any() or (ab32 >= 1).any() or (np.diff(ab32) >= 0).any():
        raise ValueError("Noise schedule is not representable safely in float32")
    return net, acum, cfg, cond_norm, baseline_norm


def read_conditions(residual_path):
    """读残差文件的 prediction/valid_mask/residual_scale/observation 与元数据。"""
    with np.load(residual_path, allow_pickle=False) as data:
        need = ("prediction", "valid_mask", "residual_scale")
        missing = [k for k in need if k not in data.files]
        if missing:
            raise KeyError("输入缺少键 %s：%s（需新版 step2 残差文件）"
                           % (",".join(missing), residual_path))
        pred = data["prediction"].astype(np.float32)
        raw_mask = data["valid_mask"]
        if not np.isin(raw_mask, [0, 1]).all():
            raise ValueError("valid_mask must contain only 0/1")
        mask = raw_mask.astype(bool)
        scale = check_scale(data["residual_scale"], source=str(residual_path))
        obs = data["observation"].astype(np.float32) if "observation" in data.files else None
        x_cond = (data["condition_input"].astype(np.float32)
                  if "condition_input" in data.files else None)
        pred_context = (data["prediction_context"].astype(np.float32)
                        if "prediction_context" in data.files else None)
        latitude = data["latitude"].copy() if "latitude" in data.files else None
        longitude = data["longitude"].copy() if "longitude" in data.files else None
        meta = {k: data[k].copy() for k in METADATA_KEYS if k in data}
    if pred.ndim not in (2, 3) or mask.shape != pred.shape or (obs is not None and obs.shape != pred.shape):
        raise ValueError("prediction/observation/mask must have matching [H,W] or [N,H,W] shapes")
    if not np.isfinite(pred[mask]).all() or (obs is not None and not np.isfinite(obs[mask]).all()):
        raise ValueError("Nonfinite prediction or observation at valid pixels")
    if pred.ndim == 2:                        # 统一批维 [n,H,W]
        pred, mask = pred[None], mask[None]
        obs = obs[None] if obs is not None else None
    return pred, mask, scale, obs, meta, x_cond, pred_context, latitude, longitude


@torch.no_grad()
def ddpm_sample_chain(net, cond, mask, ab, alpha, beta, ab_prev, gen,
                      prediction_type="epsilon", clip_x0=None):
    """一条 DDPM 反向链：x_T ~ N(0,I) → x_0（缩放残差 r0_hat）。

    cond [B,1,H,W] float32；mask [B,1,H,W] bool。
    每步由 ε_pred 反解 x0 估计（可裁剪稳定化），再用标准后验
    p(x_{t-1}|x_t, x0) 的均值公式推进；无效格点的信号与噪声全程置 0。
    CPU 发生器产噪声后搬运到设备，保证跨后端可复现。
    """
    device = cond.device
    # r_t 恒为单通道（in_channels=1）；cond 可为 9 通道，二者在 stem 拼接
    x_shape = (cond.shape[0], 1, cond.shape[-2], cond.shape[-1])
    x = torch.randn(x_shape, generator=gen).to(device)
    x = torch.where(mask, x, torch.zeros_like(x))
    for t_idx in range(ab.numel() - 1, -1, -1):
        t = torch.full((x_shape[0],), t_idx, device=device, dtype=torch.long)
        model_output = net(x, t, cond=cond, valid_mask=mask[:, 0])
        ab_t, abm_t = ab[t_idx], ab_prev[t_idx]
        eps_pred = (model_output if prediction_type == "epsilon" else
                    torch.sqrt(ab_t) * model_output + torch.sqrt(1.0 - ab_t) * x)
        # x0 估计：由 r_t = √ᾱ·x0 + √(1-ᾱ)·ε 反解
        x0 = (x - torch.sqrt(1.0 - ab_t) * eps_pred) / torch.sqrt(ab_t)
        if clip_x0 is not None:
            x0 = x0.clamp(-clip_x0, clip_x0)
        # 后验均值 = coef_x0·x0 + coef_x·x_t（Ho et al. 2020 式 7）
        coef_x0 = torch.sqrt(abm_t) * beta[t_idx] / (1.0 - ab_t)
        coef_x = torch.sqrt(alpha[t_idx]) * (1.0 - abm_t) / (1.0 - ab_t)
        mean = coef_x0 * x0 + coef_x * x
        if t_idx > 0:
            var = beta[t_idx] * (1.0 - abm_t) / (1.0 - ab_t)
            z = torch.randn(x_shape, generator=gen).to(device)
            x = mean + torch.sqrt(var) * torch.where(mask, z, torch.zeros_like(z))
        else:
            x = mean                          # t=0：直接输出均值，不再加噪
        x = torch.where(mask, x, torch.zeros_like(x))
    return x


def reconstruct_members(prediction, residual_samples, residual_scale,
                        alpha_mean, alpha_spread, clip_nonnegative=True):
    """将残差集合拆成均值和成员异常，并分别回加到确定性基线。

    ``alpha_mean`` 只缩放 K 个扩散残差的集合均值；``alpha_spread`` 只缩放
    每个成员相对该均值的异常。未做非负截断时，改变 ``alpha_spread`` 不会
    改变订正集合均值。令两个系数相等可严格退化为旧公式
    ``prediction + alpha_mean * residual_samples * residual_scale``。
    """
    prediction = np.asarray(prediction)
    residual_samples = np.asarray(residual_samples)
    if residual_samples.ndim != prediction.ndim + 1:
        raise ValueError("residual_samples must add exactly one member dimension")
    if residual_samples.shape[1:] != prediction.shape:
        raise ValueError("prediction and residual_samples spatial shapes must match")
    if residual_samples.shape[0] == 0:
        raise ValueError("At least one residual member is required")
    residual_scale = check_scale(residual_scale)
    if not (np.isfinite(alpha_mean) and alpha_mean >= 0
            and np.isfinite(alpha_spread) and alpha_spread >= 0):
        raise ValueError("alpha_mean and alpha_spread must be finite and nonnegative")
    if alpha_mean == alpha_spread:
        # Preserve the legacy floating-point operation order as well as formula.
        members = prediction[None] + alpha_mean * residual_samples * residual_scale
    else:
        residual_mean = np.mean(residual_samples, axis=0, keepdims=True)
        weighted_residual = (
            alpha_mean * residual_mean
            + alpha_spread * (residual_samples - residual_mean)
        )
        members = prediction[None] + residual_scale * weighted_residual
    return np.maximum(members, 0.0) if clip_nonnegative else members


def sample_file(net, acum_np, device, in_path, out_path, args, gen, cond_norm,
                baseline_norm, cfg):
    """对一个残差文件逐样本采 K 条链，写出订正集合与评估统计。"""
    replace = args.overwrite
    if out_path.exists():
        if args.skip_existing:
            # 断点续跑：仅当样本区间、成员数和 checkpoint 均与本次请求一致时跳过。
            complete = completed_output_matches(out_path, in_path, args)
            if complete:
                print("  跳过已完成：%s" % out_path.name, flush=True)
                return {}
            print("  重新生成不完整的输出：%s" % out_path.name, flush=True)
            replace = True
        elif not args.overwrite:
            raise FileExistsError("采样结果已存在：加 --overwrite 或先删除：%s" % out_path)
    (pred, mask, scale, obs, meta, x_cond, pred_context,
     latitude, longitude) = read_conditions(in_path)
    # Conditions are stored in physical units; normalize with the training scale.
    scale = getattr(args, "sampling_scale", None) or scale
    n = pred.shape[0]
    # 样本区间切分（并行用）：处理 [start, end)；max_samples<=0 表示一直到末尾
    start, end = sample_bounds(n, args.sample_start, args.max_samples)
    n_use = max(0, end - start)
    if n_use == 0:
        print("  样本区间为空（start=%d end=%d n=%d），跳过" % (start, end, n))
        return {}

    if not np.any(mask[start:end]):
        raise ValueError("Selected samples contain no valid pixels")

    # 与训练完全一致的调度：ᾱ_t、α_t=ᾱ_t/ᾱ_{t-1}、β_t=1-α_t
    ab = torch.from_numpy(acum_np).to(device, torch.float32)
    ab_prev = torch.cat([torch.ones(1, device=device, dtype=torch.float32), ab[:-1]])
    alpha = ab / ab_prev
    beta = 1.0 - alpha

    cond_all = build_condition(
        pred, mask, scale, prediction_context=pred_context,
        circulation=x_cond, circulation_norm=cond_norm,
        baseline_norm=baseline_norm, latitude=latitude, longitude=longitude,
        include_mask=cfg.get("mask_channel", False),
        include_coordinates=cfg.get("spatial_condition", False),
        metadata=meta, include_metadata=cfg.get("metadata_condition", False),
        keep_context=not net.mask_condition)
    if cond_all.shape[1] != net.cond_channels:
        raise ValueError("构造的条件通道数 %d 与 checkpoint 的 %d 不一致"
                         % (cond_all.shape[1], net.cond_channels))

    r0_all = np.empty((n_use, args.num_samples) + pred.shape[-2:], dtype=np.float32)
    corr_all = np.empty_like(r0_all)
    t0 = time.time()
    for j in range(n_use):
        i = start + j                       # 全局样本索引；j 为本地存放索引
        ci = torch.from_numpy(cond_all[i:i + 1])
        mi = torch.from_numpy(mask[i:i + 1])
        # K 条独立链按 chain_batch 并批：同一样本复制多份，各自抽不同初始噪声
        chunks = []
        for k0 in range(0, args.num_samples, args.chain_batch):
            c = min(args.chain_batch, args.num_samples - k0)
            cb = ci.repeat(c, 1, 1, 1).to(device)
            mb = mi.repeat(c, 1, 1, 1).to(device)
            chunks.append(ddpm_sample_chain(net, cb, mb, ab, alpha, beta, ab_prev,
                                            gen, cfg.get("prediction_type", "epsilon"),
                                            args.clip_x0))
        # 网络输出为 [K,C=1,H,W]，去掉通道维以匹配 [K,H,W] 的存放数组
        r0 = torch.cat(chunks, dim=0).cpu().numpy()[:, 0]          # [K,H,W]
        corrected = reconstruct_members(
            pred[i], r0, scale,
            alpha_mean=args.residual_weight,
            alpha_spread=args.alpha_spread,
            clip_nonnegative=True,
        )
        r0 = np.where(mask[i][None], r0, np.nan)
        corrected = np.where(mask[i][None], corrected, np.nan)
        r0_all[j], corr_all[j] = r0, corrected
        print("  本地 %d/%d（全局 #%d）采样完成（累计 %.1fs）"
              % (j + 1, n_use, i, time.time() - t0), flush=True)

    mean_corr = np.mean(corr_all, axis=1)             # [n_use,H,W]
    stats = {"num_samples": args.num_samples, "residual_scale": scale,
             "residual_weight": args.residual_weight,
             "alpha_spread": args.alpha_spread,
             "samples_used": int(n_use), "timesteps": int(ab.numel())}
    if getattr(args, "alpha_fit_result", None) is not None:
        stats["alpha_spread_source"] = "validation_fair_crps"
        stats["alpha_fit"] = args.alpha_fit_result
    else:
        stats["alpha_spread_source"] = "explicit_cli"
    if obs is not None:
        ob = obs[start:end]
        m = mask[start:end]

        # 逐元素 RMSE：field/ref/msk 形状需对齐（可广播），无效格点置 NaN 后忽略
        def _rmse(field, ref, msk):
            d = np.where(msk, (field - ref) ** 2, np.nan)
            return float(np.sqrt(np.nanmean(d)))

        stats["rmse_baseline"] = _rmse(pred[start:end], ob, m)
        stats["rmse_ensemble_mean"] = _rmse(mean_corr, ob, m)
        # 成员 RMSE：每个样本的 K 个成员各自对齐“本样本”观测/掩码后再平均
        stats["rmse_member_avg"] = member_rmse_mean(corr_all, ob, m)
        print("   RMSE 对比：基线 %.3f | 集合均值 %.3f | 成员均值 %.3f"
              % (stats["rmse_baseline"], stats["rmse_ensemble_mean"],
                 stats["rmse_member_avg"]))

    payload = {
        "r0_samples": r0_all,
        "corrected_members": corr_all,
        "corrected_mean": mean_corr,
        "valid_mask": mask[start:end],
        "prediction": pred[start:end],
        "residual_scale": np.asarray(scale, dtype=np.float64),
        "residual_weight": np.asarray(args.residual_weight, dtype=np.float64),
        "alpha_spread": np.asarray(args.alpha_spread, dtype=np.float64),
        "sampler": np.asarray("ddpm"),
        "timesteps": np.asarray(int(ab.numel()), dtype=np.int64),
        "checkpoint": np.asarray(str(Path(args.checkpoint).resolve())),
        "input_file": np.asarray(str(in_path)),
        "stats_json": np.asarray(json.dumps(stats, ensure_ascii=False)),
    }
    if obs is not None:
        payload["observation"] = ob
    # 将裁剪坐标直接写入采样结果，绘图不再依赖原残差文件仍位于原路径。
    if latitude is not None:
        payload["latitude"] = np.asarray(latitude).copy()
    if longitude is not None:
        payload["longitude"] = np.asarray(longitude).copy()
    payload.update(sliced_metadata(meta, start, end, n))
    payload["sample_indices"] = np.arange(start, end, dtype=np.int64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb" if replace else "xb") as handle:  # 默认排他防覆盖
        np.savez_compressed(handle, **payload)
    print("%s -> %s（%d 样本 × %d 成员）"
          % (in_path.name, out_path.name, n_use, args.num_samples))
    return stats


def collect_inputs(input_path):
    """解析输入：单文件 → [文件]；目录 → 排序的 *.npz。"""
    input_path = Path(input_path)
    if input_path.is_dir():
        files = sorted(input_path.glob("*.npz"))
        if not files:
            raise FileNotFoundError("目录中没有 .npz：%s" % input_path)
        return files
    if not input_path.is_file():
        raise FileNotFoundError("输入不存在：%s" % input_path)
    return [input_path]


def fit_alpha_from_validation(sampled_valid, alpha_mean,
                              alpha_min=0.25, alpha_max=3.0,
                              alpha_step=0.1, refine_step=0.01):
    """在目标采样前，用已生成的独立验证集 r0_samples 拟合 alpha_spread。"""
    from MODEL.fit_alpha_spread import (
        candidate_values, evaluate_alpha, load_records,
    )

    sampled_valid = Path(sampled_valid).expanduser().resolve()
    grouped, stored_weights, split_tags, skipped, file_count = load_records(sampled_valid)
    if "test" in split_tags or any(tag not in {"valid"} for tag in split_tags):
        raise ValueError(
            "--fit-alpha-valid 必须只包含 validation 样本，实际 split=%s" %
            sorted(split_tags)
        )
    if "valid" not in split_tags:
        raise ValueError("无法确认 --fit-alpha-valid 的 validation 来源")
    if not np.isfinite(alpha_mean) or alpha_mean < 0:
        raise ValueError("alpha_mean/residual_weight 必须为非负有限值")
    if stored_weights and any(
            not np.isclose(weight, alpha_mean, rtol=1e-6, atol=1e-8)
            for weight in stored_weights):
        raise ValueError(
            "验证集样本的 residual_weight 与当前 alpha_mean 不一致："
            f"stored={sorted(stored_weights)}, current={alpha_mean}"
        )

    results = {}
    for value in candidate_values(alpha_min, alpha_max, alpha_step):
        results[float(value)] = evaluate_alpha(grouped, alpha_mean, float(value))
    best = min(results.values(), key=lambda row: row["fair_crps"])
    if refine_step > 0 and refine_step < alpha_step:
        left = max(alpha_min, best["alpha_spread"] - alpha_step)
        right = min(alpha_max, best["alpha_spread"] + alpha_step)
        for value in candidate_values(left, right, refine_step):
            results[float(value)] = evaluate_alpha(grouped, alpha_mean, float(value))
        best = min(results.values(), key=lambda row: row["fair_crps"])
    return {
        "sampled_valid": str(sampled_valid),
        "file_count": file_count,
        "split_tags": sorted(split_tags),
        "skipped": skipped,
        "alpha_mean": float(alpha_mean),
        "objective": "fair_crps",
        "search": {
            "alpha_min": alpha_min, "alpha_max": alpha_max,
            "alpha_step": alpha_step, "refine_step": refine_step,
        },
        "best": best,
    }


def run(args):
    args.device = pick_device(args.device)
    device = torch.device(args.device)
    if args.device.startswith("npu"):
        torch.npu.set_device(device)
    torch.set_num_threads(NUM_THREADS)
    args.checkpoint = resolve_diffusion_checkpoint(args.checkpoint)
    print("Step5 checkpoint：%s" % args.checkpoint, flush=True)
    net, acum, cfg, cond_norm, baseline_norm = load_model(
        args.checkpoint, device, args.trust_legacy_checkpoint)
    if args.residual_weight is None:
        args.residual_weight = float(cfg.get("residual_weight", 1.0))
    if args.alpha_spread is None:
        if args.fit_alpha_valid is None:
            raise ValueError(
                "未指定 --alpha-spread。请提供 --fit-alpha-valid，"
                "先用独立验证集拟合离散度系数，再执行目标采样。"
            )
        fit = fit_alpha_from_validation(
            args.fit_alpha_valid, args.residual_weight,
            args.alpha_min, args.alpha_max, args.alpha_step, args.refine_step,
        )
        args.alpha_spread = float(fit["best"]["alpha_spread"])
        args.alpha_fit_result = fit
        fit_report = Path(args.output_dir).expanduser().resolve() / "alpha_spread_fit_used.json"
        fit_report.parent.mkdir(parents=True, exist_ok=True)
        fit_report.write_text(json.dumps(fit, ensure_ascii=False, indent=2), encoding="utf-8")
        print("验证集拟合 alpha_spread=%.8f | fair_crps=%.6f | spread/RMSE=%.6f | coverage90=%.6f"
              % (args.alpha_spread, fit["best"]["fair_crps"],
                 fit["best"]["spread_skill_ratio"], fit["best"]["coverage90"]),
              flush=True)
    if not np.isfinite(args.alpha_spread) or args.alpha_spread < 0:
        raise ValueError("alpha_spread must be finite and nonnegative")
    print("已加载模型：T=%d, base_channels=%s, cond_channels=%d, mask_condition=%s，"
          "prediction=%s, alpha_mean=%.4f, alpha_spread=%.4f，ᾱ_1=%.4g ᾱ_T=%.4g"
          % (acum.size, cfg.get("base_channels", 64), net.cond_channels,
             net.mask_condition, cfg.get("prediction_type", "epsilon"),
             args.residual_weight, args.alpha_spread, acum[0], acum[-1]))
    gen = torch.Generator()
    gen.manual_seed(args.seed)               # 采样噪声可复现（CPU 发生器 → 设备）

    inputs = collect_inputs(args.input)
    if not cfg.get("baseline_checkpoint"):
        raise ValueError(
            "扩散 checkpoint 未记录 baseline_checkpoint；请使用本次基线重新训练 Step5"
        )
    check_baseline_provenance(inputs, cfg["baseline_checkpoint"])
    print("残差基线权重来源已核验：%s" % cfg["baseline_checkpoint"], flush=True)
    if cfg.get("normalization_policy") == "training_subset_rms_v1":
        check_files_scale(inputs)
        args.sampling_scale = check_scale(cfg["residual_scale"])
    else:
        check_files_scale(inputs, cfg.get("residual_scale"))
        args.sampling_scale = cfg.get("residual_scale")
    # 多卡并行：按文件分片，本进程只处理 inputs[shard_index::num_shards]
    if args.num_shards > 1:
        inputs = inputs[args.shard_index::args.num_shards]
        print("分片 %d/%d：本进程负责 %d 个输入文件"
              % (args.shard_index, args.num_shards, len(inputs)), flush=True)
    single = len(inputs) == 1 and args.output is not None
    for one in inputs:
        if single:
            out = Path(args.output).expanduser().resolve()
        else:
            name = one.stem + (args.out_tag or "") + one.suffix
            out = Path(args.output_dir).expanduser().resolve() / name
        sample_file(net, acum, device, one, out, args, gen, cond_norm,
                    baseline_norm, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        help="Step5 的 DiffusionBestModel.pth；省略时使用本实验的默认扩散权重")
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_RESIDUAL_DIR),
                        help="含 prediction 条件的残差 .npz 文件或目录（step2 输出）")
    parser.add_argument("--output", type=Path, help="单文件模式输出 .npz 路径")
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_SAMPLED_DIR),
                        help="批量输出目录（与输入同名）")
    parser.add_argument("--num-samples", type=int, default=4, help="每样本的集合成员数 K")
    parser.add_argument("--chain-batch", type=int, default=4,
                        help="并批采样的链数上限（受设备显存限制）")
    parser.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES,
                        help="从 --sample-start 起最多采样的样本数（默认 0：处理到末尾；"
                             "设为正数可在调试或分块运行时限制样本数）")
    parser.add_argument("--sample-start", type=int, default=0,
                        help="起始样本索引（含）；与 --max-samples 组合实现单文件按样本区间切分")
    parser.add_argument("--out-tag", type=str, default="",
                        help="输出文件名后缀标记；多进程分片写同目录不同文件时用（如 _part0）")

    parser.add_argument("--clip-x0", type=float, default=None,
                        help="每步 x0 估计的裁剪幅度（s_r 单位，建议 10；缺省不裁剪）")
    parser.add_argument("--residual-weight", type=float, default=None,
                        help="集合平均残差回加系数 alpha_mean；缺省读取 checkpoint 中验证集拟合值")
    parser.add_argument("--alpha-spread", type=float, default=None,
                        help="成员异常回加系数；省略时必须通过 --fit-alpha-valid 用独立验证集拟合")
    parser.add_argument("--fit-alpha-valid", type=Path, default=None,
                        help="Independent validation Step6 sample directory used to fit alpha_spread before target sampling")
    parser.add_argument("--alpha-min", type=float, default=0.25)
    parser.add_argument("--alpha-max", type=float, default=3.0)
    parser.add_argument("--alpha-step", type=float, default=0.1)
    parser.add_argument("--refine-step", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--device", default="auto", help="auto, cpu, npu:0, cuda:0, ...")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="多卡并行采样：将输入文件按此数量分片（=并行进程数/卡数）")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="本进程负责的分片编号，取值 [0, num-shards)")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=False,
                        help="断点续跑：完整输出直接跳过，不完整（进程中断遗留）的覆盖重跑；"
                             "配合看门狗脚本使用")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False,
                        help="原地覆盖已存在的采样输出（默认禁止）")
    parser.add_argument("--trust-legacy-checkpoint", action="store_true",
                        help="Allow pickle objects only in a trusted legacy checkpoint")
    args = parser.parse_args()
    if args.num_samples <= 0 or args.chain_batch <= 0:
        parser.error("--num-samples/--chain-batch 必须为正")
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        parser.error("需满足 num-shards>=1 且 --shard-index ∈ [0, num-shards)")
    if args.sample_start < 0:
        parser.error("--sample-start 必须非负")
    if args.output is not None and Path(args.output).suffix.lower() != ".npz":
        parser.error("--output 必须以 .npz 结尾")
    if args.clip_x0 is not None and (not np.isfinite(args.clip_x0) or args.clip_x0 <= 0):
        parser.error("--clip-x0 must be finite and positive")
    if args.residual_weight is not None and (not np.isfinite(args.residual_weight)
                                             or args.residual_weight < 0):
        parser.error("--residual-weight must be finite and nonnegative")
    if args.alpha_spread is not None and (not np.isfinite(args.alpha_spread)
                                          or args.alpha_spread < 0):
        parser.error("--alpha-spread must be finite and nonnegative")
    if args.fit_alpha_valid is not None and not args.fit_alpha_valid.is_dir():
        parser.error("--fit-alpha-valid must be an existing directory")
    if any(not np.isfinite(v) for v in
           (args.alpha_min, args.alpha_max, args.alpha_step, args.refine_step)):
        parser.error("alpha search parameters must be finite")
    if (args.alpha_min < 0 or args.alpha_max < args.alpha_min
            or args.alpha_step <= 0 or args.refine_step < 0):
        parser.error("invalid alpha search range/step")
    run(args)


if __name__ == "__main__":
    from MODEL.model.console import prepare_console
    prepare_console()
    main()

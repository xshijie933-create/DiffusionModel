#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对上一阶段的缩放残差 r0 做 DDPM 前向加噪，得到 r_t。

    r_t = sqrt(ᾱ_t) * r0 + sqrt(1 - ᾱ_t) * eps，  eps ~ N(0, I)
    ᾱ_t 为噪声调度（linear/cosine）下 betas 的累积乘积。

输入：残差计算输出的 .npz（默认 /mnt/.../V2/residual/Exp3Outcome.npz）
    - residual_norm : r0 = residual / s_r，无效点为 NaN
    - 若无 residual_norm，可用 residual + residual_scale 现算
输出 .npz：
    - r_t / t / epsilon / valid_mask / alphas_cumprod / timesteps
    - 透传元数据：input_file、residual_scale、obs_source、split、年月/模式/成员等

每次训练都会重新生成噪声：本文件的 q_sample()/make_alphas_cumprod()
可直接被训练 DataLoader 导入逐 epoch 现采；脚本本身用于调度配置与离线
生成/抽查样本。不给 --seed 时每次运行噪声都不同；--seed 仅用于复现检查。

用法：
    python step3noised.py                              # 默认残差文件 → V2/noised
    python step3noised.py --seed 20 --overwrite        # 可复现并原地覆盖
    python step3noised.py --schedule cosine --timesteps 2000
    python step3noised.py --input ./residual --output-dir ./noised --overwrite
"""

import os

# ==== 限制科学计算库线程数（必须在 import numpy 之前设置才生效）====
NUM_THREADS = 8
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = str(NUM_THREADS)

import argparse
from pathlib import Path

# Support direct execution without shadowing the standard-library code module.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "MODEL.model"


import numpy as np

from MODEL.model_1.run_paths import DIFFUSION_ROOT
from MODEL.residual_checks import check_scale

# ==== 默认路径（服务器）====
DEFAULT_RESIDUAL_NPZ = str(DIFFUSION_ROOT / "residual" / "train")
DEFAULT_NOISED_DIR = str(DIFFUSION_ROOT / "noised")

# 透传的残差级/样本级元数据键（存在才写），保证可追溯
METADATA_KEYS = ("input_file", "key_obs", "key_pred", "obs_source",
                 "residual_scale", "split", "target_year", "target_month",
                 "init_year", "init_month", "lead_months", "model", "member",
                 "source_file")


def make_alphas_cumprod(timesteps, beta_start, beta_end, schedule):
    """按 DDPM 调度计算 ᾱ_t（alphas 累积乘积），ᾱ 递减 → t 越大噪声越强。

    ᾱ_t = ∏_{s≤t}(1-β_s) 是 r0 在 t 步的"信号保留系数"：ᾱ 越接近 1，r_t 越接近
    原始残差；t→T 时 ᾱ→0，r_t 趋于纯高斯噪声（方差保持性质）。
    """
    if timesteps <= 0 or not (0.0 < beta_start < beta_end < 1.0):
        raise ValueError("需 timesteps>0 且 0<beta_start<beta_end<1")
    if schedule == "linear":
        # 线性：β 从 beta_start 均匀增到 beta_end（DDPM 原文配置 1e-4 → 0.02）
        betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)
    elif schedule == "cosine":
        # 余弦调度（Nichol & Dhariwal）：ᾱ 沿 cosine 平滑衰减，末期加噪更缓和
        steps = np.arange(timesteps + 1, dtype=np.float64) / timesteps
        f = np.cos((steps + 0.008) / 1.008 * (np.pi / 2.0)) ** 2
        # β_t = 1 - ᾱ_t/ᾱ_{t-1}；clip 防止 β 过小时数值退化、过大时 ᾱ 提前归零
        betas = np.clip(1.0 - f[1:] / f[:-1], 1e-4, 0.999)
    else:
        raise ValueError("不支持的调度：%s" % schedule)
    return np.cumprod(1.0 - betas)


def q_sample(r0, t, alphas_cumprod, rng=None, epsilon=None):
    """前向扩散 q(r_t | r0)：r_t = sqrt(ᾱ_t)·r0 + sqrt(1-ᾱ_t)·ε。

    Args:
        r0: [n, ...] 缩放残差（无效点须为 NaN，NaN 会传播到 r_t 同一位置）
        t: [n] 或长度 1 的整数时间步（0..T-1），每样本独立
        alphas_cumprod: [T]，由 make_alphas_cumprod 得到
        rng: np.random.Generator；缺省用于抽 ε
        epsilon: 预先给定噪声（同 r0 形状），便于测试或复现

    Returns:
        (r_t, epsilon)：float32，同 r0 形状
    """
    r0 = np.asarray(r0, dtype=np.float64)  # 用 float64 计算，避免在噪声上叠加舍入误差
    n = r0.shape[0]
    t = np.asarray(t, dtype=np.int64).reshape(-1)
    if t.size == 1 and n != 1:
        # 允许只给一个 t：视为所有批次样本共用同一时间步
        t = np.full(n, int(t[0]), dtype=np.int64)
    if t.shape != (n,) or t.min() < 0 or t.max() >= alphas_cumprod.size:
        raise ValueError("t 与样本数/T 不一致：n=%d, t∈[%d,%d], T=%d"
                         % (n, t.min(), t.max(), alphas_cumprod.size))
    # 逐样本查 ᾱ_t，reshape 成 [n,1,...] 以便沿空间格点维广播
    ab = alphas_cumprod[t].reshape(n, *[1] * (r0.ndim - 1))
    if epsilon is None:
        # ε ~ N(0,1)，与 r0 同形状；外部传入 epsilon 时不消耗 rng（便于测试/复现）
        gen = rng if rng is not None else np.random.default_rng()
        epsilon = gen.standard_normal(size=r0.shape)
    epsilon = np.asarray(epsilon, dtype=np.float64)
    # 方差保持组合：(√ᾱ)² + (√(1-ᾱ))² = 1；无效点 r0=NaN，NaN×正数=NaN 自动传播
    r_t = np.sqrt(ab) * r0 + np.sqrt(1.0 - ab) * epsilon
    # 落盘/训练用 float32 即可，节省一半存储
    return r_t.astype(np.float32), epsilon.astype(np.float32)


def collect_inputs(input_path):
    """解析输入：单文件 → [文件]；目录 → 目录内排序的 *.npz。"""
    if input_path.is_dir():
        files = sorted(input_path.glob("*.npz"))
        if not files:
            raise FileNotFoundError("目录中没有可处理的 .npz：%s" % input_path)
        return files
    if not input_path.is_file():
        raise FileNotFoundError("输入不存在：%s" % input_path)
    return [input_path]


def noise_from_file(input_path, output_path, acum, timesteps, rng, overwrite):
    """读一个残差文件 → 每样本采 t 与 ε → 计算 r_t → 落盘（默认防覆盖）。"""
    if output_path.exists() and not overwrite:
        raise FileExistsError("加噪结果已存在：加 --overwrite 覆盖或先删除：%s" % output_path)

    with np.load(input_path, allow_pickle=False) as data:
        # r0：优先用已归一化的 residual_norm，否则用 residual / s_r 现算
        if "residual_norm" in data:
            r0 = data["residual_norm"].astype(np.float64)
        elif "residual" in data and "residual_scale" in data:
            scale = check_scale(data["residual_scale"], source=str(input_path))
            if scale <= 0:
                raise ValueError("residual_scale 必须为正：%s" % scale)
            r0 = data["residual"].astype(np.float64) / scale
        else:
            raise KeyError("输入需含 residual_norm 或 residual+residual_scale；可选键：%s"
                           % ", ".join(sorted(data.files)))
        if "valid_mask" not in data or data["valid_mask"].shape != r0.shape:
            raise KeyError("valid_mask 缺失或与残差形状不符：%s" % input_path)
        mask = data["valid_mask"].astype(bool)
        meta = {k: data[k].copy() for k in METADATA_KEYS if k in data}

    single = r0.ndim == 2                     # 二维视为单个 [lat, lon] 样本，补上批维统一处理
    n = 1 if single else r0.shape[0]
    # 每样本独立均匀抽 t∈[0,T)：t 越大 ᾱ 越小、噪声占比越高
    t = rng.integers(0, timesteps, size=n).astype(np.int64)
    r_t, epsilon = q_sample(r0[None] if single else r0, t, acum, rng=rng)
    if single:
        r_t, epsilon = r_t[0], epsilon[0]     # 还原二维形状写出，与输入文件保持一致

    # 一致性校验：无效格点必须借由 r0 的 NaN 传导为 r_t 的 NaN
    if not np.isnan(r_t[~mask]).all():
        raise RuntimeError("r_t 的 NaN 区域与 valid_mask 不完全一致，请检查残差文件：%s"
                           % input_path)

    payload = {
        "r_t": r_t,                # 加噪后的缩放残差：扩散网络输入
        "t": t,                    # 每样本时间步，与 r_t 逐样本对应
        "epsilon": epsilon,        # 实际抽取的 ε：ε-prediction 的标准训练目标
        "valid_mask": mask,        # 有效格点：损失只在 mask 上计算
        # 完整 ᾱ 表随结果存盘：推理/复现同一 t 时无需再传调度参数
        "alphas_cumprod": np.asarray(acum, dtype=np.float64),
        "timesteps": np.asarray(timesteps, dtype=np.int64),
        "noised_from": np.asarray(str(input_path)),  # 源残差文件路径，溯源
    }
    payload.update(meta)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb" if overwrite else "xb") as handle:  # 默认排他防覆盖
        np.savez_compressed(handle, **payload)

    # 打印有效性摘要：t 小则 std 接近 r0(≈1)，t 大则 std 接近 1（纯噪声）
    valid = r_t[mask].astype(np.float64)
    print("%s -> %s" % (input_path.name, output_path.name))
    print("   样本数：%d | t∈[%d,%d] | r_t 有效均值/标准差：%.4f / %.4f"
          % (n, t.min(), t.max(), valid.mean(), valid.std()))
    return output_path


def run(args):
    """确定调度 → 逐文件采样 (t, ε) → 加噪写出。"""
    input_path = args.input.expanduser().resolve()
    is_batch = input_path.is_dir()
    inputs = collect_inputs(input_path)
    output_dir = args.output_dir.expanduser().resolve()

    # 调度只计算一次，本次全部文件共用同一 ᾱ 表，保证加噪强度口径一致
    acum = make_alphas_cumprod(args.timesteps, args.beta_start,
                               args.beta_end, args.schedule)
    # 单一随机流贯穿整次运行：不同文件抽到不同的 (t, ε)；--seed 仅决定可复现性，
    # 不给则系统熵播种 → 每次运行噪声都不同（与"每轮训练重新生成噪声"的语义一致）
    rng = np.random.default_rng(args.seed)
    print("噪声调度 %s：T=%d，ᾱ_1=%.4g，ᾱ_T=%.4g%s"
          % (args.schedule, args.timesteps, acum[0], acum[-1],
             "" if args.seed is None else "，seed=%d（噪声可复现）" % args.seed))

    if is_batch:
        output_dir.mkdir(parents=True, exist_ok=True)
    for one in inputs:
        # 单文件模式优先 --output；否则在输出目录内与输入同名写出
        out = (args.output.expanduser().resolve()
               if (not is_batch and args.output is not None)
               else output_dir / one.name)
        noise_from_file(one, out, acum, args.timesteps, rng, args.overwrite)
    print("加噪完成，共 %d 个文件；输出：%s" % (len(inputs), output_dir))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_RESIDUAL_NPZ),
                        help="残差 .npz（默认 residual/Exp3Outcome.npz），或包含多个残差 .npz 的目录")
    parser.add_argument("--output", type=Path,
                        help="单文件模式的加噪输出 .npz（目录模式忽略）")
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_NOISED_DIR),
                        help="加噪输出目录（批量、或单文件未指定 --output 时使用）")
    parser.add_argument("--timesteps", type=int, default=1000, help="扩散总步数 T")
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="linear",
                        help="β 噪声调度类型（默认 linear；选 cosine 时 beta-start/end 不生效）")
    parser.add_argument("--beta-start", type=float, default=1e-4, help="β 起始值（linear 调度）")
    parser.add_argument("--beta-end", type=float, default=0.02, help="β 终止值（linear 调度）")
    parser.add_argument("--seed", type=int, default=None,
                        help="给定则可复现 (t, ε)（仅检查用）；省略每次运行生成新噪声")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False,
                        help="原地覆盖已存在的加噪输出以重新生成（默认禁止覆盖）")
    args = parser.parse_args()
    if args.output is not None and args.output.suffix.lower() != ".npz":
        parser.error("--output 必须以 .npz 结尾")
    if args.timesteps <= 0:
        parser.error("--timesteps 必须为正整数")

    run(args)


if __name__ == "__main__":
    from .console import prepare_console
    prepare_console()
    main()


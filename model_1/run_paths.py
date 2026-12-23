"""model_1 的数据与产物路径，以及冻结权重来源。"""

import os
from pathlib import Path

import numpy as np

from MODEL.model.paths import MASTER_DIR


DATASET_DIR = Path(os.environ.get(
    "BASELINE_DATASET_DIR", str(MASTER_DIR / "train" / "DataSetForDL_Global")
))
BASELINE_RUNS_DIR = Path(os.environ.get(
    "BASELINE_PROJECT_DIR", str(MASTER_DIR / "baseline" / "global_resunet")
)) / "runs_d"
DIFFUSION_ROOT = Path(os.environ.get(
    "FROZEN_RESUNET_MODEL1_OUTPUT_ROOT", str(MASTER_DIR / "model_1")
))


def resolve_baseline_checkpoint(explicit=None, *, residual_path=None):
    """显式路径优先。Step1 选最新最佳权重，Step5 沿用残差记录的权重。"""
    candidate = explicit or os.environ.get("BASELINE_RESUNET_CHECKPOINT")
    if candidate is None and residual_path is not None:
        with np.load(residual_path, allow_pickle=False) as data:
            if "checkpoint_file" not in data.files:
                raise ValueError(f"{residual_path}: 缺少 checkpoint_file，请重新生成残差")
            weights = {Path(str(value)).expanduser().resolve()
                       for value in np.asarray(data["checkpoint_file"]).flat}
        if len(weights) != 1:
            raise ValueError(f"{residual_path}: 未记录唯一的冻结基线权重")
        candidate, = weights
    if candidate is None:
        requested_run = os.environ.get("BASELINE_TEST_RUN_DIR")
        if requested_run:
            candidate = Path(requested_run).expanduser().resolve() / "Exp3BestModel.pth"
    if candidate is None:
        candidate = os.environ.get("BASELINE_PINNED_CHECKPOINT")
    if candidate is None:
        weights = [p for p in BASELINE_RUNS_DIR.glob("train_*/Exp3BestModel.pth") if p.is_file()]
        if not weights:
            raise FileNotFoundError(f"{BASELINE_RUNS_DIR} 下没有 train_*/Exp3BestModel.pth")
        candidate = max(weights, key=lambda p: (p.stat().st_mtime_ns, p.parent.name))
    path = Path(candidate).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"冻结基线权重不存在：{path}")
    return path


def resolve_diffusion_checkpoint(explicit=None):
    """默认在本实验的产物目录取权重，显式路径仍可用于历史实验。"""
    candidate = (explicit or os.environ.get("FROZEN_DIFFUSION_CHECKPOINT")
                 or DIFFUSION_ROOT / "diffusion_run" / "DiffusionBestModel.pth")
    path = Path(candidate).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"扩散权重不存在：{path}，请完成 Step5 或传入 --checkpoint")
    return path

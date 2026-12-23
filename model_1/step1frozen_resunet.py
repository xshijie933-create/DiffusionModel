"""加载已训练的 Res34-Unet 基线模型并冻结其全部参数，仅产生预测输出。

本脚本是"冻结基线 + 可训练扩散网络"两阶段方案的第一步：
  - 加载 Step4 训练产出的完整 checkpoint（非 ImageNet 骨干权重）
  - 冻结所有参数梯度和 BatchNorm 统计量
  - 方案 D 从全球预测取出东部有效格点，复用全球坐标索引格式导出
  - 后续训练阶段只有扩散网络参数被更新

用法示例：
    python step1frozen_resunet.py \\
        --checkpoint /path/to/Exp3BestModel.pth \\
        --normalization /path/to/MaxMinForDataForDL.npz \\
        --sample /path/to/sample_0000.npz \\
        --output ./prediction_sample_0000.npz \\
        --device npu:0

    # 批量模式：--sample 指向样本目录，--output-dir 下逐样本写 prediction_<名>.npz；
    # 已存在的输出默认跳过（可中断续跑），--overwrite 才原地覆盖
    python step1frozen_resunet.py \\
        --sample /mnt/training/xiesj/master/train/DataSetForDL_Global/Train \\
        --output-dir /mnt/training/xiesj/master/model_1/prediction/Train \\
        --device npu:0
"""

import argparse
import csv
import hashlib
import importlib.util
import os
import sys
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

# Support direct execution without shadowing the standard-library code module.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "MODEL.model"


import numpy as np
import torch
from MODEL.model.checkpoints import load_checkpoint
from MODEL.model_1.run_paths import DATASET_DIR, DIFFUSION_ROOT, resolve_baseline_checkpoint
from torch import nn

from MODEL.model_1.resunet_backbone import Resnet50_Unet

GLOBAL_SHAPE = (181, 360)


@lru_cache(maxsize=1)
def scheme_d_modules():
    """Load the exact backbone and grid implementation used by Scheme D."""
    from importlib import import_module

    directory = Path(__file__).resolve().parents[1] / "model" / "Res-Unet"
    sys.path.insert(0, str(directory))
    try:
        return import_module("Step0_ResUnet50_China"), import_module("EastChinaGrid")
    finally:
        sys.path.pop(0)


def scheme_d_target_grid(checkpoint):
    if (checkpoint.get("target_region") != "global"
            or tuple(checkpoint.get("target_shape", ())) != GLOBAL_SHAPE
            or checkpoint.get("loss_region") != "east_china"
            or "loss_mask" not in checkpoint):
        raise ValueError("需要方案 D 权重（全球输出、中国东部 MSE 和 loss_mask）")
    _, grid = scheme_d_modules()
    return grid.scoring_grid(np.asarray(checkpoint["loss_mask"]))



class FrozenResUNet(nn.Module):
    """冻结 Res-Unet 基线模型的包装器，训练全程保持参数与 BatchNorm 统计不变。

    功能：
        1. 禁止所有参数计算梯度（requires_grad=False）
        2. 将模型置于 eval 模式，固定 BatchNorm 的 running_mean/running_var
        3. 重写 train()，确保即使外层调用 .train() 也不会解冻基线
        4. 前向推理使用 no_grad()，节省显存并允许输出作为扩散网络条件

    Attributes:
        base (nn.Module): 被冻结的原始 Resnet50_Unet 模型实例
    """

    def __init__(self, base, target_shape=(35, 61)):
        """初始化冻结包装器。

        Args:
            base: 已加载权重的 Resnet50_Unet 实例
        """
        super().__init__()
        self.base = base
        self.target_shape = tuple(target_shape)
        self.base.requires_grad_(False)  # 关闭基线全部参数的梯度计算
        self.eval()  # 将整个包装器（含基线）设为评估模式

    def train(self, mode=True):
        """重写 train()，防止外层训练循环意外解冻基线 BatchNorm。

        即使外部对扩散模型调用 .train()，内部 base 仍保持 eval，
        从而保证 BatchNorm 使用固定的 running 统计而非重新计算。

        Args:
            mode: 训练模式开关，默认 True

        Returns:
            self: 支持链式调用
        """
        super().train(mode)
        # 外层 diffusion_model.train() 不应改变基线的 eval 状态
        self.base.eval()
        return self

    @torch.no_grad()
    def forward(self, x):
        """冻结基线的前向推理（不计算梯度）。

        Args:
            x: 归一化后的输入张量，方案 D 为 [B, 8, 181, 360]

        Returns:
            prediction.unsqueeze(1): 形状 [B, 1, H, W] 的区域预测

        Raises:
            ValueError: 当输出形状不符合 [B, 35, 61] 预期时
        """
        # 使用 no_grad：基线输出可作为条件喂给后续可训练的降噪网络
        self.base.eval()
        prediction = self.base(x)
        if prediction.ndim != 3 or prediction.shape[-2:] != self.target_shape:
            raise ValueError(
                f"Expected baseline output [B,{self.target_shape[0]},"
                f"{self.target_shape[1]}], got {tuple(prediction.shape)}"
            )
        return prediction.unsqueeze(1)


@lru_cache(maxsize=2)
def recover_new_target_grid(target_region="china"):
    """恢复全国或东部目标网格，保证冻结推理与对应 Step4 完全一致。"""
    # The shared ChinaGrid definition lives under MODEL/model/Res-Unet;
    # model_1 and model_2 must both resolve that same 35x61 grid contract.
    module_path = (Path(__file__).resolve().parents[1]
                   / "model" / "Res-Unet" / "ChinaGrid.py")
    if not module_path.is_file():
        raise FileNotFoundError(f"未找到新版网格定义：{module_path}")
    spec = importlib.util.spec_from_file_location("new_baseline_china_grid", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载新版网格定义：{module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    grid = module.recover_target_grid()
    rows, cols, china_mask = grid[:3]
    if (len(rows), len(cols)) != (35, 61) or china_mask.shape != (35, 61):
        raise ValueError("ResUnet ChinaGrid 必须返回 35×61 目标网格")
    if target_region != "east_china":
        return grid

    china_rows, china_cols, china_mask = grid[:3]
    rows = np.arange(18 + 90, 55 + 91, dtype=np.int64)
    cols = np.arange(110, 138, dtype=np.int64)
    global_mask = np.zeros((181, 360), dtype=bool)
    global_mask[china_rows[:, None], china_cols] = china_mask
    east_mask = global_mask[np.ix_(rows, cols)]
    if (len(rows), len(cols)) != (38, 28) or east_mask.shape != (38, 28):
        raise ValueError("中国东部目标网格必须为 38×28")
    return (rows, cols, east_mask,
            (rows - 90).astype(np.float32), cols.astype(np.float32))


def embed_china_prediction(values, target_grid):
    """把局地区域输出嵌回全球网格，目标掩膜外置 NaN。"""
    array = np.asarray(values, dtype=np.float32)
    rows, cols, china_mask = target_grid[:3]
    if array.shape[-2:] != china_mask.shape:
        raise ValueError(f"Expected [...,{china_mask.shape}], got {array.shape}")
    local = array.copy()
    local[..., ~china_mask] = np.nan
    global_field = np.full((*array.shape[:-2], 181, 360), np.nan, dtype=np.float32)
    global_field[..., rows[:, None], cols] = local
    return global_field


def select_device(name):
    """根据设备名称字符串选择计算设备（CPU 或昇腾 NPU）。

    Args:
        name: 设备标识字符串
              - "cpu": 使用 CPU
              - "npu" 或 "npu:<index>": 使用第 index 张昇腾 NPU 卡

    Returns:
        torch.device: 对应的 PyTorch 设备对象

    Raises:
        RuntimeError: NPU 不可用时
        ValueError: 设备名称不合法时
    """
    if name == "npu" or name.startswith("npu:"):
        # torch_npu 为可选依赖：仅在装了 CANN 的机器上存在，缺失时由下面的句柄判断兜底
        try:
            # noinspection PyUnresolvedReferences
            import torch_npu  # noqa: F401  注册昇腾 NPU 后端，提供 torch.npu 命名空间
        except ImportError:
            pass
        # torch.npu 由 torch_npu 在运行时动态挂载，静态分析不可解析，统一经 getattr 取句柄
        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_available():
            raise RuntimeError("Ascend NPU is unavailable in this environment")
        # 解析设备索引：npu:1 → 1，npu → 0
        index = int(name.split(":", 1)[1]) if ":" in name else 0
        try:
            npu.set_device(index)
        except RuntimeError as error:
            raise RuntimeError(
                "NPU initialization failed before model inference. Load the matching "
                "CANN set_env.sh BEFORE starting Python (or use MODEL/run_npu.sh). "
                "Do not retry initialization in this process. "
                f"ASCEND_HOME_PATH={os.environ.get('ASCEND_HOME_PATH', '<unset>')}; "
                f"ASCEND_OPP_PATH={os.environ.get('ASCEND_OPP_PATH', '<unset>')}; "
                f"ACL_OP_COMPILER_CACHE_MODE={os.environ.get('ACL_OP_COMPILER_CACHE_MODE', '<default>')}. "
                f"Original error: {error}") from error
        return torch.device("npu", index)
    if name != "cpu":
        raise ValueError("Use cpu or npu:<visible device index>")
    return torch.device("cpu")


def load_frozen_resunet(checkpoint_path, device, trust_legacy=False, checkpoint=None):
    """加载完整 checkpoint 并构建冻结的 Res-Unet 模型。

    步骤：
        1. 实例化网络结构（inputchannel=8, outputchannel=1）
        2. 从 .pth checkpoint 恢复训练权重
        3. 处理 DDP 训练可能添加的 "module." 前缀
        4. 用 FrozenResUNet 包装并迁移到目标设备

    Args:
        checkpoint_path: Step4 训练保存的完整模型路径（如 Exp3BestModel.pth）
        device: 目标计算设备

    Returns:
        FrozenResUNet: 冻结完毕、已迁移至设备的模型实例
    """
    checkpoint = (load_checkpoint(checkpoint_path, trust_legacy)
                  if checkpoint is None else checkpoint)
    target_shape = tuple(checkpoint.get("target_shape", (35, 61)))
    if target_shape == GLOBAL_SHAPE:
        scheme_d_target_grid(checkpoint)
        backbone, _ = scheme_d_modules()
        base = backbone.Resnet50_Unet(8, 1, BN_enable=True, resnet_pretrain=False)
    elif target_shape in ((35, 61), (38, 28)):
        base = Resnet50_Unet(8, 1, BN_enable=True, resnet_pretrain=False,
                            target_shape=target_shape)
    else:
        raise ValueError(f"Unsupported baseline target_shape: {target_shape}")
    state = checkpoint["model_state_dict"]
    # DDP 训练保存的权重 key 带 "module." 前缀，仅在其存在时兼容去除
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    # strict=True 要求所有 key 精确匹配，加载失败说明结构/文件不兼容
    base.load_state_dict(state, strict=True)
    return FrozenResUNet(base, target_shape).to(device=device, dtype=torch.float32)


def preprocess_x(x, x_maxmin, *, global_input=False):
    """对原始输入 X 执行与 Step4/Step5 完全一致的预处理。

    处理顺序（不可改变）：
        1. NaN → 0 填充（缺失观测区域）
        2. 逐通道 min-max 归一化至 [0, 1]
        3. 仅旧版基线执行 OpenCV resize；方案 D 保留全球 1° 格点
        4. 转为 float32 torch.Tensor

    Args:
        x: numpy.ndarray, 形状 [8, 181, 360]，8 个通道的原始输入场
        x_maxmin: numpy.ndarray, 形状 [8, 2]，每个通道的 [最大值, 最小值]

    Returns:
        torch.Tensor: 归一化后的 float32 张量

    Raises:
        ValueError: 输入形状不匹配、极值非法或 resize 后存在非有限值
    """
    x = np.array(x, dtype=np.float64 if global_input else None, copy=True)
    extrema = np.asarray(x_maxmin)
    if x.shape != (8, 181, 360) or extrema.shape != (8, 2):
        raise ValueError("Expected X [8,181,360] and Xmaxmin [8,2]")
    # extrema[:, 0] 为各通道最大值，extrema[:, 1] 为各通道最小值
    xmax = extrema[:, 0].reshape(8, 1, 1)
    xmin = extrema[:, 1].reshape(8, 1, 1)
    # 验证极值合法性：全部有限且 max > min
    if not np.isfinite(extrema).all() or np.any(xmax <= xmin):
        raise ValueError("Invalid original normalization statistics")
    x[np.isnan(x)] = 0  # Step1: 缺失(NaN)区域填 0
    x = (x - xmin) / (xmax - xmin)  # Step2: 逐通道 min-max 归一化
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite values after X preprocessing")
    if global_input:
        return torch.from_numpy(x.astype(np.float32))
    import cv2

    # Step3: 逐通道 resize 到网络输入尺寸；cv2.resize 参数顺序为 (宽, 高)
    resized = np.array([
        cv2.resize(channel, (368, 192), interpolation=cv2.INTER_LINEAR)
        for channel in x
    ])
    if not np.isfinite(resized).all():
        raise ValueError("Nonfinite values after original X preprocessing")
    return torch.from_numpy(resized.astype(np.float32))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bound_normalization(checkpoint, checkpoint_path, explicit_path=None,
                        allow_legacy=False):
    """Use only the normalization bound to this baseline checkpoint."""
    if "normalization_xmaxmin" not in checkpoint and allow_legacy:
        if explicit_path is None:
            raise ValueError(
                "Legacy checkpoint requires an explicit --normalization file"
            )
        snapshot = Path(explicit_path).expanduser().resolve()
        with np.load(snapshot, allow_pickle=False) as data:
            values = np.asarray(data["Xmaxmin"], dtype=np.float64)
        if (values.shape != (8, 2) or not np.isfinite(values).all()
                or np.any(values[:, 0] <= values[:, 1])):
            raise ValueError("Invalid legacy normalization Xmaxmin")
        return values, snapshot
    if "normalization_xmaxmin" not in checkpoint:
        raise ValueError(
            "Baseline checkpoint lacks normalization_xmaxmin; retrain it with the current ResUNet Step4"
        )
    values = checkpoint["normalization_xmaxmin"]
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    values = np.asarray(values, dtype=np.float64)
    if (values.shape != (8, 2) or not np.isfinite(values).all()
            or np.any(values[:, 0] <= values[:, 1])):
        raise ValueError("Invalid checkpoint normalization_xmaxmin")

    expected_dataset = checkpoint.get("dataset_dir")
    if not expected_dataset:
        raise ValueError(
            "Baseline checkpoint lacks dataset_dir; retrain it with the current ResUNet Step4"
        )
    if Path(expected_dataset).expanduser().resolve() != DATASET_DIR.resolve():
        raise ValueError(
            f"Checkpoint dataset {expected_dataset} differs from frozen dataset {DATASET_DIR.resolve()}"
        )

    snapshot = (Path(explicit_path).expanduser().resolve()
                if explicit_path is not None else
                Path(checkpoint_path).resolve().parent
                / checkpoint.get("normalization_file", "MaxMinForDataForDL.npz"))
    if not snapshot.is_file():
        raise FileNotFoundError(f"Bound normalization snapshot is missing: {snapshot}")
    expected_sha = checkpoint.get("normalization_sha256")
    actual_sha = file_sha256(snapshot)
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError("Normalization snapshot SHA256 differs from checkpoint")
    with np.load(snapshot, allow_pickle=False) as data:
        snapshot_values = np.asarray(data["Xmaxmin"], dtype=np.float64)
    if not np.array_equal(values, snapshot_values):
        raise ValueError("Embedded normalization differs from the bound snapshot")
    return values, snapshot


def load_sample_for_inference(
        sample_path, extrema, device, target_grid, external_metadata=None, *, global_input=False,
):
    """读取样本并构造归一化输入与待导出的观测、掩膜及元数据。"""
    with np.load(sample_path, allow_pickle=False) as sample:
        raw_x = sample["X"].copy()
        x = preprocess_x(raw_x, extrema, global_input=global_input).unsqueeze(0).to(device)
        nmme_valid_mask = np.isfinite(raw_x[0])
        if global_input:
            nmme_valid_mask &= raw_x[0] != -99999.0
        payload = {"nmme_valid_mask": nmme_valid_mask[None]}
        # 若样本包含 Y（观测降水），保存原始值与有效掩码供后续评估
        if "Y" in sample:
            y = sample["Y"].copy()
            if global_input:
                if y.shape != GLOBAL_SHAPE or np.isinf(y).any():
                    raise ValueError(f"{sample_path}: 方案 D 需要全球 GPCC Y")
                y = y.astype(np.float32)
                y[y == -99999.0] = np.nan
            elif y.shape == target_grid[2].shape:
                y = embed_china_prediction(y, target_grid)
            elif y.shape != (181, 360):
                raise ValueError(
                    f"Expected Y [181,360] or {target_grid[2].shape}, got {y.shape}"
                )
            payload["observation"] = y[None]  # [1, 181, 360]
            # 掩码：排除 NaN 和哨兵值 -99999.0（GPCC 缺测标记）
            payload["observation_mask"] = (
                np.isfinite(y) & (y != -99999.0) & nmme_valid_mask
            )[None]  # [1, 181, 360] bool
        # 保留样本已有的元数据（年月/模式/成员等），不从文件名猜测缺失信息
        if global_input:
            payload["split"] = np.asarray(sample_path.parent.name)
        for key in ("split", "target_year", "target_month", "init_year",
                    "init_month", "lead_months", "model", "member"):
            if key in sample:
                payload[key] = sample[key].copy()
            elif external_metadata is not None and key in external_metadata:
                value = external_metadata[key]
                if key in ("split", "model"):
                    parsed = value
                elif key == "lead_months":
                    parsed = float(value)
                else:
                    parsed = int(value)
                payload[key] = np.asarray(parsed)
    return x, payload


@lru_cache(maxsize=8)
def _metadata_table(csv_path):
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        return {str(row.get("filename", "")).replace("\\", "/"): row
                for row in csv.DictReader(handle)}


def load_sample_metadata(sample_path):
    """Read metadata from the sample_meta.csv beside Train/Valid/Test."""
    sample_path = Path(sample_path).resolve()
    csv_path = sample_path.parent.parent / "sample_meta.csv"
    if not csv_path.is_file():
        return None
    relative = "%s/%s" % (sample_path.parent.name, sample_path.name)
    table = _metadata_table(str(csv_path))
    return table.get(relative)


def valid_prediction_file(path, checkpoint_file=None, normalization_file=None, source_file=None, *, checkpoint_sha256=None):
    """Read every array so truncated ZIP members cannot be mistaken for completed work."""
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        pred = arrays.get("prediction")
        if pred is None or pred.shape != (1, 181, 360):
            return False
        prediction_mask = arrays.get("prediction_mask")
        if prediction_mask is None:
            values_valid = bool(np.isfinite(pred).all())  # 兼容旧全球预测文件
        else:
            prediction_mask = np.asarray(prediction_mask)
            values_valid = (
                prediction_mask.shape == pred.shape
                and prediction_mask.dtype == np.bool_
                and bool(prediction_mask.any())
                and bool(np.isfinite(pred[prediction_mask]).all())
                and bool(np.isnan(pred[~prediction_mask]).all())
            )
        metadata_valid = all(
            key in arrays for key in
            ("source_file", "checkpoint_file", "normalization_file")
        )
        if metadata_valid and checkpoint_file is not None:
            metadata_valid &= (
                str(np.asarray(arrays["checkpoint_file"]).reshape(-1)[0])
                == str(Path(checkpoint_file).resolve())
            )
        if metadata_valid and normalization_file is not None:
            metadata_valid &= (
                str(np.asarray(arrays["normalization_file"]).reshape(-1)[0])
                == str(Path(normalization_file).resolve())
            )
        if metadata_valid and source_file is not None:
            metadata_valid &= (
                str(np.asarray(arrays["source_file"]).reshape(-1)[0])
                == str(Path(source_file).resolve())
            )
        if checkpoint_sha256 is not None:
            metadata_valid &= arrays.get("checkpoint_sha256", np.asarray("")).item() == checkpoint_sha256
        return values_valid and metadata_valid
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def atomic_save_prediction(path, payload, overwrite=False):
    """Publish only complete files; hard-link publication preserves no-overwrite semantics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        elif os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def export_sample(
        frozen, extrema, device, target_grid, meta, sample_path, output_path,
        overwrite=False, *, inferred=None,
):
    """单样本流程：冻结基线前向推理 → 组装 payload → 排他写 .npz（不覆盖）。"""
    global_input = frozen.target_shape == GLOBAL_SHAPE
    if inferred is None:
        x, payload = load_sample_for_inference(
            sample_path, extrema, device, target_grid, load_sample_metadata(sample_path),
            global_input=global_input,
        )
        output = frozen(x)[0, 0].cpu().numpy()
    else:
        output, payload = inferred
    if global_input:
        rows, cols = target_grid[:2]
        output = output[np.ix_(rows, cols)]
    if not np.isfinite(output).all():
        raise ValueError("Base prediction contains NaN or infinity")
    prediction = embed_china_prediction(output[None], target_grid)
    prediction_mask = np.isfinite(prediction)
    payload["prediction"] = prediction  # [1,181,360]，仅新版中国网格有效
    payload["prediction_mask"] = prediction_mask
    if "observation_mask" in payload:
        payload["observation_mask"] &= prediction_mask
    rows, cols, _, latitude, longitude = target_grid
    payload["target_rows"] = np.asarray(rows, dtype=np.int64)
    payload["target_cols"] = np.asarray(cols, dtype=np.int64)
    payload["target_latitude"] = np.asarray(latitude, dtype=np.float32)
    payload["target_longitude"] = np.asarray(longitude, dtype=np.float32)
    # 记录来源文件绝对路径，确保结果可追溯
    payload["source_file"] = np.asarray(str(Path(sample_path).resolve()))
    payload["checkpoint_file"] = np.asarray(meta["checkpoint_file"])
    payload["normalization_file"] = np.asarray(meta["normalization_file"])
    payload["normalization_sha256"] = np.asarray(meta["normalization_sha256"])
    if global_input:
        payload["loss_region"] = np.asarray("east_china")
        payload["checkpoint_sha256"] = np.asarray(meta["checkpoint_sha256"])
    payload["target_region"] = np.asarray(meta.get("target_region", "china"))
    payload["target_shape"] = np.asarray(
        meta.get("target_shape", target_grid[2].shape), dtype=np.int64
    )
    atomic_save_prediction(output_path, payload, overwrite)
    print(
        "Saved member prediction:", output_path,
        "| local:", tuple(output.shape),
        "| aligned:", payload["prediction"].shape,
        "| valid:", int(prediction_mask.sum()),
    )


def run_export(args):
    """单样本或目录批量导出：模型与归一化极值只加载一次，逐样本推理。"""
    input_path = Path(args.sample)
    output_dir = (Path(args.output_dir) if args.output_dir is not None else
                  DIFFUSION_ROOT / "prediction" / (input_path.name if input_path.is_dir()
                                                   else input_path.parent.name))
    if input_path.is_dir():
        files = sorted(input_path.glob("*.npz"))
        if not files:
            raise FileNotFoundError("样本目录中没有 .npz：%s" % input_path)
        if args.output is not None:
            raise ValueError("目录批量模式请改用 --output-dir，--output 无效")
        output_dir = output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs = [output_dir / ("prediction_" + f.stem + ".npz") for f in files]
    elif input_path.is_file():
        out = (Path(args.output) if args.output is not None
               else output_dir / ("prediction_" + input_path.stem + ".npz"))
        files, outputs = [input_path], [out]
    else:
        raise FileNotFoundError("样本输入不存在：%s" % input_path)

    checkpoint_path = resolve_baseline_checkpoint(args.checkpoint)
    checkpoint = load_checkpoint(
        checkpoint_path, getattr(args, "trust_legacy_checkpoint", False)
    )
    extrema, normalization_path = bound_normalization(
        checkpoint, checkpoint_path, args.normalization,
        getattr(args, "allow_legacy_baseline", False)
    )
    target_region = checkpoint.get("target_region", "china")
    expected_shape = tuple(checkpoint.get("target_shape", (35, 61)))
    global_input = expected_shape == GLOBAL_SHAPE
    if global_input:
        target_grid = scheme_d_target_grid(checkpoint)
        if any(path.resolve().parent.parent != DATASET_DIR.resolve() for path in files):
            raise ValueError("方案 D 样本必须来自权重绑定的数据集")
        target_region = "east_china"
    else:
        target_grid = recover_new_target_grid(target_region)
        if target_grid[2].shape != expected_shape:
            raise ValueError(f"checkpoint target_shape={expected_shape} 与区域网格不一致")
    device = select_device(args.device)
    # 归一化极值与冻结模型在循环外只加载一次（批量模式的关键加速点）
    meta = {"checkpoint_file": str(checkpoint_path),
            "normalization_file": str(normalization_path),
            "normalization_sha256": str(
                checkpoint.get("normalization_sha256", file_sha256(normalization_path))
            ),
            "target_region": str(target_region),
            "target_shape": target_grid[2].shape}
    if global_input:
        meta["checkpoint_sha256"] = file_sha256(checkpoint_path)
    print("新版基线 checkpoint:", checkpoint_path)
    print("新版归一化文件:", normalization_path)
    frozen = load_frozen_resunet(
        checkpoint_path, device, getattr(args, "trust_legacy_checkpoint", False),
        checkpoint=checkpoint)

    done, skipped = 0, 0
    batch_size = getattr(args, "batch_size", 8) if global_input else 1
    for start in range(0, len(files), batch_size):
        batch = list(zip(files[start:start + batch_size], outputs[start:start + batch_size]))
        pending = [
            index for index, (sample_path, output_path) in enumerate(batch)
            if args.overwrite or not valid_prediction_file(
                output_path, checkpoint_path, normalization_path, sample_path,
                checkpoint_sha256=meta.get("checkpoint_sha256"),
            )
        ]
        skipped += len(batch) - len(pending)
        if not pending:
            continue
        samples = [
            load_sample_for_inference(
                path, extrema, device, target_grid, load_sample_metadata(path),
                global_input=global_input,
            )
            for path, _ in batch
        ]
        predictions = frozen(torch.cat([x for x, _ in samples]))[:, 0].cpu().numpy()
        for index in pending:
            sample_path, output_path = batch[index]
            export_sample(
                frozen, extrema, device, target_grid, meta, sample_path, output_path,
                args.overwrite or output_path.exists(),
                inferred=(predictions[index], samples[index][1]),
            )
            done += 1
    print("导出完成：成功 %d / 跳过 %d（已存在输出，--overwrite 可覆盖）" % (done, skipped))
    # 验证冻结成功：可训练参数数量应为 0
    print("Trainable base parameters:", sum(p.numel() for p in frozen.parameters()
                                             if p.requires_grad))
    print("Base training mode:", frozen.base.training)


def main():
    """默认对 DataSetForDL_Global/Test 使用最新方案 D 权重批量推理。"""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="ResUnet Step4 最佳权重；缺省选择 runs_d/train_* 中最近写入的最佳权重")
    parser.add_argument("--normalization", type=Path,
                        default=None,
                        help="可选：显式指定权重绑定的归一化快照并进行一致性校验")
    parser.add_argument("--sample", type=Path,
                        default=DATASET_DIR / "Test",
                        help="单个样本 .npz，或包含多个样本 .npz 的目录（批量模式）")
    parser.add_argument("--output", default=None,
                        help="单样本模式的输出 .npz 路径（目录模式禁用；缺省写入 --output-dir）")
    parser.add_argument("--output-dir", type=Path,
                        help="输出目录；缺省写入本实验 prediction/输入集名称")
    parser.add_argument("--device", default="npu:0",
                        help="计算设备：npu:<index> 或 cpu")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False,
                        help="覆盖已存在的预测输出（默认跳过，支持中断续跑）")
    parser.add_argument("--trust-legacy-checkpoint", action="store_true",
                        help="Allow pickle objects only in a trusted legacy checkpoint")
    parser.add_argument("--allow-legacy-baseline", action="store_true",
                        help="仅在显式提供 --normalization 时允许旧格式基线权重")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="方案 D 推理批量大小，核对时与 Step5 一致")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须为正数")
    if args.output is not None and Path(args.output).suffix.lower() != ".npz":
        parser.error("--output must end in .npz")
    run_export(args)


if __name__ == "__main__":
    from MODEL.model.console import prepare_console
    prepare_console()
    main()

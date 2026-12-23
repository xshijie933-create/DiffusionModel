#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在"已对齐"网格上计算残差：residual = observation - prediction。

支持两类输入（按文件内键名自动识别）：
1) Exp3Outcome.npz（Step5 测试输出，单文件、首维为样本批 N）：
    - real  : [N, 181, 360]  GPCC 实测降水。其数据源为 1° 文件
      /mnt/training/tongx/datasets/GPCC/All_full_data_monthly_v2022_2011_10.nc
      （经 Step1 插值到 1° 全球
      网格、Step2 组装为样本 Y），与预测同网格同单位(mm/month)，缺测 -99999/NaN。
      因 Outcome 文件不含年/月元数据，观测直接复用其中已对齐的 real 场，
      原始 GPCC 目录仅记入输出元数据以便溯源。
    - model : [N, 181, 360]  ResUNet 订正后的预测（与 real 同网格）
    - nmme  : [N, 181, 360]  订正前原始 NMME 预报（--key-pred nmme 可算订正前残差）
2) prediction_sample_XXXX.npz（step1frozen_resunet.py 导出）或其目录：
    - prediction / observation / observation_mask : [1, 181, 360]

键名自动回退：observation→real、prediction→model（→nmme），显式指定优先。

尺度归一化（残差除以固定尺度 s_r）：
    s_r = sqrt(mean(residual_valid^2))，即"有效残差的均方根"，为一个标量。
    residual_norm = residual / s_r。s_r 必须从训练集拟合一次并冻结复用：
      优先级 --scale 显值 > --scale-json 载入 > 由当前输入拟合；拟合结果默认写入
      residual_scale.json，供 valid/test 用 --scale-json 载入同一尺度。

输出 .npz 内容：
    - residual      : float32，原始残差(mm/month)，无效格点置 NaN
    - prediction    : float32，基线预测原场(mm/month)，无效格点 NaN（step5 条件/step6 采样）
    - observation   : float32，GPCC 观测原场(mm/month)，无效格点 NaN（step6 评估）
    - residual_norm : float32，residual / s_r，无效格点仍为 NaN
    - residual_scale: 标量 float64，本结果所用的固定尺度 s_r
    - valid_mask    : bool，实际参与计算的有效格点
    - obs_source    : 观测的原始 1° GPCC 文件（溯源）
    - 透传元数据     : source_file / target_year / target_month / model / member / split 等
    - stats_json    : 本样本残差统计(含 residual_scale)；批量格式另写 *_per_sample_stats.json
遵循约定：对源文件只读、禁止覆盖已有输出、import numpy 前限制线程、allow_pickle=False。

用法：
    # 默认目标区为与本次基线一致的全国 ChinaGrid（35×61）。
    # 1) 训练集：拟合固定尺度 s_r，输出残差/归一化残差，并写 residual_scale.json
    python step2acc_residual.py --input /mnt/training/xiesj/master/baseline/MODEL/prediction/Train
    # 2) 有效/测试集：载入训练拟合出的同一 s_r 归一化（切勿各自重新拟合）
    python step2acc_residual.py --input .../prediction/Valid --scale-json .../residual/train/residual_scale.json
    # 默认：处理单个 Exp3Outcome.npz，由自身有效残差拟合 s_r，输出到 V2/residual
    python step2acc_residual.py
"""

import os

# ==== 限制科学计算库线程数（必须在 import numpy 之前设置才生效）====
NUM_THREADS = 8
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = str(NUM_THREADS)

import argparse
import json
from pathlib import Path

# Support direct execution without shadowing the standard-library code module.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "MODEL.model"


import numpy as np
from MODEL.residual_checks import check_scale
from MODEL.model.paths import GPCC_FILE
from MODEL.model_1.run_paths import DIFFUSION_ROOT
from MODEL.model.regions import recover_east_china_region, recover_new_baseline_region

# ==== 默认数据路径（服务器）====
# 模型预测数据：原始 Res-Unet Step5 输出（含 real/model/nmme 三个批量场）
DEFAULT_PREDICTION_NPZ = str(DIFFUSION_ROOT / "prediction" / "Train")
# 原始 GPCC 观测文件（real 字段的最终来源，仅写入输出做溯源）
GPCC_RAW_FILE = str(GPCC_FILE)
# 残差结果默认输出目录
DEFAULT_RESIDUAL_DIR = str(DIFFUSION_ROOT / "residual" / "train")
# 结果里透传的样本级元数据键（存在才写），便于后续按年月/成员/模式汇总
METADATA_KEYS = ("split", "target_year", "target_month", "init_year",
                 "init_month", "lead_months", "model", "member", "source_file",
                 "target_region", "target_shape", "checkpoint_file",
                 "normalization_file", "normalization_sha256", "checkpoint_sha256", "loss_region")


# 键名自动回退：优先用户指定，其次样本格式，再次 Outcome 批量格式
OBS_KEY_ALIASES = ("observation", "real")
PRED_KEY_ALIASES = ("prediction", "model", "nmme")


def _pick_key(files, requested, aliases):
    """在 npz 键列表中为请求键选择实际可用的键（请求键优先，其次按别名顺序）。"""
    if requested in files:
        return requested
    for key in aliases:
        if key in files:
            return key
    return requested  # 都不可用时原样返回，交由 _read 给出可读错误


def _read(data, key, path):
    """从已打开的 npz 安全取键，缺失时给出可读错误与可选键列表。"""
    if key not in data:
        raise KeyError("键 '%s' 不在 %s 中；可选键：%s"
                       % (key, path, ", ".join(sorted(data.files))))
    return data[key]


def _summarize(residual, mask):
    """在有效格点上统计残差；有符号均值反映系统性偏差方向（偏高/偏低）。"""
    valid = residual[mask]
    stats = {
        "direction": "observation - prediction",
        "shape": list(residual.shape),
        "total_points": int(residual.size),
        "valid_points": int(mask.sum()),
        "invalid_points": int((~mask).sum()),
    }
    if valid.size == 0:
        stats.update({"max_absolute": None, "mean_absolute": None,
                      "mean_signed": None, "rmse": None})
        return stats
    stats.update({
        "max_absolute": float(np.abs(valid).max()),
        "mean_absolute": float(np.abs(valid).mean()),
        "mean_signed": float(valid.mean()),
        "rmse": float(np.sqrt(np.mean(valid ** 2))),
    })
    return stats


# ==== 固定尺度 s_r：有效残差的均方根 sqrt(mean(r_valid^2)) ====
def finalize_scale(sum_sq, count):
    """由累计的平方和与有效点数得到 s_r = sqrt(sum_sq / count)。"""
    if count <= 0:
        raise ValueError("残差集中无有效格点，无法计算尺度 s_r")
    return check_scale(np.sqrt(sum_sq / count), source="fitted residual scale")


def load_scale(path):
    """从 residual_scale.json 读取已拟合的固定尺度 s_r（用于把训练尺度复用到 valid/test）。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        return check_scale(json.load(handle)["residual_scale"], source=str(path))


def save_scale(path, scale, count, source, overwrite=False):
    """写出固定尺度，供后续数据集复用与反归一化（默认不覆盖已有文件）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if overwrite else "x", encoding="utf-8") as handle:
        json.dump({"residual_scale": scale,
                   "definition": "sqrt(mean(residual_valid^2))",
                   "valid_points": int(count),
                   "fit_source": str(source)}, handle, ensure_ascii=False, indent=2)


_REGION_MASK_CACHE = {}


def _build_region_mask(shapefile):
    """把国界矢量(.geojson/.shp)栅格化成 [181,360] 布尔掩膜（True=境内）。

    网格约定：纬度升序（行0=90°S）、经度 0~360°E（列0=0°E）。
    境内判定：逐省面 shapely.contains_xy（含边界）后按位 OR，不做 union_all——
    union_all 对带瑕疵的几何会静默丢面（曾致华北平原整片丢失，217 少算 149 点）。
    按文件路径缓存，只解析一次。依赖 geopandas + shapely。
    """
    key = str(Path(shapefile).expanduser().resolve())
    if key in _REGION_MASK_CACHE:
        return _REGION_MASK_CACHE[key]
    if not Path(key).is_file():
        raise FileNotFoundError("国界矢量不存在：%s" % key)
    try:
        import geopandas as gpd
        import shapely
    except ImportError as exc:
        raise ImportError("叠加国界需 geopandas 与 shapely，请先安装") from exc
    geodf = gpd.read_file(key)
    if geodf.crs is None:
        geodf = geodf.set_crs("EPSG:4326")
    geoms = shapely.make_valid(geodf.geometry.values)
    polys = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if g.geom_type in ("Polygon", "MultiPolygon"):
            polys.append(g)
        elif g.geom_type == "GeometryCollection":
            polys.extend([p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon")])
    if not polys:
        raise ValueError("国界矢量中没有可用的面要素：%s" % key)
    lat_vec = np.arange(-90, 91, 1)
    lon_vec = np.arange(0, 360, 1)
    lon2d, lat2d = np.meshgrid(lon_vec, lat_vec)
    xs = lon2d.ravel().astype(np.float64)
    ys = lat2d.ravel().astype(np.float64)
    inside = np.zeros(xs.size, dtype=bool)
    for poly in polys:
        inside |= np.asarray(shapely.contains_xy(poly, xs, ys), dtype=bool)
    region = inside.reshape(lat2d.shape)
    _REGION_MASK_CACHE[key] = region
    print("国界掩膜已栅格化：境内格点 %d / %d（%s）"
          % (region.sum(), region.size, Path(key).name))
    return region


def _load_residual(input_path, key_obs, key_pred, sentinel, bbox=None, region_mask=None):
    """读观测/预测 → 对齐维度 → 构造有效掩码 → 求 residual=obs-pred（无效点置 NaN）。

    bbox=(latS,latN,lonW,lonE) 给定时，把残差与所有空间场裁到该经纬度框
    （数据约定：纬度升序 行0=90°S，经度 0~360 列0=0°E）；None=保持全球。
    region_mask=[181,360] bool 给定时，与陆地有效掩膜取交集，只保留境内格点。

    Returns:
        (residual: float64 [.., lat, lon], mask: bool 同形, base_payload: dict 待写元数据)
    """
    with np.load(input_path, allow_pickle=False) as data:
        scheme_d = data.get("loss_region", np.asarray("")).item() == "east_china"
        obs_key = _pick_key(data.files, key_obs, OBS_KEY_ALIASES)
        pred_key = _pick_key(data.files, key_pred, PRED_KEY_ALIASES)
        obs = _read(data, obs_key, input_path).astype(np.float64)
        pred = _read(data, pred_key, input_path).astype(np.float64)
        if obs.shape != pred.shape:
            raise ValueError("观测与预测形状不一致：%s%s vs %s%s（需为已对齐数据）"
                             % (obs_key, obs.shape, pred_key, pred.shape))
        if obs.ndim < 2:
            raise ValueError("期望至少 [lat, lon]，实际 %s%s" % (pred_key, obs.shape))

        # 统一维度：最后两维为空间格点，前面所有批次/样本维展平成一个样本维
        # （Exp3Outcome 的 real/model 以 [n_batches, batch_size, lat, lon] 存储）
        if obs.ndim > 3:
            obs = obs.reshape(-1, obs.shape[-2], obs.shape[-1])
            pred = pred.reshape(-1, pred.shape[-2], pred.shape[-1])

        # 有效掩码：优先复用文件自带 observation_mask（同样展平），否则按 NaN/哨兵现算
        mask = None
        if "observation_mask" in data:
            own_mask = np.asarray(data["observation_mask"])
            if own_mask.ndim > 3:
                own_mask = own_mask.reshape(-1, own_mask.shape[-2], own_mask.shape[-1])
            if own_mask.shape != obs.shape:
                raise ValueError("observation_mask shape differs from observation")
            if not np.isfinite(own_mask).all() or not np.isin(own_mask, [0, 1]).all():
                raise ValueError("observation_mask must contain only 0/1")
            mask = own_mask.astype(bool)
        nmme_valid = None
        if "nmme_valid_mask" in data:
            nmme_valid = np.asarray(data["nmme_valid_mask"])
            if nmme_valid.ndim > 3:
                nmme_valid = nmme_valid.reshape(
                    -1, nmme_valid.shape[-2], nmme_valid.shape[-1]
                )
            if nmme_valid.shape != obs.shape:
                raise ValueError("nmme_valid_mask shape differs from observation")
            if not np.isfinite(nmme_valid).all() or not np.isin(nmme_valid, [0, 1]).all():
                raise ValueError("nmme_valid_mask must contain only 0/1")
            nmme_valid = nmme_valid.astype(bool)
        finite = np.isfinite(obs) & np.isfinite(pred)
        pred_finite = np.isfinite(pred)
        if sentinel is not None:
            finite &= obs != sentinel
            if not scheme_d:
                finite &= pred != sentinel
                pred_finite &= pred != sentinel
        mask = finite if mask is None else mask & finite
        if nmme_valid is not None:
            mask &= nmme_valid
        if region_mask is not None:
            # 叠加国界掩膜：只保留境内格点（与陆地有效点取交集），境外置为无效
            mask = mask & region_mask

        residual = obs - pred
        residual[~mask] = np.nan  # 无效点显式置 NaN，避免污染统计与下游训练

        # 保留基线预测与观测原场（无效点同样置 NaN）：
        # step5 条件训练需要 prediction/s_r 作条件通道；step6 采样评估需要观测
        pred_field = pred.astype(np.float32).copy()
        pred_field[~mask] = np.nan
        # 保留目标区外但仍在上下文 bbox 内的基线场。训练损失继续只看
        # valid_mask；开启 bbox-context-cond 时扩散模型可利用边界外信息。
        pred_context = pred.astype(np.float32).copy()
        pred_context[~pred_finite] = np.nan
        obs_field = obs.astype(np.float32).copy()
        obs_field[~mask] = np.nan

        base_payload = {
            "residual": residual.astype(np.float32),
            "prediction": pred_field,
            "prediction_context": pred_context,
            "observation": obs_field,
            "valid_mask": mask,
            "input_file": np.asarray(str(input_path)),
            "key_obs": np.asarray(obs_key),
            "key_pred": np.asarray(pred_key),
            "obs_source": np.asarray(GPCC_RAW_FILE),  # 精确记录本次使用的 1° GPCC 文件
        }
        if nmme_valid is not None:
            base_payload["nmme_valid_mask"] = nmme_valid
        for key in METADATA_KEYS:  # 原样带出样本标注，保证可追溯
            if key in data and key not in (obs_key, pred_key, "nmme"):
                base_payload[key] = data[key].copy()
        # 9 通道条件扩展：按 source_file 回读 Exp5 样本的 8 通道环流场 X，
        # 以 condition_input 并入残差文件，使 step5/step6 无需再追踪样本路径
        if ("source_file" in data and residual.ndim == 3 and residual.shape[0] == 1):
            sample_path = Path(str(np.asarray(data["source_file"]).reshape(-1)[0]))
            if sample_path.is_file():
                with np.load(sample_path, allow_pickle=False) as sample:
                    if "X" in sample.files:
                        x_cond = sample["X"].astype(np.float32)   # [8,181,360]
                        if x_cond.shape != (8, *residual.shape[-2:]):
                            raise ValueError("condition_input 形状 %s 与残差 %s 不符"
                                             % (x_cond.shape, residual.shape))
                        base_payload["condition_input"] = x_cond
        if scheme_d and "condition_input" not in base_payload:
            raise ValueError(f"{input_path}: 无法读取 D1 的 8 通道源样本")

    if bbox is not None:
        lat_s, lat_n, lon_w, lon_e = bbox
        rows = slice(int(lat_s) + 90, int(lat_n) + 90 + 1)
        cols = slice(int(lon_w) % 360, int(lon_e) % 360 + 1)
        if rows.start < 0 or rows.stop > 181 or cols.stop - cols.start <= 0:
            raise ValueError("bbox 越界或为空：%s（网格 181×360）" % (bbox,))
        residual = residual[..., rows, cols]
        mask = mask[..., rows, cols]
        for _k in ("residual", "prediction", "prediction_context", "observation",
                   "valid_mask", "nmme_valid_mask", "condition_input"):
            if _k in base_payload:
                base_payload[_k] = base_payload[_k][..., rows, cols]
        base_payload["latitude"] = np.arange(-90, 91, dtype=np.float32)[rows]
        base_payload["longitude"] = np.arange(0, 360, dtype=np.float32)[cols]
    else:
        base_payload["latitude"] = np.arange(-90, 91, dtype=np.float32)
        base_payload["longitude"] = np.arange(0, 360, dtype=np.float32)
    return residual, mask, base_payload


def residual_from_file(input_path, output_path, key_obs, key_pred, sentinel, scale,
                       overwrite=False, bbox=None, region_mask=None):
    """对单个文件计算 residual，并按固定尺度 s_r 归一化后落盘。

    兼容两种形态：
        - 样本文件：obs/pred 为 [1, 181, 360]（键 observation/prediction）
        - Outcome 批量文件：obs/pred 为 [N, 181, 360] 或 [n_batches, batch_size, 181, 360]
          （键 real/model/nmme），前面所有批次/样本维统一展平成样本维 N。

    Args:
        scale: 固定尺度 s_r（>0）；residual_norm = residual / s_r，原始 residual 一并保留

    Returns:
        dict: 残差统计摘要（含所用 residual_scale）
    """
    if output_path.exists() and not overwrite:
        raise FileExistsError("残差结果已存在：加 --overwrite 覆盖或先删除：%s" % output_path)

    scale = check_scale(scale)
    residual, mask, payload = _load_residual(input_path, key_obs, key_pred, sentinel,
                                             bbox, region_mask)

    # 归一化：除以固定尺度 s_r；无效点为 NaN，NaN/正数仍为 NaN
    payload["residual_norm"] = (residual / scale).astype(np.float32)
    payload["residual_scale"] = np.asarray(scale, dtype=np.float64)

    stats = _summarize(residual, mask)
    stats["residual_scale"] = scale
    payload["stats_json"] = np.asarray(json.dumps(stats, ensure_ascii=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb" if overwrite else "xb") as handle:  # 默认排他创建防覆盖
        np.savez_compressed(handle, **payload)

    if residual.ndim == 3:  # Outcome 批量格式：另存逐样本统计，便于按样本筛查
        per_sample = [_summarize(residual[i], mask[i]) for i in range(residual.shape[0])]
        sidecar = output_path.with_name(output_path.stem + "_per_sample_stats.json")
        if overwrite or not sidecar.exists():
            with sidecar.open("w", encoding="utf-8") as handle:
                json.dump({"count": len(per_sample), "residual_scale": scale,
                           "items": per_sample}, handle, ensure_ascii=False, indent=2)
        print("   逐样本统计已写入：%s" % sidecar.name)
    return stats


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


def fit_scale_from_inputs(inputs, key_obs, key_pred, sentinel, bbox=None, region_mask=None):
    """池化所有输入的有效残差格点，拟合固定尺度 s_r = sqrt(mean(r^2)) 与有效点数。"""
    sum_sq, count = 0.0, 0
    for one in inputs:
        residual, mask, _ = _load_residual(one, key_obs, key_pred, sentinel, bbox, region_mask)
        valid = residual[mask]
        sum_sq += float(np.sum(valid * valid))
        count += int(valid.size)
    return finalize_scale(sum_sq, count), count


def run(args):
    """执行读入 — 求差 — 确定固定尺度 s_r — 归一化 — 统计 — 写出（单文件或批量）。"""
    input_path = args.input.expanduser().resolve()
    is_batch = input_path.is_dir()
    inputs = collect_inputs(input_path)
    output_dir = args.output_dir.expanduser().resolve()

    if (args.crop_lat is None) != (args.crop_lon is None):
        raise ValueError("--crop-lat 与 --crop-lon 必须同时给定")
    with np.load(inputs[0], allow_pickle=False) as first:
        scheme_d = first.get("loss_region", np.asarray("")).item() == "east_china"
        if scheme_d:
            rows, cols = first["target_rows"], first["target_cols"]
            d_bbox = (int(rows[0]) - 90, int(rows[-1]) - 90, int(cols[0]), int(cols[-1]))
            reference = {key: first[key] for key in (
                "checkpoint_file", "checkpoint_sha256", "normalization_sha256",
                "target_rows", "target_cols", "prediction_mask",
            )}
    preset = args.region_preset or ("checkpoint" if scheme_d else "china")
    if scheme_d:
        if preset not in ("checkpoint", "east-china") or args.crop_lat is not None or args.region_shapefile is not None:
            raise ValueError("D1 使用冻结权重中的东部掩膜和固定外接框")
        for path in inputs[1:]:
            with np.load(path, allow_pickle=False) as sample:
                for key, expected in reference.items():
                    if key not in sample or not np.array_equal(sample[key], expected):
                        raise ValueError(f"{path}: {key} 与同批方案 D 预测不一致")
        if args.scale_json is None and args.scale is None and input_path.name.lower() != "train" and (
                is_batch or input_path.parent.name.lower() != "train"):
            raise ValueError("Valid/Test 必须用 --scale-json 复用 Train 的残差尺度")
    elif preset == "checkpoint":
        raise ValueError("预测文件没有方案 D 掩膜来源")
    preset_mask = preset_bbox = None
    if preset == "china" and not scheme_d:
        preset_mask, preset_bbox = recover_new_baseline_region()
    elif preset == "east-china" and not scheme_d:
        preset_mask, preset_bbox = recover_east_china_region()
    bbox = None
    if scheme_d:
        bbox = d_bbox
    elif preset_bbox is not None and args.crop_lat is None:
        bbox = preset_bbox
    elif args.crop_lat is not None:
        bbox = (args.crop_lat[0], args.crop_lat[1], args.crop_lon[0], args.crop_lon[1])
    if bbox is not None:
        print("条件上下文裁剪：lat %.0f~%.0f°N, lon %.0f~%.0f°E"
              % bbox)
    if preset_bbox is not None and not (
            bbox[0] <= preset_bbox[0] <= preset_bbox[1] <= bbox[1]
            and bbox[2] <= preset_bbox[2] <= preset_bbox[3] <= bbox[3]):
        raise ValueError("上下文 bbox 必须完整包含目标区域 %s" %
                         (preset_bbox,))
    country_mask = (_build_region_mask(args.region_shapefile)
                    if args.region_shapefile is not None else None)
    if preset in ("china", "east-china") and not scheme_d:
        region_mask = preset_mask
        if country_mask is not None:
            print("提示：区域预设使用项目固定掩膜；"
                  "--region-shapefile 仅完成可读性检查，不会改变目标掩膜")
        label = ("全国 ChinaGrid 35×61" if preset == "china"
                 else "中国东部 18~55°N、110~137°E（38×28，含边界）")
        print("目标区域：%s；有效格点 %d" % (label, int(region_mask.sum())))
    else:
        region_mask = country_mask

    # ==== 固定尺度 s_r：显值 > 载入文件 > 由输入(训练集)有效残差拟合 ====
    fitted = False
    if args.scale is not None:
        if args.scale <= 0:
            raise ValueError("尺度 s_r 必须为正数：%s" % args.scale)
        scale, scale_src, count = float(args.scale), "命令行 --scale 指定", None
    elif args.scale_json is not None:
        json_path = args.scale_json.expanduser().resolve()
        scale, scale_src, count = load_scale(json_path), "载入 %s" % json_path, None
    else:
        scale, count = fit_scale_from_inputs(inputs, args.key_obs, args.key_pred,
                                             args.sentinel, bbox, region_mask)
        scale_src = "由输入残差拟合(有效格点均方根)"
        fitted = True
    scale = check_scale(scale)
    print("固定尺度 s_r = %.6f（%s）；归一化残差 residual_norm = residual / s_r"
          % (scale, scale_src))

    if is_batch:
        output_dir.mkdir(parents=True, exist_ok=True)

    all_stats = []
    for i, one in enumerate(inputs):
        if not is_batch and args.output is not None:
            out = args.output.expanduser().resolve()
        else:
            out = output_dir / one.name
        stats = residual_from_file(one, out, args.key_obs, args.key_pred, args.sentinel,
                                   scale, args.overwrite, bbox, region_mask)
        all_stats.append({one.name: stats})
        rmse = stats["rmse"] if stats["rmse"] is not None else float("nan")
        mean_signed = stats["mean_signed"] if stats["mean_signed"] is not None else float("nan")
        mean_abs = stats["mean_absolute"] if stats["mean_absolute"] is not None else float("nan")
        print("[%d/%d] %s -> %s" % (i + 1, len(inputs), one.name, out.name))
        print("   有效/总：%d/%d | RMSE：%.4f | 有符号均值：%.4f | 平均绝对：%.4f"
              % (stats["valid_points"], stats["total_points"], rmse, mean_signed, mean_abs))

    if is_batch:
        summary_path = output_dir / "residual_summary.json"
        if summary_path.exists() and not args.overwrite:  # 汇总默认不覆盖
            raise FileExistsError("汇总文件已存在：%s（加 --overwrite 或更换输出目录）" % summary_path)
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump({"count": len(inputs), "items": all_stats}, handle,
                      ensure_ascii=False, indent=2)
        print("批量残差完成，共 %d 个样本；汇总：%s" % (len(inputs), summary_path))

    # 拟合得到的固定尺度写入 JSON，供 valid/test 用同一 s_r 归一化与后续反归一化
    if fitted and args.save_scale:
        scale_dir = (args.output.expanduser().resolve().parent
                     if (not is_batch and args.output is not None) else output_dir)
        scale_path = (args.scale_out.expanduser().resolve()
                      if args.scale_out else scale_dir / "residual_scale.json")
        if scale_path.exists() and not args.overwrite:
            check_scale(load_scale(scale_path), scale, str(scale_path))
            print("尺度文件已存在且一致：%s" % scale_path)
        else:
            save_scale(scale_path, scale, count, input_path, overwrite=args.overwrite)
            print("已保存固定尺度 s_r：%s" % scale_path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_PREDICTION_NPZ),
                        help="预测 .npz（默认 Exp3Outcome.npz），或包含多个预测 .npz 的目录")
    parser.add_argument("--output", type=Path,
                        help="单文件模式的残差输出 .npz（目录模式忽略）")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(DEFAULT_RESIDUAL_DIR),
                        help="残差输出目录（批量、或单文件未指定 --output 时使用）")
    parser.add_argument("--key-obs", default="observation",
                        help="观测键名（默认 observation，缺失时自动回退 real）")
    parser.add_argument("--key-pred", default="prediction",
                        help="预测键名（默认 prediction，缺失时自动回退 model，再回退 nmme）")
    parser.add_argument("--sentinel", type=float, default=-99999.0,
                        help="缺测哨兵值（默认 -99999.0）；无自带 mask 时据此判缺测")
    parser.add_argument("--scale", type=float, default=None,
                        help="固定尺度 s_r 显式值；给定则直接用它归一化（valid/test 复用训练尺度时用）")
    parser.add_argument("--scale-json", type=Path, default=None,
                        help="从 JSON 读取已拟合的固定尺度 s_r（键 residual_scale），优先级低于 --scale")
    parser.add_argument("--save-scale", action=argparse.BooleanOptionalAction, default=True,
                        help="当 s_r 由输入拟合时写出 residual_scale.json 以便复用（--no-save-scale 关闭）")
    parser.add_argument("--scale-out", type=Path, default=None,
                        help="--save-scale 的输出路径，默认 输出目录/residual_scale.json")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False,
                        help="原地覆盖已存在的残差/统计/尺度输出以重新生成（默认禁止覆盖）")
    parser.add_argument("--crop-lat", type=float, nargs=2, default=None,
                        metavar=("LAT_S", "LAT_N"),
                        help="裁剪纬度范围(°N，如 20 45)；须与 --crop-lon 同时给；缺省=不裁剪(全球)")
    parser.add_argument("--crop-lon", type=float, nargs=2, default=None,
                        metavar=("LON_W", "LON_E"),
                        help="裁剪经度范围(°E，0~360，如 100 150)；须与 --crop-lat 同时给")
    parser.add_argument("--region-preset", choices=("checkpoint", "china", "east-china", "none"),
                        default=None,
                        help="方案 D 默认复用导出的权重掩膜；旧预测默认全国；"
                             "east-china=18~55°N、110~137°E 的 38×28 网格")
    parser.add_argument("--region-shapefile", type=Path, default=None,
                        help="自定义国界矢量(.geojson/.shp)，供 region-preset=none 使用；"
                             "east-china 使用固定经纬度框，此参数只检查文件可读性")
    args = parser.parse_args()
    if args.output is not None and args.output.suffix.lower() != ".npz":
        parser.error("--output 必须以 .npz 结尾")
    run(args)


if __name__ == "__main__":
    from MODEL.model.console import prepare_console
    prepare_console()
    main()

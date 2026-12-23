#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查 Step6 扩散采样结果中的 0 截断（clip_nonnegative）对偏差与标定指标的影响。

用途
----
对照三套结果，判断 "32 通道偏差更小、覆盖率更接近 90%" 是模型本身的技巧，
还是 α_spread 放大 + max(x,0) 截断造成的机械抬升：

    1) baseline  冻结 ResUNet 基线（同模型同月每个输入成员 prediction 的集合平均）
    2) unclipped 扩散重建但 不做非负截断
    3) clipped   扩散重建 + max(x, 0)（当前 Step6 实际做法）

对每个来源模式分别输出：RMSE、MAE、偏差、CRPS、公平 CRPS、RMS 离散度、
SSR（离散度/技巧比）、90% 区间覆盖率，以及截断统计（负值成员占比、
含负成员的格点占比、截断带来的集合均值抬升量）。

重建公式与 model_4/step6sample.reconstruct_members 一致：
    members = prediction + s_r * [ α_mean·mean_K(r0) + α_spread·(r0 − mean_K(r0)) ]
    clipped = max(members, 0)

α 系数默认读取 NPZ 中保存的 residual_weight / alpha_spread（逐文件校验唯一），
也可用 --alpha-mean / --alpha-spread 强制覆盖后重算。

用法（在服务器上，任意目录均可执行，仅依赖 numpy）
--------------------------------------------------
    python check_clip_bias.py \
        --sampled /mnt/training/xiesj/master/baseline/MODEL/model_4/DataSetForDL1207/run_20261214_154850_684456/K32/<sha>/Test \
        --output  /mnt/training/xiesj/master/tmp/clip_bias_check

    # 强制指定 α（例如与 64 通道对齐做对照）：
    python check_clip_bias.py --sampled ... --output ... --alpha-mean 0.0 --alpha-spread 1.84

输出
----
    <output>/clip_bias_by_source.csv   每个模型 × 三套口径的指标
    <output>/clip_bias_summary.json    α 值、截断统计、一致性校验
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


POLICIES = ("baseline", "unclipped", "clipped")
KNOWN_SOURCES = ("CanCM4i", "CanSIPS-IC3", "CanSIPSv2", "GEM-NEMO")
WANTED_KEYS = (
    "r0_samples", "prediction", "observation", "valid_mask", "residual_scale",
    "residual_weight", "alpha_spread", "corrected_members",
    "model", "member", "target_year", "target_month",
    "input_file", "source_file",
)


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def to_text(value) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        return to_text(value.reshape(-1)[0])
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def text_at(data, key, index, total):
    if key not in data.files:
        return ""
    array = data[key]
    if array.ndim == 0:
        return to_text(array)
    flat = array.reshape(-1)
    if flat.size == total:
        return to_text(flat[index])
    if flat.size == 1:
        return to_text(flat[0])
    if flat.size > index:
        return to_text(flat[index])
    return ""


# 与 evaluate_nmme_dispersion.py 一致的 1207 数据划分与样本编号规则：
# 每个目标月 180 个文件，按 CanCM4i(30) → CanSIPS-IC3(60) → CanSIPSv2(60) → GEM-NEMO(30)
# 连续编号；同来源内按“成员 × 3 个月”排列（within_model = (member-1)*3 + month_idx）。
SPLIT_YEARS = {
    "Train": (1982, 1983, 1984, 1985, 1990, 1991, 1992, 1993, 1994, 1995,
              2000, 2001, 2002, 2003, 2004, 2005, 2010, 2011, 2012, 2013, 2014),
    "Valid": (1986, 1987, 1996, 1997, 2006, 2007, 2015, 2016),
    "Test": (1988, 1989, 1998, 1999, 2008, 2009, 2017, 2018),
}
MODEL_BLOCKS = ((0, 30, "CanCM4i"), (30, 90, "CanSIPS-IC3"),
                (90, 150, "CanSIPSv2"), (150, 180, "GEM-NEMO"))
TARGET_MONTHS = (6, 7, 8)
INVALID_TOKENS = {"", "unknown", "none", "nan", "null", "-1", "-99999", "<na>"}


def infer_source(text: str) -> str | None:
    """从任意字符串里识别来源模式名；识别不了返回 None。"""
    low = text.lower()
    if low.strip() in INVALID_TOKENS:
        return None
    for name in KNOWN_SOURCES:
        if name.lower() in low:
            return name
    compact = low.replace("_", "-").replace(" ", "-").replace(".", "-")
    squashed = compact.replace("-", "")
    for name in KNOWN_SOURCES:
        if name.lower().replace("-", "") in squashed:
            return name
    return None


def legacy_metadata(stem: str, split: str) -> dict | None:
    """按 1207 数据集的样本编号顺序还原 model/member/target_year/target_month。"""
    import re
    match = re.fullmatch(r"(?:prediction_)?sample_(\d+)", stem)
    if match is None or split not in SPLIT_YEARS:
        return None
    number = int(match.group(1))
    year_index, within_year = divmod(number, 180)
    if year_index >= len(SPLIT_YEARS[split]):
        return None
    for start, end, model in MODEL_BLOCKS:
        if start <= within_year < end:
            within_model = within_year - start
            return {"model": model, "member": within_model // 3 + 1,
                    "target_year": SPLIT_YEARS[split][year_index],
                    "target_month": TARGET_MONTHS[within_model % 3]}
    return None


def load_meta_csv(path: Path) -> dict:
    """读取 DataSetForDL1207/sample_meta.csv（若存在），键为相对路径与文件名。"""
    if not path.is_file():
        return {}
    table = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name = str(row.get("filename", "")).replace("\\", "/").strip()
                if not name:
                    continue
                table[name] = row
                table.setdefault(Path(name).name, row)
    except OSError:
        return {}
    return table


def resolve_file_metadata(path: Path, data, meta_table: dict) -> dict:
    """确定一个采样文件的 model / target_year / target_month / member。

    优先级：NPZ 内嵌元数据 → input_file 对应 sample_meta.csv 行 → input_file 的
    legacy 编号规则 → 样本文件名本身的 legacy 编号规则。
    """
    meta = {}
    for key in ("model", "target_year", "target_month", "member"):
        value = text_at(data, key, 0, 1)
        if value.strip().lower() not in INVALID_TOKENS:
            meta[key] = value.strip()
    input_file = text_at(data, "input_file", 0, 1).replace("\\", "/")
    split = ""
    if input_file:
        parts = Path(input_file).parts
        for part in ("Test", "Valid", "Train"):
            if part in parts:
                split = part
                break
    # ① sample_meta.csv
    if meta_table and input_file:
        base = Path(input_file).name
        row = meta_table.get(base)
        if row:
            for key in ("model", "target_year", "target_month", "member"):
                if key not in meta and row.get(key) not in (None, ""):
                    meta[key] = str(row[key]).strip()
    # ② legacy 编号（input_file 或本文件名）
    need = [k for k in ("model", "target_year", "target_month") if k not in meta]
    if need:
        candidates = []
        if input_file:
            candidates.append(Path(input_file).stem)
        candidates.append(path.stem)
        for stem in candidates:
            legacy = legacy_metadata(stem, split)
            if legacy:
                for key in need:
                    meta.setdefault(key, legacy[key])
                break
    source = infer_source(str(meta.get("model", "")))
    if source is None:
        raise ValueError(
            f"{path.name}: 无法确定来源模式（model={meta.get('model', '')!r}, "
            f"input_file={input_file!r}）。请检查 NPZ 元数据，或确认采样目录来自 1207 数据集")
    try:
        year = int(float(meta["target_year"]))
        month = int(float(meta["target_month"]))
    except (KeyError, ValueError) as error:
        raise ValueError(
            f"{path.name}: 无法确定 target_year/target_month（input_file={input_file!r}）") from error
    if not (1 <= month <= 12):
        raise ValueError(f"{path.name}: 非法月份 {month}")
    return {"source": source, "target_year": year, "target_month": month,
            "member": meta.get("member", ""), "split": split}


def as_sample(array, index, total, name):
    array = np.asarray(array)
    if array.ndim == 2:
        if total != 1:
            raise ValueError(f"{name}: 2D 字段但文件内含 {total} 个样本")
        return array
    if array.ndim == 3:
        return array[index]
    raise ValueError(f"{name}: 需要 [H,W] 或 [N,H,W]，实际 {array.shape}")


def scalar_at(array, index, total):
    flat = np.asarray(array).reshape(-1)
    if flat.size == 1:
        return float(flat[0])
    if flat.size == total:
        return float(flat[index])
    return float(flat[index])


def crps_components(members, observation):
    """标准经验 CRPS 与有限成员修正的 fair CRPS（与 compare_nmme_diffusion_crps 一致）。"""
    values = np.sort(members, axis=0)
    count = values.shape[0]
    term1 = np.mean(np.abs(values - observation[None]), axis=0)
    coeff = (2.0 * np.arange(1, count + 1) - count - 1.0)[:, None]
    pair_sum = np.sum(coeff * values, axis=0)
    standard = term1 - pair_sum / (count * count)
    fair = term1 - pair_sum / (count * (count - 1))
    return float(np.mean(standard)), float(np.mean(fair))


# --------------------------------------------------------------------------- #
# 第一遍：建立 (来源, 年, 月) -> [(文件, 样本序号)] 索引
# --------------------------------------------------------------------------- #
def scan_index(sampled_dir: Path):
    files = sorted(sampled_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"{sampled_dir} 下没有 .npz 文件")
    # 若 input_file 指向 DataSetForDL1207/Test/sample_XXXX.npz，尝试读取其 sample_meta.csv
    meta_tables = {}
    groups = defaultdict(list)
    member_seen = defaultdict(list)
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            input_file = text_at(data, "input_file", 0, 1).replace("\\", "/")
            dataset_root = Path(input_file).parent.parent if input_file else None
            if dataset_root is not None and dataset_root not in meta_tables:
                meta_tables[dataset_root] = load_meta_csv(dataset_root / "sample_meta.csv")
            meta_table = meta_tables.get(dataset_root, {}) if dataset_root is not None else {}
            meta = resolve_file_metadata(path, data, meta_table)
            total = 1
            if "target_year" in data.files:
                year_array = data["target_year"]
                total = max(total, int(year_array.reshape(-1).size))
        for index in range(total):
            groups[(meta["source"], meta["target_year"], meta["target_month"])].append((path, index))
            if index == 0:
                member_seen[(meta["source"], meta["target_year"], meta["target_month"])].append(
                    str(meta["member"]) or path.stem)

    # 打印分组自检，便于发现元数据缺失或重复成员
    print(f"  来源 × 目标月 分组数：{len(groups)}")
    for key in sorted(groups):
        n_members = len(groups[key])
        labels = member_seen.get(key, [])
        duplicates = len(labels) - len(set(labels))
        note = f"  [警告: 有 {duplicates} 个重复成员编号]" if duplicates else ""
        print(f"    {key[0]:<13} {key[1]}-{key[2]:02d}  输入文件 {n_members:>3} 个{note}")
    return groups, len(files)


# --------------------------------------------------------------------------- #
# 第二遍：逐月逐来源重建并汇总
# --------------------------------------------------------------------------- #
class Accumulator:
    """按来源累计各项指标（RMSE/MAE/偏差按格点池化；CRPS/覆盖率按月等权）。"""

    def __init__(self):
        self.months = 0
        self.points = 0
        self.sse = 0.0
        self.sae = 0.0
        self.bias_sum = 0.0
        self.var_sum = 0.0
        self.crps_sum = 0.0
        self.fair_sum = 0.0
        self.coverage_sum = 0.0
        # 截断统计（只对扩散口径累计）
        self.member_entries = 0
        self.negative_entries = 0
        self.pixel_entries = 0
        self.any_negative_pixels = 0
        self.lift_sum = 0.0

    def add_point_metrics(self, ensemble_mean, truth):
        self.points += truth.size
        diff = ensemble_mean - truth
        self.sse += float(np.square(diff).sum())
        self.sae += float(np.abs(diff).sum())
        self.bias_sum += float(diff.sum())

    def add_clip_stats(self, raw):
        # raw: [members, points]，尚未截断
        self.member_entries += int(raw.size)
        self.negative_entries += int((raw < 0).sum())
        self.pixel_entries += int(raw.shape[1])
        self.any_negative_pixels += int((raw.min(axis=0) < 0).sum())
        self.lift_sum += float((np.maximum(raw, 0.0).mean(axis=0) - raw.mean(axis=0)).sum())

    def add_distribution(self, members, truth):
        self.var_sum += float(np.var(members, axis=0, ddof=1).sum())
        crps, fair = crps_components(members, truth)
        self.crps_sum += crps
        self.fair_sum += fair
        q05, q95 = np.percentile(members, (5, 95), axis=0)
        self.coverage_sum += float(np.mean((truth >= q05) & (truth <= q95)))
        self.months += 1

    def result(self):
        if self.points == 0:
            return {}
        rmse = float(np.sqrt(self.sse / self.points))
        rms_spread = float(np.sqrt(self.var_sum / self.points)) if self.months else float("nan")
        return {
            "months": self.months,
            "points": self.points,
            "rmse": rmse,
            "mae": float(self.sae / self.points),
            "bias": float(self.bias_sum / self.points),
            "crps": float(self.crps_sum / self.months) if self.months else float("nan"),
            "fair_crps": float(self.fair_sum / self.months) if self.months else float("nan"),
            "rms_spread": rms_spread,
            "ssr": float(rms_spread / rmse) if rmse > 0 else float("nan"),
            "coverage90": float(self.coverage_sum / self.months) if self.months else float("nan"),
            "clip_member_fraction": (self.negative_entries / self.member_entries
                                     if self.member_entries else float("nan")),
            "clip_pixel_fraction": (self.any_negative_pixels / self.pixel_entries
                                    if self.pixel_entries else float("nan")),
            "clip_mean_lift": (self.lift_sum / self.pixel_entries
                               if self.pixel_entries else float("nan")),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sampled", type=Path, required=True,
                        help="Step6 采样输出目录（Test 或 Valid 的 *.npz 所在目录）")
    parser.add_argument("--output", type=Path, required=True, help="输出目录")
    parser.add_argument("--alpha-mean", type=float, default=None,
                        help="覆盖 residual_weight；缺省读取 NPZ 内保存值")
    parser.add_argument("--alpha-spread", type=float, default=None,
                        help="覆盖 alpha_spread；缺省读取 NPZ 内保存值")
    args = parser.parse_args()

    sampled = args.sampled.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    groups, n_files = scan_index(sampled)
    print(f"扫描 {sampled}")
    print(f"  文件 {n_files} 个，分组 {len(groups)} 个（来源 × 目标月）")

    acc = {source: {policy: Accumulator() for policy in POLICIES}
           for source in (*KNOWN_SOURCES, "ALL")}
    stored_weights = set()
    stored_spreads = set()
    verify_max = 0.0
    verify_count = 0

    for (source, year, month), items in sorted(groups.items()):
        records = []
        for path, index in items:
            with np.load(path, allow_pickle=False) as data:
                total = 1
                if "target_year" in data.files:
                    ya = data["target_year"]
                    total = int(ya.reshape(-1).size) if ya.ndim else 1
                r0 = np.asarray(data["r0_samples"])
                if r0.ndim == 3:
                    r0 = r0[index]
                elif r0.ndim == 4:
                    r0 = r0[index]
                pred = as_sample(data["prediction"], index, total, "prediction")
                obs = as_sample(data["observation"], index, total, "observation")
                mask = as_sample(data["valid_mask"], index, total, "valid_mask").astype(bool)
                scale = scalar_at(data["residual_scale"], index, total)
                if "residual_weight" in data.files:
                    stored_weights.add(round(scalar_at(data["residual_weight"], index, total), 8))
                if "alpha_spread" in data.files:
                    stored_spreads.add(round(scalar_at(data["alpha_spread"], index, total), 8))
                saved_members = None
                if "corrected_members" in data.files:
                    saved_members = np.asarray(data["corrected_members"])
                    if saved_members.ndim == 4:
                        saved_members = saved_members[index]
                weight_value = (scalar_at(data["residual_weight"], index, total)
                                if "residual_weight" in data.files else None)
                spread_value = (scalar_at(data["alpha_spread"], index, total)
                                if "alpha_spread" in data.files else None)
            records.append(dict(r0=r0, pred=np.asarray(pred), obs=np.asarray(obs),
                                mask=mask, scale=scale, saved=saved_members,
                                weight=weight_value, spread=spread_value))

        # 同月同来源所有成员共用的有效格点（与 fit_alpha_spread 的口径一致）
        obs0 = records[0]["obs"]
        common = np.ones(obs0.shape, dtype=bool)
        for rec in records:
            good = (rec["mask"] & np.isfinite(rec["obs"]) & np.isfinite(rec["pred"]))
            good &= np.all(np.isfinite(rec["r0"]), axis=0)
            common &= good
        if not common.any():
            continue
        truth = np.asarray(obs0, dtype=np.float64)[common]

        # 当前月使用的 α 值（来自 NPZ；若命令行覆盖则用命令行）
        weight = args.alpha_mean if args.alpha_mean is not None else records[0]["weight"]
        spread = args.alpha_spread if args.alpha_spread is not None else records[0]["spread"]
        if weight is None or spread is None:
            raise ValueError(
                f"{source} {year}-{month:02d}: NPZ 缺少 residual_weight/alpha_spread，"
                "请用 --alpha-mean / --alpha-spread 显式指定")
        # 同月内各文件的 α 必须一致，否则无法合并成完整集合
        for rec in records[1:]:
            if rec["weight"] is not None and not np.isclose(rec["weight"], weight, atol=1e-8):
                raise ValueError(f"{source} {year}-{month:02d}: residual_weight 不一致")
            if rec["spread"] is not None and not np.isclose(rec["spread"], spread, atol=1e-8):
                raise ValueError(f"{source} {year}-{month:02d}: alpha_spread 不一致")

        raw_groups, clip_groups, pred_list, saved_list = [], [], [], []
        for rec in records:
            r0 = np.asarray(rec["r0"], dtype=np.float64)[:, common]      # [K, P]
            residual_mean = np.mean(r0, axis=0, keepdims=True)
            weighted = weight * residual_mean + spread * (r0 - residual_mean)
            raw = rec["pred"][common].astype(np.float64)[None, :] + rec["scale"] * weighted
            raw_groups.append(raw)
            clip_groups.append(np.maximum(raw, 0.0))
            pred_list.append(rec["pred"][common].astype(np.float64))
            if rec["saved"] is not None:
                saved_list.append(np.asarray(rec["saved"], dtype=np.float64)[:, common])

        raw_all = np.concatenate(raw_groups, axis=0)        # [M, P]
        clip_all = np.concatenate(clip_groups, axis=0)
        base_mean = np.mean(np.stack(pred_list, axis=0), axis=0)  # 各输入成员基线预测的平均

        # 一致性校验：重建的 clipped 与保存的 corrected_members 是否一致
        if saved_list:
            saved_all = np.concatenate(saved_list, axis=0)
            if saved_all.shape == clip_all.shape:
                verify_max = max(verify_max, float(np.max(np.abs(saved_all - clip_all))))
                verify_count += 1

        # 基线
        for target in (acc[source]["baseline"], acc["ALL"]["baseline"]):
            target.add_point_metrics(base_mean, truth)

        # 未截断
        for target in (acc[source]["unclipped"], acc["ALL"]["unclipped"]):
            target.add_point_metrics(raw_all.mean(axis=0), truth)
            target.add_distribution(raw_all, truth)

        # 截断
        for target in (acc[source]["clipped"], acc["ALL"]["clipped"]):
            target.add_point_metrics(clip_all.mean(axis=0), truth)
            target.add_distribution(clip_all, truth)
            target.add_clip_stats(raw_all)

    # 写表
    rows = []
    for source in (*KNOWN_SOURCES, "ALL"):
        for policy in POLICIES:
            res = acc[source][policy].result()
            if not res:
                continue
            row = {"source": source, "policy": policy}
            row.update(res)
            rows.append(row)

    fields = ["source", "policy", "months", "points", "rmse", "mae", "bias",
              "crps", "fair_crps", "rms_spread", "ssr", "coverage90",
              "clip_member_fraction", "clip_pixel_fraction", "clip_mean_lift"]
    with (output / "clip_bias_by_source.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = {
        "sampled": str(sampled),
        "n_files": n_files,
        "n_groups": len(groups),
        "alpha_mean_used": weight,
        "alpha_spread_used": spread,
        "stored_residual_weight_values": sorted(stored_weights),
        "stored_alpha_spread_values": sorted(stored_spreads),
        "reconstruction_checked_months": verify_count,
        "reconstruction_max_abs_diff_vs_saved_corrected_members": verify_max,
        "rows": rows,
    }
    with (output / "clip_bias_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    # 控制台摘要
    print(f"α_mean（重建用）= {weight}   α_spread（重建用）= {spread}")
    print(f"NPZ 内保存的 residual_weight 取值集合：{sorted(stored_weights)}")
    print(f"NPZ 内保存的 alpha_spread 取值集合：{sorted(stored_spreads)}")
    if verify_count:
        print(f"与保存的 corrected_members 比对：{verify_count} 个月，最大绝对差 = {verify_max:.3e}")
    print()
    header = (f"{'来源':<12}{'口径':<10}{'RMSE':>8}{'MAE':>8}{'偏差':>9}"
              f"{'CRPS':>8}{'SSR':>7}{'覆盖90':>8}{'截断成员比':>10}{'均值抬升':>9}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['source']:<12}{row['policy']:<10}"
              f"{row['rmse']:>8.3f}{row['mae']:>8.3f}{row['bias']:>9.3f}"
              f"{row['crps']:>8.3f}{row['ssr']:>7.3f}{row['coverage90']*100:>7.2f}%"
              f"{row['clip_member_fraction']*100:>9.2f}%{row['clip_mean_lift']:>9.3f}")
    print()
    print(f"已写出：{output / 'clip_bias_by_source.csv'}")
    print(f"已写出：{output / 'clip_bias_summary.json'}")


if __name__ == "__main__":
    main()
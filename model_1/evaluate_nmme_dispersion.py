#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐个模式评估 model_1 原始 NMME 集合的离散度与概率技巧。

本脚本直接读取 ``DataSetForDL1207/{Train,Valid,Test}`` 中的样本。每个样本
的 ``X[0]`` 是一个原始 NMME 降水成员，``Y`` 是对应 GPCC 观测。脚本按
``(model, target_year, target_month)`` 汇集同一模式、同一时次的全部成员，再
分别计算四个来源模式的集合指标，避免把不同模式混成一个集合。

输出：
  * ``summary.json``：各模式的池化指标和数据来源；
  * ``by_model_case.csv``：逐模式、逐目标年/月指标；
  * ``by_model.csv``：各 NMME 来源模式的汇总指标；
  * ``nmme_model_diagnostics.png``：逐模式 CRPS、spread/RMSE 和覆盖率诊断图。

优先读取样本内或数据集根目录 ``sample_meta.csv`` 的元数据。旧版数据没有
元数据时，按本项目固定的 180 样本/年顺序回溯年月、模式和成员编号。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


SPLIT_YEARS = {
    "Train": (1982, 1983, 1984, 1985, 1990, 1991, 1992, 1993, 1994, 1995,
              2000, 2001, 2002, 2003, 2004, 2005, 2010, 2011, 2012, 2013, 2014),
    "Valid": (1986, 1987, 1996, 1997, 2006, 2007, 2015, 2016),
    "Test": (1988, 1989, 1998, 1999, 2008, 2009, 2017, 2018),
}
MODEL_BLOCKS = (
    (0, 30, "CanCM4i"),
    (30, 90, "CanSIPS-IC3"),
    (90, 150, "CanSIPSv2"),
    (150, 180, "GEM-NEMO"),
)
TARGET_MONTHS = (6, 7, 8)
GLOBAL_SHAPE = (181, 360)
BUNDLED_CJK_FONT = Path(__file__).resolve().parents[1] / "fonts" / "NotoSansCJKsc-Regular.otf"


@dataclass(frozen=True)
class Record:
    case: tuple[int, int]
    model: str
    member: str
    forecast: np.ndarray
    observation: np.ndarray
    valid_mask: np.ndarray
    source: str


def _python_scalar(value):
    values = np.asarray(value).reshape(-1)
    if values.size != 1:
        return None
    result = values[0]
    if isinstance(result, bytes):
        return result.decode("utf-8", errors="replace")
    return result.item() if hasattr(result, "item") else result


def _integer(value):
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def load_metadata_table(dataset_root: Path) -> tuple[dict[str, dict[str, str]], Path | None]:
    csv_path = dataset_root / "sample_meta.csv"
    if not csv_path.is_file():
        return {}, None
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = {
            str(row.get("filename", "")).replace("\\", "/"): row
            for row in csv.DictReader(handle)
        }
    return rows, csv_path.resolve()


def legacy_metadata(path: Path, split: str) -> dict[str, object]:
    match = re.fullmatch(r"sample_(\d+)", path.stem)
    if match is None or split not in SPLIT_YEARS:
        return {}
    number = int(match.group(1))
    year_index, within_year = divmod(number, 180)
    years = SPLIT_YEARS[split]
    if year_index >= len(years):
        return {}
    for start, end, model in MODEL_BLOCKS:
        if start <= within_year < end:
            within_model = within_year - start
            return {
                "split": split,
                "target_year": years[year_index],
                "target_month": TARGET_MONTHS[within_model % 3],
                "model": model,
                "member": within_model // 3 + 1,
                "metadata_source": "legacy_sample_order",
            }
    return {}


def resolve_metadata(path: Path, data, dataset_root: Path,
                     table: dict[str, dict[str, str]]) -> dict[str, object]:
    split = path.parent.name.title()
    metadata = legacy_metadata(path, split)
    relative = path.resolve().relative_to(dataset_root.resolve()).as_posix()
    row = table.get(relative, {})
    if row:
        metadata.update({key: value for key, value in row.items() if value not in (None, "")})
        metadata["metadata_source"] = "sample_meta.csv"
    for key in ("split", "target_year", "target_month", "model", "member"):
        if key in data.files:
            value = _python_scalar(data[key])
            if value is not None:
                metadata[key] = value
                metadata["metadata_source"] = "embedded_npz"
    year = _integer(metadata.get("target_year"))
    month = _integer(metadata.get("target_month"))
    if year is None or month not in range(1, 13):
        raise ValueError(
            f"{path}: 无法确定 target_year/target_month；请提供 sample_meta.csv 或样本元数据"
        )
    metadata["target_year"] = year
    metadata["target_month"] = month
    metadata["model"] = str(metadata.get("model") or "unknown")
    metadata["member"] = str(metadata.get("member") or path.stem)
    return metadata


def align_nmme_to_observation(raw: np.ndarray, observation: np.ndarray, data,
                              target_lat_min: int | None = None,
                              target_lon_min: int | None = None,
                              *, crop_provenance: dict | None = None) -> np.ndarray:
    if raw.shape == observation.shape:
        return raw.astype(np.float64, copy=False)
    if raw.shape != GLOBAL_SHAPE:
        raise ValueError(
            f"X[0] 空间尺寸为 {raw.shape}，与 Y={observation.shape} 不一致且不是 {GLOBAL_SHAPE}"
        )
    if "target_rows" in data.files and "target_cols" in data.files:
        rows = np.asarray(data["target_rows"], dtype=np.int64).reshape(-1)
        cols = np.asarray(data["target_cols"], dtype=np.int64).reshape(-1)
    elif target_lat_min is not None and target_lon_min is not None:
        rows = np.arange(target_lat_min + 90,
                         target_lat_min + 90 + observation.shape[0], dtype=np.int64)
        cols = np.arange(target_lon_min % 360,
                         target_lon_min % 360 + observation.shape[1], dtype=np.int64)
        source = "explicit_origin"
    elif target_lat_min is None and target_lon_min is None:
        from MODEL.model.regions import recover_new_baseline_region

        _, bbox = recover_new_baseline_region()
        south, north, west, east = map(int, bbox)
        rows = np.arange(south + 90, north + 91, dtype=np.int64)
        cols = np.arange(west, east + 1, dtype=np.int64)
        source = "ChinaGrid"
    else:
        raise ValueError("请同时提供 --target-lat-min 和 --target-lon-min")
    if (len(rows), len(cols)) != observation.shape:
        raise ValueError(
            f"目标索引 {(len(rows), len(cols))} 与 Y={observation.shape} 不一致"
        )
    if rows.min() < 0 or rows.max() >= raw.shape[0] or cols.min() < 0 or cols.max() >= raw.shape[1]:
        raise ValueError("NMME 裁剪索引越界")
    if crop_provenance is not None and not ("target_rows" in data.files and "target_cols" in data.files):
        crop_provenance.update(source=source,
                               latitude_min=int(rows[0]) - 90, latitude_max=int(rows[-1]) - 90,
                               longitude_min=int(cols[0]), longitude_max=int(cols[-1]))
    return raw[np.ix_(rows, cols)].astype(np.float64, copy=False)


def read_records(dataset: Path, sentinel: float, target_lat_min: int | None = None,
                 target_lon_min: int | None = None) -> tuple[list[Record], dict[str, object]]:
    dataset = dataset.expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{dataset}")
    files = sorted(dataset.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"{dataset} 中没有 NPZ 样本")
    dataset_root = dataset.parent if dataset.name.title() in SPLIT_YEARS else dataset
    table, metadata_path = load_metadata_table(dataset_root)
    records = []
    metadata_sources: set[str] = set()
    crop_provenance: dict = {}
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            if "X" not in data.files or "Y" not in data.files:
                raise KeyError(f"{path.name} 缺少 X 或 Y")
            x = np.asarray(data["X"])
            observation = np.asarray(data["Y"], dtype=np.float64)
            if x.ndim != 3 or x.shape[0] < 1 or observation.ndim != 2:
                raise ValueError(f"{path.name}: 期望 X=[C,H,W]、Y=[H,W]，实际 {x.shape}、{observation.shape}")
            forecast = align_nmme_to_observation(
                np.asarray(x[0], dtype=np.float64), observation, data,
                target_lat_min, target_lon_min, crop_provenance=crop_provenance,
            )
            metadata = resolve_metadata(path, data, dataset_root, table)
        valid = np.isfinite(observation) & (observation != sentinel) & np.isfinite(forecast)
        if not valid.any():
            continue
        metadata_sources.add(str(metadata.get("metadata_source", "unknown")))
        records.append(Record(
            case=(int(metadata["target_year"]), int(metadata["target_month"])),
            model=str(metadata["model"]), member=str(metadata["member"]),
            forecast=forecast, observation=observation, valid_mask=valid,
            source=str(path),
        ))
    if not records:
        raise RuntimeError("没有含共同有效 NMME/GPCC 格点的样本")
    provenance = {
        "dataset_directory": str(dataset),
        "dataset_root": str(dataset_root.resolve()),
        "sample_meta_csv": str(metadata_path) if metadata_path else None,
        "metadata_sources": sorted(metadata_sources),
        "sample_files_seen": len(files),
        "sample_records_used": len(records),
        "first_sample": str(files[0].resolve()),
        "last_sample": str(files[-1].resolve()),
        "nmme_precipitation_channel": 0,
        "target_crop_fallback": {
            "used": bool(crop_provenance),
            **crop_provenance,
            "used_only_when_X_is_global_and_target_rows_cols_are_absent": True,
        },
    }
    return records, provenance


def crps_fields(members: np.ndarray, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = members.shape[0]
    if count < 2:
        raise ValueError("CRPS/fair CRPS 至少需要两个集合成员")
    ordered = np.sort(members, axis=0)
    term1 = np.mean(np.abs(ordered - observation[None]), axis=0)
    coefficients = (2.0 * np.arange(1, count + 1) - count - 1.0)[:, None]
    pair_sum = np.sum(coefficients * ordered, axis=0)
    standard = np.maximum(term1 - pair_sum / (count * count), 0.0)
    fair = term1 - pair_sum / (count * (count - 1))
    return standard, fair


def _empty_stats() -> dict[str, float]:
    return defaultdict(float)


def evaluate_group(case: tuple[int, int], records: list[Record],
                   common_mask: np.ndarray | None = None) -> tuple[dict[str, object], dict[str, float]]:
    if len(records) < 2:
        raise ValueError(f"{case[0]}-{case[1]:02d}: 只有 {len(records)} 个成员")
    identities = [(item.model, item.member) for item in records]
    if len(set(identities)) != len(identities):
        duplicates = sorted({identity for identity in identities if identities.count(identity) > 1})
        raise ValueError(f"{case[0]}-{case[1]:02d}: 模式/成员重复：{duplicates}")
    reference = records[0].observation
    if any(item.observation.shape != reference.shape or
           not np.allclose(item.observation, reference, rtol=0, atol=0, equal_nan=True)
           for item in records[1:]):
        raise ValueError(f"{case[0]}-{case[1]:02d}: 不同成员的 GPCC 观测不一致")
    members = np.stack([item.forecast for item in records], axis=0)
    common = np.logical_and.reduce([item.valid_mask for item in records])
    common &= np.isfinite(reference) & np.isfinite(members).all(axis=0)
    if common_mask is not None:
        if common_mask.shape != common.shape:
            raise ValueError(f"{case[0]}-{case[1]:02d}: 跨模式共同掩膜尺寸不一致")
        common &= common_mask
    if not common.any():
        raise ValueError(f"{case[0]}-{case[1]:02d}: 没有共同有效格点")
    values = members[:, common]
    truth = reference[common]
    count, points = values.shape
    ensemble_mean = values.mean(axis=0)
    error = ensemble_mean - truth
    variance = np.var(values, axis=0, ddof=1)
    standard_crps, fair_crps = crps_fields(values, truth)
    q05, q95 = np.percentile(values, (5, 95), axis=0)
    covered = (truth >= q05) & (truth <= q95)
    below = truth < values.min(axis=0)
    above = truth > values.max(axis=0)
    stats = _empty_stats()
    stats.update({
        "points": float(points),
        "sum_crps": float(standard_crps.sum()),
        "sum_fair_crps": float(fair_crps.sum()),
        "sum_error2": float(np.square(error).sum()),
        "sum_abs_error": float(np.abs(error).sum()),
        "sum_error": float(error.sum()),
        "sum_variance": float(variance.sum()),
        "sum_spread": float(np.sqrt(variance).sum()),
        "sum_width90": float((q95 - q05).sum()),
        "covered": float(covered.sum()),
        "below": float(below.sum()),
        "above": float(above.sum()),
        "negative_values": float((values < 0).sum()),
        "member_values": float(values.size),
        "member_count_sum": float(count * points),
        "finite_ideal_sum": float(math.sqrt(count / (count + 1.0)) * points),
    })
    metrics = finalize_stats(stats, cases=1)
    row = {
        "year": case[0], "month": case[1], "case": f"{case[0]}-{case[1]:02d}",
        "member_count": count, "model_count": len({item.model for item in records}),
        **metrics,
    }
    return row, stats


def merge_stats(items: list[dict[str, float]]) -> dict[str, float]:
    result = _empty_stats()
    for item in items:
        for key, value in item.items():
            result[key] += value
    return result


def finalize_stats(stats: dict[str, float], cases: int) -> dict[str, object]:
    points = stats["points"]
    if points <= 0:
        raise ValueError("没有可汇总的有效格点")
    rmse = math.sqrt(stats["sum_error2"] / points)
    rms_spread = math.sqrt(stats["sum_variance"] / points)
    return {
        "cases": cases,
        "valid_point_cases": int(points),
        "crps": stats["sum_crps"] / points,
        "fair_crps": stats["sum_fair_crps"] / points,
        "rmse_ensemble_mean": rmse,
        "mae_ensemble_mean": stats["sum_abs_error"] / points,
        "bias_ensemble_mean": stats["sum_error"] / points,
        "rms_spread": rms_spread,
        "mean_pointwise_spread": stats["sum_spread"] / points,
        "spread_skill_ratio": rms_spread / rmse if rmse > 0 else None,
        "finite_member_ideal_spread_skill_ratio": stats["finite_ideal_sum"] / points,
        "spread_minus_rmse": rms_spread - rmse,
        "coverage90": stats["covered"] / points,
        "mean_width90": stats["sum_width90"] / points,
        "below_ensemble_fraction": stats["below"] / points,
        "above_ensemble_fraction": stats["above"] / points,
        "outside_ensemble_fraction": (stats["below"] + stats["above"]) / points,
        "negative_member_fraction": stats["negative_values"] / stats["member_values"],
        "mean_member_count": stats["member_count_sum"] / points,
    }


def common_case_masks(records: list[Record]) -> dict[tuple[int, int], np.ndarray]:
    grouped: dict[tuple[int, int], list[Record]] = defaultdict(list)
    for record in records:
        grouped[record.case].append(record)
    masks = {}
    for case, items in grouped.items():
        reference = items[0].observation
        if any(item.observation.shape != reference.shape or
               not np.allclose(item.observation, reference, rtol=0, atol=0, equal_nan=True)
               for item in items[1:]):
            raise ValueError(f"{case[0]}-{case[1]:02d}: 跨模式 GPCC 观测不一致")
        members = np.stack([item.forecast for item in items], axis=0)
        mask = np.logical_and.reduce([item.valid_mask for item in items])
        mask &= np.isfinite(reference) & np.isfinite(members).all(axis=0)
        if not mask.any():
            raise ValueError(f"{case[0]}-{case[1]:02d}: 跨模式没有共同有效格点")
        masks[case] = mask
    return masks


def evaluate_by_model(records: list[Record]):
    masks = common_case_masks(records)
    model_rows = []
    case_rows = []
    by_model: dict[str, dict[tuple[int, int], list[Record]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_model[record.model][record.case].append(record)
    for model in sorted(by_model):
        model_stats = []
        member_counts = []
        for case in sorted(by_model[model]):
            subset = by_model[model][case]
            if len(subset) < 2:
                continue
            row, item_stats = evaluate_group(case, subset, masks[case])
            case_rows.append({"model": model, **row})
            model_stats.append(item_stats)
            member_counts.append(len(subset))
        if model_stats:
            model_rows.append({
                "model": model,
                "member_count_min": min(member_counts),
                "member_count_max": max(member_counts),
                **finalize_stats(merge_stats(model_stats), cases=len(model_stats)),
            })
    if not model_rows:
        raise RuntimeError("没有任何模式具有至少两个可评估集合成员")
    return model_rows, case_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def configure_font() -> None:
    if BUNDLED_CJK_FONT.is_file():
        font_manager.fontManager.addfont(str(BUNDLED_CJK_FONT))
        family = font_manager.FontProperties(fname=str(BUNDLED_CJK_FONT)).get_name()
        plt.rcParams["font.family"] = family
    plt.rcParams["axes.unicode_minus"] = False


def annotate_bars(axis, bars, decimals: int, *, offset_points: float = 3.0) -> None:
    for bar in bars:
        value = float(bar.get_height())
        if not np.isfinite(value):
            continue
        axis.annotate(
            f"{value:.{decimals}f}",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, offset_points),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def draw_diagnostics(rows: list[dict[str, object]], output: Path, dpi: int) -> None:
    configure_font()
    x = np.arange(len(rows))
    labels = [str(row["model"]) for row in rows]
    width = 0.36
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), layout="constrained")
    crps_bars = axes[0, 0].bar(
        x - width / 2, [row["crps"] for row in rows], width, label="CRPS",
    )
    fair_crps_bars = axes[0, 0].bar(
        x + width / 2, [row["fair_crps"] for row in rows], width, label="Fair CRPS",
    )
    annotate_bars(axes[0, 0], crps_bars, 2)
    annotate_bars(axes[0, 0], fair_crps_bars, 2)
    axes[0, 0].set_ylabel("降水量单位")
    axes[0, 0].set_title("各模式概率评分（越低越好）")
    axes[0, 0].legend(frameon=False)

    rmse_bars = axes[0, 1].bar(
        x - width / 2, [row["rmse_ensemble_mean"] for row in rows],
        width, label="集合均值 RMSE", color="#D55E00",
    )
    spread_bars = axes[0, 1].bar(
        x + width / 2, [row["rms_spread"] for row in rows],
        width, label="RMS spread", color="#0072B2",
    )
    annotate_bars(axes[0, 1], rmse_bars, 2)
    annotate_bars(axes[0, 1], spread_bars, 2)
    axes[0, 1].set(ylabel="降水量单位", title="各模式离散度与集合均值误差")
    axes[0, 1].legend(frameon=False)

    ratios = [np.nan if row["spread_skill_ratio"] is None
              else row["spread_skill_ratio"] for row in rows]
    ratio_bars = axes[1, 0].bar(x, ratios, color="#0072B2")
    annotate_bars(axes[1, 0], ratio_bars, 3)
    axes[1, 0].set(ylabel="RMS spread / RMSE", title="离散技巧比")

    coverage_bars = axes[1, 1].bar(
        x, [row["coverage90"] for row in rows], color="#009E73",
    )
    annotate_bars(axes[1, 1], coverage_bars, 3)
    axes[1, 1].axhline(0.9, linestyle="--", color="#D55E00", label="标称覆盖率 0.90")
    axes[1, 1].set(ylim=(0, 1), ylabel="覆盖率", title="经验 5%–95% 区间覆盖率")
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("model_1 使用的各 NMME 模式集合离散度诊断", fontsize=16)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="DataSetForDL1207 的 Train/Valid/Test 目录")
    parser.add_argument("--output", type=Path, required=True, help="评估输出目录")
    parser.add_argument("--sentinel", type=float, default=-99999.0, help="GPCC 缺测标记")
    parser.add_argument("--target-lat-min", type=int, help="自定义局地网格最小纬度，默认由 ChinaGrid 恢复")
    parser.add_argument("--target-lon-min", type=int, help="自定义局地网格最小经度，默认由 ChinaGrid 恢复")
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    if (args.target_lat_min is None) != (args.target_lon_min is None):
        parser.error("请同时提供 --target-lat-min 和 --target-lon-min")

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    records, provenance = read_records(
        args.dataset, args.sentinel, args.target_lat_min, args.target_lon_min,
    )
    by_model, by_model_case = evaluate_by_model(records)
    report = {
        "provenance": provenance,
        "models": {str(row["model"]): {key: value for key, value in row.items()
                                       if key != "model"}
                   for row in by_model},
        "metric_definitions": {
            "crps": "经验集合 CRPS；越低越好",
            "fair_crps": "修正有限集合成员数偏差的 fair CRPS；M>=2",
            "rms_spread": "sqrt(mean(pointwise sample variance, ddof=1))",
            "spread_skill_ratio": "rms_spread / rmse_ensemble_mean；小于理想值通常表示欠离散",
            "coverage90": "观测落入集合经验 5%--95% 分位区间的比例",
            "aggregation": "每个模式独立组成集合；模式间使用相同目标年月和跨模式共同有效格点，随后分别池化",
            "crpss_note": "CRPSS 需要独立且明确的参考集合；本脚本不使用测试集自身构造气候态参考",
        },
    }
    summary_path = output / "summary.json"
    summary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )
    write_csv(output / "by_model.csv", by_model)
    write_csv(output / "by_model_case.csv", by_model_case)
    draw_diagnostics(by_model, output / "nmme_model_diagnostics.png", args.dpi)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"已写出：{summary_path}")
    print(f"已写出：{output / 'by_model.csv'}")
    print(f"已写出：{output / 'by_model_case.csv'}")
    print(f"已写出：{output / 'nmme_model_diagnostics.png'}")


if __name__ == "__main__":
    main()

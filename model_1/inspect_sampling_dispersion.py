#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查 Step6 采样的成员数、回加系数和实际离散度。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def scalar(data, key):
    if key not in data.files:
        return None
    value = np.asarray(data[key]).reshape(-1)
    return value[0].item() if value.size else None


def batch(array, name):
    array = np.asarray(array)
    if array.ndim == 2:
        return array[None]
    if array.ndim == 3:
        return array
    raise ValueError(f"{name} 维度异常：{array.shape}")


def inspect(files):
    ks = []
    alpha_spread = []
    residual_weight = []
    checkpoints = set()
    rows = []
    total_points = 0
    sum_mean_sd = 0.0
    sum_variance = 0.0
    sum_mean_check_error = 0.0
    max_mean_check_error = 0.0
    sum_zero_fraction = 0.0

    for path in files:
        with np.load(path, allow_pickle=False) as data:
            required = {"corrected_members", "valid_mask"}
            missing = required.difference(data.files)
            if missing:
                raise KeyError(f"{path.name} 缺少字段：{sorted(missing)}")
            members = np.asarray(data["corrected_members"], dtype=np.float64)
            if members.ndim == 3:
                members = members[None]
            if members.ndim != 4:
                raise ValueError(f"{path.name}: corrected_members 应为 [N,K,H,W]，实际 {members.shape}")
            mask = batch(data["valid_mask"], "valid_mask").astype(bool)
            if mask.shape != members.shape[:1] + members.shape[2:]:
                raise ValueError(f"{path.name}: valid_mask={mask.shape}, members={members.shape}")
            mean_field = None
            if "corrected_mean" in data.files:
                mean_field = batch(data["corrected_mean"], "corrected_mean").astype(np.float64)
                if mean_field.shape != mask.shape:
                    raise ValueError(f"{path.name}: corrected_mean={mean_field.shape}, mask={mask.shape}")

            a = scalar(data, "alpha_spread")
            w = scalar(data, "residual_weight")
            checkpoint = scalar(data, "checkpoint")
            if a is not None:
                alpha_spread.append(float(a))
            if w is not None:
                residual_weight.append(float(w))
            if checkpoint is not None:
                checkpoints.add(str(checkpoint))

            per_file_points = 0
            per_file_sd = []
            per_file_rms = []
            per_file_mean_error = []
            per_file_zero = []
            for i in range(members.shape[0]):
                valid = mask[i] & np.isfinite(members[i]).all(axis=0)
                if not valid.any():
                    continue
                values = members[i][:, valid]
                variance = (np.var(values, axis=0, ddof=1)
                            if values.shape[0] > 1 else np.zeros(values.shape[1]))
                sd = np.sqrt(variance)
                per_file_points += int(valid.sum())
                per_file_sd.extend(sd.tolist())
                per_file_rms.extend(variance.tolist())
                per_file_zero.extend((values == 0).mean(axis=0).tolist())
                if mean_field is not None:
                    expected = values.mean(axis=0)
                    actual = mean_field[i][valid]
                    error = np.abs(actual - expected)
                    per_file_mean_error.extend(error.tolist())

            if per_file_points:
                total_points += per_file_points
                sum_mean_sd += float(np.sum(per_file_sd))
                sum_variance += float(np.sum(per_file_rms))
                sum_zero_fraction += float(np.sum(per_file_zero))
                if per_file_mean_error:
                    sum_mean_check_error += float(np.sum(per_file_mean_error))
                    max_mean_check_error = max(max_mean_check_error, max(per_file_mean_error))
                row = {
                    "file": path.name,
                    "K": int(members.shape[1]),
                    "valid_points": per_file_points,
                    "mean_pointwise_sd": float(np.mean(per_file_sd)),
                    "rms_spread": float(np.sqrt(np.mean(per_file_rms))),
                    "zero_fraction": float(np.mean(per_file_zero)),
                }
                if per_file_mean_error:
                    row["mean_abs_corrected_mean_check_error"] = float(np.mean(per_file_mean_error))
                rows.append(row)
            ks.append(int(members.shape[1]))

    result = {
        "files": len(files),
        "files_with_valid_points": len(rows),
        "member_counts": sorted(set(ks)),
        "all_files_have_K_32": bool(ks) and set(ks) == {32},
        "alpha_spread": {
            "min": min(alpha_spread) if alpha_spread else None,
            "max": max(alpha_spread) if alpha_spread else None,
            "unique": sorted(set(alpha_spread)),
        },
        "residual_weight": {
            "min": min(residual_weight) if residual_weight else None,
            "max": max(residual_weight) if residual_weight else None,
            "unique": sorted(set(residual_weight)),
        },
        "checkpoint_count": len(checkpoints),
        "checkpoints": sorted(checkpoints),
        "valid_points": total_points,
        "pooled_mean_pointwise_sd": sum_mean_sd / total_points if total_points else None,
        "pooled_rms_spread": float(np.sqrt(sum_variance / total_points)) if total_points else None,
        "pooled_zero_fraction": sum_zero_fraction / total_points if total_points else None,
        "corrected_mean_consistency": {
            "mean_abs_error": sum_mean_check_error / total_points if total_points else None,
            "max_abs_error": max_mean_check_error,
        },
        "per_file": rows,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampled", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    sampled = args.sampled.expanduser().resolve()
    files = sorted(sampled.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"{sampled} 中没有 NPZ 文件")
    result = inspect(files)
    output = args.output.expanduser().resolve() if args.output else sampled / "sampling_dispersion_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_file"}, ensure_ascii=False, indent=2))
    print(f"已写出：{output}")


if __name__ == "__main__":
    main()

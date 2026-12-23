#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""评估 model1 的 Step6 扩散采样结果。

输入目录中的每个 NPZ 必须包含：corrected_members、valid_mask、prediction、observation。
脚本同时输出：
  * 逐样本指标 CSV；
  * pooled（所有有效格点合并）的最终指标 JSON；
  * 如提供 --run-dir，则记录 DiffusionReport.json 中的最佳 epoch/选择指标。

与 evaluate_sampled.py 的逐样本平均不同，本脚本的 RMSE/CRPS 是按所有有效格点
合并后计算，避免不同样本有效格点数不同时产生等权样本偏差。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# 允许从任意工作目录执行：python .../model_1/evaluate_final_results.py
V1_ROOT = Path(__file__).resolve().parents[2]
if str(V1_ROOT) not in sys.path:
    sys.path.insert(0, str(V1_ROOT))

from MODEL.evaluate_sampled import METRIC_KEYS, per_sample_metrics
from MODEL.model_1.run_paths import DIFFUSION_ROOT


REQUIRED = ("corrected_members", "valid_mask", "prediction", "observation")


def _sample_arrays(cm, mask, pred, obs, index):
    """将单样本输入统一为 [K,H,W]、[H,W]。"""
    if cm.ndim == 4:
        cm = cm[index]
    if cm.ndim != 3:
        raise ValueError(f"corrected_members 需要 [K,H,W] 或 [N,K,H,W]，实际 {cm.shape}")
    if pred.ndim == 3:
        pred = pred[index]
    if obs.ndim == 3:
        obs = obs[index]
    if mask.ndim == 3:
        mask = mask[index]
    return np.asarray(cm), np.asarray(mask, dtype=bool), np.asarray(pred), np.asarray(obs)


def _files_and_samples(files):
    """逐个产生有效样本及其逐样本指标。"""
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            missing = [k for k in REQUIRED if k not in data.files]
            if missing:
                raise KeyError(f"{path.name} 缺少字段: {', '.join(missing)}")
            cm = data["corrected_members"]
            mask = data["valid_mask"]
            pred = data["prediction"]
            obs = data["observation"]
        n = cm.shape[0] if cm.ndim == 4 else 1
        for i in range(n):
            members, valid, baseline, truth = _sample_arrays(cm, mask, pred, obs, i)
            row = per_sample_metrics(members, truth, baseline, valid)
            if row is not None:
                row["file"] = path.name
                row["sample_index"] = i
                yield path, i, members, valid, baseline, truth, row


def evaluate(files):
    rows = []
    n_valid = 0
    baseline_sse = mean_sse = 0.0
    baseline_abs = crps_sum = fair_crps_sum = spread_sum = 0.0
    coverage_count = 0
    member_sse = None
    member_count = None
    file_names = set()

    for path, index, members, valid, baseline, truth, row in _files_and_samples(files):
        rows.append(row)
        file_names.add(path.name)
        vm = valid & np.isfinite(truth) & np.isfinite(baseline)
        vm &= np.isfinite(members).all(axis=0)
        if not vm.any():
            continue
        mv = members[:, vm]
        ov = truth[vm]
        pv = baseline[vm]
        k, n = mv.shape
        ens = mv.mean(axis=0)

        # DPDM 对应的集合平均 RMSE：先对同一时刻同一点的成员求平均，
        # 再与观测比较，并在全部有效格点上做 pooled RMSE。
        baseline_sse += float(np.square(pv - ov).sum())
        mean_sse += float(np.square(ens - ov).sum())
        baseline_abs += float(np.abs(pv - ov).sum())

        xs = np.sort(mv, axis=0)
        coef = (2.0 * np.arange(1, k + 1) - k - 1.0)[:, None]
        absolute = np.mean(np.abs(mv - ov[None, :]), axis=0)
        pairwise = np.sum(coef * xs, axis=0)
        crps_sum += float(np.maximum(absolute - pairwise / (k * k), 0.0).sum())
        if k > 1:
            fair_crps_sum += float(np.maximum(absolute - pairwise / (k * (k - 1)), 0.0).sum())
        spread_sum += float(np.std(mv, axis=0, ddof=1).sum()) if k > 1 else 0.0
        q05 = np.percentile(mv, 5, axis=0)
        q95 = np.percentile(mv, 95, axis=0)
        coverage_count += int(((ov >= q05) & (ov <= q95)).sum())
        n_valid += n

        if member_sse is None:
            member_sse = np.zeros(k, dtype=np.float64)
            member_count = np.zeros(k, dtype=np.int64)
        if k != len(member_sse):
            raise ValueError(f"成员数不一致：此前 K={len(member_sse)}，{path.name}#{index} 为 K={k}")
        member_sse += np.square(mv - ov[None, :]).sum(axis=1)
        member_count += n

    if not rows or n_valid == 0:
        raise RuntimeError("没有可评估的有效样本/格点")
    rmse_baseline = float(np.sqrt(baseline_sse / n_valid))
    rmse_mean = float(np.sqrt(mean_sse / n_valid))
    rmse_members = np.sqrt(member_sse / member_count)
    crps = float(crps_sum / n_valid)
    crps_baseline = float(baseline_abs / n_valid)
    spread = float(spread_sum / n_valid)
    pooled = {
        "num_files": len(file_names),
        "num_samples_evaluated": len(rows),
        "num_valid_gridpoints": int(n_valid),
        "member_count": int(len(member_sse)),
        "rmse_baseline": rmse_baseline,
        "rmse_ensemble_mean": rmse_mean,
        "rmse_member_mean": float(rmse_members.mean()),
        "rmse_member_each": [float(x) for x in rmse_members],
        "delta_rmse_mean_minus_baseline": rmse_mean - rmse_baseline,
        "rmse_skill": float(1.0 - rmse_mean / rmse_baseline) if rmse_baseline else float("nan"),
        "crps": crps,
        "fair_crps": fair_crps_sum / n_valid if len(member_sse) > 1 else None,
        "crps_baseline_mae": crps_baseline,
        "crps_skill": float(1.0 - crps / crps_baseline) if crps_baseline else float("nan"),
        "ensemble_spread": spread,
        "spread_skill_ratio": float(spread / rmse_mean) if rmse_mean else float("nan"),
        "coverage_90": float(coverage_count / n_valid),
        "metric_note": (
            "rmse_ensemble_mean is the DPDM-style metric: ensemble mean at each time/grid "
            "point first, then pooled RMSE against observation. CRPS is empirical ensemble CRPS."
        ),
    }
    return pooled, rows


def load_provenance(run_dir: Path | None):
    if run_dir is None:
        return {}
    report = run_dir / "DiffusionReport.json"
    if not report.is_file():
        return {"run_dir": str(run_dir), "warning": f"未找到 {report}"}
    with report.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    keys = ("best_epoch", "selection_metric", "best_selection_score", "baseline_checkpoint")
    return {"run_dir": str(run_dir), **{k: data.get(k) for k in keys if k in data}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampled", type=Path, required=True, help="Step6 sampled NPZ 目录")
    parser.add_argument("--output", type=Path, default=DIFFUSION_ROOT / "evaluation",
                        help="最终评估输出目录，默认使用本实验的 evaluation")
    parser.add_argument("--run-dir", type=Path, default=None, help="model1 diffusion_runs/train_xxx 目录")
    args = parser.parse_args()

    sampled = args.sampled.expanduser().resolve()
    output = args.output.expanduser().resolve()
    files = sorted(sampled.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"{sampled} 中没有 .npz 文件")
    output.mkdir(parents=True, exist_ok=True)
    pooled, rows = evaluate(files)
    result = {"provenance": load_provenance(args.run_dir), "pooled": pooled}
    with (output / "model1_final_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=True)
    fields = ["file", "sample_index", "K", "valid"] + list(METRIC_KEYS)
    with (output / "model1_per_sample_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=True))
    print(f"已写出：{output / 'model1_final_metrics.json'}")
    print(f"已写出：{output / 'model1_per_sample_metrics.csv'}")


if __name__ == "__main__":
    main()

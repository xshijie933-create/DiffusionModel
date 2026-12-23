#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot final model_1 diffusion training and sampling results.

Examples on the server::

    python -m MODEL.model_1.plot_final_results \
        --run-dir /mnt/training/xiesj/master/baseline/MODEL/diffusion_runs/train_20261202_200122 \
        --sampled-dir /mnt/training/xiesj/master/baseline/MODEL/sampled \
        --output-dir /mnt/training/xiesj/master/baseline/MODEL/model_1/figures
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .evaluate_final_results import _sample_arrays, evaluate
else:
    from evaluate_final_results import _sample_arrays, evaluate


def read_training_log(run_dir: Path):
    path = run_dir / "training_log.csv"
    if not path.is_file():
        raise FileNotFoundError(f"缺少训练日志：{path}")
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            def value(key):
                text = row.get(key, "")
                return np.nan if text in (None, "") else float(text)
            rows.append((int(float(row["epoch"])), value("train_loss"),
                         value("valid_loss"), value("selection_score")))
    if not rows:
        raise ValueError(f"训练日志为空：{path}")
    return np.asarray(rows, dtype=np.float64)


def load_report(run_dir: Path):
    path = run_dir / "DiffusionReport.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, path: Path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_training(run_dir: Path, output_dir: Path, report):
    data = read_training_log(run_dir)
    epoch, train, valid, selected = data.T
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    axes[0].plot(epoch, train, label="Train diffusion loss", lw=1.8)
    axes[0].plot(epoch, valid, label="Validation diffusion loss", lw=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Masked MSE")
    axes[0].set_title("Model1 diffusion training loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    metric = report.get("selection_metric")
    label = {"sampled-rmse": "Normalized residual RMSE",
             "diffusion-loss": "Validation masked MSE"}.get(metric, "Selection score")
    axes[1].plot(epoch, selected, "o-", ms=2.5, lw=1.2, color="#c0392b", label=label)
    finite = np.isfinite(selected)
    if finite.any():
        reported = np.flatnonzero(finite & (epoch == report.get("best_epoch")))
        best_i = int(reported[0]) if reported.size else int(np.argmin(np.where(finite, selected, np.inf)))
        best_epoch = int(epoch[best_i])
        best_value = float(selected[best_i])
        axes[1].scatter([best_epoch], [best_value], color="#1f4e79", zorder=3)
        axes[1].axvline(best_epoch, color="#1f4e79", ls="--", alpha=0.45)
        axes[1].annotate(f"best epoch={best_epoch}\nscore={best_value:.4f}",
                         (best_epoch, best_value), xytext=(8, 10),
                         textcoords="offset points")
    elif report.get("best_epoch") is not None:
        axes[1].text(.04, .94, "Report best epoch=%s\nselection score=%s" %
                     (report.get("best_epoch"), report.get("best_selection_score")),
                     transform=axes[1].transAxes, va="top")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel(label)
    axes[1].set_title("Model1 selection metric")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    save(fig, output_dir / "model1_training_and_selection.png")


def plot_rmse(pooled, rows, output_dir: Path):
    baseline = np.asarray([row["rmse_baseline"] for row in rows])
    corrected = np.asarray([row["rmse_mean"] for row in rows])
    baseline_scores = [pooled["rmse_baseline"], baseline.mean()]
    corrected_scores = [pooled["rmse_ensemble_mean"], corrected.mean()]
    x = np.arange(2)
    width = 0.38
    fig, (summary, paired) = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for offset, scores, label, color in (
        (-width / 2, baseline_scores, "Frozen ResUNet", "#777777"),
        (width / 2, corrected_scores, "Diffusion ensemble mean", "#0072B2"),
    ):
        bars = summary.bar(x + offset, scores, width, label=label, color=color)
        summary.bar_label(bars, fmt="%.2f", padding=3)
    summary.set_xticks(x, ["Pooled grid points", "Mean per sample"])
    summary.set(ylabel="RMSE (mm/month)", ylim=(0, max(*baseline_scores, *corrected_scores, 1) * 1.23))
    summary.grid(axis="y", alpha=0.25)
    summary.legend(frameon=False)
    limit = max(baseline.max(), corrected.max(), 1) * 1.05
    paired.scatter(baseline, corrected, s=10, alpha=0.4, color="#0072B2")
    paired.plot([0, limit], [0, limit], "--", color="#666666", lw=1)
    paired.set(xlim=(0, limit), ylim=(0, limit), aspect="equal",
               xlabel="Frozen ResUNet RMSE (mm/month)",
               ylabel="Diffusion mean RMSE (mm/month)", title="Paired sample RMSE")
    fig.suptitle(f"Model1 test RMSE | {len(rows)} samples | K={pooled['member_count']}")
    save(fig, output_dir / "model1_rmse_ensemble_mean.png")

    summary = output_dir / "model1_rmse_summary.json"
    summary.write_text(json.dumps({
        "pooled": pooled,
        "mean_sample": {"rmse_baseline": float(baseline.mean()),
                        "rmse_ensemble_mean": float(corrected.mean())},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_example(sampled_dir: Path, rows, output_dir: Path):
    ranked = sorted(rows, key=lambda row: row["delta_mean_minus_baseline"])
    case = ranked[len(ranked) // 2]
    path = sampled_dir / case["file"]
    index = case["sample_index"]
    with np.load(path, allow_pickle=False) as data:
        members, valid, pred, obs = _sample_arrays(
            data["corrected_members"], data["valid_mask"], data["prediction"],
            data["observation"], index)
        lat, lon = data.get("latitude"), data.get("longitude")
    valid = valid & np.isfinite(obs) & np.isfinite(pred) & np.isfinite(members).all(axis=0)
    corr = members.mean(axis=0)
    precip = [np.where(valid, field, np.nan) for field in (obs, pred, corr)]
    errors = [precip[1] - precip[0], precip[2] - precip[0]]
    low = min(0, np.nanmin(precip))
    high = max(low + 1e-6, np.nanmax(precip))
    bound = max(1e-6, np.nanmax(np.abs(errors)))
    h, w = obs.shape
    coords = (lat is not None and lon is not None and lat.shape == (h,) and lon.shape == (w,))
    x, y = (lon, lat) if coords else (np.arange(w), np.arange(h))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for ax, field, title in zip(axes.flat, precip + errors,
                               ("Observation", "Frozen ResUNet", "Diffusion ensemble mean",
                                "Frozen ResUNet − observation", "Diffusion mean − observation")):
        is_error = ax in axes[1]
        image = ax.pcolormesh(x, y, field, shading="nearest",
                             cmap="RdBu_r" if is_error else "YlGnBu",
                             vmin=-bound if is_error else low, vmax=bound if is_error else high)
        ax.set(title=title, xlabel="Longitude (°E)" if coords else "Column index",
               ylabel="Latitude (°N)" if coords else "Row index")
        if is_error:
            error_image = image
        else:
            precip_image = image
    axes[1, 2].axis("off")
    fig.colorbar(precip_image, ax=axes[0], label="Precipitation (mm/month)")
    fig.colorbar(error_image, ax=axes[1, :2], label="Signed error (mm/month)")
    fig.suptitle(f"Median paired RMSE change | {path.stem} #{index} | "
                 f"RMSE {case['rmse_baseline']:.2f} → {case['rmse_mean']:.2f} mm/month")
    save(fig, output_dir / f"model1_example_{path.stem}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--sampled-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.run_dir is None and args.sampled_dir is None:
        parser.error("provide --run-dir or --sampled-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.sampled_dir:
        files = sorted(args.sampled_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No sampled NPZ files in {args.sampled_dir}")
        stems = {re.sub(r"_part\d+$", "", path.stem) for path in files}
        if len(stems) != len(files):
            raise ValueError(f"Duplicate sample files in {args.sampled_dir}")
        pooled, rows = evaluate(files)
        plot_rmse(pooled, rows, args.output_dir)
        plot_example(args.sampled_dir, rows, args.output_dir)
        print(f"Evaluated {len(rows)} samples from {pooled['num_files']}/{len(files)} files")
    if args.run_dir:
        plot_training(args.run_dir, args.output_dir, load_report(args.run_dir))
    print("图片输出目录：", args.output_dir)


if __name__ == "__main__":
    main()

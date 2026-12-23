"""Score frozen and diffusion ensembles by NMME model and target month."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import re

from .evaluate_nmme_dispersion import (
    BUNDLED_CJK_FONT, GLOBAL_SHAPE, _integer, crps_fields, legacy_metadata, load_metadata_table, write_csv,
)
from .plot_final_results import save
from .evaluate_final_results import _sample_arrays
from ..model_dual.ensemble import _text_at
from ..model.regions import recover_new_baseline_region
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def update_metadata(metadata, values):
    """Keep valid lower-priority fields when a newer source has placeholders."""
    for key in ("model", "member", "target_year", "target_month"):
        value = str(values.get(key, "")).strip()
        if key == "model":
            valid = value.lower() not in {"", "unknown", "none", "nan", "null", "-1"}
        else:
            number = _integer(value)
            valid = number is not None and (
                key == "member" and number >= 0
                or key == "target_year" and 1000 <= number <= 9999
                or key == "target_month" and 1 <= number <= 12
            )
        if valid:
            metadata[key] = value


def index_samples(directory, table, use_legacy_order, dataset_root=None):
    cases = defaultdict(dict)
    files = sorted(directory.glob("*.npz"))
    for path in files:
        stem = re.sub(r"_part\d+$", "", path.stem).removeprefix("prediction_")
        sampled_name = Path(stem + ".npz")
        source = sampled_name
        with np.load(path, allow_pickle=False) as data:
            if "source_file" in data:
                name = _text_at(data, "source_file", 0, 1).replace("\\", "/")
                if name:
                    source = Path(name).name
            source = Path(source)
            shape = data["observation"].shape
            total = shape[0] if len(shape) == 3 else 1
            keys = ("model", "member", "target_year", "target_month")
            for index in range(total):
                metadata = {}
                if total == 1:
                    update_metadata(metadata, table.get(f"Test/{source.name}", {}))
                update_metadata(metadata, {key: _text_at(data, key, index, total) for key in keys})
                if len(metadata) < len(keys) and total == 1 and dataset_root is not None:
                    original = dataset_root / "Test" / source.name
                    if original.is_file():
                        with np.load(original, allow_pickle=False) as raw:
                            recovered = {}
                            update_metadata(recovered, {key: _text_at(raw, key, 0, 1) for key in keys})
                        metadata = {**recovered, **metadata}
                if len(metadata) < len(keys) and use_legacy_order and total == 1:
                    inferred = legacy_metadata(source, "Test") or legacy_metadata(sampled_name, "Test")
                    if inferred:
                        metadata = {**inferred, **metadata}
                model = str(metadata.get("model", "")).strip()
                member = _integer(metadata.get("member"))
                year = _integer(metadata.get("target_year"))
                month = _integer(metadata.get("target_month"))
                if not model or model.lower() == "unknown" or member is None or year is None or month not in range(1, 13):
                    missing = ", ".join(key for key in keys if key not in metadata)
                    raise ValueError(f"{path.name}#{index}: missing {missing}; check --dataset-root "
                                     "or enable --legacy-1207-order for a verified legacy 1207 Test split")
                key = (model, member)
                if key in cases[year, month]:
                    raise ValueError(f"Duplicate source member {key} for {year}-{month:02d}: {path}")
                cases[year, month][key] = (path, index, source.name)
    if not cases:
        raise ValueError(f"No sampled files in {directory}")
    return cases


def align_source(field, shape, latitude, longitude, target_rows, target_cols):
    if field.shape == shape:
        return field
    if field.shape == GLOBAL_SHAPE:
        if latitude is not None and longitude is not None:
            lat = np.asarray(latitude).reshape(-1) + 90
            lon = np.asarray(longitude).reshape(-1) % 360
            if np.all(lat == np.rint(lat)) and np.all(lon == np.rint(lon)):
                target_rows, target_cols = lat.astype(int), lon.astype(int)
        if target_rows is not None and target_cols is not None:
            rows = np.asarray(target_rows).reshape(-1)
            cols = np.asarray(target_cols).reshape(-1)
            rows_ok = np.all((rows >= 0) & (rows < field.shape[0]) & (rows == np.rint(rows)))
            cols_ok = np.all((cols >= 0) & (cols < field.shape[1]) & (cols == np.rint(cols)))
            if (len(rows), len(cols)) == shape and rows_ok and cols_ok:
                return field[np.ix_(rows.astype(int), cols.astype(int))]
    raise ValueError(f"无法将原始网格 {field.shape} 对齐到采样网格 {shape}")


def verify_china_coordinates(shape, lat, lon, rows, cols, bbox):
    south, north, west, east = map(int, bbox)
    expected_lat = np.arange(south, north + 1)
    expected_lon = np.arange(west, east + 1)
    if shape != (len(expected_lat), len(expected_lon)):
        raise ValueError(f"采样网格 {shape} 与 ChinaGrid 区域 {bbox} 不一致")
    for name, actual, expected in (
        ("采样纬度", lat, expected_lat), ("采样经度", lon, expected_lon),
        ("原始目标行索引", rows, expected_lat + 90), ("原始目标列索引", cols, expected_lon),
    ):
        if actual is not None and not np.array_equal(np.asarray(actual).reshape(-1), expected):
            raise ValueError(f"{name}与生成 GPCC 标签使用的 ChinaGrid 不一致：{actual}")
    return expected_lat, expected_lon


def load_case(entries, dataset_root, china_bbox=None, audit=None):
    grouped = defaultdict(list)
    truth = common = None
    for (model, _), (path, index, source_name) in sorted(entries.items()):
        with np.load(path, allow_pickle=False) as data:
            draws, valid, frozen, obs = _sample_arrays(
                data["corrected_members"], data["valid_mask"], data["prediction"], data["observation"], index)
            lat, lon = data.get("latitude"), data.get("longitude")
            residual = _text_at(data, "input_file", 0, 1)
        if (lat is None or lon is None) and residual and Path(residual).is_file():
            with np.load(residual, allow_pickle=False) as data:
                lat, lon = data.get("latitude"), data.get("longitude")
        original = dataset_root / "Test" / source_name
        with np.load(original, allow_pickle=False) as raw:
            rows, cols = raw.get("target_rows"), raw.get("target_cols")
            raw_nmme, raw_obs = raw["X"][0], raw["Y"]
            try:
                if china_bbox is not None:
                    lat, lon = verify_china_coordinates(obs.shape, lat, lon, rows, cols, china_bbox)
                nmme = align_source(raw_nmme, obs.shape, lat, lon, rows, cols)
                source_obs = align_source(raw_obs, obs.shape, lat, lon, rows, cols)
            except ValueError as exc:
                raise ValueError(f"{path.name} / {original.name}: {exc}") from exc
        valid &= np.isfinite(obs) & (obs != -99999) & np.isfinite(frozen) & np.isfinite(draws).all(axis=0)
        valid &= np.isfinite(nmme) & (nmme != -99999) & np.isfinite(source_obs) & (source_obs != -99999)
        if not valid.any():
            raise ValueError(f"{path.name} 与 {original.name} 没有共同有效格点")
        if not np.allclose(obs[valid], source_obs[valid], rtol=1e-6, atol=1e-5):
            raise ValueError(f"{path.name} 与 {original.name} 的观测在有效格点上不一致")
        if audit is not None and source_name == "sample_0000.npz":
            audit.update(source_file=str(original), sampled_file=str(path),
                         original_nmme_shape=list(raw_nmme.shape), original_gpcc_shape=list(raw_obs.shape),
                         sampled_shape=list(obs.shape), china_bbox=list(china_bbox),
                         legacy_bbox=[18, 18 + obs.shape[0] - 1, 73, 73 + obs.shape[1] - 1],
                         gpcc_compared_points=int(valid.sum()),
                         gpcc_max_abs_difference=float(np.max(np.abs(obs[valid] - source_obs[valid]))))
            if raw_nmme.shape == GLOBAL_SHAPE:
                old = raw_nmme[108:108 + obs.shape[0], 73:73 + obs.shape[1]]
                both = valid & np.isfinite(old) & (old != -99999)
                audit["nmme_compared_points"] = int(both.sum())
                if both.any():
                    audit["nmme_changed_points"] = int(np.count_nonzero(old[both] != nmme[both]))
                    for name, field in (("legacy", old), ("china_grid", nmme)):
                        audit[f"{name}_single_member_rmse"] = float(
                            np.sqrt(np.mean(np.square(field[both].astype(np.float64) - obs[both]))))
        if common is None:
            truth, common = obs, valid
        else:
            if obs.shape != truth.shape:
                raise ValueError(f"Observation shape mismatch: {path}")
            common &= valid
            if not np.array_equal(obs[common], truth[common]):
                raise ValueError(f"Observation mismatch on common grid: {path}")
        grouped[model].append((nmme, frozen, draws))
    if not common.any():
        raise ValueError("No common valid cells for target month")
    return grouped, truth[common].astype(np.float64), common


def score(values, truth, probabilistic=True):
    error = values.mean(axis=0) - truth
    stats = {"points": truth.size, "sse": np.square(error).sum(),
             "member_sse": np.square(values - truth).sum(axis=1),
             "abs_error": np.abs(error).sum(), "bias": error.sum()}
    if not probabilistic:
        return stats
    crps, fair = crps_fields(values, truth)
    lo, hi = np.percentile(values, [5, 95], axis=0)
    variance = np.var(values, axis=0, ddof=1)
    stats.update({
        "crps": crps.sum(), "fair_crps": fair.sum(),
        "variance": variance.sum(), "std": np.sqrt(variance).sum(),
        "coverage90": np.count_nonzero((truth >= lo) & (truth <= hi)),
        "width90": (hi - lo).sum(),
        "outside_range": np.count_nonzero((truth < values.min(axis=0)) | (truth > values.max(axis=0))),
    })
    return stats


def metrics(stats):
    points = stats["points"]
    rmse = np.sqrt(stats["sse"] / points)
    result = {"points": points, "members": len(stats["member_sse"]), "rmse": rmse,
            "member_rmse": np.sqrt(stats["member_sse"] / points).mean(),
            "mae": stats["abs_error"] / points, "bias": stats["bias"] / points}
    if "variance" not in stats:
        return result
    spread = np.sqrt(stats["variance"] / points)
    result.update({
            "crps": stats["crps"] / points, "fair_crps": stats["fair_crps"] / points,
            "spread": spread, "mean_spread": stats["std"] / points,
            "spread_skill": spread / rmse if rmse else np.nan,
            "coverage90": stats["coverage90"] / points, "width90": stats["width90"] / points,
            "outside_range": stats["outside_range"] / points})
    return result


def compare(nmme, frozen, diffusion):
    row = {f"{method}_{key}": value for method, result in
           (("nmme", nmme), ("frozen", frozen), ("diffusion", diffusion)) for key, value in result.items()}
    row["rmse_delta_nmme"] = diffusion["rmse"] - nmme["rmse"]
    row["rmse_delta_frozen"] = diffusion["rmse"] - frozen["rmse"]
    for key, reference, suffix in (("rmse", nmme, "_nmme"), ("rmse", frozen, "_frozen"),
                                   ("crps", nmme, ""), ("fair_crps", nmme, "")):
        ref = reference[key]
        row[f"{key}_skill{suffix}"] = 1 - diffusion[key] / ref if ref > 0 else np.nan
    return row


def evaluate(cases, dataset_root, china_bbox=None, audit=None):
    totals = {}
    case_rows = []
    roster = set(next(iter(cases.values())))
    for (year, month), entries in sorted(cases.items()):
        if entries.keys() != roster:
            raise ValueError(f"Incomplete or inconsistent model/member roster for {year}-{month:02d}")
        grouped, truth, mask = load_case(entries, dataset_root, china_bbox, audit)
        for model, pairs in grouped.items():
            draw_counts = {len(draws) for _, _, draws in pairs}
            if len(draw_counts) != 1 or next(iter(draw_counts)) < 2:
                raise ValueError(f"Inconsistent diffusion draw counts: {model}, {year}-{month:02d}")
            nmme = score(np.stack([raw[mask] for raw, _, _ in pairs]).astype(np.float64), truth)
            frozen = score(np.stack([field[mask] for _, field, _ in pairs]).astype(np.float64), truth, probabilistic=False)
            diffusion = score(np.concatenate([draws[:, mask] for _, _, draws in pairs]).astype(np.float64), truth)
            current_scores = (nmme, frozen, diffusion)
            case_rows.append({"model": model, "target": f"{year}-{month:02d}",
                              **compare(*(metrics(stats) for stats in current_scores))})
            if model not in totals:
                totals[model] = current_scores
                continue
            for total, current in zip(totals[model], current_scores):
                if total["member_sse"].shape != current["member_sse"].shape:
                    raise ValueError(f"Member count changes across cases: {model}")
                for key, value in current.items():
                    total[key] += value
    return ([{"model": model, "target_cases": len(cases), **compare(*(metrics(stats) for stats in scores))}
             for model, scores in sorted(totals.items())], case_rows)


# key, axis label, reference line, conversion to percentage units
PANELS = (
    ("rmse", "集合均值均方根误差（毫米/月）", None, 1),
    ("member_rmse", "逐成员均方根误差的均值（毫米/月）", None, 1),
    ("mae", "集合均值平均绝对误差（毫米/月）", None, 1),
    ("bias", "集合均值平均偏差（毫米/月）", 0, 1),
    ("crps", "连续分级概率评分 CRPS（毫米/月）", None, 1),
    ("fair_crps", "公平 CRPS（毫米/月）", None, 1),
    ("spread", "均方根离散度（毫米/月）", None, 1),
    ("mean_spread", "逐格点离散度均值（毫米/月）", None, 1),
    ("spread_skill", "离散技巧比（均方根离散度 / RMSE）", 1, 1),
    ("coverage90", "90% 预测区间覆盖率（%）", 90, 100),
    ("width90", "90% 预测区间平均宽度（毫米/月）", None, 1),
    ("outside_range", "观测落在集合范围外的比例（%）", None, 100),
    ("rmse_delta", "扩散订正的 RMSE 变化（毫米/月）", 0, 1),
    ("rmse_skill", "扩散订正的 RMSE 技巧评分（%）", 0, 100),
    ("crps_skill", "CRPS 技巧评分（相对原始 NMME，%）", 0, 100),
    ("fair_crps_skill", "公平 CRPS 技巧评分（相对原始 NMME，%）", 0, 100),
)


def plot_panel(ax, rows, panel, timeline=False):
    key, label, reference, scale = panel
    x = np.arange(len(rows))
    nmme = (f"nmme_{key}", "原始 NMME", "#C05B14")
    frozen = (f"frozen_{key}", "冻结 ResUNet", "#666666")
    diffusion = (f"diffusion_{key}", "扩散订正", "#0072B2")
    if key in {"rmse_delta", "rmse_skill"}:
        series = ((f"{key}_nmme", "相对原始 NMME", nmme[2]),
                  (f"{key}_frozen", "相对冻结 ResUNet", frozen[2]))
    elif key in {"crps_skill", "fair_crps_skill"}:
        series = ((key, "扩散订正", diffusion[2]),)
    else:
        series = (nmme, frozen, diffusion) if frozen[0] in rows[0] else (nmme, diffusion)
    for i, (column, name, color) in enumerate(series):
        values = np.asarray([row[column] for row in rows]) * scale
        if timeline:
            ax.plot(x, values, ".-", label=name, color=color, linewidth=1)
        else:
            width = 0.78 / max(len(series), 2)
            offset = (i - (len(series) - 1) / 2) * width
            bars = ax.bar(x + offset, values, width=width, label=name, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    if reference is not None:
        ax.axhline(reference, color="#B44E28", linestyle="--", linewidth=1)
    ax.set_ylabel(label)
    step = max(1, (len(rows) + 7) // 8) if timeline else 1
    ax.set_xticks(x[::step], [row["target" if timeline else "model"] for row in rows[::step]],
                  rotation=30 if timeline else 0)
    ax.set_xlabel("目标年月" if timeline else "来源模式")
    ax.grid(axis="y", alpha=0.25)
    ax.margins(y=0.16)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampled-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True, help="原始数据集根目录，含 Test 样本")
    parser.add_argument("--font", type=Path, default=BUNDLED_CJK_FONT, help="中文字体路径")
    parser.add_argument("--legacy-1207-order", action="store_true", help="Use known 1207 ordering for missing metadata")
    parser.add_argument("--expected-inputs", type=int, help="Expected number of source samples across both shards")
    parser.add_argument("--verify-china-grid", action="store_true", help="使用生成 GPCC 标签的 ChinaGrid 核验坐标")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error(f"找不到中文字体：{args.font}，可用 --font 指定")
    font_manager.fontManager.addfont(str(args.font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(args.font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    table, _ = load_metadata_table(args.dataset_root)
    cases = index_samples(args.sampled_dir, table, args.legacy_1207_order, args.dataset_root)
    inputs = sum(map(len, cases.values()))
    if args.expected_inputs is not None and inputs != args.expected_inputs:
        parser.error(f"Expected {args.expected_inputs} source samples; found {inputs}")
    bbox = audit = None
    if args.verify_china_grid:
        _, bbox = recover_new_baseline_region()
        audit = {}
        pair = next(((key, entry) for entries in cases.values() for key, entry in entries.items()
                     if entry[2] == "sample_0000.npz"), None)
        if pair is None:
            parser.error("找不到 sample_0000.npz 对应的 Step6 文件")
        key, entry = pair
        load_case({key: entry}, args.dataset_root, bbox, audit)
        print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    model_rows, case_rows = evaluate(cases, args.dataset_root, bbox)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if audit is not None:
        (args.output_dir / "grid_audit_sample_0000.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "metrics_by_model.csv", model_rows)
    write_csv(args.output_dir / "metrics_by_model_target.csv", case_rows)
    for panel in PANELS:
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        plot_panel(ax, model_rows, panel)
        ax.set_title(f"Model 1 测试集逐模式评估（{len(cases)} 个目标年月）")
        save(fig, args.output_dir / f"by_model_{panel[0]}.png")
    for row in model_rows:
        model = row["model"]
        selected = [case for case in case_rows if case["model"] == model]
        fig, axes = plt.subplots(8, 2, figsize=(14, 23), constrained_layout=True)
        for ax, panel in zip(axes.flat, PANELS):
            plot_panel(ax, selected, panel, timeline=True)
        fig.suptitle(f"Model 1 测试集逐年月评估：{model}\n"
                     f"原始 NMME 与冻结 ResUNet 各 {row['nmme_members']} 个成员，"
                     f"扩散订正 {row['diffusion_members']} 个成员")
        safe_model = re.sub(r"[^\w.-]+", "_", model)
        save(fig, args.output_dir / f"by_target_{safe_model}.png")
    print(f"Evaluated {inputs} source samples, {len(cases)} target months, {len(model_rows)} models")
    print(args.output_dir)


if __name__ == "__main__":
    main()

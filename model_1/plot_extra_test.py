"""逐模式检验 DataSetForDL1207 的全国 Test。直接运行本文件即可。"""
from pathlib import Path
import argparse
import itertools
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if not __package__:
    sys.path.insert(0, str(ROOT / "code/V1"))
from MODEL.model_1.evaluate_nmme_dispersion import (
    BUNDLED_CJK_FONT, MODEL_BLOCKS, SPLIT_YEARS, load_metadata_table, crps_fields, write_csv)
from MODEL.model_1.plot_test_by_model import index_samples, load_case, recover_new_baseline_region

RUN = ROOT / "baseline/MODEL/model_1/DataSetForDL1207/legacy_20261201"
MODELS = [m for _, _, m in MODEL_BLOCKS]
YEARS = SPLIT_YEARS["Test"]
TESTS = ["mse", "mae", "crps", "bs300", "bs500", "tail", "vs"]
COLORS = {"raw": "#637D99", "base": "#CB7625", "diff": "#008675"}
LABEL = {"raw": "原始 NMME", "base": "冻结 ResUNet", "diff": "扩散订正"}


def neighbors(mask):
    # Each valid horizontal or vertical edge appears once, without crossing holes.
    ids = np.full(mask.shape, -1)
    ids[mask] = np.arange(mask.sum())
    a = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    b = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    ok = (a >= 0) & (b >= 0)
    if not ok.any():
        raise ValueError("无有效相邻格点")
    return a[ok], b[ok]


def scores(x, y, edge, prob=True):
    x = np.asarray(x, dtype=float)
    center = x.mean(0)
    error = center - y
    if np.ptp(center) == 0 or np.ptp(y) == 0:
        raise ValueError("常数降水场的空间相关系数无定义")
    out = dict(mse=np.mean(error**2), mae=np.abs(error).mean(),
               pcc=np.corrcoef(center, y)[0, 1])
    if prob:
        a, b = edge
        obs = np.sqrt(np.abs(y[a] - y[b]))
        pred = np.sqrt(np.abs(x[:, a] - x[:, b])).mean(0)
        out.update(vs=np.mean((pred - obs)**2), crps=crps_fields(x, y)[0].mean(),
                   tail=crps_fields(x.clip(min=300), y.clip(min=300))[0].mean())
        for t in (300, 500):
            out[f"bs{t}"] = np.mean(((x >= t).mean(0) - (y >= t))**2)
    return out


def sign_test(delta):
    # Exact two-sided test. Annual sums and annual means give identical p values.
    signs = np.array(list(itertools.product((-1, 1), repeat=len(delta))))
    null = np.abs(signs @ delta)
    return np.mean(null >= null[-1] - 1e-12 * null.max())


def evaluate(args):
    table, _ = load_metadata_table(args.dataset_root)
    cases = index_samples(args.sampled_dir, table, True, args.dataset_root)
    expected = set(itertools.product(YEARS, (6, 7, 8)))
    if set(cases) != expected:
        raise ValueError(f"Test 年月不匹配 {set(cases) ^ expected}")
    _, bbox = recover_new_baseline_region()
    roster = set(next(iter(cases.values())))
    counts = {m: sum(k == m for k, _ in roster) for m in MODELS}
    if len(roster) != 60 or list(counts.values()) != [10, 20, 20, 10]:
        raise ValueError(f"成员不完整 {counts}")
    rows = []
    fixed = None
    for date, entries in sorted(cases.items()):
        if set(entries) != roster:
            raise ValueError(f"{date} 成员不一致")
        groups, y, mask = load_case(entries, args.dataset_root, bbox)
        if mask.sum() != 967 or (fixed is not None and not np.array_equal(mask, fixed)):
            raise ValueError(f"{date} 与全国 Test 固定掩膜不符，格点数 {mask.sum()}")
        fixed = mask.copy()
        edge = neighbors(mask)
        for model in MODELS:
            pairs = groups[model]
            if any(len(x) != 32 for _, _, x in pairs):
                raise ValueError(f"{date} {model} 预期每个源成员有 32 次采样")
            row = dict(model=model, year=date[0], month=date[1], cells=y.size,
                       edges=len(edge[0]), events300=int(sum(y >= 300)), events500=int(sum(y >= 500)))
            for key, fields in [
                ("raw", np.stack([r[mask] for r, _, _ in pairs])),
                ("base", np.stack([f[mask] for _, f, _ in pairs])),
                ("diff", np.concatenate([d[:, mask] for _, _, d in pairs]))]:
                row.update({key+"_"+k: v for k, v in scores(fields, y, edge, key != "base").items()})
            rows.append(row)
        print(f"{date[0]}-{date[1]:02d} 已完成", flush=True)
    return rows


def summarize(rows):
    summary, tests = [], []
    for m in MODELS:
        group = sorted([r for r in rows if r["model"] == m], key=lambda r: (r["year"], r["month"]))
        avg = {k: np.mean([r[k] for r in group]) for k in group[0] if k.startswith(("raw_", "base_", "diff_"))}
        summary.append(dict(model=m, **avg))
        for metric in TESTS:
            ref = "base" if metric in ("mse", "mae") else "raw"
            delta = np.array([r[ref+"_"+metric] - r["diff_"+metric] for r in group]).reshape(8, 3).mean(1)
            tests.append(dict(model=m, metric=metric, reference=ref, improvement=delta.mean(),
                              p=sign_test(delta), **dict(zip(map(str, YEARS), delta))))
    return summary, tests


def render(summary, tests, out, font, preview=False):
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "axes.unicode_minus": False, "font.size": 11, "pdf.fonttype": 42})

    def finish(fig, name, title, note, keys=()):
        fig.suptitle(("模拟数据预览  |  " if preview else "") + title, y=.97, fontsize=19, weight="bold")
        if keys:
            fig.legend(handles=[Patch(color=COLORS[k], label=LABEL[k]) for k in keys],
                       loc="upper center", bbox_to_anchor=(.5,.89), ncol=len(keys), frameon=False)
        fig.text(.5, .035, note, ha="center", fontsize=10, color="#34475A")
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=180, facecolor="white")
        plt.close(fig)

    def bars(ax, metric, title, keys, digits):
        y = np.arange(4)
        width = .72/len(keys)
        for i, k in enumerate(keys):
            vals = [r[k+"_"+metric] for r in summary]
            rects = ax.barh(y+(i-(len(keys)-1)/2)*width, vals, height=.91*width, color=COLORS[k])
            ax.bar_label(rects, fmt=f"%.{digits}f", padding=4, fontsize=9)
        ax.set_yticks(y, MODELS)
        ax.invert_yaxis()
        ax.set_title(title, pad=12, fontsize=13)
        ax.margins(x=.16 if metric == "pcc" else .27)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.18)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.locator_params(axis="x", nbins=5)

    pair = ["raw", "diff"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.subplots_adjust(left=.082, right=.99, top=.73, bottom=.15, wspace=.38)
    for ax, (metric, title, d) in zip(axes, [
        ("bs300", "月降水 ≥ 300 毫米的布里尔评分", 5),
        ("bs500", "月降水 ≥ 500 毫米的布里尔评分", 5),
        ("tail", "尾部 CRPS（毫米/月）", 3)]):
        bars(ax, metric, title, pair, d)
    finish(fig, "01_extremes", "极端降水预报  |  三项评分均越低越好",
           "全国 Test · 24 个月 · 共同有效格点等权  |  尾部 CRPS 将观测及各成员低于 300 毫米/月的值统一抬至 300。", pair)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    fig.subplots_adjust(left=.095, right=.98, top=.74, bottom=.14, wspace=.32)
    bars(axes[0], "pcc", "集合均值与 GPCC 的空间相关系数（越高越好）", list(COLORS), 3)
    bars(axes[1], "vs", "相邻格点变差函数评分（越低越好）", pair, 3)
    finish(fig, "02_spatial", "降水空间分布与相邻格点差异",
           "全国 Test · 逐月计算后取 24 个月均值  |  变差函数评分采用 0.5 阶绝对差，水平和垂直相邻格点对等权。", list(COLORS))

    fig, ax = plt.subplots(figsize=(13, 5.5))
    fig.subplots_adjust(left=.13, right=.98, top=.75, bottom=.21)
    values = np.array([t["p"] for t in tests]).reshape(4, -1)
    direction = np.sign([t["improvement"] for t in tests]).reshape(values.shape)
    ax.imshow(direction * np.where(values < .05, 1, .22), cmap="BrBG", vmin=-1.25, vmax=1.25, aspect="auto")
    for (i, j), p in np.ndenumerate(values):
        label = {1:"改善", -1:"变差", 0:"持平"}[direction[i,j]]
        ax.text(j, i, f"{label}\np = {p:.4f}", ha="center", va="center",
                color="white" if p < .05 else "#203044")
    ax.set_xticks(range(7), ["均方误差", "平均绝对误差", "CRPS", "布里尔 ≥300", "布里尔 ≥500", "尾部 CRPS", "变差函数评分"])
    ax.set_yticks(range(4), MODELS)
    ax.tick_params(length=0, pad=8)
    ax.axvline(1.5, color="white", lw=4)
    ax.spines[:].set_visible(False)
    ax.set_title("前两列对比冻结 ResUNet，后五列对比原始 NMME   |   深色表示双侧 p < 0.05", pad=14)
    finish(fig, "03_significance", "扩散订正的统计显著性  |  逐模式配对检验",
           "以 8 个夏季为配对单位，枚举全部 256 种符号翻转。方向取决于平均评分差，p 值未做多重比较校正。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT/"train/DataSetForDL1207")
    parser.add_argument("--sampled-dir", type=Path, default=RUN/"sampled/Test")
    parser.add_argument("--output-dir", type=Path, default=RUN/"figures/Test_extra")
    parser.add_argument("--font", type=Path, default=BUNDLED_CJK_FONT)
    args = parser.parse_args()
    data = evaluate(args)
    summary, tests = summarize(data)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("monthly", data), ("summary", summary), ("significance", tests)]:
        write_csv(out / (name+".csv"), rows)
    render(summary, tests, out, args.font)
    print(out)

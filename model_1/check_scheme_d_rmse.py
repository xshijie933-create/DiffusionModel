"""核对 model_1 冻结预测与方案 D Step5 的东部有效格点和 RMSE。"""

import argparse
import json
from pathlib import Path

import numpy as np

from .run_paths import DIFFUSION_ROOT
from .step1frozen_resunet import file_sha256


def compare_predictions(prediction_dir, step5_dir, *, atol=1e-4):
    report = json.loads((step5_dir / "metrics.json").read_text(encoding="utf-8"))
    if report.get("loss_region") != "east_china" or report.get("target_region") != "global":
        raise ValueError("请选择方案 D 的 Step5 测试结果目录")
    with np.load(step5_dir / "Exp3Outcome.npz", allow_pickle=False) as outcome:
        names = outcome["sample_name"].tolist()
        real, model, mask = (outcome[key] for key in ("real", "model", "valid_mask"))
        region, lat, lon = (outcome[key] for key in ("region_mask", "lat", "lon"))
    if len(names) != len(set(names)) or real.shape != model.shape or real.shape != mask.shape:
        raise ValueError("Step5 输出的样本名或空间场异常")
    expected = {f"prediction_{Path(name).stem}.npz" for name in names}
    missing = expected - {path.name for path in prediction_dir.glob("prediction_*.npz")}
    if missing:
        raise FileNotFoundError(f"缺少 {len(missing)} 个冻结预测，例如 {min(missing)}")
    source_dir = Path(report["test_dataset_dir"]).resolve()
    checkpoint = Path(report["checkpoint"]).resolve()
    checkpoint_sha256 = file_sha256(checkpoint)
    total, count, max_gap = 0.0, 0, 0.0
    for i, name in enumerate(names):
        path = prediction_dir / f"prediction_{Path(name).stem}.npz"
        with np.load(path, allow_pickle=False) as frozen:
            if (Path(frozen["source_file"].item()).resolve() != source_dir / name
                    or Path(frozen["checkpoint_file"].item()).resolve() != checkpoint
                    or frozen["checkpoint_sha256"].item() != checkpoint_sha256
                    or frozen["normalization_sha256"].item() != report["normalization_sha256"]):
                raise ValueError(f"{name}: 源样本、权重或归一化与 Step5 不一致")
            rows, cols = frozen["target_rows"], frozen["target_cols"]
            indices = np.ix_(rows, cols)
            np.testing.assert_array_equal(rows - 90, lat, err_msg=name)
            np.testing.assert_array_equal(cols, lon, err_msg=name)
            np.testing.assert_array_equal(frozen["prediction_mask"][0][indices], region, err_msg=name)
            valid = frozen["observation_mask"][0][indices]
            observed = frozen["observation"][0][indices]
            predicted = frozen["prediction"][0][indices]
        np.testing.assert_array_equal(valid, mask[i], err_msg=name)
        np.testing.assert_array_equal(observed[valid], real[i][valid], err_msg=name)
        if not valid.any():
            continue
        np.testing.assert_allclose(predicted[valid], model[i][valid], rtol=0, atol=atol, err_msg=name)
        max_gap = max(max_gap, float(np.abs(predicted[valid] - model[i][valid]).max()))
        total += float(np.square(predicted[valid].astype(np.float64) - observed[valid]).sum())
        count += int(valid.sum())

    reference = report["model"]
    if not count or count != reference["valid_points"]:
        raise ValueError(f"有效格点计数不一致，冻结预测 {count}，Step5 {reference['valid_points']}")
    rmse = float(np.sqrt(total / count))
    np.testing.assert_allclose(rmse, reference["rmse"], rtol=0, atol=atol)
    return rmse, reference["rmse"], count, max_gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step5-dir", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, default=DIFFUSION_ROOT / "prediction" / "Test")
    parser.add_argument("--atol", type=float, default=1e-4, help="格点预测及 RMSE 的绝对容差，单位 mm/月")
    args = parser.parse_args()
    rmse, reference, count, max_gap = compare_predictions(
        args.prediction_dir, args.step5_dir, atol=args.atol,
    )
    print(f"冻结 RMSE {rmse:.8f}，方案 D Step5 RMSE {reference:.8f} mm/月")
    print(f"共同有效格点 {count}，最大预测差 {max_gap:.8g} mm/月，核对通过")


if __name__ == "__main__":
    main()

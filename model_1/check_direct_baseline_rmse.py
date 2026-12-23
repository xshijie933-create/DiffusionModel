"""Score NMME, frozen ResUNet and diffusion with the original Step5 mask."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluate_final_results import _sample_arrays
from .evaluate_nmme_dispersion import load_metadata_table
from .plot_test_by_model import align_source, index_samples


def file_stats(source, prediction_file, sampled_file, sample_index):
    with np.load(source, allow_pickle=False) as raw, np.load(prediction_file, allow_pickle=False) as frozen:
        if Path(str(frozen['source_file'].item())).resolve() != source.resolve():
            raise ValueError(f'预测来源不匹配：{prediction_file}')
        rows, cols = frozen['target_rows'], frozen['target_cols']
        grid = np.ix_(rows, cols)
        prediction = frozen['prediction'][0][grid]
        nmme = raw['X'][0].astype(np.float32)
        observation = raw['Y'].astype(np.float32)
        if nmme.shape == (181, 360):
            nmme = nmme[grid]
        if observation.shape == (181, 360):
            observation = observation[grid]
        checkpoint = str(frozen['checkpoint_file'].item())
        norm = str(frozen['normalization_sha256'].item())

    valid = (np.isfinite(observation) & (observation != -99999)
             & np.isfinite(nmme) & np.isfinite(prediction))
    with np.load(sampled_file, allow_pickle=False) as sampled:
        draws, sample_mask, sample_base, sample_obs = _sample_arrays(
            sampled['corrected_members'], sampled['valid_mask'], sampled['prediction'],
            sampled['observation'], sample_index,
        )
        if len(draws) != 32:
            raise ValueError(f'{sampled_file.name}：预期 32 个扩散成员，实际 {len(draws)}')
        lat, lon = sampled.get('latitude'), sampled.get('longitude')
        if sample_mask.shape == valid.shape:
            if lat is not None and not np.array_equal(lat.reshape(-1), rows - 90):
                raise ValueError(f'{sampled_file.name}：纬度与 Step1 不一致')
            if lon is not None and not np.array_equal(lon.reshape(-1), cols):
                raise ValueError(f'{sampled_file.name}：经度与 Step1 不一致')
        if draws.shape[1:] == (181, 360):
            draws = draws[:, rows[:, None], cols]
        sample_mask, sample_base, sample_obs = (
            align_source(field, valid.shape, None, None, rows, cols)
            for field in (sample_mask, sample_base, sample_obs)
        )
    available = sample_mask.astype(bool) & np.isfinite(draws).all(axis=0)
    if np.any(valid & ~available):
        raise ValueError(f'{sampled_file.name}：扩散缺少 {np.count_nonzero(valid & ~available)} 个原版 Step5 有效格点')
    if not (np.allclose(sample_obs[valid], observation[valid], rtol=1e-6, atol=1e-5)
            and np.allclose(sample_base[valid], prediction[valid], rtol=1e-6, atol=1e-5)):
        raise ValueError(f'{sampled_file.name}：Step6 观测或冻结预测与源文件不一致')
    truth = observation[valid].astype(np.float64)
    fields = (nmme[valid].astype(np.float64), prediction[valid].astype(np.float64),
              draws[:, valid].mean(axis=0, dtype=np.float64))
    sse = [float(np.square(field - truth).sum()) for field in fields]
    return sse, truth.size, checkpoint, norm


def main():
    root = Path('/mnt/training/xiesj/master')
    dataset = root / 'train/DataSetForDL1207/Test'
    run = root / 'baseline/MODEL/model_1/DataSetForDL1207/legacy_20261201'
    files = sorted(dataset.glob('sample_*.npz'))
    if len(files) != 1440:
        raise ValueError(f'预期 1440 个 Test 文件，实际 {len(files)}：{dataset}')

    table, _ = load_metadata_table(dataset.parent)
    cases = index_samples(run / 'sampled/Test', table, True, dataset.parent)
    entries = {}
    for case in cases.values():
        for (model, _), (path, index, name) in case.items():
            if name in entries:
                raise ValueError(f'重复的采样源文件：{name}')
            entries[name] = (model, path, index)
    if set(entries) != {source.name for source in files}:
        raise ValueError('Step6 两分片的源文件与原始 Test 文件不一致')

    totals = defaultdict(lambda: np.zeros(5, dtype=np.float64))
    checkpoints, norms = set(), set()
    for source in files:
        model, path, index = entries[source.name]
        sse, points, checkpoint, norm = file_stats(
            source, run / 'prediction/Test' / f'prediction_{source.name}', path, index,
        )
        totals[model] += [*sse, points, 1]
        checkpoints.add(checkpoint)
        norms.add(norm)

    overall = np.sum(list(totals.values()), axis=0)
    if not overall[3] or len(checkpoints) != 1 or len(norms) != 1:
        raise ValueError('有效格点为空，或权重、归一化来源不唯一')
    print('原版 Step5 池化 RMSE（毫米/月）')
    print(f'{"模式":<14} {"文件数":>8} {"有效格点":>10} {"NMME":>12} {"ResUNet":>12} {"扩散":>12} {"扩散−ResUNet":>16}')
    for name, values in [*sorted(totals.items()), ('Test 合计', overall)]:
        nmme, frozen, diffusion = np.sqrt(values[:3] / values[3])
        print(f'{name:<14} {int(values[4]):>8d} {int(values[3]):>10d} '
              f'{nmme:>12.6f} {frozen:>12.6f} {diffusion:>12.6f} {diffusion - frozen:>+16.6f}')
    nmme, frozen, diffusion = np.sqrt(overall[:3] / overall[3])
    print(f'相对历史冻结基线 54.042873：NMME {nmme - 54.042873:+.6f} | '
          f'冻结 {frozen - 54.042873:+.6f} | 扩散 {diffusion - 54.042873:+.6f} mm/月')
    if round(float(frozen), 6) != 54.042873:
        print('注意：本次未复现历史冻结基线，请核对有效格点数、权重和归一化。')
    print(f'权重: {next(iter(checkpoints))}')
    print(f'归一化 SHA-256: {next(iter(norms))}')


if __name__ == '__main__':
    main()

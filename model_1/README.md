# model_1 D1 中国东部残差扩散

默认样本为 `train/DataSetForDL_Global`，冻结基线取
`baseline/global_resunet/runs_d` 下最近更新的正式权重。实验产物保存于
`/mnt/training/xiesj/master/model_1`。用 `BASELINE_TEST_RUN_DIR`
固定本轮训练的 ResUNet 运行目录，Train、Valid、Test 均使用其中同一份权重。
归一化取绑定的快照，Step1 复用方案 D 的全球前向和 checkpoint 东部掩膜。

## 先核对冻结预测

加载服务器 CANN 环境后，在 `master/code/V1` 下设置变量。
`run` 填方案 D 的实际训练目录，`test_result` 填其 Step5 的 `test_*` 结果目录。
`--batch-size` 应与直接 Step5 相同，默认均为 8。

```bash
cd /mnt/training/xiesj/master/code/V1
py=../../.venv/bin/python
root=/mnt/training/xiesj/master
run=/path/to/train_run
test_result=/path/to/train_run/test_result
export BASELINE_TEST_RUN_DIR="$run"
out=${FROZEN_RESUNET_MODEL1_OUTPUT_ROOT:-$root/model_1}
```

```bash
$py -m MODEL.model_1.step1frozen_resunet --device npu:1
$py -m MODEL.model_1.check_scheme_d_rmse --step5-dir "$test_result"
```

核对脚本检查源样本、权重、归一化、坐标、国界与有效掩膜，并比较逐点预测
及按全部有效样本格点汇总的 RMSE。

## 中国东部残差与扩散训练

冻结预测核对通过后，生成 Train、Valid 的预测。Step2 用 Train 拟合残差尺度，
Valid 和 Test 复用该尺度。条件包含 1 通道基线预测及整个东部外接框内的
8 通道 NMME 场，损失只在东部有效格点计算。扩散 U-Net 使用 64 基础通道。

```bash
data=$root/train/DataSetForDL_Global
$py -m MODEL.model_1.step1frozen_resunet --sample "$data/Train" --device npu:1
$py -m MODEL.model_1.step1frozen_resunet --sample "$data/Valid" --device npu:1
$py -m MODEL.model_1.step2acc_residual
$py -m MODEL.model_1.step2acc_residual --input "$out/prediction/Valid" --output-dir "$out/residual/valid" --scale-json "$out/residual/train/residual_scale.json"
$py -m MODEL.model_1.step5diffusion --device npu:1 --world-size 1
```

训练完成后的测试与汇总。示例用 `--alpha-spread 1` 保留原始扩散集合离散度。

```bash
$py -m MODEL.model_1.step2acc_residual --input "$out/prediction/Test" --output-dir "$out/residual/test" --scale-json "$out/residual/train/residual_scale.json"
$py -m MODEL.model_1.step6sample --input "$out/residual/test" --output-dir "$out/sampled/Test" --num-samples 32 --alpha-spread 1 --device npu:1
$py -m MODEL.model_1.evaluate_final_results --sampled "$out/sampled/Test" --output "$out/evaluation"
```

## 历史 DataSetForDL1207 的 NMME 集合离散度评估

`evaluate_nmme_dispersion.py` 直接读取 model_1 使用的数据集，将同一模式、同一
目标年/月的原始 `X[0]` 成员组成集合。四个 NMME 来源模式分别计算，不会混成
多模式集合。它输出标准 CRPS、fair CRPS、集合均值 RMSE、RMS spread、离散技巧
比、90% 覆盖率、区间宽度和集合外比例；模式间统一使用跨模式共同有效格点。
全国网格复用生成 GPCC 标签时的 `ChinaGrid`。已核验的 DataSetForDL1207 全国区域为
纬度 19--53°N、经度 74--134°E。如样本保存了 `target_rows/target_cols`，则优先使用
文件内索引。`summary.json` 记录实际使用的回退坐标。

```bash
cd /mnt/training/xiesj/master/code/V1
../../.venv/bin/python -m MODEL.model_1.evaluate_nmme_dispersion \
  --dataset /mnt/training/xiesj/master/train/DataSetForDL1207/Test \
  --output /mnt/training/xiesj/master/model_1/nmme_dispersion_test
```

结果写入 `summary.json`、`by_model.csv`、`by_model_case.csv` 和
`nmme_model_diagnostics.png`。CRPSS 需要明确且独立的参考集合，因此脚本不会
用测试集自身临时构造气候态参考并报告一个可能泄漏信息的 CRPSS。


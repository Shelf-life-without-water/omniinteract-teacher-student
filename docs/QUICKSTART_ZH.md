# 快速复现

## 0. 前置条件

- Linux x86_64；
- NVIDIA GPU；
- CUDA 12.8 驱动兼容环境；
- 至少一张可容纳 MiniCPM-o 4.5 的 GPU；C7 真并行建议两张；
- Conda/Miniforge；
- 对 gated Hugging Face 数据已接受许可证。

## 1. 解压并注入路径

```bash
unzip minicpmo_av_validation_code_v1.2.zip
cd minicpmo_av_validation_code_v1.2
bash scripts/configure_prefix.sh --prefix /absolute/storage/prefix
```

`--prefix` 是父目录，代码会统一在其下使用 `fd_omni/`。不要手工搜索替换项目源文件。

## 2. 环境与数据

```bash
sudo bash environment/setup_system.sh
bash environment/create_envs.sh
bash environment/verify_envs.sh
export HF_TOKEN=YOUR_TOKEN
bash download/download_all.sh
bash download/verify_downloads.sh
```

## 3. 清单与预检

```bash
bash scripts/build_stratified25_manifest.sh
bash scripts/preflight.sh
```

确认 `preflight.json` 中模型路径、统一处理器 API、数据总数与 ffmpeg 均通过。

## 4. 首轮无训练实验

```bash
GPU_ID=0 bash scripts/run_stage_a.sh
S2_CALIBRATION_ROOT=/absolute/path/to/disjoint_baseline_outputs GPU_ID=0 \
  bash scripts/calibrate_s2.sh
GPU_ID=0 bash scripts/run_stage_b.sh
GPU_ID=0 bash scripts/run_stage_c_probes.sh
bash scripts/evaluate_all.sh
```

## 5. 训练实验

```bash
export TRAIN_MANIFEST=/absolute/path/to/disjoint_train_manifest.jsonl
export TRAIN_DATASET_ROOT=/absolute/path/to/train_dataset_root
export TRAIN_TAG=kd_train_v1
bash scripts/collect_training_caches.sh
export TRAIN_CACHE_ROOT="${FD_ROOT}/fd_omni/cache/component_validation_v1/training/${TRAIN_TAG}"
bash scripts/run_stage_c_training.sh
```

程序会拒绝训练清单与 `omniinteract_stratified25.jsonl` 发生任何可识别重叠。隐藏的 `unsafe_allow_overlap` 仅供单元测试，不能用于报告结果。

## 6. 官方评测

```bash
export JUDGE_API_URL=https://your-endpoint/v1
export JUDGE_API_MODEL=your-model
export JUDGE_API_KEY=YOUR_KEY
bash scripts/evaluate_one.sh baseline --official-dry-run
bash scripts/evaluate_one.sh baseline --official
```

## 7. 最小接口检查

在没有模型和真实数据的 CI 中：

```bash
python -m pip install -e '.[media,eval,dev]'
python -m pytest
```

端到端 mock 测试会生成临时视频、运行三种配置、验证清单锁与输出 schema。

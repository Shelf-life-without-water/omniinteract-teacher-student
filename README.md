# MiniCPM-o 4.5 音视频教师—学生《验证实验》代码包

本仓库实现一套**路径可移植、参数可比较、结论可归因**的验证流水线，覆盖：

- T0 / B0 / B1：高时间分辨率 causal teacher、低成本 student 与 Vanilla KD；
- C1–C7：分区一致性、平衡 AV 蒸馏、Fixed-K token、视觉特征复用、latent plan、continuation、fast/slow 双路径；
- S1–S2：exact-prefix 复用审计与 interruption state switch；
- OmniInteract 官方评测适配、局部性能/时延统计、bootstrap 置信区间与统一结果表。

所有主验证实验都读取同一份锁定清单：**OmniInteract 250 条中的规范化分层固定 25 条**。实验 YAML 只覆盖目标变量；seed、解码、attention、视觉尺寸、滑窗、计时方法与日志字段统一写在 `configs/protocol.yaml`。

> **科学边界**：这 25 条用于快速验证和组件筛选，不用于蒸馏训练。B1、C1、C2、C5、C6 的训练入口默认要求另一份与评测清单完全不相交的训练清单，并执行 sample-id、媒体哈希和注释哈希重叠检查。25 条结果不能替代最终 250 条、多个 seed 与独立训练集上的正式结论。

## v1.5 training protocol

The repository now uses external, family-specific training pools and a locked two-stage protocol:

1. compare all variants inside one component on the same deterministic pilot train/dev manifests;
2. select the winner using external dev only;
3. train only that winner on the corresponding full family manifest;
4. keep OmniInteract-25 and OmniInteract-250 evaluation-only.

Four GPUs are used for cache sharding and parallel pilot variants. See `docs/TWO_STAGE_TRAINING.md`.

Training-data availability can be checked before downloading:

```bash
bash download/verify_training_datasets.sh
```

Download missing external corpora:

```bash
DOWNLOAD_LARGE_TRAINING_DATA=1 \
TRAIN_DATASETS=instructs2s_200k,relays2s,omnivideo_100k,futureomni_off,humdial \
  bash download/download_training_datasets.sh
```

Prepare and run the two stages:

```bash
bash scripts/prepare_external_training_pool.sh
bash scripts/prepare_component_training_manifests.sh
GPU_IDS=0,1,2,3 bash scripts/run_four_gpu_pilot.sh
GPU_IDS=0,1,2,3 bash scripts/run_four_gpu_full.sh
```

## 1. 仓库结构

```text
configs/                 统一协议、路径模板、单实验与套件 YAML
download/                模型、仓库、所有已列数据集的正常下载脚本
environment/             三个隔离 Conda 环境与 Dockerfile
scripts/                 从配置前缀到 A/B/C/D 阶段、训练与评测的一键入口
src/minicpmo_validation/ 模型后端、严格因果流、组件、KD、评测和日志
manifests/               只存清单说明；实际清单写到工作空间
docs/                    协议、实验矩阵、训练、结果字段、出处与兼容性
tests/                   配置、清单、组件、loss、mock 端到端与可移植性测试
tools/                   preflight、上游 API 探测、哈希、路径扫描与结果表
```

## 2. 解压与配置路径前缀

```bash
unzip minicpmo_av_validation_code_v1.2.zip
cd minicpmo_av_validation_code_v1.2

# prefix 是“将要包含 fd_omni/ 的绝对目录”
bash scripts/configure_prefix.sh --prefix /absolute/storage/prefix
```

该命令只生成本地 `.env` 和 `configs/paths.local.yaml`，不会改动受版本控制的路径模板。实际工作空间为：

```text
/absolute/storage/prefix/fd_omni/
```

检查生成结果：

```bash
cat .env
cat configs/paths.local.yaml
```

## 3. 配置环境

### 3.1 主机方式

```bash
sudo bash environment/setup_system.sh
bash environment/create_envs.sh
bash environment/verify_envs.sh
```

环境被隔离为：

- `minicpmo-infer`：MiniCPM-o 4.5 推理与 trace；
- `minicpmo-train`：缓存式 residual/slot 蒸馏验证；
- `omniinteract-eval`：官方 OmniInteract ASR、对齐和裁判评测，避免依赖冲突。

### 3.2 Docker 方式

```bash
docker build -f environment/Dockerfile.infer -t minicpmo-av-infer:1.0 .
docker build -f environment/Dockerfile.eval  -t minicpmo-av-eval:1.0 .
```

## 4. 下载模型、仓库和数据

```bash
# 对 gated Hugging Face 资源，先在网页接受条款，再设置：
export HF_TOKEN=YOUR_TOKEN

bash download/download_all.sh
bash download/verify_downloads.sh
```

下载脚本使用正常 GitHub、Hugging Face 与 Google Drive 地址，不包含代理或区域加速。默认下载：

- MiniCPM-o 4.5；
- OmniInteract 与官方适配仓库；
- JointAVBench；
- Full-Duplex-Bench v1/v1.5 和 v3；
- HumDial-FDBench；
- InstructS2S-Eval；
- DAVE；
- Daily-Omni；
- VideoFDB（gated，未授权时明确跳过）；
- Qwen3-ASR 与 ForcedAligner（官方 OmniInteract 评测需要）；
- 先前使用过的对照仓库与可选 vLLM-Omni PR 快照。

外部训练池默认不下载。InstructS2S-200K、RelayS2S 和 OmniVideo-100K 均需显式启用：

```bash
DATASETS=instructs2s_200k DOWNLOAD_LARGE_TRAINING_DATA=1 \
  bash download/download_datasets.sh
```

## 5. 冻结统一分层固定 25 条

> **Leakage policy:** OmniInteract 的全部 250 条均为冻结测试集。分层 25 条只用于 smoke/debug；不得用于训练、验证、S2 校准、早停、调参或 checkpoint 选择。正式结果必须在全部 250 条上运行。


```bash
bash scripts/build_stratified25_manifest.sh
bash scripts/preflight.sh
```

生成：

```text
${FD_ROOT}/fd_omni/manifests/omniinteract_all250.jsonl
${FD_ROOT}/fd_omni/manifests/omniinteract_stratified25.jsonl
${FD_ROOT}/fd_omni/manifests/omniinteract_stratified25.jsonl.sha256
${FD_ROOT}/fd_omni/manifests/omniinteract_stratified25.selection.json
```

统一 25 条采用固定分层比例：`1q1a=15`、`1q1a_math=6`、`1qna=4`。每个子集内用 `SHA256("42\0" + sample_id)` 做跨平台确定性无放回采样，选中后按子集顺序和自然数字 ID 输出。程序要求总数严格为 250；缺文件、重复 ID、quota 不符、映射错误或哈希不一致都会停止。所有方法读取同一份 manifest 和同一 SHA-256。

## 6. 依次运行验证实验

### A：无训练效率组件

```bash
bash scripts/run_stage_a.sh
S2_CALIBRATION_ROOT=/absolute/path/to/disjoint_baseline_outputs \
  bash scripts/calibrate_s2.sh
```

运行 baseline、C4-Visual、C4-AV、C3-K2/4/8/16、S1；随后从与 stratified25 不相交的 calibration baseline trace 校准 S2 perception vector 并验证 S2。

### B：Teacher–Student 基础诊断

```bash
bash scripts/run_stage_b.sh
```

运行：

- `t0_hr250_v4_full`；
- `b0_lr500_v1_reduced`；
- `b0_lr1000_v1_reduced`；
- T0/B0 同一物理 prefix 的 hidden/logit/action/latency 对齐探针。

### C：专用蒸馏信号的未训练探针

```bash
bash scripts/run_stage_c_probes.sh
```

运行 C1 partition、C2 A-only/V-only/AV、C5 plan proxy 和 C6 continuation proxy。若分层固定 25 条没有 interruption，C6 会显式标记不可估计，不会伪造分数。

### C：有独立训练清单时训练验证 adapter

```bash
export TRAIN_MANIFEST=/absolute/path/to/external_train_manifest.jsonl
export TRAIN_DATASET_ROOT=/absolute/path/to/external_dataset_root
export TRAIN_TAG=kd_train_v1
bash scripts/collect_training_caches.sh

export TRAIN_CACHE_ROOT="${FD_ROOT}/fd_omni/cache/component_validation_v1/training/${TRAIN_TAG}"
bash scripts/run_stage_c_training.sh
```

可以只训练一个组件：

```bash
TRAIN_MANIFEST="$TRAIN_MANIFEST" TRAIN_CACHE_ROOT="$TRAIN_CACHE_ROOT" \
  bash scripts/train_validation_adapter.sh c1_partition_full
```

默认实现训练小型 residual/slot validation adapter，冻结 MiniCPM-o 基座，用于验证蒸馏信号是否可利用；这不是对官方模型全参数训练脚本的冒充。详见 `docs/TRAINING_AND_CACHES.md`。

### D：Fast/Slow 并行路径

```bash
FAST_GPU=0 SLOW_GPU=1 bash scripts/run_stage_d.sh
```

两个进程共享同一分层固定 25 条清单，fast/slow 各自锁定配置，并用非阻塞 handoff trace 合并结果。只有一张 GPU 时，可分别运行 `c7_fast_only`、`c7_slow_only`，不要把串行执行误报为并行延迟。

### 一键入口

```bash
# 默认执行 A、S2、B、C probes 和本地汇总；不默认训练、不默认双 GPU C7。
bash scripts/run_all_validation.sh

# 具备训练清单和双 GPU 时：
RUN_TRAINING=1 RUN_C7=1 \
TRAIN_MANIFEST="$TRAIN_MANIFEST" TRAIN_CACHE_ROOT="$TRAIN_CACHE_ROOT" \
FAST_GPU=0 SLOW_GPU=1 \
  bash scripts/run_all_validation.sh
```

## 7. 单独运行、续跑与覆盖

```bash
# 单组件
GPU_ID=0 bash scripts/run_one.sh c3_fixedk_k8

# 只运行少量样本做接口 smoke；正式表格不得与 25 条结果混用
LIMIT=2 GPU_ID=0 bash scripts/run_one.sh baseline

# 覆盖已有同配置结果
OVERWRITE=1 GPU_ID=0 bash scripts/run_one.sh baseline
```

结果续跑前会校验：experiment config hash、manifest SHA-256、sample ID、视频哈希与注释哈希。不同清单或不同配置不能误用旧缓存。

## 8. 评测

### 8.1 本地性能、时延与行为统计

```bash
bash scripts/evaluate_one.sh baseline
bash scripts/evaluate_all.sh
```

汇总表：

```text
${FD_ROOT}/fd_omni/outputs/component_validation_v1/tables/local_metrics.csv
${FD_ROOT}/fd_omni/outputs/component_validation_v1/tables/local_metrics.md
```

### 8.2 官方 OmniInteract 评测

```bash
export JUDGE_API_URL=https://your-openai-compatible-endpoint/v1
export JUDGE_API_MODEL=your-judge-model
export JUDGE_API_KEY=YOUR_KEY

# 先检查将调用的上游命令
bash scripts/evaluate_one.sh baseline --official-dry-run

# 正式执行 ASR、forced alignment 与官方评价
EVAL_GPU_IDS=0 EVAL_WORKERS=1 \
  bash scripts/evaluate_one.sh baseline --official
```

官方仓库接口发生变化时，适配器会做版本/路径检查并失败退出，而不是静默退回非等价指标。详见 `docs/UPSTREAM_COMPATIBILITY.md`。

## 9. 输出与比较原则

每个实验目录至少包含：

```text
resolved_config.yaml
run_environment.json
batch_summary.json
samples/<sample_id>/trace.jsonl
samples/<sample_id>/sample_summary.json
samples/<sample_id>/responses.jsonl
samples/<sample_id>/output.wav
samples/<sample_id>/captures/*.safetensors
eval/local_eval.json
```

最重要的归因规则：

- C3/C4/S1/S2 与同一个未训练 baseline 比；
- B1 先与 B0 比，再计算 Teacher Gap Recovery；
- C1/C2/C5/C6 与同一个 B1 比；
- C5/C6 必须同时报告 slot-only control；
- 首音频、p50/p95 step latency 与质量指标必须来自同一 25 条、同一机器、同一 protocol hash；
- 25 条为筛选结果，正式论文结论需再跑全 250、多个 seed 和独立训练数据。

## 10. 代码质量检查

```bash
python tools/check_no_private_paths.py .
python -m ruff check src tests tools environment/verify_env.py
python -m pytest
python -m compileall -q src tools tests
find scripts download environment -name '*.sh' -print0 | xargs -0 -n1 bash -n
```

仓库内不包含任何机器私有绝对路径；所有运行目录由 `FD_ROOT` 注入。

更多说明：

- [快速复现中文说明](docs/QUICKSTART_ZH.md)
- [科学协议](docs/SCIENTIFIC_PROTOCOL.md)
- [实验矩阵](docs/EXPERIMENT_MATRIX.md)
- [训练与缓存](docs/TRAINING_AND_CACHES.md)
- [数据下载与许可证](docs/DATASETS.md)
- [结果字段](docs/RESULT_SCHEMA.md)
- [完整公开逐模块运行指令](RUN_MODULES_PUBLIC_REPRO.txt)
- [论文与上游出处](docs/SOURCES.md)
- [上游兼容性](docs/UPSTREAM_COMPATIBILITY.md)


## Formal OmniInteract-250 evaluation

```bash
GPU_ID=0 bash scripts/run_one_full250.sh baseline
FULL250_OUTPUTS="${FD_ROOT}/fd_omni/outputs/component_validation_full250" \
  bash scripts/evaluate_all_full250.sh
```

For a trained adapter, pass the generated YAML path to `run_one_full250.sh`.


外部训练数据的完整说明见 [`docs/TRAINING_DATASETS.md`](docs/TRAINING_DATASETS.md)。

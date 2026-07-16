# 数据下载与许可证注意事项

`download/download_all.sh` 只调用公开的 Git、Hugging Face CLI、gdown 和 unzip/tar，不包含镜像、代理或下载加速。

| 资源 | 下载方式 | 默认 | 说明 |
|---|---|---:|---|
| OmniInteract | Hugging Face `lucky-lance/OmniInteract`, revision `e195f75` | 是 | 解压 `data.tar.gz`，主实验使用 |
| JointAVBench | Hugging Face `WayneZENG/JointAVBench` | 是 | 辅助 AV 诊断；主 stratified25 不混入 |
| Full-Duplex-Bench v1/v1.5 | 官方 GitHub 仓库 | 是 | 链接到仓库数据目录 |
| Full-Duplex-Bench v3 | 官方 Google Drive 文件 | 是 | `gdown --fuzzy` 正常下载 |
| HumDial-FDBench | Hugging Face `ASLP-lab/HumDial-FDBench` | 是 | 辅助全双工评测 |
| InstructS2S-Eval | Hugging Face `ICTNLP/InstructS2S-Eval` | 是 | 辅助 instruction-following 评测 |
| InstructS2S-200K | Hugging Face `ICTNLP/InstructS2S-200K` | 否 | 345 GB，需显式确认 |
| RelayS2S training corpus | Hugging Face `mailong225/speech_to_speech` | 否 | 227 GB，需显式大数据开关 |
| OmniVideo-100K | Hugging Face `MiG-NJU/OmniVideo-100K` | 否 | 52.9 GB，C2/C5 AV训练 |
| FutureOmni OFF 7K | Hugging Face + 官方 Google Drive | 否 | 7K标注和训练视频 |
| DAVE | Hugging Face / 官方 GitHub | 是 | 原子 AV 诊断 |
| VideoFDB | Hugging Face `nvidia/video-full-duplex-benchmark` | 尝试 | gated；未授权时跳过 |
| Daily-Omni | Hugging Face `liarliar/Daily-Omni` | 是 | AV reasoning 辅助评测 |

## 选择下载内容

```bash
DATASETS=omniinteract,jointavbench,dave bash download/download_datasets.sh
MODELS=minicpmo,qwen3_asr,qwen3_aligner bash download/download_models.sh
```

## Gated 数据

在 Hugging Face 网页接受对应许可证后：

```bash
export HF_TOKEN=YOUR_TOKEN
bash download/download_datasets.sh
```

脚本不会绕过任何访问控制。

## 完整性

模型和关键数据写 tree hash/provenance 到：

```text
${FD_ROOT}/fd_omni/provenance/
```

正式实验归档应保留下载时解析出的 Git commit、Hugging Face revision 和 manifest hashes。各数据集保留其原始许可证；本仓库的 Apache-2.0 只覆盖本仓库原创代码。

## 外部训练数据

完整下载、解包和统一清单准备见 `docs/TRAINING_DATASETS.md`。

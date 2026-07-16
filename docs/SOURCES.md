# 方法出处、篇名与上游仓库

本代码只迁移可检验思想，不声称复现跨领域论文的完整训练管线。代码中的具体 same-prefix 定义、CrossTerm、fixed four-slot continuation 与实验归因由本项目实现。

## 基础模型与评测

- **MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction** — MiniCPM-o 4.5 基础模型。论文：`https://arxiv.org/abs/2604.27393`；模型：`https://huggingface.co/openbmb/MiniCPM-o-4_5`；Demo：`https://github.com/OpenBMB/MiniCPM-o-Demo`。
- **OmniInteract: Benchmarking Real-World Streaming Interaction for Real-Time Omnimodal Assistants** — 主验证集与官方评测。论文：`https://arxiv.org/abs/2605.26485`；仓库：`https://github.com/Lucky-Lance/OmniInteract`；数据：`https://huggingface.co/datasets/lucky-lance/OmniInteract`。
- **Distilling the Knowledge in a Neural Network** — Vanilla logit KD。`https://arxiv.org/abs/1503.02531`。
- **FitNets: Hints for Thin Deep Nets** — hidden representation matching。`https://arxiv.org/abs/1412.6550`。

## C1 Partition-Consistent Same-Prefix Distillation

- **LogCD: Local-to-global Consistency Distillation for Few-step Image Generation**，CVPR 2026 — 局部更新一致性与全局轨迹一致性。`https://openaccess.thecvf.com/content/CVPR2026/`。
- **Adaptive Video Distillation: Mitigating Oversaturation and Temporal Collapse in Few-Step Generation**，CVPR 2026 / arXiv:2603.21864 — temporal regularization。`https://arxiv.org/abs/2603.21864`。

## C2 Balanced AV Interaction Distillation

- **Uncertainty-Aware Knowledge Distillation for Multimodal Large Language Models**，CVPR 2026 / arXiv:2603.21426 — sample-level uncertainty weighting。`https://arxiv.org/abs/2603.21426`；代码：`https://github.com/Jingchensun/beta-kd`。
- **Towards Robust Multi-Modal Semantic Segmentation with Teacher-Student Framework and Hybrid Prototype Distillation**，CVPR 2026 — cross-modal 与 modality-specific prototypes。`https://openaccess.thecvf.com/content/CVPR2026/`。
- **VideoFDB: Evaluating Full-Duplex Vision-Speech Capabilities in Conversational Agents**，arXiv:2605.30256 — visual-stream ignorance / captioning collapse 诊断。`https://arxiv.org/abs/2605.30256`；数据：`https://huggingface.co/datasets/nvidia/video-full-duplex-benchmark`。
- **DAVE: Diagnostic Audio-Visual Evaluation**，arXiv:2503.09321 — joint-required AV 诊断。`https://arxiv.org/abs/2503.09321`；代码：`https://github.com/gorjanradevski/dave`。

## C3 Fixed-K Early AV Token Bottleneck

- **EarlyTom: Early Token Compression Completes Fast Video Understanding**，CVPR 2026 / arXiv:2605.30010 — vision encoder 内 early compression。`https://arxiv.org/abs/2605.30010`；代码：`https://github.com/viridisGreen/EarlyTom`。
- **StreamingTOM: Streaming Token Compression for Efficient Video Understanding**，arXiv:2510.18269 — causal fixed per-frame budget。`https://arxiv.org/abs/2510.18269`。
- **Unified Spatiotemporal Token Compression for Video-LLMs at Ultra-Low Retention**，arXiv:2603.21957 — 全局预算与 merge。`https://arxiv.org/abs/2603.21957`。

## C4 AV-Guided Feature Reuse / S1

- **Accelerating Streaming Video Large Language Models via Hierarchical Token Compression**，CVPR 2026 / arXiv:2512.00891 — STC-Cacher 与 STC-Pruner。`https://arxiv.org/abs/2512.00891`；代码：`https://github.com/lern-to-write/STC`。
- **OmniZip: Audio-Guided Dynamic Token Compression for Fast Omnimodal Large Language Models**，arXiv:2511.14582 — audio-guided visual retention。`https://arxiv.org/abs/2511.14582`；代码：`https://github.com/KD-TAO/OmniZip`。
- **LiveServe: Interaction-Aware Serving for Real-Time Omni-Modal LLMs**，arXiv:2606.22983 — next-use-aware KV 与 playback-aware scheduling。`https://arxiv.org/abs/2606.22983`。

## C5 Compact Latent Plan Distillation

- **Fast-ThinkAct: Efficient Vision-Language-Action Reasoning via Verbalizable Latent Planning**，CVPR 2026 / arXiv:2601.09708 — fixed-length latent planning 与 teacher distillation。`https://arxiv.org/abs/2601.09708`。

## C6 Continuation-Preserving Memory

- **OASIS: On-Demand Hierarchical Event Memory for Streaming Video Reasoning**，CVPR 2026 / arXiv:2604.17052 — bounded long-stream memory。`https://arxiv.org/abs/2604.17052`；代码：`https://github.com/Solus-sano/OASIS`。
- **MuKV: Multi-Grained KV Cache Compression for Long Streaming Video Question-Answering**，CVPR 2026 / arXiv:2605.22269 — multi-grained KV。`https://arxiv.org/abs/2605.22269`。

## C7 Fast/Slow Parallel Path

- **DuplexOmni: Real-Time Listening, Seeing, Thinking, and Speaking for Full-Duplex Interaction**，arXiv:2606.09186 — interaction/thinking 解耦。`https://arxiv.org/abs/2606.09186`。
- **DuplexSLA: A Full-Duplex Spoken Language Model with Synchronized Speech, Language, and Action**，arXiv:2605.20755 — 同一时间线的 speech/language/action。`https://arxiv.org/abs/2605.20755`；代码：`https://github.com/hyzhang24/DuplexSLA`。
- **RelayS2S: A Dual-Path Speculative Generation for Real-Time Dialogue**，arXiv:2603.23346 — fast/slow dual path 与 prefix handoff。`https://arxiv.org/abs/2603.23346`；代码：`https://github.com/mailong25/relays2s`。

## S2 Interruption State Switch

- **Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering**，arXiv:2606.11386 — perception-vector steering。`https://arxiv.org/abs/2606.11386`。
- **How Should LLMs Listen While Speaking? A Study of User-Stream Routing in Full-Duplex Spoken Dialogue**，arXiv:2605.10199 — channel fusion 与 external-memory routing。`https://arxiv.org/abs/2605.10199`。

## 下载脚本中涉及的其他公开数据

- JointAVBench：`https://huggingface.co/datasets/WayneZENG/JointAVBench`。
- Full-Duplex-Bench：`https://github.com/DanielLin94144/Full-Duplex-Bench`。
- HumDial-FDBench：`https://github.com/ASLP-lab/HumDial-FDBench`。
- InstructS2S-Eval：`https://huggingface.co/datasets/ICTNLP/InstructS2S-Eval`。
- Daily-Omni：`https://github.com/Lliar-liar/Daily-Omni`；数据：`https://huggingface.co/datasets/liarliar/Daily-Omni`。

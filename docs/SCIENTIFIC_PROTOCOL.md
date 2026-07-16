# 科学协议与可比性约束

## 1. Primary validation set

主验证集固定为 OmniInteract 250 条数据中的分层 25 条，比例严格继承官方三个子集的规模：

- `1q1a`: 150/250 = 60%，选择 15 条；
- `1q1a_math`: 60/250 = 24%，选择 6 条；
- `1qna`: 40/250 = 16%，选择 4 条。

采样规则固定如下：

1. 先完整校验官方 250 条，并在每个子集内建立规范化 sample ID；
2. 对每个样本计算 `SHA256("42\0" + sample_id)`；
3. 每个子集独立按该哈希升序排列，无放回选择对应 quota；
4. 选中后按 `1q1a → 1q1a_math → 1qna` 和自然数字 ID 输出；
5. 清单记录相对路径、sample ID、媒体大小、视频 SHA-256、注释 SHA-256；
6. 清单自身写 SHA-256 与 selection sidecar，sidecar 固定 seed、quota 和全部 selected IDs；
7. 每次续跑校验 manifest hash、sample ID 和媒体哈希。

该哈希分层采样不依赖 Python、NumPy 或平台 RNG 实现，因此不同机器会生成完全相同的 25 条。所有方法必须读取同一个 `omniinteract_stratified25.jsonl`，不得按组件重新抽样。该集合保证包含 6 条 math 与 4 条 1qna，但 1qna 中是否包含特定 interruption 类型仍取决于固定抽样结果；缺失的专用事件指标报告 `N/A`，不得临时换样本后仍称为主表。

可额外建立 diagnostic set，但必须放在 supplementary 表，使用不同 manifest hash，绝不能与 primary stratified25 混算。

## 2. 不变参数

唯一公共源为 `configs/protocol.yaml`：

- seed 42；
- greedy decode；
- bfloat16；
- SDPA；
- 统一 system prompt；
- 最大视觉边 640；
- `max_slice_nums=1`；
- 滑窗 basic，high=7000，low=5000；
- 长度惩罚 1.1；
- CUDA 同步计时；
- TF32 关闭；
- 同一 logging schema；
- bootstrap seed 和重复次数固定。

单实验 YAML 只能覆盖其研究变量。例如 C3 只改变 `K`，C4 只增加复用 gate，T0/B0 只改变 packetization/fps/token budget。

## 3. 同一物理 prefix

C1 比较按物理结束时间 `t` 对齐，不按 step 编号：

```text
t = 1.0 s
Teacher: 4 × 250 ms
Student-500: 2 × 500 ms
Student-1000: 1 × 1000 ms
```

帧采样使用每个 packet 内的 bin center，并强制 `frame_timestamp < packet_end`。任何越过 causal boundary 的 frame 会触发异常。

## 4. 计时

- 模型加载时间不计入 step latency；
- 媒体解码是否计入由 protocol 固定，不能逐实验更改；
- CUDA event 前后同步；
- 记录 prefill、generation、finalize、wall、TTS、token-to-wave；
- 报告 p50/p90/p95/p99，不只报告平均值；
- 记录 first-speak physical timestamp 与 wall-clock onset；
- C7 记录两个进程的开始、完成、handoff 和 overlap，禁止用串行总时长冒充 overlap。

## 5. 训练/评测隔离

OmniInteract stratified25 只作评测。训练时：

- 使用独立 `TRAIN_MANIFEST`；
- 检查 sample ID、相对文件名、视频 SHA-256、注释 SHA-256；
- 缓存目录写 train manifest provenance；
- adapter checkpoint 写 objective、base config hash、cache hash；
- 训练后仍在同一 stratified25 上评测；
- C5/C6 必须保留相同参数量的 slot-only control。

## 6. 统计与归因

- paired bootstrap 以 sample 为抽样单位；
- primary report 同时给原始 per-sample 值和聚合置信区间；
- 只在同一 manifest hash、protocol hash、硬件类别下比较 latency；
- Teacher Gap Recovery：

\[
R = \frac{M_{student}-M_{B0}}{M_{T0}-M_{B0}}
\]

当分母接近零或方向与指标“越大越好/越小越好”不一致时，标为不可解释，不强行给百分比。

## 7. Go/No-Go

25 条只做筛选：

- C4：错误复用接近零且 p95 下降；
- C3：能力—token 曲线平滑，且 KD 能追回压缩损失；
- C1：相对 B1 继续显著缩小 partition gap；
- C2：AV joint increment 与 joint-required 指标共同改善；
- C5：超过 slot-only control；
- C6：超过 slot-only control，outer recovery 提升且成本可控；
- C7：onset 接近 fast、最终质量接近 slow、纠正率可接受。

进入论文主表前必须补齐：全 250、至少 3 个训练 seed、训练/评测独立、硬件重复测量和强基线。


## Frozen benchmark policy

All 250 OmniInteract samples are held out. The stratified 25 is a deterministic smoke subset only. No OmniInteract sample may enter training, validation, calibration, early stopping, hyperparameter tuning, or checkpoint selection. Formal reporting uses `omniinteract_all250.jsonl`.

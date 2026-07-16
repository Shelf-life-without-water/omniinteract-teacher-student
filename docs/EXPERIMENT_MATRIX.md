# 实验矩阵

| 阶段 | 配置 | 唯一变化 | 训练 | 直接对照 | 主要输出 |
|---|---|---|---:|---|---|
| A | `baseline` | 官方 1s/1fps 路径 | 否 | — | 质量、延迟、显存、action |
| A | `c4_visual` | 视觉相似度复用 | 否 | baseline | encoder calls、reuse、错误复用 |
| A | `c4_av` | 视觉 + 音频变化双 gate | 否 | baseline | 同上 |
| A | `c3_fixedk_k{2,4,8,16}` | 固定视觉 token K | 否 | baseline | token–质量–延迟曲线 |
| A | `s1_prefix_reuse` | 缓存命中与 committed KV 审计 | 否 | baseline | repeated prefill、KV、throughput |
| A | `s2_state_switch` | interruption 后 perception vector | 否 | baseline | state switch、正常 QA 退化 |
| B | `t0_hr250_v4_full` | 250ms、4fps、full visual | 否 | B0 | teacher upper bound |
| B | `b0_lr500_v1_reduced` | 500ms、1fps、K=8 | 否 | T0/B0-1s | C1 中间 partition |
| B | `b0_lr1000_v1_reduced` | 1s、1fps、K=8 | 否 | T0 | student baseline |
| B | `b1a_logit_kd` | CE + logit KD adapter | 是 | B0 | Vanilla KD recovery |
| B | `b1b_logit_hidden_kd` | + hidden KD | 是 | B1a | 普通状态匹配增益 |
| C | `c1_state` | + state loss | 是 | B1a | same-prefix state gap |
| C | `c1_innovation` | + temporal innovation | 是 | B1a | trajectory delta gap |
| C | `c1_partition` | + 500/1000 partition loss | 是 | B1a | packetization gap |
| C | `c1_partition_full` | 三项联合 | 是 | B1a/各子项 | 完整 C1 |
| C | `c2_cross` | AV joint increment | 是 | B1a | modality interaction |
| C | `c2_prototype` | A/V/AV prototypes | 是 | B1a | modality balance |
| C | `c2_uncertainty` | teacher entropy weighting | 是 | B1a | 不可靠 prefix 降权 |
| C | `c2_balanced_av_full` | 三项联合 | 是 | B1a/各子项 | 完整 C2 |
| C | `c5_slot_control` | 4 plan slots，无 teacher plan | 是 | B1a | 容量控制 |
| C | `c5_plan_kd` | 4 slots + plan target | 是 | slot control | compact planning |
| C | `c6_slot_control` | 4 continuation slots，无 KD | 是 | B1a | 容量控制 |
| C | `c6_cont_kd` | unfinished-mask conservation/KD | 是 | slot control | outer recovery |
| D | `c7_fast_only` | 短窗口 | 否 | — | onset upper bound |
| D | `c7_slow_only` | 长窗口 | 否 | — | quality upper bound |
| D | `c7_parallel` | 两进程并行 + handoff | 否/轻量 | fast/slow | onset、quality、correction、overlap |

## A-only / V-only / AV

C2 的 A-only 和 V-only 保留完全相同的时间轴：

- A-only：每个视觉时刻输入同尺寸黑色 null frame，不删除位置；
- V-only：每个音频 packet 输入同长度零波形，不缩短序列；
- AV：原始输入。

这样 cross term 不混入序列长度与时间位置变化。

## C3 Fixed-K

默认 `uniform_merge` 使用连续 token 分箱，所有原 token 恰好被归入一个分箱，不采用随机删除。`K` 之外的 runtime 参数不变。若上游模型无法在当前 resampler/placeholder API 中安全设置 K，preflight 或 hook 安装会失败退出。

## Distillation validation scope

缓存式 adapter 的目标是验证“某种 teacher signal 是否可学习且能改变在线行为”，不是宣称已完成官方模型的全参数重训。正式方法阶段可将同一 loss 和对齐器接入上游训练栈；本仓库把 loss、cache schema 和在线 hook 分开，便于替换训练器而保持评测协议不变。

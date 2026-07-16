# 结果文件与字段

## 1. `resolved_config.yaml`

完全展开的 protocol + experiment + paths；包含 `config_hash` 和源文件列表。任何表格都应保留此文件。

## 2. `batch_summary.json`

包含：

- experiment ID；
- config hash；
- manifest path 与 SHA-256；
- 成功/失败/跳过样本；
- 每个 sample 输出目录；
- 运行环境路径。

## 3. `trace.jsonl`

每个物理 prefix 一行，核心字段：

```text
experiment_id, sample_id, step_index
physical_prefix_start_s, physical_prefix_end_s
audio_packet_ms, video_fps, frame_timestamps_s
is_listen, text, end_of_turn, audio_samples
kv_cache_length, av_token_count, vision_encoder_calls, feature_reused
latency_ms, memory_bytes, component_events, capture_path
```

`frame_timestamps_s` 可用于审计无未来帧。`capture_path` 指向 decision-boundary hidden/top-k logits。

## 4. `sample_summary.json`

- 视频时长和 step 数；
- first speak；
- total wall time / RTF；
- peak GPU memory；
- status 和 error；
- annotation-derived interruption/outer-task metadata（若可得）。

## 5. `local_eval.json`

本地评测只使用可直接从 trace 得到的指标：

- latency quantiles；
- first-speak；
- RTF；
- speak ratio / action changes；
- encoder calls、reuse ratio、AV token；
- KV / memory；
- paired bootstrap CI。

IA-QTF1、NCCS 和语义正确性由官方 OmniInteract evaluator 产生，不在本地 evaluator 中伪实现。

## 6. 结果比较

`compare-local` 要求相同 sample IDs 并做 paired delta：

```bash
conda run -n minicpmo-infer python -m minicpmo_validation.cli compare-local \
  --reference-root <baseline> \
  --candidate-root <candidate> \
  --output <comparison.json>
```

不同 manifest SHA 或缺失样本会停止，而不是进行非配对平均比较。

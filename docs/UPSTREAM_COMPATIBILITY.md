# 上游兼容性与版本锁

## 1. 原则

本仓库不复制模型权重，也不把大段官方源码 vendor 进来。下载脚本拉取上游仓库，随后记录 resolved commit：

```text
${FD_ROOT}/fd_omni/provenance/upstream_repos.resolved.json
```

实验归档必须保留该文件。

## 2. MiniCPM-o 4.5 API

运行时使用官方 `MiniCPM-o-Demo` 的：

- `core.processors.unified.UnifiedProcessor`；
- `set_duplex_mode()`；
- `prepare()`；
- 每步 `prefill() → generate() → finalize()`；
- `duplex.decoder.get_cache_length()`；
- sliding-window config。

`tools/inspect_upstream.py` 会在实验前检查上述接口。C3/C4/S2 使用薄 hook/monkey patch；目标 module 或 method 唯一解析失败时直接停止。

## 3. Chunk 支持

官方 adapter 常以 1 秒驱动。T0 的 250ms 与 B0-500 需要上游 full-duplex runtime 支持对应 packet；后端会尝试设置并回读 chunk-related attributes。若无法确认生效且 `fail_fast.unsupported_chunk=true`，实验失败，不把 1 秒结果错误标记为 250ms。

## 4. OmniInteract evaluator

`eval/official.py` 只调用上游真实脚本，不重新实现 IA-QTF1/NCCS。适配器检查：

- evaluator 入口存在；
- batch summary 和音频布局完整；
- Qwen3-ASR 与 ForcedAligner 路径存在；
- judge endpoint 参数齐全；
- dry-run 输出完整命令。

若上游目录结构改变，应更新 adapter 并在 release notes 中记录，不允许静默降级。

## 5. 依赖隔离

MiniCPM-o 推理固定 `transformers==4.51.0`；官方评测的 `qwen-asr` 可能需要不同版本，所以分为两个 Conda 环境。不要在同一环境“pip install -U transformers”后继续引用旧结果。

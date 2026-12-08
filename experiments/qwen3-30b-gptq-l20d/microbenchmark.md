# 合成写回微基准

这项旁证使用同一张 L20D、当前实验的 LLMC 与 compressed-tensors 版本，以及
Qwen3-30B-A3B 的专家投影尺寸。输入是固定 seed 的合成张量。每组 128 个专家，
同时写回 BF16 权重、BF16 scale 和 INT8 zero point，共 407,371,776 bytes。
CPU offload 存储和 onloaded CUDA 参数均保留并逐元素核对。

| 投影 batch 形状 | 现有写回 A | 同代码 A/A | 整批预分配 pinned 暂存 B |
|---|---:|---:|---:|
| `[128, 768, 2048]` gate 或 up | 59.57 ms | 59.12 ms | 21.59 ms |
| `[128, 2048, 768]` down | 57.74 ms | 57.71 ms | 21.97 ms |

各列为 7 次交替测试的 wall time 中位数。计时前后同步 CUDA。固定阶段内排除
模块、目的缓冲区和 pinned 暂存分配。B 将同一参数类别的 GPU 张量批量复制到
pinned CPU 暂存，等待传输后再逐专家更新已有 CPU 存储，同时用原 GPU slice
更新已缓存的 onloaded 参数。两个形状的 CPU 和 GPU 参数数据均逐元素一致。
预分配的 pinned 暂存大小等于单批载荷，约 388.5 MiB。

现有调用从 `GPTQModifier.compress_module_list` 进入
`helpers.update_batch_qparams`，后者逐专家调用 compressed-tensors 的
`update_offload_parameter`。CPUCache 对已有参数执行 `offloaded.copy_(data)`，
并维护已 onload 的副本。#3609 针对 solver loss 和 RTN flag 的读回，
本微基准测量权重与 qparams 写回。正式整模收益仍取决于 CPUCache 实际出现的
频率、同 shape 批大小、内存预算及端到端 profile。该旁证未改变 LLMC 源码。

```bash
source env.sh
HF_HUB_OFFLINE=1 .quant-env/bin/python bench_writeback.py logs/synthetic-writeback-repeat.json
```

原始样本保存在 `logs/synthetic-writeback.json`。

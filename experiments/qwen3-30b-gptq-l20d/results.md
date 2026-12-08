# Qwen3-30B-A3B 单卡 LLMC GPTQ W4A16 基线

2026-12-08，Asia/Shanghai。环境为单张 NVIDIA L20D，PyTorch 2.13.0+cu130，
驱动 580.105.08，vLLM 0.27.1。重载路径沿用 4B 的 PyTorch/vLLM 安装。
LLMC 量化使用 Transformers 5.25.0 和 compressed-tensors 0.20.2a20261130，
系统 vLLM 使用 Transformers 5.16.1 和 compressed-tensors 0.17.0。
整机依赖的完整记录保存在 `logs/baseline.*-packages.txt`。

| 固定项 | 实测或固定值 |
|---|---|
| 上游 LLMC main | `0e2edf5748d53c87477e31e0180eb344db063ab9` |
| Qwen 模型 revision | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` |
| 权重来源 | ModelScope 镜像下载，16 个权重分片逐一匹配固定 HF manifest 的 SHA-256 |
| 校准来源 | WikiText-2 raw train，revision `b08601e04326c79dfdd32d625aee71d232d685c3` |
| 固定 token IDs SHA-256 | `0b162ac617542af783721fc31a49f39f5e78a02223f78053a3e722e8451586f1` |
| 配方 | W4A16 INT4，group 128，static actorder，dampening 0.01，block 128，seed 0 |
| 路由 | top-8，每层 128 个专家。CPU offload，逐子图 OneShot |
| 启动前资源 | 274,110 MiB 空闲 GPU 显存，124 GiB 主存可用，9.7 PiB 文件系统可用，无其它 GPU 计算进程 |
| CUDA 路径 | FP32 4×4 矩阵乘法通过。NVML 报 8.9，PyTorch CUDA 报 10.3 |

## 真实 30B 短输入 smoke

4 条 256-token 输入共 1,024 个有效 token。48 层路由行数都与
`1,024 × 8` 一致。每层覆盖 98–128 个专家，只有 2 层覆盖全部 128 个。
未记录 RTN fallback。短输入 smoke 未导出，覆盖率用于确认测量和路由，
正式基线使用完整的 32,768-token 流。

| Smoke 阶段 | Wall time | 峰值 allocated | 峰值 reserved |
|---|---:|---:|---:|
| 模型加载 | 215.54 s | 0 GiB | 0 GiB |
| OneShot 校准、求解、层间搬运 | 869.48 s | 15.25 GiB | 19.65 GiB |

短跑的 solver 参数写回记录到 15,723 份权重及对应 qparams，均为 CUDA→CUDA。
逐专家 CPUCache 写回的 [合成微基准](microbenchmark.md) 因此只对独立
CPUCache 条件提供证据。短跑的完整专家覆盖和计时保存在
`runs/baseline-smoke/profile.json`，与正式基线的数据分开保存。

## 真实 32,768-token 基线

128 个 256-token 批次，无 padding 或 shuffle。48 层各收到 262,144 条
top-8 路由记录。实际命中 6,062 / 6,144 个层内专家。逐层覆盖 122–128，
共 82 个零命中专家，对应 246 个投影。LLMC 报告的 Hessian 反演 RTN 回退
为 0。逐层及逐专家记录保存在 `runs/baseline/profile.json`。

| 同步阶段 | Wall time | 峰值 allocated | 峰值 reserved |
|---|---:|---:|---:|
| 模型加载 | 165.73 s | 0 GiB | 0 GiB |
| OneShot | 1,106.61 s | 15.40 GiB | 23.52 GiB |
| 压缩及导出 | 89.10 s | 1.49 GiB | 23.52 GiB |

阶段在开始和结束时同步 CUDA。下表中的 host 时间包括调用自身的排队及等待。
显存为记录点的最大已分配量，完整阶段峰值见上表。

| OneShot 子区间 | Host 累计 | CUDA stream 累计 | 记录点显存 |
|---|---:|---:|---:|
| 层权重搬入与重构 | 546.39 s | 546.57 s | 1.88 GiB |
| 校准前向（含 Gram 与路由） | 342.42 s | 342.79 s | 6.17 GiB |
| Gram / Hessian 累积 | 96.62 s | 0.725 s（6,252 次采样） | 6.18 GiB |
| 量化后的前向传播 | 91.09 s | 91.43 s | 1.88 GiB |
| 层卸载 | 42.83 s | 42.83 s | 0.15 GiB |
| GPTQ 求解 | 15.74 s | 19.67 s | 9.04 GiB |
| 求解内 Hessian 分解 | 14.44 s | 13.96 s | 7.59 GiB |
| GPTQ 权重及 qparams 写回 | 0.89 s | 0.90 s | 9.01 GiB |

Gram 是校准前向的子区间，Hessian 分解是求解的子区间。CUDA stream 区间可能
包含 host enqueue 间隔，表格各项不能相加。用分输入宽度的采样比例外推，
Gram 的 stream 区间**估算**为 186.41 s。该估算不作为 kernel 时间实测。
两次跑的同步点相同，短跑每个 Gram 都记录，正式 baseline 按宽度每 257 次
记录，阶段 wall time 分开保存。

### 原始量化产物及离线修复

原始导出重现了 [#3446](https://github.com/vllm-project/llm-compressor/issues/3446)
描述的零命中专家失效。246 个零命中投影中，213 个解量化为全零，涉及 80 个
专家。这 213 个投影的 scale 都是有限的 1.0，另外 33 个投影没有全零。
例如第 2 层专家 19 的 up projection 含 12,288 个 scale，全部为 1.0，
解量化后 1,572,864 个权重全为 0。因而仅检查 scale 为正不足以识别本次异常。
保留原始 checkpoint 和逐投影的 packed、scale 与解量化检查结果
`runs/baseline/raw-zero-hit-audit.json`。离线修复从 BF16 重新做对称分组 RTN，
只处理 246 个零命中投影的 packed 权重和 scale。LLMC 求解时记录的 0 次 RTN
回退与离线修复数量分别统计。

离线修复副本通过全部检查。18,624 组 packed 权重及对应 scale 均符合预期，
243 个排除张量逐字节一致。246 个修复投影的解量化结果均为有限非全零。
量化张量载荷为 16,686,185,472 bytes（15.54 GiB），BF16 为
61,064,245,248 bytes（56.87 GiB），减少 72.67%。修复清单在
`runs/baseline/gptq-rtn-repair/rtn_repair.json`。

### vLLM 生成与质量对照

三组都在同一套系统 PyTorch/vLLM 中单独启动进程，使用同一 BF16 tokenizer、
相同的留出 token IDs，按 4B 的最终方案逐篇串行评分。
三组固定 `moe_backend=triton`，attention 保持 FlashInfer。BF16 自动选取的
FlashInfer TRTLLM MoE 首次编译未完成，已保留日志。三个 Triton 分支均完成
`The capital of France is` 的 12-token 贪心续写，均以 `Paris.` 开头。

| 产物 | 有效 token | 平均 token NLL（nats） | 困惑度 |
|---|---:|---:|---:|
| BF16 | 288 | 3.313850 | 27.490749 |
| 原始 GPTQ，结构检查失败 | 288 | 3.273836 | 26.412456 |
| GPTQ + 离线 RTN 副本 | 288 | 3.299318 | 27.094166 |

RTN 副本相对 BF16 的 NLL 差为 −0.014531。三个数值描述这 288 个 token。
原始 GPTQ 确实能加载、生成和评分，结构检查仍失败。报告与原始、修复副本
分别保留，短样本 NLL 无法代替专家投影验收。

### 独立性能工程切口

优先拆分 CPUCache 层权重搬入的逐参数 H2D。实际调用链为
`SequentialPipeline.__call__` → `onload_and_restructure_modules` →
`_source_modules` → `dict(source._parameters)` →
`OffloadCache.__getitem__` / `CPUCache.onload`。这段搬入与重构占
OneShot wall time 的 49.38%。它值得优先验证。对照现有 pinned staging 后，
把候选 PR 限于为同设备、同 dtype 的连续 MoE expert 权重做有界分组搬入，
用真实单层确认 H2D 次数、耗时、峰值及权重与 qparam 的逐字节一致性。
搬入区间还包含结构准备，现有数据尚不能把 546.39 s 全部归因给 H2D。

这属于 [#3126](https://github.com/vllm-project/llm-compressor/issues/3126)
权重调度 RFC 下的窄切口。已有层级 pinned staging、异步预取以及按文件分组
的磁盘读优化，候选的新增部分是 CPU 内存到 GPU 的同形状权重传输合批。
与 [#3591](https://github.com/vllm-project/llm-compressor/pull/3591)
的 Gram 复用、[#3609](https://github.com/vllm-project/llm-compressor/pull/3609)
的结果读回、[#3610](https://github.com/vllm-project/llm-compressor/pull/3610)
的传播路径、[#3617](https://github.com/vllm-project/llm-compressor/pull/3617)
的多 rank 计数归约和 [#3618](https://github.com/vllm-project/llm-compressor/pull/3618)
的成对求解不同。真实整模写回耗时仅 0.89 s，参数写回均为 CUDA→CUDA。
CPUCache D2H 合成优化的 2.6–2.8 倍局部结果不适用于这条整模写回路径。

### #3447 单卡短回归

在同一张卡分别运行基线 SHA `0e2edf5748d53c87477e31e0180eb344db063ab9`
和 [#3447](https://github.com/vllm-project/llm-compressor/pull/3447) head
`635759dd4bd31d0b7548d50a6b3f8cee47baef3d`。三专家 fixture 只路由到前两个
专家。基线的第三个专家 scale 最小值为 0，解量化后的非零权重为 0 / 16,384。
PR head 将第三个专家登记为零命中 RTN，最小 scale 为 0.01121129，
解量化后有 15,254 / 16,384 个非零权重，与直接 RTN 的最大容差
`1e-7` 一致。这个验证使用同一 venv、精确 head 构建和单 GPU，
整模 30B 数值来自上面的原始基线与离线修复实验。

```bash
source env.sh
.quant-env/bin/python -m pip install --no-deps --target "$PROFILE_ROOT/pr3447-runtime" ./pr3447
PYTHONPATH="$PROFILE_ROOT/source/src" .quant-env/bin/python pr3447_regression.py --expect base
PYTHONPATH="$PROFILE_ROOT/pr3447-runtime" .quant-env/bin/python pr3447_regression.py --expect fixed
```

## 未覆盖的验收

双卡 OneShot 专家归属、候选 PR 的端到端收益和更大质量评测均待单独验证。

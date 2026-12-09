# 低显存 DDP 共享 CPU 缓冲区回写复测

## 改动

[Compressed Tensors diff](compressed-tensors.diff) 增加源 rank 的共享 CPU 写回路径。符合条件的 CUDA 张量直接复制到共享 CPU 存储，优先复用当前子图的独占旧缓冲区。没有匹配缓冲区时为普通连续张量分配新的共享存储，非连续、空、特殊张量及非 CUDA 来源调用原回写。其他 rank 继续通过批量元数据重建共享存储。

[LLM Compressor diff](llm-compressor.diff) 在顺序校准的 CUDA DDP CPU offload 下打开此路径。环境未提供新接口时使用原回写入口。两份 diff 已在干净的基线源码副本上通过 `git apply --check`，实际应用后的四个文件与 GPU 验证源码一致。

## 正确性

- 双 rank 边界测试检查源 rank 数据、独占存储复用、共享别名、空张量、CPU 来源、非连续回退、形状和 dtype 变化，以及参数类型与梯度标记。[用例](check-shared-writeback.py) · [日志](edges.log)
- Qwen3 前三层产物逐字节相同（3,510 个张量）。OneShot 14.94 → 9.42 秒。[原始结果](prefix-compare.json)
- 整模两次均导出 56,115 个张量，16,693,166,560 字节，SHA-256 为 `8cb4833e14bf4fad556ea28d8ada80751e23e919f5d230ffb10cb6d5becf70b6`。[原始结果](full-compare.json)

## 整模性能

复用同机两张 NVIDIA H20 和已验证的 Qwen3-30B-A3B BF16 权重。LLMC 基线为 `258560ba1a598d9e2bb6f6dcaedd46adea8b6d4c`，快照为 `8143878278a202cc0ff9ef1bbe00b2abb1adf86d`。两条路径都是 W4A16 整模顺序校准，启用全部专家校准，以相同的 8×512 全局校准 token运行。校准 token SHA-256 为 `eda5c8eef4c2232a2f2f4fdd83386200608928310880e385fb687a2585b02d77`。

先跑批量回写，再跑直接回写。每项阶段时间、显存数据分别取两 rank 最大值。阶段合计是表中三个阶段的和。

| 路径 | 加载 | OneShot | 导出 | 阶段合计 | 峰值分配 | 峰值保留 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 DDP（此前参照） | 60.37 s | 207.10 s | 90.81 s | 358.28 s | 8.79 GiB | 14.92 GiB |
| 批量回写（本次） | 55.07 s | 159.68 s | 85.97 s | 300.72 s | 8.79 GiB | 14.92 GiB |
| 直接写共享缓冲区（本次） | 54.39 s | 106.92 s | 88.61 s | 249.92 s | 8.79 GiB | 14.92 GiB |

相对同轮批量回写，OneShot 节省 52.76 秒（33.0%），为 **1.49×**。相对原始 DDP 为 **1.94×**。2× 对应 103.55 秒，本次相差 3.37 秒。

首次前三层启动时额外传入 config，在权重加载阶段等待。两条路径复跑时均使用三层检查点自带的 config，计时采用复跑。整模运行通过原有的 OneShot 入口加载两份源码变体。对照基线使用[批量回写补丁](batch-writeback.diff)。主机峰值内存未采集。


## 复现配置

测试使用 PyTorch 2.10.0+cu128、Transformers 5.24.0，以及 Compressed Tensors 0.20.2a20261130。候选路径在相同版本上应用 [Compressed Tensors 补丁](compressed-tensors.diff)，LLMC 入口更新已提交到本分支。基线在同一版本的 Compressed Tensors 上应用 [批量回写补丁](batch-writeback.diff)，配合上表的原始 LLMC 提交。两种 Compressed Tensors 补丁分别应用到独立的源码树。

校准数据为 WikiText，8 条 512 token 的固定序列。rank 0 使用前四条，rank 1 使用后四条。两卡运行时使用相同的 BF16 检查点、FP32 Hessian 和 GPTQ W4A16 配方。GPTQ 针对 Linear，跳过 lm_head 和 MoE gate，使用 block_size=128、dampening_frac=0.01、memoryless_minmax、batched_quantization=auto。顺序校准每子图一个目标，batch_size=1，启用误差传播和全专家校准。权重通过 auto_offload 加载，激活 offload 到 CPU，导出为 safetensors。

在包含两份候选补丁的 Python 环境中验证回退与共享存储复用。

```sh
torchrun --standalone --nproc-per-node=2 experiments/moe-gptq-shared-cpu-writeback/check-shared-writeback.py
```

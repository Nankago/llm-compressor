# Granite W4A16 全专家校准的 GPTQ Gram 复用

在单张 H100 上，四对已核验导出的运行将 OneShot 墙钟中位缩短 **2.166 s（逐对百分比中位数 3.97%）**，第一次校准前向中位节省 **2.090 s**。独立诊断记录到 **96,768 次命中**。原第二对的基线导出出现五段连续零字节，因此按相同 BA 顺序从原始权重重跑整对。经核验的四对分别导出，全部 7,274 个张量逐一比对，每对均为零差异。[精简逐轮结果、各类张量哈希和诊断计数](gram-integration.json)

## 接入位置

基线是 upstream main `f8f81b8d53130088a72e643b1f012a33c6eec85b`，实施提交是 `8a7bdd1d06c461f6ed7158c8f1e8085003d18b6a`。核查时 #3531 仍开放。该提案先在 meta 上重组模块、再向已注册 hook 的对象加载权重。实际基线在 `Oneshot.apply_recipe_modifiers` 中先线性化，再初始化 session，`GPTQModifier.on_calibration_start` 随后在 Linear 上注册统计 hook。[上游 #3531](https://github.com/vllm-project/llm-compressor/pull/3531) · [实测基线](https://github.com/vllm-project/llm-compressor/tree/f8f81b8d53130088a72e643b1f012a33c6eec85b)

`LinearExperts2D.forward` 为一次全专家调用建立作用域，返回或抛异常时恢复外层状态。共享量只有本次输入的 Gram 增量。复用要求同一普通 CUDA 二维张量、相同版本、同一执行设备和流、相同矩阵乘精度、FP32 Hessian、普通 Linear、无 loss mask 且关闭 CUDA autocast。样本计数仍先按原规则更新，Hessian 各自按输入顺序加同一个增量。带 mask、输入替换或原地修改、跨流、推理张量等回退。独立定向测试对每次更新比对 FP32 Hessian 的原始字节和计数，并检查跨前向及异常退出。[专家前向](../../../src/llmcompressor/modeling/moe/linear_experts.py) · [作用域](../../../src/llmcompressor/modeling/moe/context.py) · [Hessian 更新](../../../src/llmcompressor/modifiers/gptq/helpers.py) · [定向测试](../../../tests/llmcompressor/modifiers/gptq/test_expert_gram.py)

## Granite 配对

A 为基线，B 为库级复用。耗时单位是秒，显存单位是 MiB。第一次前向是全部子图、全部样本的校准前向 CUDA event 耗时之和，含统计 hook。四轮都使用同一张物理 H100，每臂从原始 checkpoint 新起进程。两次完整负载预热排除在四轮之外。半秒一次的 NVML 采样记录中，同卡未出现其他计算进程。

| 轮 | 顺序 | OneShot A / B | 第一次前向 A / B | allocated A / B | reserved A / B | OneShot 节省 |
|---:|:---:|---:|---:|---:|---:|---:|
| 1 | AB | 54.096 / 52.395 | 29.560 / 27.716 | 1204.64 / 1204.64 | 1896.00 / 1896.00 | 1.702 |
| 2（复跑） | BA | 54.798 / 52.167 | 29.933 / 27.598 | 1204.64 / 1204.64 | 1896.00 / 1896.00 | 2.631 |
| 3 | AB | 54.949 / 52.276 | 30.021 / 27.647 | 1204.64 / 1204.64 | 1896.00 / 1896.00 | 2.673 |
| 4 | BA | 54.189 / 52.912 | 29.270 / 28.094 | 1204.64 / 1204.64 | 1896.00 / 1896.00 | 1.277 |

逐对计算 A−B 后取中位数，括号内为最小至最大值。

| 指标 | 配对节省的中位数（范围） |
|---|---:|
| OneShot，s | 2.166（1.277 至 2.673） |
| OneShot，% | 3.97（2.36 至 4.86） |
| 第一次校准前向，s | 2.090（1.176 至 2.374） |
| 第一次校准前向，% | 7.02（4.02 至 7.91） |
| 峰值 allocated，MiB | 0.00（0.00 至 0.00） |
| 峰值 reserved，MiB | 0.00（0.00 至 0.00） |

Granite 3.1 1B-A400M Base revision `408b6e90baab8cf24f4aa9f8e19703ffa0a53b29`，两片 BF16 权重 SHA-256 由驱动逐次校验。WikiText-2 raw train 的 64×1,024 窗口共 65,536 token，按 little-endian int64 的 SHA-256 为 `9784cb0bc0b32cfa39a4714d5e5270f376993cc219cc37ebb258b7977f65cc6d`。W4A16 对称、group size 128、`imatrix_mse`、block size 128、damping 0.01、batched auto、batch size 1、全专家、`propagate_error=True`、`log_sequential_error=False`，激活 offload 为 CPU。每个子图包含一个顺序目标，25 个子图的有序模块名清单 SHA-256 为 `ff936d8c4d6ecb7e5c13c5f7bcad1cf1dbf996eb5940dbbaca7b5d839861aaa8`。每臂第一次和传播前向各 1,600 次。分组选项、分组哈希、依赖和 offload 已逐次对齐。

设备为 H100 80GB HBM3，UUID `GPU-824ec5b7-85a1-18e4-4b08-d8f41f920b49`，驱动 580.126.20、CUDA 13.4、Python 3.12.3、PyTorch `2.14.0a0+4fdf77b940.nv26.8.63802676`、Transformers 5.24.0、compressed-tensors 0.20.2a20261103。两臂使用同一解释器和缓存，矩阵乘精度为 `high`。模型载入、校验、导出均在计时外，OneShot 前后同步 CUDA。正式轮仅在子图前向边界记 event。诊断轮另起进程，在 Hessian 更新期间计数真实 Tensor.matmul，不计入性能。

## 命中与导出

Granite 基线计算 153,600 次 Gram，实施计算 56,832 次。24 层 × 64 个样本产生 1,536 个冷启动，每次的 64 个 gate/up 投影计算一次、命中 63 次。另有 49,152 次输入对象不同（down 投影），6,144 次作用域外更新（注意力投影）。两项均走原计算路径。原型的四对 OneShot 节省中位数为 2.28%。本次百分比来自当前 main 上的独立四对。上游代码、Transformers 版本及旧实验的 observer 补丁不同，绝对耗时不能合并统计。[原型及原报告](https://github.com/Nankago/llm-compressor/blob/44cad4b8067d9de80a26c7a6399080d0a4601b4f/benchmarks/gptq_moe/results/forward-ablation.md)

每次导出后比对完整键集，以及每个键的 dtype、shape、原始值字节 SHA-256。对称 W4A16 在此布局省略 zero point，两臂对应键数均为零。每类的哈希取有序名称、dtype、shape 和逐张量 SHA-256 的 JSON 映射。通过校验的四对同类哈希一致。[比较程序](../compare_exports.py)

| 导出字段 | 张量数 | 清单 SHA-256 |
|---|---:|---|
| `weight` | 74 | `2b56908683338de2f52ca17de0443b5b9234c9b4c6f7b33d96157cb2aae493e8` |
| `weight_packed` | 2,400 | `d695b55e7dc7b61210e8d5f6e71dc937ee606811fd4050dfd9ef06423ccbc329` |
| `weight_scale` | 2,400 | `ca4ab32cc260897d8fc49ee9fa4c3243a8d9e3f38a63240cc35878e2c7c85c82` |
| `weight_shape` | 2,400 | `b90e1969f2fefb31d375cb716d3a6c2358d35aa6ad97eaa4ce14b5abf9872a00` |

这四对的八份 `model.safetensors` 整文件 SHA-256 均为 `8c9f1a5e56dd9dc35f84ee78c73993b947580b32284b9c66e51dd0e9ce61c428`。

### 原第二对的基线导出异常

原第二对按 BA 顺序运行。原始 OneShot A/B 为 54.367 / 52.718 s，第一次前向为 29.811 / 27.908 s。峰值 allocated 为 1204.64 / 1204.64 MiB，reserved 为 1896.00 / 1896.00 MiB。按最初四对计算，墙钟中位节省 1.675 s（3.09%），范围 1.277 至 2.673 s。上表改用重跑整对的数据，两次 BA 的数据均保留在 JSON 中。

* 原基线 `model.safetensors` 的 SHA-256 为 `d6a296cd65ec25c0cbb4ee4bd489de31e0a76337e836055ba86d2ab6f6c16eb4`。服务器独立进程复读得到相同哈希。文件头完全相同，异常基线的 2,022 个张量存在差异，包括 102 个 packed、1,865 个 scale 和 55 个其余权重。
* 二进制比对发现，全部 49,246,625 个差异字节在异常基线中均为零，集中在文件偏移 [162,163)、[179,184)、[291,297)、[424,437)、[703,725) MiB 五个连续区间。区间以 MiB 对齐并跨越张量边界。原始 BF16 checkpoint 中未量化的 embedding 与其余各臂吻合。该 embedding 在异常基线的尾部也被清零。原第二对基线、复用和第一对基线的全部 2,400 条舍入 GPTQ error 日志相同。
* 异常定位到未修改基线的导出文件内容。原运行没有在写入器入口抓取张量，无法进一步区分原次写入与后续存储阶段。重跑在计时结束后对进入 safetensors 写入器的 7,274 个张量逐一取哈希、保存后立即重读，并由父进程再次校验整文件 SHA。两臂送写清单、即时读回和最终整文件均与第一对一致。保留原失败文件和逐键差异清单供复核。

## TinyMoE 和 DDP

预训练 TinyMoE-100M-2x8 revision `0c1d097c964b949bc0092fa8e99c88c325421167`，2×128 token。先完成普通 OneShot 冒烟与导出重载。Granite 主实验后重新执行两种激活 offload，再运行两卡 DDP。下表每项都和相同配置、相同 rank 的基线比较。校验在子图压缩前覆盖所有目标模块的 Hessian 字节哈希和样本计数。

| 配置 | 基线 Gram | 实施 Gram | 命中 | Hessian 和计数 | 导出张量差异 |
|---|---:|---:|---:|---|---:|
| 首次普通 OneShot | 560 | 260 | 300 | 280 个模块逐一一致 | 0 / 873 |
| CPU 激活 offload | 560 | 260 | 300 | 280 个模块逐一一致 | 0 / 873 |
| CUDA 激活 offload | 560 | 260 | 300 | 280 个模块逐一一致 | 0 / 873 |
| 两卡 DDP，CPU offload，rank 0 | 280 | 130 | 150 | 280 个模块逐一一致 | 0 / 873 |
| 两卡 DDP，CPU offload，rank 1 | 280 | 130 | 150 | 280 个模块逐一一致 | 0 / 873 |

离线构造的两专家 OneShot 还覆盖了带 mask 和无 mask 两条入口。相同的四次 gate/up 更新，无 mask 实际计算一次，带 mask 实际计算四次。底层测试另覆盖内容相同的新对象、原地修改、跨流和跨前向回退。定向测试连同上游 loss-mask 测试共 10 项通过。

真实 TinyMoE 的两份线性化 packed checkpoint 由原报告的 compressed-tensors 解包器读取，280 个投影均已覆盖，严格加载到原生 Mixtral 后运行相同输入，BF16 logits SHA-256 均为 `0c47adecccdd3a6b0e95663008fe6c224d58ee1b338f0cb2f31d20fcb2154f78`。[严格重载代码](https://github.com/Nankago/llm-compressor/blob/8e7e6ad781a416b967b3c4a498d8469d97224d61/examples/qda_kl_eval/backend.py)

也用库提供的 2D MoE 映射（对 Mixtral 已线性化布局指定空转换，移除 `.experts.gate_up_proj`、`.experts.down_proj` 两个融合目标）和 Transformers `from_pretrained(..., quantization_config=CompressedTensorsConfig(dequantize=True))` 重载两份导出，恢复原生 experts 后的 logits 与上述严格解包结果逐位相同。

Granite 全部张量的逐键哈希清单保存在服务器同一原始结果目录下的 `r1-tensors.json.gz`、`r2-repeat-tensors.json.gz`、`r3-tensors.json.gz` 和 `r4-tensors.json.gz`，原异常清单单存为 `r2-tensors.json.gz`。四份通过校验的清单解压后的 JSON SHA-256 均为 `03f6deb08e5f9a607b11430dbc4ca4ebbdd6a8eb96a227106062042421d5eaaa`，每轮的独立摘要也见结果 JSON。[完整逐张量 SHA-256 清单（gzip）](granite-tensors.json.gz)

## 复现

将基线和代码提交分别检出为 `BASE` 和 `CANDIDATE`。以下命令使用同一 Python 环境、原始 BF16 模型目录 `MODEL`、固定 WikiText token 文件 `BANK` 和空闲 H100 的 UUID。选择器仅改变子进程导入的源码目录。两臂共用预热后的 Triton、Inductor 和 CUDA 磁盘缓存。

```bash
export CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$OUT/triton" TORCHINDUCTOR_CACHE_DIR="$OUT/inductor" CUDA_CACHE_PATH="$OUT/cuda"
mkdir -p "$OUT" "$CUDA_CACHE_PATH"
bench="$REPORT_CHECKOUT/benchmarks/gptq_moe"
run() {
    local label=$1 arm=$2 src=$BASE
    shift 2
    if [[ $arm == reuse ]]; then src=$CANDIDATE; fi
    PYTHONPATH="$src/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$bench/gram_integration.py" \
        --checkpoint granite --model "$MODEL" --tokens "$BANK" --offload cpu \
        --output "$OUT/$label-$arm.json" "$@"
}
for arm in base reuse; do run warm "$arm"; done
for i in 1 2 3 4; do
    order=(base reuse)
    if (( i % 2 == 0 )); then order=(reuse base); fi
    for arm in "${order[@]}"; do run "r$i" "$arm" --export "$OUT/r$i-$arm"; done
done
for arm in base reuse; do run diagnostic "$arm" --diagnose; done
for i in 1 2 3 4; do
    "$PY" "$bench/compare_exports.py" "$OUT/r$i-base" "$OUT/r$i-reuse" "$OUT/r$i-parity.json" --manifest "$OUT/r$i-tensors.json.gz"
done
```

TinyMoE 使用相同驱动，换成 `--checkpoint tiny --model "$TINY" --tokens "$TINY_BANK"`，两臂均加 `--diagnose --export`。分别设置 `--offload cpu` 和 `--offload cuda`。DDP 使用两张空闲卡，以 `"$PY" -m torch.distributed.run --standalone --nproc_per_node=2` 启动同一驱动，`--offload cpu`。两个 rank 各消费一个 128-token 样本。Tiny token 取原型提交 `44cad4b` 的 `benchmarks/gptq_moe/run.py:data` 对 Tiny tokenizer 生成的前两个窗口，seed 42。Granite token 文件使用原报告归档的 `tokens.npy`。驱动在每个子进程开始时重新读取并校验 checkpoint 权重，主计时在模型载入、线性化以及输入校验完成后开始，停止后才导出。

复现第二对的写入校验时，依次为 B 和 A 运行独立校验驱动，保留相同的校准参数，并指定新的 `--export` 与 `--output`。每次运行会另写一份 `.writer.json`。[写入校验驱动](../verify_save.py)

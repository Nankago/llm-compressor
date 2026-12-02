# LLM Compressor 实验记录 · 2026-12-03

本轮在 CPU 分配上运行。容器内的 `nvidia-smi` 是空文件，没有编号的 NVIDIA 设备节点。CUDA 版 PyTorch 返回 `is_available=False`、`device_count=0`。GPU 型号、显存与占用均未取得。[环境原始记录](gram/preflight.txt)

| 实验 | 本轮测到的结果 | 待验证 |
|---|---|---|
| [#3591 回归与 Granite 导出](gram/) | 指定 head 的 7 项 GPTQ loss-mask 测试通过。Granite CPU 配对沿用原 65,536 个 token 和 25 个子图，7,274 个导出张量全部逐字节一致 | 3 项 CUDA 用例均跳过。同流命中、跨流回退和两条专家 OneShot 路径仍需实卡执行 |
| [Qwen3-0.6B 配对](qad/) | seed 42，CPU 冒烟使用 128 个校准 token。196 个 Linear 的起始 qparams 一致；两份导出的 702 个张量均逐字节一致，重载成功 | 32,768-token GPU seed 42、43 的耗时、显存和质量指标 |
| [HERA/QET 候选](qet/) | 三个完整 Linear 在严格等字节预算下，基础 QET 的权重 MSE 分别为 RTN 的 2.16、2.48、1.81 倍，层输出 MSE 也均较高 | 可用同一编码产物复核 CUDA 解码。实验范围限于 v4 基础算法的 PyTorch 原型 |
| [QAD loss_mask](qad-mask/) | 4 项新 CPU 回归通过。完整 QAD 目录 67 通过、6 跳过。屏蔽位置的教师输出变化不影响所选 token 的损失与梯度 | 实现与测试可单独提 PR |
| [两进程 CPU/Gloo EP](ep-gloo/) | 共享层和两个专家样本数为 5、4、4，qparams 与 9 个 packed 导出张量一致。共享 Hessian 的最大绝对差为 3.05e−5，专家 Hessian 逐字节相同 | 实验显式完成路由、共享统计归约和分片导出，生产 OneShot 的 EP 集成仍待验证 |

每项子目录均含复现命令和结果。#3591 使用独立 checkout 检出 `a44971474b08ce54095ab4661ebe3ea267226973`，对照为 `258560ba1a598d9e2bb6f6dcaedd46adea8b6d4c`。旧报告四轮 H100 的 3.97% 对应实现 `8a7bdd1d`。[历史报告](https://github.com/Nankago/llm-compressor/blob/cb6bf544e13482c098b5406fcb67a5dd9946e00e/benchmarks/gptq_moe/results/gram-integration.md)

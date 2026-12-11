# llm-engine

从零构建的 LLM 推理引擎。目标：朴素 KV Cache → PagedAttention → Triton kernel → 投机解码。

代码以自写为主；参考开源实现的设计决策与取舍记录在 `NOTES.md`。仓库同时保留早期基础模块实现，用来记录从张量计算、注意力到 KV Cache 的学习递进。

## 当前进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| 基础实现 | MNIST 训练、手写多头注意力、位置编码、LayerNorm、FFN、MiniTransformer | 已保留源码 |
| 0 | 多层 KV Cache：预分配、按层读写、位置管理、显存统计 | 已实现 |
| 1 | prefill／decode 因果注意力、GQA、与全量重算对拍 | 已实现 |
| 2 | PagedAttention：BlockTable、按需分配、空闲回收 | 已实现（CPU 参考实现，`paged.py`） |
| 3 | Triton 分页 attention kernel 与 roofline 分析 | 后续开发 |
| 4 | 投机解码：草稿模型与接受率感知准入 | 后续开发 |

当前 KV Cache 使用 PyTorch 张量实现，尚未声称是完整模型服务框架或自定义 CUDA／Triton 推理内核。分页实现的 attention 目前只支持单序列（B=1），块表管理可支持多序列交错分配与回收。

## 仓库结构

```text
kv.py                            多层 KV Cache、GQA 与因果注意力
paged.py                         分页 KV Cache：块表、按需分配、空闲回收、分页注意力
check_stage1.py                  多层形状、层间隔离、位置推进和显存验收
foundations/
  mnist.py                       MNIST 训练与测试流程（基础学习阶段）
  attention.py                   单头／多头注意力手写实现（基础学习阶段）
  mini_transformer.py            位置编码、LayerNorm、FFN 与 MiniTransformer
NOTES.md                         参考来源、设计决策与取舍
```

## 环境与运行

建议使用独立 Python 环境：

```bash
python -m pip install -r requirements.txt
```

运行 KV Cache／GQA 对拍：

```bash
python check_stage1.py
```

运行分页实现（跨块边界对拍 + 分配回收）：

```bash
python paged.py
```

验收覆盖：

- `4 Q heads / 4 KV heads` 与 `4 Q heads / 2 KV heads`
- 两层 KV Cache 的层间隔离
- prefill 后逐 token decode 的位置推进
- Cache 路径与全量重算的逐元素对拍
- `nbytes` 显存统计
- 分页：跨块边界的对拍、按需分配、块回收与复用

在 `4/2` 配置下，K／V 缓存规模为 `4/4` 配置的 50%。

运行基础实现：

```bash
python foundations/attention.py
python foundations/mini_transformer.py
python foundations/mnist.py
```

MNIST 首次运行会通过 `torchvision` 下载数据集；数据集、权重、缓存和虚拟环境不会提交到仓库。

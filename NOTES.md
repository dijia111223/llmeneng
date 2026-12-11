# 笔记

## KV cache预分配maxlen是为了节省重新复制历史kv的时间，和每一步用cat属于是两个不一样的方向一个节省时间一个更省空间，预分配确实省了时间但是太浪费空间
## 10.12，应用GQA机制，确实省下来一半显存，但是没省计算，也没减少maxlen所浪费的空间
## 10.16，开始写拒绝采样的 ascendc 算子（rejection_sample），tiling 数值链路通了、kernel 的 Init 编译通过，代码在 self_kernel 仓库
## 12.11，kv.py 接口收口 + paged.py 分页 KV（AI 起草，我还没逐行过）
- pos 从 attention 内部挪到调用方：一次 forward 里所有层用同一个 pos，forward 结束只推进一次。之前多层会每层各推一次，pos 直接翻倍（L=2 时 prefill 后 pos=4，应为 2）
- paged.py 参考 vLLM PagedAttention 的块表：物理池按块分配，第 p 个 token 存在 block_table[p // block_size] 的第 p % block_size 个槽；块按需分配、序列结束归还
- 取舍 1：gather 会把零散块拷成连续张量，省掉的是预分配浪费的显存，不是这次拷贝；省拷贝要等阶段 3 的 kernel
- 取舍 2：attention 只支持 B=1；块表是每序列一份，两序列交错分配/归还在测试里跑过了
- 取舍 3：固定块大小，不做块内碎片整理
## 12.11，paged_triton.py：分页 attention 的 Triton kernel（AI 起草，我还没逐行过）
- 一个 program 负责一个 (序列, q head, q token)：按块表直接取 K/V，在线 softmax，不需要 padding，也不需要先 gather
- GQA 不在 kernel 里复制 KV：q head 映射到 kv head，同一个 kv head 被 H/Hkv 个 q head 读，重复读靠 L2 吸收；否则 DRAM 读量要乘 H/Hkv
- 实测（WSL，RTX 4060 Laptop 8GB，torch 2.14+cu130，triton 3.8；B=32, H=8/Hkv=2, D=64, bs=16，BLOCK_N=64）：
  ctx=512/1024 约 71%/82% 峰值带宽，ctx=2048 约 60%，ctx=128 约 43%（单步太小，launch 开销占比高）
- BLOCK_N 试了 16/32/64/128：64 最快；128 掉到约 131 GB/s，寄存器压力上来了
- 没做的：split-K（长上下文下 CTA 只有 B×H 个，SM 吃不满）；fp16/bf16；接入上层生成循环
## 12.11，spec_demo.py：投机解码独立 demo（AI 起草，没接进引擎）
- 贪心版：draft 提 K 个 token，target 一次前向验 K+1 个（输入 = 上轮最后 token + 草稿），第一个不一致的位置用 target 的 token 顶上；输出与 target 逐 token 贪心完全一致
- cache 同步：每轮把 target/draft 的 pos 截到 len(context)-1，下一轮 verify 的第一个 token 就是上一轮最后吐出的 token，不用额外前向
- 随机版：draft 采样 q、target 给 p，按 min(1,p/q) 接受；拒绝就从 normalize(max(p-q,0)) 重采 —— 200k 合成样本 TV=0.0032，1.5k 模型样本 TV=0.0059
- draft 必须在 target 的输出上蒸馏；直接在原文本上训，接受率只有 20% 左右（两个模型各背各的窗口，argmax 对不齐）
- 蒸馏到位时贪心接受率 100%（上限）；随机模式下 96% 左右
- CPU 上墙钟没收益（draft 前向 + Python 开销和 target 同量级），省下来的是 target 前向次数（约 5x）；到 GPU 上 target 前向主导时才会变成墙钟收益




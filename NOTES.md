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



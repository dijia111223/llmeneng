"""分页 KV cache 与分页 attention（CPU 参考实现）。

思路（抄 vLLM PagedAttention 的块表，取舍写在 NOTES.md）：
- 物理池是 num_blocks 个固定大小的块，每块存 block_size 个 token 的 K/V；
- 每条序列持有一个 block_table（物理块号列表），第 p 个 token 存在
  block_table[p // block_size] 的第 p % block_size 个槽里；
- 块按需分配、用完归还，所以显存只跟"实际用到的 token 数"有关，不跟 max_len 有关；
- 这个 CPU 版 gather 时会把零散的块拷成连续张量，真正省掉这次拷贝要靠 kernel（阶段 3）。

单序列实现（B=1），多序列的块表管理是独立的。
"""
from math import sqrt

import torch


class BlockAllocator:
    """管理物理块的空闲/占用。"""

    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))  # 从末尾 pop
        self._used = set()

    @property
    def num_free(self):
        return len(self._free)

    @property
    def num_used(self):
        return len(self._used)

    def allocate(self, n=1):
        if n > len(self._free):
            raise RuntimeError(f"块不够：要 {n} 块，只剩 {len(self._free)}")
        blocks = [self._free.pop() for _ in range(n)]
        self._used.update(blocks)
        return blocks

    def free(self, blocks):
        for b in blocks:
            if b not in self._used:
                raise ValueError(f"块 {b} 不在占用中")
            self._used.remove(b)
            self._free.append(b)


class PagedKVCache:
    def __init__(self, n_layer, n_kv_head, head_dim, num_blocks, block_size, dtype=torch.float32):
        self.n_layer = n_layer
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        shape = (num_blocks, block_size, n_kv_head, head_dim)
        self.k = [torch.zeros(*shape, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.zeros(*shape, dtype=dtype) for _ in range(n_layer)]
        self.blocks = BlockAllocator(num_blocks)

    def nbytes(self):
        # 池子按块数分配，和序列长度无关
        return 2 * len(self.k) * self.k[0].numel() * self.k[0].element_size()

    def new_block_table(self):
        return []

    def grow(self, block_table, total_tokens):
        """保证 block_table 装得下 total_tokens 个 token，不够就按需分配。"""
        need = (total_tokens + self.block_size - 1) // self.block_size
        if len(block_table) < need:
            block_table.extend(self.blocks.allocate(need - len(block_table)))
        return block_table

    def free_blocks(self, block_table):
        """归还整条序列占用的块，block_table 清空。"""
        self.blocks.free(block_table)
        block_table.clear()

    def write(self, layer, block_table, start, k_new, v_new):
        """把 [B=1, n_kv_head, S, D] 的 K/V 写进块表映射的物理位置。"""
        B, H, S, D = k_new.shape
        if B != 1:
            raise ValueError("当前分页实现只支持 B=1")
        if start + S > len(block_table) * self.block_size:
            raise IndexError(f"block_table 不够长：start={start}, S={S}, 只有 {len(block_table)} 块")
        for i in range(S):
            p = start + i
            blk = block_table[p // self.block_size]
            off = p % self.block_size
            self.k[layer][blk, off] = k_new[0, :, i, :]
            self.v[layer][blk, off] = v_new[0, :, i, :]

    def gather(self, layer, block_table, upto):
        """把前 upto 个 token 从物理块收集成连续张量 [1, n_kv_head, upto, D]。"""
        need = (upto + self.block_size - 1) // self.block_size
        if len(block_table) < need:
            raise IndexError(f"block_table 不够长：需要 {need} 块，只有 {len(block_table)} 块")
        blk = torch.tensor([block_table[p // self.block_size] for p in range(upto)])
        off = torch.tensor([p % self.block_size for p in range(upto)])
        k = self.k[layer][blk, off]   # [upto, n_kv_head, D]
        v = self.v[layer][blk, off]
        return k.permute(1, 0, 2).unsqueeze(0), v.permute(1, 0, 2).unsqueeze(0)


def paged_attention(q, k_new, v_new, cache, block_table, pos, layer=0, causal=True):
    """q [1, n_head, S, D]，k_new/v_new [1, n_kv_head, S, D]，pos 是这批 token 的起始位置。"""
    S = q.shape[-2]
    cache.grow(block_table, pos + S)
    cache.write(layer, block_table, pos, k_new, v_new)
    k_all, v_all = cache.gather(layer, block_table, pos + S)

    g = q.shape[1] // k_all.shape[1]
    if g > 1:
        k_all = k_all.repeat_interleave(g, dim=1)
        v_all = v_all.repeat_interleave(g, dim=1)

    score = q @ k_all.transpose(-2, -1) / sqrt(q.shape[-1])
    if causal:
        total = pos + S
        q_idx = torch.arange(pos, total).view(1, 1, S, 1)
        k_idx = torch.arange(total).view(1, 1, 1, total)
        score = score.masked_fill(q_idx < k_idx, float("-inf"))
    score = torch.softmax(score, dim=-1)
    return score @ v_all


def _reference(q, k, v, n_head, n_kv_head):
    g = n_head // n_kv_head
    k_ref = k.repeat_interleave(g, dim=1)
    v_ref = v.repeat_interleave(g, dim=1)
    score = q @ k_ref.transpose(-2, -1) / sqrt(q.shape[-1])
    mask = torch.triu(torch.ones(q.shape[-2], q.shape[-2], dtype=torch.bool), diagonal=1)
    score = score.masked_fill(mask, float("-inf"))
    return torch.softmax(score, dim=-1) @ v_ref


def run(n_head=4, n_kv_head=2, block_size=4, T=37, P=10, n_layer=2, num_blocks=32):
    torch.manual_seed(0)
    B, D = 1, 8
    q = torch.randn(B, n_head, T, D)
    k = torch.randn(B, n_kv_head, T, D)
    v = torch.randn(B, n_kv_head, T, D)
    out_ref = _reference(q, k, v, n_head, n_kv_head)

    cache = PagedKVCache(n_layer, n_kv_head, D, num_blocks, block_size)
    table = cache.new_block_table()
    pos = 0
    outs = [paged_attention(q[:, :, :P], k[:, :, :P], v[:, :, :P], cache, table, pos=pos)]
    pos += P
    for t in range(P, T):
        outs.append(paged_attention(q[:, :, t:t + 1], k[:, :, t:t + 1],
                                    v[:, :, t:t + 1], cache, table, pos=pos))
        pos += 1
    out_cache = torch.cat(outs, dim=2)
    used = len(table)
    maxdiff = (out_ref - out_cache).abs().max().item()
    print("T=%d block_size=%d out.shape=%s maxdiff=%.2e blocks=%d/%d nbytes=%d PASS=%s" % (
        T, block_size, out_cache.shape, maxdiff, used, num_blocks, cache.nbytes(),
        "PASS" if torch.allclose(out_ref, out_cache, atol=1e-5) else "FAIL"))
    cache.free_blocks(table)
    print("free 之后 used=%d free=%d table=%s" % (cache.blocks.num_used, cache.blocks.num_free, table))


if __name__ == "__main__":
    run()

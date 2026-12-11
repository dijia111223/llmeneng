"""Triton 分页 attention kernel（GPU 版，阶段 3）。

对应 paged.py 的 CPU 参考实现：块表寻址、GQA、因果 mask、免 padding 的在线 softmax。
区别只在寻址：CPU 版先 gather 成连续张量再算，这里直接在 kernel 里按块表取数。

跑法（需要带 CUDA 的环境，本机在 WSL 的 ~/ssc/venv）：
    /home/dev1/ssc/venv/bin/python paged_triton.py

没有 CUDA 时只打印 skip，不报错。
"""
from math import sqrt

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # CPU 环境没有 triton 也能 import 这个文件
    HAS_TRITON = False

from paged import BlockAllocator


if HAS_TRITON:

    @triton.jit
    def _paged_attn_kernel(
        q_ptr, k_ptr, v_ptr, bt_ptr, ctx_ptr, out_ptr,
        stride_qb, stride_qh, stride_qs, stride_qd,
        stride_kslot, stride_khead,
        stride_vslot, stride_vhead,
        stride_bb, stride_bt,
        stride_ob, stride_oh, stride_os, stride_od,
        n_heads, n_kv_heads, head_dim, block_size,
        q_start, S, scale,
        BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        i_s = pid % S
        bh = pid // S
        i_b = bh // n_heads
        i_h = bh % n_heads
        i_kvh = i_h // (n_heads // n_kv_heads)

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim

        q = tl.load(
            q_ptr + i_b * stride_qb + i_h * stride_qh + i_s * stride_qs + offs_d * stride_qd,
            mask=mask_d, other=0.0,
        )
        ctx = tl.load(ctx_ptr + i_b)
        pos = q_start + i_s

        offs_n = tl.arange(0, BLOCK_N)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], tl.float32)

        for start_n in range(0, ctx, BLOCK_N):
            tok = start_n + offs_n
            valid = tok < ctx
            blk = tl.load(bt_ptr + i_b * stride_bb + (tok // block_size) * stride_bt,
                          mask=valid, other=0)
            # 物理槽位 = 块号 * 块大小 + 块内偏移；池子按 [num_blocks, block_size, H, D] 连续
            phys = blk * block_size + (tok % block_size)
            kv_mask = valid[:, None] & mask_d[None, :]

            k = tl.load(k_ptr + phys[:, None] * stride_kslot + i_kvh * stride_khead
                        + offs_d[None, :], mask=kv_mask, other=0.0)
            qk = tl.sum(q[None, :] * k, axis=1) * scale
            qk = tl.where(valid & (tok <= pos), qk, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v = tl.load(v_ptr + phys[:, None] * stride_vslot + i_kvh * stride_vhead
                        + offs_d[None, :], mask=kv_mask, other=0.0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(
            out_ptr + i_b * stride_ob + i_h * stride_oh + i_s * stride_os + offs_d * stride_od,
            out, mask=mask_d,
        )


class TritonPagedKVCache:
    """GPU 上的分页 KV cache：池子和块表在显存里，块分配复用 paged.BlockAllocator。"""

    def __init__(self, n_layer, n_kv_head, head_dim, num_blocks, block_size,
                 device="cuda", dtype=torch.float32):
        shape = (num_blocks, block_size, n_kv_head, head_dim)
        self.n_layer = n_layer
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.device = device
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.blocks = BlockAllocator(num_blocks)

    def new_block_table(self):
        return []

    def grow(self, block_table, total_tokens):
        need = (total_tokens + self.block_size - 1) // self.block_size
        if len(block_table) < need:
            block_table.extend(self.blocks.allocate(need - len(block_table)))
        return block_table

    def free_blocks(self, block_table):
        self.blocks.free(block_table)
        block_table.clear()

    def write(self, layer, block_table, start, k_new, v_new):
        """k_new/v_new: [1, n_kv_head, S, D]，按块表映射写进池子。"""
        B, H, S, D = k_new.shape
        if B != 1:
            raise ValueError("单次 write 只写一条序列")
        if start + S > len(block_table) * self.block_size:
            raise IndexError("block_table 不够长，先 grow()")
        phys = torch.tensor(
            [block_table[p // self.block_size] * self.block_size + p % self.block_size
             for p in range(start, start + S)],
            dtype=torch.long, device=self.device,
        )
        self.k[layer].view(-1, H, D)[phys] = k_new[0].permute(1, 0, 2)
        self.v[layer].view(-1, H, D)[phys] = v_new[0].permute(1, 0, 2)

    def pack_block_table(self, tables):
        """把若干条序列的块表 pad 成 [B, max_blocks] 的 int32 张量。"""
        max_blocks = max(len(t) for t in tables)
        out = torch.zeros((len(tables), max_blocks), dtype=torch.int32, device=self.device)
        for b, t in enumerate(tables):
            if t:
                out[b, :len(t)] = torch.tensor(t, dtype=torch.int32, device=self.device)
        return out


def triton_paged_attention(q, cache, layer, tables, ctx_lens, q_start, scale=None,
                           block_n=16):
    """q [B, n_head, S, D]；tables 是每条序列的块表；ctx_lens 是每条序列的 KV 长度。"""
    if not HAS_TRITON:
        raise RuntimeError("没有 triton")
    B, H, S, D = q.shape
    Hkv = cache.n_kv_head
    if H % Hkv:
        raise ValueError(f"n_head={H} 必须能被 n_kv_head={Hkv} 整除")
    q = q.contiguous()
    bt = cache.pack_block_table(tables)
    ctx = torch.tensor(ctx_lens, dtype=torch.int32, device=q.device)
    out = torch.empty_like(q)
    k, v = cache.k[layer], cache.v[layer]

    grid = (B * H * S,)
    _paged_attn_kernel[grid](
        q, k, v, bt, ctx, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(1), k.stride(2),
        v.stride(1), v.stride(2),
        bt.stride(0), bt.stride(1),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H, Hkv, D, cache.block_size,
        q_start, S, (1.0 / sqrt(D)) if scale is None else scale,
        BLOCK_D=triton.next_power_of_2(D),
        BLOCK_N=block_n,
    )
    return out


def _reference(q, k_all, v_all, n_head, n_kv_head, q_start):
    """q [B,H,S,D]；k_all/v_all [B,Hkv,T,D]；返回 causal 参考输出。"""
    g = n_head // n_kv_head
    k_ref = k_all.repeat_interleave(g, dim=1)
    v_ref = v_all.repeat_interleave(g, dim=1)
    score = q @ k_ref.transpose(-2, -1) / sqrt(q.shape[-1])
    S, T = q.shape[-2], k_all.shape[-2]
    q_idx = torch.arange(q_start, q_start + S, device=q.device).view(1, 1, S, 1)
    k_idx = torch.arange(T, device=q.device).view(1, 1, 1, T)
    score = score.masked_fill(q_idx < k_idx, float("-inf"))
    return torch.softmax(score, dim=-1) @ v_ref


def _check_case(n_head, n_kv_head, D, T, P, block_size, num_blocks):
    device = "cuda"
    torch.manual_seed(0)
    q = torch.randn(1, n_head, T, D, device=device)
    k = torch.randn(1, n_kv_head, T, D, device=device)
    v = torch.randn(1, n_kv_head, T, D, device=device)

    cache = TritonPagedKVCache(1, n_kv_head, D, num_blocks, block_size, device=device)
    table = cache.new_block_table()
    outs = []
    pos = 0

    cache.grow(table, P)
    cache.write(0, table, pos, k[:, :, :P].contiguous(), v[:, :, :P].contiguous())
    outs.append(triton_paged_attention(q[:, :, :P], cache, 0, [table], [P], q_start=0))
    pos = P

    for t in range(P, T):
        cache.grow(table, pos + 1)
        cache.write(0, table, pos, k[:, :, t:t + 1].contiguous(), v[:, :, t:t + 1].contiguous())
        outs.append(triton_paged_attention(q[:, :, t:t + 1], cache, 0, [table], [pos + 1], q_start=pos))
        pos += 1

    got = torch.cat(outs, dim=2)
    ref = _reference(q, k, v, n_head, n_kv_head, q_start=0)
    maxdiff = (got - ref).abs().max().item()
    used = len(table)
    cache.free_blocks(table)
    return torch.allclose(got, ref, atol=1e-4, rtol=1e-3), maxdiff, used


def _check_batch(n_head, n_kv_head, D, S, block_size, num_blocks):
    """两条序列同长度批处理：块表不同、GQA 要正确。"""
    device = "cuda"
    torch.manual_seed(1)
    B, T = 2, 64
    q = torch.randn(B, n_head, S, D, device=device)
    k = torch.randn(B, n_kv_head, T, D, device=device)
    v = torch.randn(B, n_kv_head, T, D, device=device)

    cache = TritonPagedKVCache(1, n_kv_head, D, num_blocks, block_size, device=device)
    tables = [cache.new_block_table(), cache.new_block_table()]
    for b in range(B):
        cache.grow(tables[b], T)
        cache.write(0, tables[b], 0, k[b:b + 1].contiguous(), v[b:b + 1].contiguous())
    q_start = T - S
    got = triton_paged_attention(q, cache, 0, tables, [T, T], q_start=q_start)
    ref = _reference(q, k, v, n_head, n_kv_head, q_start=q_start)
    maxdiff = (got - ref).abs().max().item()
    for t in tables:
        cache.free_blocks(t)
    return torch.allclose(got, ref, atol=1e-4, rtol=1e-3), maxdiff


def _bench_batch(ctx_len, batch=32, block_n=16, n_head=8, n_kv_head=2, D=64, block_size=16, iters=50):
    """批量 decode：一个 kernel 里 B 条序列 × H 个 head。返回 (ms/step, tokens/s, GB/s)。"""
    device = "cuda"
    torch.manual_seed(2)
    blocks_per_seq = (ctx_len + block_size - 1) // block_size
    num_blocks = batch * blocks_per_seq + 8
    cache = TritonPagedKVCache(1, n_kv_head, D, num_blocks, block_size, device=device)
    tables = [cache.new_block_table() for _ in range(batch)]
    for b in range(batch):
        cache.grow(tables[b], ctx_len)
        k = torch.randn(1, n_kv_head, ctx_len, D, device=device)
        v = torch.randn(1, n_kv_head, ctx_len, D, device=device)
        cache.write(0, tables[b], 0, k, v)

    q = torch.randn(batch, n_head, 1, D, device=device)
    out = torch.empty_like(q)
    bt = cache.pack_block_table(tables)
    ctx = torch.full((batch,), ctx_len, dtype=torch.int32, device=device)
    kp, vp = cache.k[0], cache.v[0]
    scale = 1.0 / sqrt(D)
    grid = (batch * n_head,)

    def launch():
        _paged_attn_kernel[grid](
            q, kp, vp, bt, ctx, out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            kp.stride(1), kp.stride(2),
            vp.stride(1), vp.stride(2),
            bt.stride(0), bt.stride(1),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            n_head, n_kv_head, D, block_size,
            ctx_len - 1, 1, scale,
            BLOCK_D=triton.next_power_of_2(D),
            BLOCK_N=block_n,
        )

    for _ in range(10):
        launch()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        launch()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    tokens_per_s = batch / (ms * 1e-3)
    # DRAM 实际读量：K/V 只按 kv head 计；4 个 q head 共享同一个 kv head 的数据，靠 L2 命中，
    # 不重复计入 DRAM。若 L2 不命中，读量要乘 H/Hkv。
    nbytes = batch * n_kv_head * ctx_len * D * 4 * 2
    gbps = nbytes / (ms * 1e-3) / 1e9
    for t in tables:
        cache.free_blocks(t)
    return ms, tokens_per_s, gbps


def main():
    if not torch.cuda.is_available():
        print("skip: 没有 CUDA")
        return 0
    print("gpu:", torch.cuda.get_device_name(0), "| triton", triton.__version__)
    failed = 0

    cases = [
        ("4/4 D=8 bs=4", dict(n_head=4, n_kv_head=4, D=8, T=37, P=10, block_size=4, num_blocks=32)),
        ("4/2 D=8 bs=4", dict(n_head=4, n_kv_head=2, D=8, T=37, P=10, block_size=4, num_blocks=32)),
        ("4/2 D=8 bs=8", dict(n_head=4, n_kv_head=2, D=8, T=37, P=10, block_size=8, num_blocks=32)),
        ("8/2 D=64 bs=16", dict(n_head=8, n_kv_head=2, D=64, T=129, P=17, block_size=16, num_blocks=64)),
    ]
    for name, kw in cases:
        ok, maxdiff, blocks = _check_case(**kw)
        print(f"[{'PASS' if ok else 'FAIL'}] 连续生成 {name}: maxdiff={maxdiff:.2e}, blocks={blocks}")
        failed += 0 if ok else 1

    ok, maxdiff = _check_batch(8, 2, 64, S=9, block_size=16, num_blocks=64)
    print(f"[{'PASS' if ok else 'FAIL'}] 两条序列同批 GQA 8/2: maxdiff={maxdiff:.2e}")
    failed += 0 if ok else 1

    print()
    print("批量 decode 吞吐（B=32, H=8, Hkv=2, D=64, bs=16；GB/s 按 DRAM 实际读量，4060 Laptop 峰值约 272 GB/s）:")
    print("  ctx    BN=16 ms/step   BN=16 tok/s   BN=16 GB/s   BN=64 ms/step   BN=64 tok/s   BN=64 GB/s   %峰值")
    for ctx in (128, 512, 1024, 2048):
        m16, t16, b16 = _bench_batch(ctx, block_n=16)
        m64, t64, b64 = _bench_batch(ctx, block_n=64)
        print(f"  {ctx:5d}  {m16:11.3f}  {t16:11.0f}  {b16:11.1f}  {m64:12.3f}  {t64:11.0f}  {b64:11.1f}"
              f"  {b64 / 272 * 100:5.1f}%")

    print()
    if failed:
        print(f"{failed} 项未通过")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

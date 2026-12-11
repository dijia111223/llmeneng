"""第 0/1 阶段验收：KV Cache 接口收口 + 多层正确性。

跑法：
    $env:PYTHONUTF8="1"
    python check_stage1.py

判据：全部 PASS 才算过；任一 FAIL 会打印第一处失败。

这个文件只定义"怎么调用"，不定义"怎么实现"。接口名可以改，改完跟我说，我同步脚本。
"""
import sys
from math import sqrt

import torch

import kv

B, D, T, P = 1, 8, 12, 5

# 名字 -> (n_head, n_kv_head, n_layer)
SHAPES = {
    "4/4-L2": (4, 4, 2),
    "4/2-L2": (4, 2, 2),
}


def reference(q, k, v, n_head, n_kv_head):
    """全量重算的参考实现：q [B,n_head,T,D]，k/v [B,n_kv_head,T,D]，因果 mask。"""
    g = n_head // n_kv_head
    k_ref = k.repeat_interleave(g, dim=1)
    v_ref = v.repeat_interleave(g, dim=1)
    score = q @ k_ref.transpose(-2, -1) / sqrt(q.shape[-1])
    mask = torch.triu(torch.ones(q.shape[-2], q.shape[-2], dtype=torch.bool), diagonal=1)
    score = score.masked_fill(mask, float("-inf"))
    return torch.softmax(score, dim=-1) @ v_ref


def one_forward(cache, q, k, v, n_layer, pos):
    """一次 forward 的形状：每层拿同一个 pos 写同一批 token，pos 由调用方推进一次。"""
    outs = []
    for layer in range(n_layer):
        outs.append(kv.attention_with_cache(q, k, v, cache, layer, pos=pos))
    cache.advance(q.shape[-2])  # 一次 forward 只推进一次
    return outs


def check_shape(name, n_head, n_kv_head, n_layer):
    torch.manual_seed(0)
    q = torch.randn(B, n_head, T, D)
    k = torch.randn(B, n_kv_head, T, D)
    v = torch.randn(B, n_kv_head, T, D)
    cache = kv.KVCache(n_layer, B, n_kv_head, D, max_len=T)

    # prefill：一次喂 P 个 token
    outs = [[o] for o in one_forward(cache, q[:, :, :P], k[:, :, :P], v[:, :, :P], n_layer, 0)]
    if cache.pos != P:
        return f"prefill 后 pos={cache.pos}，应为 {P}（多层是不是每层都推进了一次）"

    # decode：逐 token，pos 从 P 走到 T-1
    for t in range(P, T):
        step = one_forward(cache, q[:, :, t:t + 1], k[:, :, t:t + 1], v[:, :, t:t + 1], n_layer, cache.pos)
        for layer in range(n_layer):
            outs[layer].append(step[layer])
    if cache.pos != T:
        return f"decode 后 pos={cache.pos}，应为 {T}"

    ref = reference(q, k, v, n_head, n_kv_head)
    for layer in range(n_layer):
        got = torch.cat(outs[layer], dim=2)
        diff = (got - ref).abs().max().item()
        if not torch.allclose(got, ref, atol=1e-5):
            return f"第 {layer} 层 cache 输出与全量重算不一致，maxdiff={diff:.2e}"

    want_bytes = 2 * n_layer * B * n_kv_head * T * D * 4  # K+V，fp32
    got_bytes = cache.nbytes()
    if got_bytes != want_bytes:
        return f"nbytes={got_bytes}，应为 {want_bytes}"
    return None


def check_layer_isolation():
    """两层写不同内容，读第 0 层不能读到第 1 层的东西。"""
    torch.manual_seed(1)
    cache = kv.KVCache(2, B, 2, D, max_len=T)
    k0 = torch.randn(B, 2, P, D)
    v0 = torch.randn(B, 2, P, D)
    k1 = torch.randn(B, 2, P, D)
    v1 = torch.randn(B, 2, P, D)

    for layer in range(2):
        cache.write(layer, 0, k0, v0) if layer == 0 else cache.write(layer, 0, k1, v1)

    rk, rv = cache.read(0, P)
    if not torch.allclose(rk, k0) or not torch.allclose(rv, v0):
        return "第 0 层的 K/V 被第 1 层覆盖了（write 的层参数没生效？）"
    return None


def main():
    failed = 0
    for name, (n_head, n_kv_head, n_layer) in SHAPES.items():
        err = check_shape(name, n_head, n_kv_head, n_layer)
        print(f"[{'PASS' if err is None else 'FAIL'}] {name}")
        if err:
            print(f"       {err}")
            failed += 1

    err = check_layer_isolation()
    print(f"[{'PASS' if err is None else 'FAIL'}] 层隔离")
    if err:
        print(f"       {err}")
        failed += 1

    print()
    if failed:
        print(f"{failed} 项未通过")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()

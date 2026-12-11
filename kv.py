import torch
from math import sqrt

# GQA：多 Q 对少 KV。q [B, n_head, S, D]，新 K/V [B, n_kv_head, S, D]，
# cache 里按层存 [B, n_kv_head, max_len, D]，读 [0 : pos+S] 后扩到 n_head。
#
# pos 的生命周期：由调用方传入，一次 forward 里所有层用同一个 pos 写同一批 token，
# forward 结束后只推进一次。attention 内部不再自己加 pos。


class KVCache:
    def __init__(self, n_layer, batch, n_kv_head, head_dim, max_len, dtype=torch.float32):
        shape = (batch, n_kv_head, max_len, head_dim)
        self.k = [torch.zeros(*shape, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.zeros(*shape, dtype=dtype) for _ in range(n_layer)]
        self._pos = 0  # 一次分配，全程复用

    @property
    def pos(self):
        return self._pos  # 已有的 token 数

    def write(self, layer, pos, k_new, v_new):
        # 把这一步的 K/V 写到第 layer 层的 [pos : pos+S] 段
        S = k_new.shape[-2]
        if pos + S > self.k[layer].shape[2]:
            raise IndexError(f"越界：pos={pos}, S={S}, max_len={self.k[layer].shape[2]}")
        self.k[layer][:, :, pos:pos + S, :] = k_new
        self.v[layer][:, :, pos:pos + S, :] = v_new

    def read(self, layer, upto=None):
        # 取出第 layer 层 [0 : upto] 的历史 K/V，默认到 pos
        upto = self._pos if upto is None else upto
        return self.k[layer][:, :, :upto, :], self.v[layer][:, :, :upto, :]

    def advance(self, n):
        # 推进 pos：一次 forward 只调一次
        self._pos += n

    def nbytes(self):
        # K+V 一共占多少字节
        return 2 * len(self.k) * self.k[0].numel() * self.k[0].element_size()


def attention_with_cache(q, k_new, v_new, cache, layer, pos=None, causal=True):
    if pos is None:
        pos = cache.pos
    S = q.shape[-2]
    if k_new.shape[-2] != S:
        raise ValueError(f"q 和 k_new 的序列长度不一致：{S} vs {k_new.shape[-2]}")

    cache.write(layer, pos, k_new, v_new)
    k_all, v_all = cache.read(layer, upto=pos + S)

    def expand(k, v):
        g = q.shape[1] // k.shape[1]
        if g > 1:
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)
        return k, v

    k_all, v_all = expand(k_all, v_all)

    score = q @ k_all.transpose(-2, -1) / sqrt(q.shape[-1])
    if causal:
        total = pos + S
        q_idx = torch.arange(pos, total).view(1, 1, S, 1)
        k_idx = torch.arange(total).view(1, 1, 1, total)
        score = score.masked_fill(q_idx < k_idx, float("-inf"))
    score = torch.softmax(score, dim=-1)
    return score @ v_all


def run(n_head, n_kv_head):
    torch.manual_seed(0)       # 固定种子，两次运行才可比
    B, D, L, T, P = 1, 8, 2, 12, 5

    q = torch.randn(B, n_head, T, D)
    k = torch.randn(B, n_kv_head, T, D)
    v = torch.randn(B, n_kv_head, T, D)

    # 参考路径
    g = n_head // n_kv_head
    k_ref = k.repeat_interleave(g, dim=1)
    v_ref = v.repeat_interleave(g, dim=1)
    score = q @ k_ref.transpose(-2, -1) / sqrt(q.shape[-1])
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    score = score.masked_fill(mask, float("-inf"))
    out_ref = torch.softmax(score, dim=-1) @ v_ref

    # cache 路径：先喂前 P 个，再逐个喂；pos 在循环外推进
    cache = KVCache(L, B, n_kv_head, D, max_len=T)
    pos = 0
    outs = [attention_with_cache(q[:, :, :P], k[:, :, :P], v[:, :, :P], cache, 0, pos=pos)]
    cache.advance(P)
    pos += P
    for t in range(P, T):
        outs.append(attention_with_cache(q[:, :, t:t + 1], k[:, :, t:t + 1],
                                         v[:, :, t:t + 1], cache, 0, pos=pos))
        cache.advance(1)
        pos += 1
    out_cache = torch.cat(outs, dim=2)
    print("out_ref.shape=%s, out_cache.shape=%s, pos=%d, nbytes=%d, maxdiff=%.2e, PASS=%s" % (
        out_ref.shape, out_cache.shape, cache.pos, cache.nbytes(),
        (out_ref - out_cache).abs().max().item(),
        "PASS" if torch.allclose(out_ref, out_cache, atol=1e-5) else "FAIL"))
    return cache.nbytes()


if __name__ == "__main__":
    n44 = run(4, 4)
    n42 = run(4, 2)
    print(f" nbyte减半:{n42}/{n44}={n42 / n44:.2f}")

"""投机解码独立 demo（不接入引擎，单独跑）。

包含：
1. 两个字符级小模型：target（2 层）和 draft（1 层，容量小、训练步数少）；
2. 贪心投机解码 vs target 贪心逐 token 解码，逐 token 比对；
3. 随机采样版：接受/拒绝 + 残差重采样，验经验分布是否贴回 target 分布；
4. 速度对照：wall time 和 target 前向次数。

跑法：
    $env:PYTHONUTF8="1"
    python spec_demo.py

约定：
- 每轮 target 只前向 1 次（输入 = 上轮最后吐出的 token + K 个草稿 token）；
- draft 每轮做 K+1 次前向（K 个草稿 + 1 次同步最后吐出的 token）。
"""
import time
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- 数据与 tokenizer

TEXT = (
    "the cat sat on the warm mat. the dog ran through the cold fog. "
    "a fox jumped over the lazy log. trees grow tall in the summer sun. "
    "rivers run down to the deep sea. birds sing in the morning light. "
    "the wind moves the green leaves. rain falls on the roof at night. "
    "children play in the park. the old man reads a book by the fire. "
    "a small boat moves across the lake. the moon rises over the hills. "
    "we walk along the river and talk about the day. "
    "the sun sets and the sky turns red. lamps light up the quiet street. "
) * 2  # 拼两遍：文本长一点，模型能记住更多转移，生成出来的东西才像话

VOCAB = sorted(set(TEXT))
STOI = {c: i for i, c in enumerate(VOCAB)}
ITOS = {i: c for i, c in enumerate(VOCAB)}
V = len(VOCAB)
IDS = torch.tensor([STOI[c] for c in TEXT], dtype=torch.long)
MAX_LEN = 4096


# ---------------------------------------------------------------- 模型（带 KV cache）

class KVCache:
    def __init__(self, n_layer, n_head, head_dim, max_len, batch=1):
        shape = (batch, n_head, max_len, head_dim)
        self.k = [torch.zeros(shape) for _ in range(n_layer)]
        self.v = [torch.zeros(shape) for _ in range(n_layer)]
        self.pos = 0

    def write(self, layer, pos, k, v):
        S = k.shape[2]
        self.k[layer][:, :, pos:pos + S, :] = k
        self.v[layer][:, :, pos:pos + S, :] = v

    def read(self, layer, upto):
        return self.k[layer][:, :, :upto, :], self.v[layer][:, :, :upto, :]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cache, layer, pos):
        B, S, _ = x.shape
        q = self.wq(x).reshape(B, S, self.n_head, self.d_head).transpose(1, 2)
        k = self.wk(x).reshape(B, S, self.n_head, self.d_head).transpose(1, 2)
        v = self.wv(x).reshape(B, S, self.n_head, self.d_head).transpose(1, 2)
        if cache is not None:
            cache.write(layer, pos, k, v)          # 写入口用传进来的 pos
            k_all, v_all = cache.read(layer, pos + S)
        else:
            k_all, v_all = k, v
        score = q @ k_all.transpose(-2, -1) / sqrt(self.d_head)
        q_idx = torch.arange(pos, pos + S).view(S, 1)
        if cache is not None:
            k_idx = torch.arange(pos + S).view(1, -1)       # 历史 [0, pos+S)
        else:
            k_idx = torch.arange(pos, pos + S).view(1, -1)  # 没有 cache 时只有当前窗口
        score = score.masked_fill(q_idx < k_idx, float("-inf"))   # 因果 mask
        out = torch.softmax(score, dim=-1) @ v_all
        return self.wo(out.transpose(1, 2).reshape(B, S, -1))


class Block(nn.Module):
    def __init__(self, d_model, n_head, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )

    def forward(self, x, cache, layer, pos):
        x = x + self.attn(self.ln1(x), cache, layer, pos)
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, d_model, n_head, d_ff, n_layer):
        super().__init__()
        self.tok = nn.Embedding(V, d_model)
        self.pos = nn.Embedding(MAX_LEN, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head, d_ff) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, V, bias=False)

    def new_cache(self, max_len=None):
        max_len = MAX_LEN if max_len is None else max_len
        attn = self.blocks[0].attn
        return KVCache(len(self.blocks), attn.n_head, attn.d_head, max_len)

    def forward(self, idx, cache=None, pos=0):
        S = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(pos, pos + S).unsqueeze(0))
        for i, block in enumerate(self.blocks):
            x = block(x, cache, i, pos)
        return self.head(self.ln(x))


# ---------------------------------------------------------------- 训练

def train(model, steps, seq_len, lr, seed, data=None):
    """随机窗口训练；pos 传绝对位置，否则位置编码只学过 0..31，生成超过 32 就会漂。"""
    data = IDS if data is None else data
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss = None
    for _ in range(steps):
        start = torch.randint(0, len(data) - seq_len - 1, (1,)).item()
        x = data[start:start + seq_len].unsqueeze(0)
        y = data[start + 1:start + seq_len + 1].unsqueeze(0)
        logits = model(x, pos=start)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item()


# ---------------------------------------------------------------- 基础解码

@torch.no_grad()
def prefill(model, ids):
    cache = model.new_cache()
    logits = model(ids.unsqueeze(0), cache, 0)
    cache.pos = ids.shape[0]
    return logits[:, -1], cache


@torch.no_grad()
def step(model, tok, cache):
    logits = model(tok.view(1, 1), cache, cache.pos)
    cache.pos += 1
    return logits[:, -1], cache


@torch.no_grad()
def greedy_target(model, prompt, n_new):
    """target 自己逐 token 贪心解码，作为对照。"""
    ids = [STOI[c] for c in prompt]
    logits, cache = prefill(model, torch.tensor(ids))
    out = []
    for _ in range(n_new):
        tok = int(logits.argmax(-1))
        out.append(tok)
        logits, cache = step(model, torch.tensor([tok]), cache)
    return "".join(ITOS[t] for t in out)


# ---------------------------------------------------------------- 贪心投机解码

@torch.no_grad()
def greedy_spec(target, draft, prompt, n_new, K=4):
    """返回 (生成文本, 统计)。每轮 target 前向 1 次：输入 [上个 token] + K 个草稿。"""
    prompt_ids = [STOI[c] for c in prompt]
    # target 的 cache 停在 prompt 少一个 token 的位置：下一轮 verify 会把最后一个 token 一起喂进去
    logits_t, cache_t = prefill(target, torch.tensor(prompt_ids[:-1]))
    logits_d, cache_d = prefill(draft, torch.tensor(prompt_ids))

    produced = []
    stats = {"rounds": 0, "draft_tokens": 0, "accepted": 0}
    last_tok = prompt_ids[-1]
    while len(produced) < n_new:
        stats["rounds"] += 1
        # 1) draft 连续提 K 个 token
        props = []
        lg = logits_d
        for _ in range(K):
            tok = int(lg.argmax(-1))
            props.append(tok)
            lg, cache_d = step(draft, torch.tensor([tok]), cache_d)
        stats["draft_tokens"] += K
        # 2) target 一次前向验 K+1 个 token：[last_tok] + props
        verify_in = torch.tensor([[last_tok] + props])
        verify_logits = target(verify_in, cache_t, cache_t.pos)
        cache_t.pos += K + 1
        # 3) 从前往后接受，第一个不一致的位置用 target 的 token 顶上
        n_acc = 0
        for j in range(K):
            if int(verify_logits[0, j].argmax(-1)) == props[j]:
                n_acc += 1
            else:
                break
        stats["accepted"] += n_acc
        produced.extend(props[:n_acc])
        if n_acc < K:
            produced.append(int(verify_logits[0, n_acc].argmax(-1)))
        else:
            produced.append(int(verify_logits[0, K].argmax(-1)))
        last_tok = produced[-1]
        # 4) 同步 cache：target 截到 len(context)-1，draft 截到 len(context)-1 再补最后一个 token
        ctx_len = len(prompt_ids) + len(produced)
        cache_t.pos = ctx_len - 1
        cache_d.pos = ctx_len - 1
        logits_d, cache_d = step(draft, torch.tensor([last_tok]), cache_d)

    return "".join(ITOS[t] for t in produced[:n_new]), stats


# ---------------------------------------------------------------- 随机采样版

def _residual_sample(p, q, gen):
    """从 normalize(max(p-q,0)) 里采样一个 token。"""
    resid = torch.clamp(p - q, min=0)
    return int(torch.multinomial(resid / resid.sum(), 1, generator=gen))


@torch.no_grad()
def stochastic_spec(target, draft, prompt, n_new, K=4, gen=None):
    """标准投机采样：draft 采样出 K 个 token，target 按 min(1,p/q) 接受，拒绝则残差重采样。

    返回 (生成文本, 统计, 每个 token 的 target 概率分布)。
    """
    gen = torch.Generator().manual_seed(0) if gen is None else gen
    prompt_ids = [STOI[c] for c in prompt]
    _, cache_t = prefill(target, torch.tensor(prompt_ids[:-1]))
    logits_d, cache_d = prefill(draft, torch.tensor(prompt_ids))

    produced = []
    stats = {"rounds": 0, "draft_tokens": 0, "accepted": 0}
    last_tok = prompt_ids[-1]
    while len(produced) < n_new:
        stats["rounds"] += 1
        props, qs = [], []
        lg = logits_d
        for _ in range(K):
            q = torch.softmax(lg[0], dim=-1)
            tok = int(torch.multinomial(q, 1, generator=gen))
            props.append(tok)
            qs.append(q)
            lg, cache_d = step(draft, torch.tensor([tok]), cache_d)
        stats["draft_tokens"] += K

        verify_logits = target(torch.tensor([[last_tok] + props]), cache_t, cache_t.pos)
        cache_t.pos += K + 1
        ps = [torch.softmax(verify_logits[0, j], dim=-1) for j in range(K + 1)]

        accepted = 0
        emitted = None
        for j in range(K):
            ratio = float(ps[j][props[j]] / qs[j][props[j]])
            u = float(torch.rand(1, generator=gen))
            if u < min(1.0, ratio):
                accepted += 1
                emitted = props[j]
            else:
                emitted = _residual_sample(ps[j], qs[j], gen)
                break
        if accepted == K:  # 全接受：从 target 分布补一个 bonus token
            emitted = int(torch.multinomial(ps[K], 1, generator=gen))
        stats["accepted"] += accepted
        produced.extend(props[:accepted])
        produced.append(emitted)
        last_tok = produced[-1]

        ctx_len = len(prompt_ids) + len(produced)
        cache_t.pos = ctx_len - 1
        cache_d.pos = ctx_len - 1
        logits_d, cache_d = step(draft, torch.tensor([last_tok]), cache_d)

    return "".join(ITOS[t] for t in produced[:n_new]), stats


# ---------------------------------------------------------------- 验收

def check_greedy_equivalence(target, draft, prompt, n_new, K):
    ref = greedy_target(target, prompt, n_new)
    got, stats = greedy_spec(target, draft, prompt, n_new, K=K)
    ok = ref == got
    print(f"[{'PASS' if ok else 'FAIL'}] 贪心逐 token 一致（K={K}, n={n_new}）")
    if not ok:
        for i, (a, b) in enumerate(zip(ref, got)):
            if a != b:
                print(f"    第一个分歧在第 {i} 个 token：target={a!r} spec={b!r}")
                print(f"    target: ...{''.join(ref[max(0, i - 8):i + 4])!r}")
                print(f"    spec  : ...{''.join(got[max(0, i - 8):i + 4])!r}")
                break
    return ok, ref, got, stats


def check_residual_sampler(n=200_000, seed=0):
    """合成分布上验证「接受/拒绝 + 残差重采样」的输出分布等于 target 分布。"""
    gen = torch.Generator().manual_seed(seed)
    p = torch.rand(V, generator=gen)
    p = p / p.sum()
    q = torch.rand(V, generator=gen)
    q = q / q.sum()

    xs = torch.multinomial(q, n, replacement=True, generator=gen)
    u = torch.rand(n, generator=gen)
    p_x, q_x = p[xs], q[xs]
    accept = u < torch.clamp(p_x / q_x, max=1.0)
    out = xs.clone()
    n_rej = int((~accept).sum())
    if n_rej:
        resid = torch.clamp(p - q, min=0)
        resid = resid / resid.sum()
        out[~accept] = torch.multinomial(resid, n_rej, replacement=True, generator=gen)
    freq = torch.bincount(out, minlength=V).double() / n
    tv = 0.5 * (freq - p.double()).abs().sum().item()
    print(f"[{'PASS' if tv < 0.02 else 'FAIL'}] 残差重采样分布对齐：n={n} TV={tv:.4f}")
    return tv < 0.02


def check_stochastic_model(target, draft, prompt, n_samples=1500, K=4):
    """模型上跑 n 次投机采样，看第一个 token 的经验分布是否贴回 target 分布。"""
    ids = torch.tensor([[STOI[c] for c in prompt]])
    logits = target(ids)
    p_target = torch.softmax(logits[0, -1], dim=-1)

    count = torch.zeros(V)
    n_acc = n_draft = 0
    for i in range(n_samples):
        gen = torch.Generator().manual_seed(i)
        text, stats = stochastic_spec(target, draft, prompt, n_new=1, K=K, gen=gen)
        count[STOI[text[0]]] += 1
        n_acc += stats["accepted"]
        n_draft += stats["draft_tokens"]
    freq = count / n_samples
    tv = 0.5 * (freq - p_target).abs().sum().item()
    print(f"[{'PASS' if tv < 0.12 else 'FAIL'}] 模型随机投机采样分布对齐：n={n_samples} TV={tv:.4f}")
    print(f"  随机模式下接受率 {n_acc / max(1, n_draft):.1%}（拒绝路径在这条测试里会被走到）")
    return tv < 0.12


def bench(target, draft, prompt, n_new, K):
    t0 = time.perf_counter()
    ref = greedy_target(target, prompt, n_new)
    t_base = time.perf_counter() - t0
    t0 = time.perf_counter()
    got, stats = greedy_spec(target, draft, prompt, n_new, K=K)
    t_spec = time.perf_counter() - t0
    n_rounds = stats["rounds"]
    print(f"  target 逐 token : {t_base * 1000:7.1f} ms  target 前向 {n_new} 次")
    print(f"  投机 (K={K})     : {t_spec * 1000:7.1f} ms  target 前向 {n_rounds} 次"
          f"  draft 前向 {stats['draft_tokens'] + n_rounds} 次")
    print(f"  接受率 {stats['accepted'] / max(1, stats['draft_tokens']):.1%}"
          f"  平均每轮 {n_new / max(1, n_rounds):.2f} 个 token"
          f"  target 前向次数比 {n_new / max(1, n_rounds):.2f}x")
    print(f"  实测耗时比 baseline/spec = {t_base / t_spec:.2f}x"
          f"（CPU 上 draft 前向和 Python 开销占比高，省下来的是 target 前向次数，不一定是墙钟）")
    print(f"  baseline 输出: {''.join(ref)}")
    print(f"  投机输出    : {''.join(got)}")
    assert ref == got


def main():
    torch.manual_seed(0)
    target = TinyGPT(d_model=64, n_head=4, d_ff=128, n_layer=2)
    draft = TinyGPT(d_model=32, n_head=2, d_ff=64, n_layer=1)
    print(f"vocab={V} target 参数量={sum(p.numel() for p in target.parameters())}"
          f" draft 参数量={sum(p.numel() for p in draft.parameters())}")

    print("\n=== 训练 ===")
    loss_t = train(target, steps=2500, seq_len=32, lr=3e-3, seed=1)
    print(f"target loss {loss_t:.4f}")

    # draft 用 target 的贪心输出做蒸馏（真实系统里 draft 通常就是这么来的）：
    # 直接在原文本上训 draft，它会学成"另一个模型"，和 target 的 argmax 对不齐，接受率很低。
    prompts = ["the cat sat ", "rain falls on ", "lamps light up "]
    distill = "".join(p + greedy_target(target, p, 200) for p in prompts)
    distill_ids = torch.tensor([STOI[c] for c in distill])
    loss_d = train(draft, steps=600, seq_len=32, lr=3e-3, seed=2, data=distill_ids)
    print(f"draft loss（蒸馏后）{loss_d:.4f}，语料 {len(distill)} 字符")

    prompt = "the moon rises "  # 和蒸馏用的 3 条 prompt 都不重合
    print("\n=== 贪心投机解码 ===")
    ok, ref, got, stats = check_greedy_equivalence(target, draft, prompt, n_new=80, K=4)
    print(f"  接受率 {stats['accepted'] / max(1, stats['draft_tokens']):.1%}"
          f"  平均每轮 {80 / max(1, stats['rounds']):.2f} 个 token")
    print(f"  输出: {''.join(got)}")
    if stats["accepted"] == stats["draft_tokens"]:
        print("  注：这里 100% 是「draft 蒸馏到位」的上限；真实系统 draft 容量小、"
              "语料和 target 有差，接受率通常 60~80%，每个 target 前向拿到的 token 数按比例打折。")

    print("\n=== 随机采样：接受/拒绝 + 残差重采样 ===")
    ok &= check_residual_sampler()
    ok &= check_stochastic_model(target, draft, prompt)

    print("\n=== 速度 ===")
    bench(target, draft, prompt, n_new=120, K=4)

    print()
    if ok:
        print("全部通过")
        return 0
    print("有检查未通过")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

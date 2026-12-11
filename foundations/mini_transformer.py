import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))    # γ 初始全 1
        self.beta  = nn.Parameter(torch.zeros(d_model))   # β 初始全 0
        self.eps = eps
    def forward(self, x):
        mean=x.mean(dim=-1,keepdim=True)# 1. 沿最后一维算 mean 和 var（keepdims=True，因为要广播回去）
        var=x.var(dim=-1,keepdim=True,unbiased=False)
        nom=(x-mean)/torch.sqrt(var+self.eps)# 2. 归一化：(x - mean) / sqrt(var + eps)
        out=(nom * self.gamma) + self.beta# 3. 缩放平移：* gamma + beta
        return out
   

 



###mini-transformer
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = d_model // n_heads
        # ③ 需要 3 组线性变换：W_Q, W_K, W_V，每组把 d_model 映射到 d_model
        #    然后用一个 nn.Linear 就能同时服务所有头（输出按头切分）
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)   # 输出投影（可加可不加，建议加）

    def forward(self, x):
    
     B, S, D = x.shape
     Q = self.W_Q(x).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)  # [B,nh,S,dh]
     K = self.W_K(x).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
     V = self.W_V(x).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
     scores = Q @ K.transpose(-2, -1) / (self.d_head ** 0.5)   # [B,nh,S,S]
     a = F.softmax(scores, dim=-1)
     out = a @ V                                              # [B,nh,S,dh]
     out = out.transpose(1, 2).reshape(B, S, D)               # 拼回头
     return self.W_O(out)
       

# ---------- FFN（前馈网络） ----------
class FFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # ⑧ 两个线性层：d_model → d_ff → d_model，中间 ReLU
        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x
    
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FFN(d_model, d_ff)
        self.layernorm1 = LayerNorm(d_model)
        self.layernorm2 = LayerNorm(d_model)
    def forward(self, x):
        # ⑩ Pre-LN 顺序：x = x + attn(LN1(x))；x = x + ffn(LN2(x))
        x = x + self.attn(self.layernorm1(x))
        x = x + self.ffn(self.layernorm2(x))
        return x

def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    PE = np.zeros((seq_len, d_model))
    pos = np.arange(seq_len).reshape(-1, 1)  # 形状 [seq_len, 1]
    i = np.arange(d_model // 2).reshape(1, -1)  # 形状 [1, d_model//2]
    div_term = np.exp(-np.log(10000) *  i / d_model)  # 形状 [1, d_model//2]
    PE[:, 0::2] = np.sin(pos * div_term)  # 偶数维度
    PE[:, 1::2] = np.cos(pos * div_term)  # 奇数维度
    return PE


class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)      # ① token id → 向量
        self.blocks = nn.ModuleList([                       # ② N 个 block 叠起来
            TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, vocab_size)          # ③ 输出头：每个位置预测下一个词

    def forward(self, tokens):
        x = self.embed(tokens)   
        S =tokens.shape[1]            # [B, S] → [B, S, D]
        pe =positional_encoding(S,self.embed.embedding_dim)     # ④ 加位置编码（注意：要加到 embedding 上！）
        pe=torch.tensor(pe,dtype=torch.float32)
        x=x+pe
        for block in self.blocks:            # ⑤ 过 N 个 block
            x = block(x)
        return self.head(x)                  # ⑥ → [B, S, vocab_size]

model = MiniTransformer(vocab_size=100, d_model=16, n_heads=4, d_ff=32, n_layers=2)
tokens = torch.randint(0, 100, (2, 10))
logits = model(tokens)
print(logits.shape)    # 期望 [2, 10, 100]
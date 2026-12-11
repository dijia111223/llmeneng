import torch
import torch.nn.functional as F

X =torch.randn(3,4)
W_Q =torch.randn(4,4);W_K=torch.randn(4,4);W_V=torch.randn(4,4)

Q=X@W_Q
K=X@W_K 
V=X@W_V

scores=Q@K.T/(4**0.5)
weight=F.softmax(scores,dim=-1)
out=weight@V

print(weight.sum(dim=1))
print(out.shape)



import torch
import torch.nn.functional as F

torch.manual_seed(0)
X = torch.randn(3, 8)                      # [seq=3, d=8]
d_head = 4                                  # 每头 4 维，2 个头

def head(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = (Q @ K.T) / (d_head ** 0.5)
    w = F.softmax(scores, dim=-1)
    return w @ V, w                          # 返回结果 + 权重

# 头1：只看前 4 维
Wq1 = torch.randn(4, 4); Wk1 = torch.randn(4, 4); Wv1 = torch.randn(4, 4)
out1, w1 = head(X[:, :4], Wq1, Wk1, Wv1)

# 头2：只看后 4 维
Wq2 = torch.randn(4, 4); Wk2 = torch.randn(4, 4); Wv2 = torch.randn(4, 4)
out2, w2 = head(X[:, 4:], Wq2, Wk2, Wv2)

out = torch.cat([out1, out2], dim=-1)       # 拼回 [3,8]
print("w1:\n", w1)
print("w2:\n", w2)                          # 两个头的权重不同 = 关注角度不同
print("out 形状:", out.shape)                # [3,8]
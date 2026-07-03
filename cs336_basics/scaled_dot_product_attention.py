import math
import torch
from einops import einsum
from cs336_basics.softmax import softmax   # 用你刚写好的 softmax（路径按你的项目结构调整）


def scaled_dot_product_attention(
    Q: torch.Tensor,      # (batch, ..., seq_len, d_k)
    K: torch.Tensor,      # (batch, ..., seq_len, d_k)
    V: torch.Tensor,      # (batch, ..., seq_len, d_v)
    mask: torch.Tensor | None = None,   # (seq_len, seq_len) 布尔，True=可以attend
) -> torch.Tensor:        # 返回 (batch, ..., seq_len, d_v)

    d_k = Q.shape[-1]   # 取出 d_k，用于缩放

    # Step 1: 计算 Q K^T，得到注意力分数 (attention scores)
    # 数学上是 Q @ K^T，形状 (..., seq_len_q, seq_len_k)
    # 关键：K 要在最后两维转置（不是整个张量转置！前面的 batch 维要保持对齐）
    # 用 einsum 最清晰、也自动处理任意多的 batch 维：
    #   Q: (... queries d_k), K: (... keys d_k) -> scores: (... queries keys)
    scores = einsum(
        Q, K,
        "... queries d_k, ... keys d_k -> ... queries keys"
    )

    # Step 2: 除以 sqrt(d_k) 缩放
    # 为什么：d_k 大时点积数值会很大，softmax 会进入梯度极小的饱和区，缩放拉回来
    scores = scores / math.sqrt(d_k)  # 填 sqrt(d_k)

    # Step 3: 应用 mask —— 把 False 的位置设成 -inf
    # 为什么 -inf：exp(-inf)=0，softmax 后这些位置概率正好为 0
    # mask 是 (seq_len, seq_len)，会广播到 scores 的 (..., seq_len, seq_len)
    if mask is not None:
        # 提示：torch.where(条件, A, B) —— 条件为True取A，为False取B
        #   或者用 masked_fill：scores.masked_fill(~mask, float('-inf'))
        # 注意 mask=True 表示"可以attend"（保留原值），False 表示"屏蔽"（设 -inf）
        scores = scores.masked_fill(~mask, float('-inf'))

    # Step 4: 对最后一维（keys 维）做 softmax，得到注意力权重
    # 为什么是最后一维：每个 query 要在所有 key 上得到一个归一化的分布
    attn_weights = softmax(scores, dim=-1)   # 填最后一维的编号

    # Step 5: 用注意力权重对 V 加权求和
    # attn: (... queries keys), V: (... keys d_v) -> out: (... queries d_v)
    output = einsum(
        attn_weights, V,
        "... queries keys, ... keys d_v -> ... queries d_v"
    )

    return output
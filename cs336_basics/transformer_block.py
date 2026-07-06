import math
import torch
import torch.nn as nn
import torch
import torch.nn.init as init
from cs336_basics.rmsnorm import RMSnorm
from cs336_basics.multihead_self_attention import MultiHeadSelfAttention
from cs336_basics.positionwise_feedforward import SwiGLU
from cs336_basics.rope import RotaryPositionalEmbedding

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta):
        super().__init__()
        # 四个组件，命名建议对应 adapter 的 state_dict key:
        self.ln1  = RMSnorm(d_model)  
        self.rope = RotaryPositionalEmbedding(theta=theta, d_k=d_model // num_heads, max_seq_len=max_seq_len)                       # 子层1 的 norm
        self.attn = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads, rope=self.rope)              # 你的 MHA 接口自己填参数
        self.ln2  = RMSnorm(d_model)                         # 子层2 的 norm（独立实例）
        self.ffn  = SwiGLU(d_model, d_ff)                    # position-wise FFN

    def forward(self, x):
        # in: x  (..., seq_len, d_model)
        # 子层 1: 残差 + MHA(norm(x))
        y =x+ self.attn(self.ln1(x))   # ← 你写。想清楚 norm 作用在哪一支、残差加的是谁

        # 子层 2: 残差 + FFN(norm(y))
        out = y + self.ffn(self.ln2(y))

        return out
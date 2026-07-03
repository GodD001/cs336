import torch
import torch.nn as nn
from cs336_basics.Linear import Linear

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int = None, device=None, dtype=None):
        super().__init__()
        
        if d_ff is None:
            # 提示1：先算 8/3 * d_model
            # 提示2：round 到最近的 64 的倍数，公式类似 round(x / 64) * 64
            x=(8/3)*d_model
            d_ff = round(x/64)*64

        # 提示3：三个 Linear 层，注意维度方向
        # w1: d_model -> d_ff  （用来生成被 SiLU 激活的那一支）
        # w3: d_model -> d_ff  （用来生成"门控"的那一支，不经过激活函数）
        # w2: d_ff -> d_model  （最后投影回原始维度）
        self.w1 = Linear(d_model,d_ff,device=device, dtype=dtype)

        self.w2 = Linear(d_ff, d_model,device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff,device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 提示4：SiLU(x) = x * sigmoid(x)，用 torch.sigmoid 实现
        s=self.w1(x)
        silu_out = s * torch.sigmoid(s) # 对 self.w1(x) 做 SiLU

        # 提示5：门控分支，直接过 w3，不加激活函数
        gate = self.w3(x)

        # 提示6：两支逐元素相乘
        gated = gate * silu_out

        # 提示7：最后过 w2 投影回 d_model
        return self.w2(gated)
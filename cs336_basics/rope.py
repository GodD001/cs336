import torch
from einops import rearrange, einsum


class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        # d_k 必须是偶数，因为要两两配对做旋转
        assert d_k % 2 == 0

        # Step 1: 计算每一对维度的频率 (逆频率)
        # 公式: theta_{i,k} = i / theta^{(2k-2)/d_k}，其中 k = 1, ..., d_k/2
        # 也就是说频率部分只跟 k 有关，和位置 i 无关
        # 提示：用 torch.arange(0, d_k, 2) 得到 [0, 2, 4, ..., d_k-2]，一共 d_k/2 个值
        # inv_freq 的 shape 应该是 (d_k/2,)
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))

        # Step 2: 构造所有位置 i = 0, ..., max_seq_len-1
        # positions shape: (max_seq_len,)
        positions = torch.arange(max_seq_len, device=device).float()

        # Step 3: 外积，得到每个位置、每一对维度上的角度 theta_{i,k}
        # freqs shape: (max_seq_len, d_k/2)
        # 提示：可以用 einsum(positions, inv_freq, "i, k -> i k") 或者 torch.outer
        freqs = einsum(positions, inv_freq, "i, k -> i k")

        # Step 4: 预计算 cos 和 sin，注册为 buffer（不是参数，不需要梯度，也不参与 state_dict 保存）
        cos = freqs.cos()  # (max_seq_len, d_k/2)
        sin = freqs.sin()  # (max_seq_len, d_k/2)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x shape: (..., seq_len, d_k)
        # token_positions shape: (..., seq_len)

        # Step 1: 根据 token_positions 从预计算好的 cos/sin 表中取出对应位置的值
        # 结果 shape 应为 (..., seq_len, d_k/2)
        cos = self.cos[token_positions]   # 用 token_positions 做索引
        sin = self.sin[token_positions]

        # Step 2: 把 x 的最后一维拆成两半：偶数位置和奇数位置
        # 按题目公式，配对方式是相邻两个一组: (x1,x2), (x3,x4), ...
        # 即 x1 = x[..., 0::2]，x2 = x[..., 1::2]
        x1 = x[..., 0::2]   # 偶数下标: 0, 2, 4, ...
        x2 = x[..., 1::2]   # 奇数下标: 1, 3, 5, ...

        # Step 3: 应用旋转矩阵
        # [cos  -sin] [x1]   [x1*cos - x2*sin]
        # [sin   cos] [x2] = [x1*sin + x2*cos]
        rotated_x1 = x1 * cos - x2 * (sin)
        rotated_x2 = x1 * sin + x2 * cos

        # Step 4: 把两部分重新交织(interleave)回原来的顺序
        # 提示：可以用 torch.stack 再 rearrange，或者用 empty_like 手动赋值回偶数/奇数位置
        out = torch.stack([rotated_x1, rotated_x2], dim=-1)
        out = rearrange(out, "... d two -> ... (d two)")

        return out
import torch
from einops import rearrange, einsum
from cs336_basics.Linear import Linear                              # 你的 Linear 模块
from cs336_basics.rope import RotaryPositionalEmbedding            # 你的 RoPE 模块
from cs336_basics.scaled_dot_product_attention import scaled_dot_product_attention    # 你刚写的函数
# 路径按你实际项目结构调整


class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,  # 可选，传入共享的RoPE模块
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0   # d_model 必须能被 num_heads 整除

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads   # 每个头的维度 d_k = d_v = d_model / h
        self.rope = rope

        # 四个投影矩阵，都是 Linear(无bias)
        # W_q, W_k, W_v: 把 d_model 投影到 h*d_k = d_model（所有头拼在一起）
        # 注意：输出维度是 num_heads * d_k = d_model，一个Linear同时算出所有头
        self.q_proj = Linear(d_model, num_heads * self.d_k, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, num_heads * self.d_k, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, num_heads * self.d_k, device=device, dtype=dtype)
        # W_o: 把拼接后的多头输出投影回 d_model
        self.output_proj = Linear(num_heads * self.d_k, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        # x shape: (..., seq_len, d_model)
        seq_len = x.shape[-2]

        # ── Step 1: 三次投影，算出 Q K V ──
        # 每个都是 (..., seq_len, num_heads * d_k) = (..., seq_len, d_model)
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # ── Step 2: 拆多头 ──
        # 把最后一维 (num_heads * d_k) 拆成 (num_heads, d_k)，
        # 并把 num_heads 维挪到 seq_len 前面，让它成为"batch-like"维度
        # 目标 shape: (..., num_heads, seq_len, d_k)
        # 提示：用 rearrange，模式 "... seq (h d) -> ... h seq d"
        Q = rearrange(Q, "... seq (h d) -> ... h seq d", h=self.num_heads)
        K = rearrange(K, "... seq (h d) -> ... h seq d", h=self.num_heads)
        V = rearrange(V, "... seq (h d) -> ... h seq d", h=self.num_heads)

        # ── Step 3: 应用 RoPE（如果有）到 Q 和 K（不是 V！）──
        # 关键：head 维已经在前面当 batch 处理了，RoPE 对每个头用相同旋转
        if self.rope is not None:
            if token_positions is None:
                # 默认位置就是 0,1,2,...,seq_len-1
                token_positions = torch.arange(seq_len, device=x.device)
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        # ── Step 4: 构造因果 mask ──
        # 下三角为 True（可以attend），上三角为 False（未来，屏蔽）
        # shape (seq_len, seq_len)
        # 提示：torch.tril(torch.ones(seq,seq, dtype=bool)) 得到下三角全True
        #   或者用广播比较：位置索引 j <= i
        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device)
        )

        # ── Step 5: 调用你写好的 scaled_dot_product_attention ──
        # Q K V: (..., num_heads, seq_len, d_k)，head 维被当作 batch 维处理
        # 输出: (..., num_heads, seq_len, d_k)
        attn_output = scaled_dot_product_attention(Q, K, V, mask=causal_mask)

        # ── Step 6: 合并多头（Step 2 的逆操作）──
        # 把 (..., num_heads, seq_len, d_k) 变回 (..., seq_len, num_heads * d_k)
        # 提示：rearrange "... h seq d -> ... seq (h d)"
        attn_output = rearrange(attn_output, "... h seq d -> ... seq (h d)")

        # ── Step 7: 输出投影 W_o ──
        # (..., seq_len, d_model) -> (..., seq_len, d_model)
        output = self.output_proj(attn_output)

        return output
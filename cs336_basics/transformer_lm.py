import torch 
import torch.nn as nn
from cs336_basics.Linear import Linear            
from cs336_basics.embedding import Embedding
from cs336_basics.transformer_block import TransformerBlock
from cs336_basics.rmsnorm import RMSnorm
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, context_length, d_model,
                 num_layers, num_heads, d_ff, theta):
        super().__init__()
        # 命名刻意对齐 reference state_dict 的 key,
        # adapter 就不用再受一遍上次的罪:
        #   token_embeddings.weight
        #   layers.{i}.attn.q_proj.weight / layers.{i}.ln1.weight / ...
        #   ln_final.weight
        #   lm_head.weight
        self.token_embeddings = Embedding(vocab_size, d_model)  # ← 你写:你的 Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
    TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        max_seq_len= context_length,
        theta=theta,
        
    )
    for _ in range(num_layers)
])            # ← 你写:num_layers 个 TransformerBlock
                                     #   想清楚两件事:
                                     #   1) 为什么必须 nn.ModuleList,普通 list 会死在哪?
                                     #   2) RoPE 的 max_seq_len 该传这里哪个参数?
        self.ln_final = RMSnorm(d_model)          # ← 你写
        self.lm_head = Linear(d_model, vocab_size)         # ← 你写:d_model → vocab_size

    def forward(self, token_ids):
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x= layer(x)
        x=self.ln_final(x)
        logtics= self.lm_head(x)
        return logtics
        # in:  (batch, seq)              int64 的 token id
        # out: (batch, seq, vocab_size)  logits
        ...  # ← 你写:embed → 依次过每个 block → ln_final → lm_head

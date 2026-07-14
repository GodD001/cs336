from cs336_basics.softmax import softmax
import torch
from cs336_basics.transformer_lm import TransformerLM


@torch.no_grad()
def decode(
    model: TransformerLM,
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    model.eval()

    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")

    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    if prompt.dim() == 1:
        prompt = prompt.unsqueeze(0)  # (t,) -> (1, t)

    x = prompt.to(device)
    generated: list[int] = []

    for _ in range(max_new_tokens):
        logits = model(x)               # (1, cur_len, vocab_size)
        next_logits = logits[0, -1, :]  # (vocab_size,)

        # A. temperature scaling
        probs = softmax(next_logits / temperature, dim=-1)

        # B. top-p / nucleus sampling
        if top_p is not None:
            # 按概率从大到小排序
            sorted_probs, sorted_indices = torch.sort(
                probs,
                descending=True,
            )

            # 累计概率
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            # 删除累计概率超过 top_p 后面的 token
            remove_mask = cumulative_probs > top_p

            # 保留第一个让累计概率超过 top_p 的 token
            remove_mask[1:] = remove_mask[:-1].clone()
            remove_mask[0] = False

            sorted_probs[remove_mask] = 0.0

            # 重新归一化，使概率和重新等于 1
            sorted_probs = sorted_probs / sorted_probs.sum()

            # 恢复到原 vocab 顺序
            probs = torch.zeros_like(probs)
            probs.scatter_(0, sorted_indices, sorted_probs)

        # C. 按概率采样
        next_id = torch.multinomial(
            probs,
            num_samples=1,
        ).item()

        generated.append(next_id)

        if eos_token_id is not None and next_id == eos_token_id:
            break

        next_tok = torch.tensor(
            [[next_id]],
            dtype=torch.long,
            device=device,
        )

        x = torch.cat([x, next_tok], dim=1)

    return torch.tensor(generated, dtype=torch.long)
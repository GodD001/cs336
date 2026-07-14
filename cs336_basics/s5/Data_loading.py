import numpy as np
import torch

def get_batch(
    x: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:

    # 最大合法起点是 len(x) - context_length - 1
    # randint 的上界不包含，所以写 len(x) - context_length
    starts = np.random.randint(
        0,
        len(x) - context_length,
        size=batch_size,
    )

    # (B, 1) + (T,) -> (B, T)
    idx = starts[:, None] + np.arange(context_length)

    inputs = x[idx]
    targets = x[idx + 1]

    inputs = torch.tensor(inputs, dtype=torch.long, device=device)
    targets = torch.tensor(targets, dtype=torch.long, device=device)

    return inputs, targets
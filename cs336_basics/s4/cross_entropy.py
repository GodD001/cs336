import torch


def cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor
) -> torch.Tensor:
    # logits: (..., vocab)
    # targets: (...)
    # 返回所有位置上的平均交叉熵

    # (a) 每个位置在 vocab 维度上的最大 logit
    # shape: (..., 1)
    m = logits.max(dim=-1, keepdim=True).values

    # (b) 稳定计算 logsumexp
    # exp(logits - m).sum(dim=-1) shape: (...)
    # m.squeeze(-1) shape: (...)
    log_sum_exp = (
        m.squeeze(-1)
        + torch.log(torch.exp(logits - m).sum(dim=-1))
    )

    # (c) 取每个位置正确 token 对应的 logit
    # targets.unsqueeze(-1): (..., 1)
    # gather 后: (..., 1)
    # squeeze 后: (...)
    target_logit = logits.gather(
        dim=-1,
        index=targets.unsqueeze(-1)
    ).squeeze(-1)

    # (d) 对所有 batch/token 位置求平均
    loss = -target_logit + log_sum_exp
    return loss.mean()
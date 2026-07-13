import torch


def gradient_clipping(parameters, max_l2_norm, eps=1e-6):
    # 没参与前向传播的参数，p.grad 会是 None
    grads = [p.grad for p in parameters if p.grad is not None]

    if len(grads) == 0:
        return

    # 把所有参数的梯度视为一个大向量：
    # sqrt(g1_1² + g1_2² + ... + g2_1² + ...)
    total_norm = torch.sqrt(
        sum((g ** 2).sum() for g in grads)
    )

    # 只有全局梯度范数超过阈值才缩放
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)

        for g in grads:
            g.mul_(scale)
import math
from collections.abc import Callable
from typing import Optional

import torch


class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)

                grad = p.grad.data

                p.data -= lr / math.sqrt(t + 1) * grad

                state["t"] = t + 1

        return loss


# 分别测试三个学习率
for lr in [1e1, 1e2, 1e3]:
    # 每次都重新初始化 weights，保证三个实验互不影响
    torch.manual_seed(0)
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))

    opt = SGD([weights], lr=lr)

    print(f"\nLearning rate: {lr}")

    for t in range(10):
        # 1. 清空上一次的梯度
        opt.zero_grad()

        # 2. 前向计算 loss
        loss = (weights ** 2).mean()

        print(f"step {t}: loss = {loss.item():.6f}")

        # 3. 反向传播，计算 weights.grad
        loss.backward()

        # 4. 根据梯度更新 weights
        opt.step()
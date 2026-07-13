import torch
import math 
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"Invalid lr: {lr}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]

                # ---- 第一次见到这个参数:初始化 state(plumbing,给你)----
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p.data)   # 一阶矩
                    state["v"] = torch.zeros_like(p.data)   # 二阶矩

                m, v = state["m"], state["v"]
                state["t"] += 1
                t = state["t"]

                # ========== 下面是 AdamW 的灵魂,自己写(建议全部 in-place)==========
                # (a) 一阶矩:  m ← β1·m + (1-β1)·grad
                # TODO
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                # (b) 二阶矩:  v ← β2·v + (1-β2)·grad²
                # TODO
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # (c) 偏差校正后的有效步长:  α_t = lr · sqrt(1 - β2^t) / (1 - β1^t)
                # step_size = ...                 # TODO
                a_t= lr *(math.sqrt(1 - beta2**t)/(1 - beta1**t))

                # (d) 参数更新:  θ ← θ - α_t · m / (sqrt(v) + eps)
                # TODO
                p.data -= a_t * m / (torch.sqrt(v) + eps)

                # (e) 解耦 weight decay:  θ ← θ - lr · wd · θ
                #     注意:用原始 lr(不是 α_t),而且是直接作用在 θ 上,和 (d) 分开
                # TODO
                p.data -=lr *wd* p.data

        return loss
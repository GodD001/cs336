import  torch
import math
class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        super().__init__(params, defaults=dict(lr=lr))

    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]                 # 每个参数的持久状态
                t = state.get("t", 0)
                p.data -= lr / math.sqrt(t + 1) * p.grad.data   # 就地改 p.data
                state["t"] = t + 1
        return loss
import torch.nn as nn
import torch
import torch.nn.init as init
class RMSnorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps= eps
        self.weight= nn.Parameter(torch.ones(d_model, device=device, dtype= dtype))
    def forward(self, x) -> torch.Tensor :
        in_dtype = x.dtype
        x= x.to(torch.float32)
        rms = torch.sqrt((x**2).mean(dim=-1, keepdim=True) + self.eps)
        result = (x/rms )*self.weight
        return result.to(in_dtype)




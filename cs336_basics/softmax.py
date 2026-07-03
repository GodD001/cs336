import torch


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    # 目标：对第 dim 维做 softmax，输出 shape 和输入完全一样
    # 公式: softmax(x)_i = exp(x_i) / sum_j exp(x_j)

    # Step 1: 数值稳定技巧 —— 减去该维度上的最大值
    # 为什么：exp(很大的数) 会溢出成 inf，inf/inf = NaN
    #        softmax 有个性质：给所有输入加/减同一个常数，结果不变
    #        所以减掉最大值（让最大变成 0），结果一样但不会溢出
    # 提示：torch.max(..., dim=dim, keepdim=True) 返回 (values, indices)，你只要 values
    #       keepdim=True 很关键，保证能广播回原 shape
    max_vals = torch.max(x, dim=dim, keepdim=True).values
    x_stable = x - max_vals   # 广播相减，最大元素现在是 0

    # Step 2: 取指数
    exp_x = torch.exp(x_stable)

    # Step 3: 沿 dim 求和作为分母
    # 提示：同样要 keepdim=True 才能广播
    sum_exp = torch.sum(exp_x, dim=dim, keepdim=True)

    # Step 4: 归一化
    return exp_x / sum_exp
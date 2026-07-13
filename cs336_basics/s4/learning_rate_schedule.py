import math


def get_lr_cosine_schedule(
    it: int,                  # 当前 step t
    max_learning_rate: float, # α_max
    min_learning_rate: float, # α_min
    warmup_iters: int,        # T_w
    cosine_cycle_iters: int,  # T_c
) -> float:
    # ── 阶段 1：Warmup（it < T_w）──
    # 线性从 0 升到 α_max
    if it < warmup_iters:
        return  (it / warmup_iters)* max_learning_rate # TODO: 用 it / T_w 做线性插值

    # ── 阶段 2：Cosine annealing（T_w ≤ it ≤ T_c）──
    elif it <= cosine_cycle_iters:
        # 先把 it 归一化到 [0, 1]
        progress = (it - warmup_iters)/(cosine_cycle_iters - warmup_iters) # TODO: (it - T_w) / (T_c - T_w)
        # 再套上面拆好的 cosine 插值公式
        return min_learning_rate + 0.5*(1+math.cos(progress* math.pi))*(max_learning_rate- min_learning_rate)      # TODO

    # ── 阶段 3：Post-annealing（it > T_c）──
    else:
        return min_learning_rate
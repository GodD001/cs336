import argparse
import numpy as np
import torch

from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.s4.AdamW import AdamW
from cs336_basics.s4.cross_entropy import cross_entropy
from cs336_basics.s4.gradient_cliping import gradient_clipping
from cs336_basics.s4.learning_rate_schedule import get_lr_cosine_schedule
from cs336_basics.s5.Data_loading import get_batch
from cs336_basics.s5.checking_point import save_checkpoint, load_checkpoint


def get_args():
    p = argparse.ArgumentParser()

    # 数据与输出
    p.add_argument("--train_path", type=str, required=True)
    p.add_argument("--val_path", type=str, required=True)
    p.add_argument("--ckpt_path", type=str, default="ckpt.pt")

    # 模型超参数
    p.add_argument("--vocab_size", type=int, default=10000)
    p.add_argument("--context_length", type=int, default=256)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=16)
    p.add_argument("--d_ff", type=int, default=1344)
    p.add_argument("--rope_theta", type=float, default=10000.0)

    # 优化器与学习率
    p.add_argument("--lr_max", type=float, default=3e-4)
    p.add_argument("--lr_min", type=float, default=3e-5)
    p.add_argument("--warmup_iters", type=int, default=200)
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=32)

    # 训练流程
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--eval_interval", type=int, default=200)
    p.add_argument("--ckpt_interval", type=int, default=1000)
    p.add_argument("--eval_batches", type=int, default=20)

    return p.parse_args()


def load_data(path, dtype=np.uint16):
    return np.memmap(path, dtype=dtype, mode="r")


@torch.no_grad()
def estimate_val_loss(model, val_data, args):
    model.eval()
    losses = []

    for _ in range(args.eval_batches):
        x, y = get_batch(
            val_data,
            args.batch_size,
            args.context_length,
            args.device,
        )

        logits = model(x)
        loss = cross_entropy(logits, y)
        losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses)


def main():
    args = get_args()
    torch.manual_seed(0)

    train_data = load_data(args.train_path)
    val_data = load_data(args.val_path)

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        theta=args.rope_theta,
    ).to(args.device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr_max,
        weight_decay=args.weight_decay,
    )

    for step in range(args.max_iters):
        # 1. 计算当前学习率
        lr = get_lr_cosine_schedule(
            step,
            args.lr_max,
            args.lr_min,
            args.warmup_iters,
            args.max_iters,
        )

        for group in optimizer.param_groups:
            group["lr"] = lr

        # 2. 随机取得一个训练 batch
        x, y = get_batch(
            train_data,
            args.batch_size,
            args.context_length,
            args.device,
        )

        # 3. 前向传播并计算损失
        logits = model(x)
        loss = cross_entropy(logits, y)

        # 4. 反向传播和参数更新
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

        # 5. 验证并输出日志
        if step % args.eval_interval == 0:
            val_loss = estimate_val_loss(model, val_data, args)

            print(
                f"step {step:5d} | "
                f"train {loss.item():.4f} | "
                f"val {val_loss:.4f} | "
                f"lr {lr:.2e}"
            )

        # 6. 保存 checkpoint
        if step % args.ckpt_interval == 0 and step > 0:
            save_checkpoint(
                model,
                optimizer,
                step,
                args.ckpt_path,
            )

    save_checkpoint(
        model,
        optimizer,
        args.max_iters,
        args.ckpt_path,
    )


if __name__ == "__main__":
    main()
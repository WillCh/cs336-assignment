import os
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn

# 从你自己的模块中导入已实现的组件
from cs336_basics.layers import TransformerLMWithLgaMoe
from cs336_basics.utils import (get_lr_cosine_schedule, cross_entropy,
  gradient_clipping, data_loading, save_checkpoint, load_checkpoint
)
from cs336_basics.optimizer import AdamW

"""
Assume the token training size is 15,000,000
Assume the 20 token -> 1 param, we need 800,000 size model
Assume we use 8 layers, then we need d_model 256
Then d_ff = d_model * 8 / 3 = 682 -> 1024
The approx each layer we have:
  rsm: 256
  Qkvo: 256x256x4 = 262,144
  ffl: 256x1024x3x8(expertise) = 6,291,456
  total = 6.5M
total we have 6.5M*8=52M
context_length = 512 batch size = 64
then 1 epoh is 15,000,000 / 512/64 = 450 steps
4 epoh is 1800 steps
"""

def parse_args():
    parser = argparse.ArgumentParser(description="CS336 Transformer Training Script")
    # 模型架构超参数
    parser.add_argument("--vocab_size", type=int, default=5000, help="词表大小 (微型测试设为 256)")
    parser.add_argument("--context_length", type=int, default=256, help="序列长度")
    parser.add_argument("--d_model", type=int, default=256, help="隐藏层维度")
    parser.add_argument("--num_layers", type=int, default=8, help="Transformer 层数")
    parser.add_argument("--num_heads", type=int, default=4, help="注意力头数")
    parser.add_argument("--d_ff", type=int, default=1024, help="FFN 中间层维度")
    parser.add_argument("--rope_theta", type=float, default=10000.0, help="RoPE 底数")
    parser.add_argument("--num_expertise", type=int, default=8, help="RoPE 底数")
    parser.add_argument("--top_k", type=int, default=2, help="RoPE 底数")
    parser.add_argument("--chunk_size", type=int, default=64, help="RoPE 底数")


    # 优化器与训练超参数
    parser.add_argument("--batch_size", type=int, default=64, help="Batch Size")
    parser.add_argument("--max_iters", type=int, default=2400, help="总训练迭代步数")
    parser.add_argument("--lr", type=float, default=5e-4, help="最高学习率")
    parser.add_argument("--min_lr", type=float, default=1e-5, help="余弦退火最小学习率")
    parser.add_argument("--warmup_iters", type=int, default=200, help="预热步数")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="解耦权重衰减系数")
    parser.add_argument("--max_norm", type=float, default=1.0, help="梯度裁剪最大范数")
    
    # 日志与评估
    parser.add_argument("--eval_interval", type=int, default=100, help="每隔多少步评估一次验证集")
    parser.add_argument("--eval_iters", type=int, default=20, help="评估时采样的批次数")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/wuxia_linear", help="模型检查点保存目录")
    
    # 数据路径
    parser.add_argument("--train_data_path", type=str, default="data/wuxia_balanced_train.bin")
    parser.add_argument("--valid_data_path", type=str, default="data/wuxia_balanced_valid.bin")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def estimate_loss(model, dataset, args, criterion):
    """在验证集上评估平均损失和困惑度 (PPL)"""
    model.eval()
    losses = []
    aux_losses = []
    for _ in range(args.eval_iters):
        x, y = data_loading(dataset, args.batch_size, args.context_length, args.device)
        logits, aux = model(x) # (B, L, V)
        loss = criterion(logits.view(-1, args.vocab_size), y.view(-1))
        losses.append(loss.item())
        aux_losses.append(aux.item())
    model.train()
    mean_loss = float(np.mean(losses))
    mean_aux_loss = float(np.mean(aux_losses))
    ppl = math.exp(min(mean_loss, 20.0)) # 避免溢出
    return mean_loss, mean_aux_loss, ppl


def main():
    args = parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    print(f"🚀 启动训练，运行设备: {args.device}")

    # 1. 🌟 使用 np.memmap 零拷贝加载数据集
    train_data = np.memmap(args.train_data_path, dtype=np.int32, mode="r")
    valid_data = np.memmap(args.valid_data_path, dtype=np.int32, mode="r")

    # 2. 实例化模型
    model = TransformerLMWithLgaMoe(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        num_expertise=args.num_expertise,
        top_k=args.top_k,
        chunk_size=args.chunk_size,
        device=args.device
    ).to(args.device)

    # 3. 参数分组与 AdamW 实例化
    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = AdamW(
      optim_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
      weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    # 4. 主训练循环
    t0 = time.time()
    for step in range(1, args.max_iters + 1):
        # 4.1 动态更新学习率
        current_lr = get_lr_cosine_schedule(
          it=step, cosine_cycle_iters=args.max_iters, 
          warmup_iters=args.warmup_iters, max_learning_rate=args.lr,
          min_learning_rate=args.min_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # 4.2 采样批次数据
        x, y = data_loading(train_data, args.batch_size, args.context_length, args.device)

        # 4.3 前向传播与损失计算
        optimizer.zero_grad(set_to_none=True)
        logits, aux_loss = model(x)  # (B, L, V)
        loss = aux_loss + cross_entropy(logits.view(-1, args.vocab_size), y.view(-1))

        # 4.4 反向传播与梯度裁剪
        loss.backward()
        total_norm = gradient_clipping(model.parameters(), args.max_norm)

        # 4.5 优化器步进
        optimizer.step()
        if step == 2:
          ckpt_path = os.path.join(args.checkpoint_dir, f"model_step_{step}.pt")
          save_checkpoint(model=model, optimizer=optimizer, iteration=step, out=ckpt_path)
          print(f"💾 检查点已保存至: {ckpt_path}\n")

        # 4.6 打印训练日志
        if step % 20 == 0 or step == 1:
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            print(f"Step {step:4d}/{args.max_iters} | Train Loss: {loss.item():.4f} | LR: {current_lr:.6f} | GradNorm: {total_norm:.2f} | Time: {dt*1000:.1f}ms")

        # 4.7 定期评估与检查点保存
        if step % args.eval_interval == 0 or step == args.max_iters:
            val_loss, aux_loss, val_ppl = estimate_loss(
              model, valid_data, args, criterion)
            print(f"\n📊 [Eval @ Step {step}] Valid Loss: {val_loss:.4f} | Aux Loss: {aux_loss:.4f}| Valid PPL: {val_ppl:.2f}\n")

            # 保存模型 Checkpoint
            ckpt_path = os.path.join(args.checkpoint_dir, f"model_step_{step}.pt")
            save_checkpoint(model=model, optimizer=optimizer, iteration=step, out=ckpt_path)
            print(f"💾 检查点已保存至: {ckpt_path}\n")

    print("🎉 训练完成！")

if __name__ == "__main__":
    main()
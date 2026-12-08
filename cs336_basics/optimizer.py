from collections.abc import Callable, Iterable
from typing import Optional, Any, Tuple
from torch.optim.optimizer import ParamsT
from torch.optim.lr_scheduler import LRScheduler
from torch.optim import Optimizer

import torch
import math


class SGD(torch.optim.Optimizer):
  def __init__(self, params, lr=1e-3):
    if lr < 0:
      raise ValueError(f"Invalid learning rate: {lr}")
    defaults = {"lr": lr}
    super().__init__(params, defaults)


  def step(self, closure: Optional[Callable] = None):
    loss = None if closure is None else closure()
    for group in self.param_groups:
      lr = group["lr"] # Get the learning rate.
      for p in group["params"]:
        if p.grad is None:
          continue
        state = self.state[p] # Get state associated with p.
        t = state.get("t", 0) # Get iteration number from the state, or 0.
        grad = p.grad.data # Get the gradient of loss with respect to p.
        p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
        state["t"] = t + 1 # Increment iteration number.
    return loss


class AdamW(torch.optim.Optimizer):
  def __init__(
      self, params: ParamsT, lr: float, betas: Tuple[float],
      weight_decay: float, eps: float, defaults: dict[str, Any]={}) -> None:
    """
      Args:
        params: the input paramters which will be optimized
        lr: learning rate
        beta_1: the first moment update rate
        beta_2: the second moment update rate
        weight_decay: lambda, the decay rate
        eps: a small float to prevent overflow
        defaults: other defaults maps
    """
    if lr < 0:
      raise ValueError(f"Invalid learning rate: {lr}")
    defaults.update({
        "lr": lr,
        "beta_1": betas[0],
        "beta_2": betas[1],
        "weight_decay": weight_decay,
        "eps": eps
    })
    super().__init__(params, defaults)

  def step(self, closure: Optional[Callable] = None):
    """Perform the step updates:
      init(𝜃) ▷ Initialize learnable parameters
      𝑚 ← 0 ▷ Initial value of the first moment vector; same shape as 𝜃
      𝑣 ← 0 ▷ Initial value of the second moment vector; same shape as 𝜃
      for 𝑡 = 1, …, 𝑇 do
        Sample batch of data 𝐵𝑡
        𝑔 ← ∇𝜃ℓ(𝜃; 𝐵𝑡) ▷ Compute the gradient of the loss
        𝛼𝑡 ← 𝛼√1−𝛽2𝑡 / (1−𝛽1𝑡) ▷ Compute adjusted 𝛼 for iteration 𝑡
        𝜃 ← 𝜃 − 𝛼𝜆𝜃 ▷ Apply weight decay
        𝑚 ← 𝛽1𝑚 + (1 − 𝛽1)𝑔 ▷ Update the first moment estimate
        𝑣 ← 𝛽2𝑣 + (1 − 𝛽2)𝑔2 ▷ Update the second moment estimate
        𝜃 ← 𝜃 − 𝛼𝑡√𝑚/(𝑣+𝜀) ▷ Apply moment-adjusted weight updates
    """
    loss = None if closure is None else closure()
    for group in self.param_groups:
      lr = group["lr"]
      beta_1 = group["beta_1"]
      beta_2 = group["beta_2"]
      weight_decay = group["weight_decay"]
      eps = group["eps"]
      for p in group["params"]:
        if p.grad is None:
          continue
        state = self.state[p] # Get state associated with p.
        # Apply weight decay
        p.data = (1.0 - lr * weight_decay) * p.data

        grad = p.grad.data # Get the gradient of loss with respect to p.
        # Compute the first order moment
        m = state.get("m", 0) # Get iteration number from the state, or 0.
        m = beta_1 * m + (1 - beta_1) * grad
        state["m"] = m

        # Compute the second order moment
        v = state.get("v", 0)
        v = beta_2 * v + (1 - beta_2) * grad * grad
        state["v"] = v

        # Compute the revise weights
        t = state.get("t", 1)
        alpha = lr * math.sqrt(1.0 - math.pow(beta_2, t)) / (1.0 - math.pow(beta_1, t))
        p.data -= alpha * m / (torch.sqrt(v) + eps)
        state["t"] = t + 1 # Increment iteration number.


class CosineLRScheduler(LRScheduler):
  def __init__(
      self, optimizer: Optimizer, 
      T_w: int, T_c: int, lr_min: float = 1e-5,
      last_epoch: int = -1) -> None:
    """LRS with 3 stages:
      Warm-up: If 𝑡 < 𝑇𝑤, then 𝛼𝑡 = 𝑡 / 𝑇𝑤 * 𝛼max.
      Cosine annealing: If 𝑇𝑤 ≤ 𝑡 ≤ 𝑇𝑐, then 𝛼𝑡 = 𝛼min +
        1/2*(1 + cos((𝑡−𝑇𝑤)/(𝑇𝑐−𝑇𝑤)𝜋))(𝛼max − 𝛼min).
      Post-annealing: If 𝑡 > 𝑇𝑐, then 𝛼𝑡 = 𝛼min.
    """
    self.T_w = T_w
    self.T_c = T_c
    self.lr_min = lr_min
    super().__init__(optimizer, last_epoch)

  def get_lr(self) -> list[float]:
    current_step = self.last_epoch

    # Linear Warmup:
    if current_step < self.T_w:
        scale = current_step / self.T_w
        return [base_lr * scale for base_lr in self.base_lrs]

    # 大于最大步数，锁定最小学习率
    if current_step >= self.T_max:
        return [self.lr_min for _ in self.base_lrs]

    # 标准 Cosine 退火区间
    decay_steps = current_step - self.T_w
    total_decay_steps = self.T_max - self.T_w

    new_lrs = []
    cos_scale = 0.5 * (1.0 + math.cos(math.pi * decay_steps / total_decay_steps))
    return [self.lr_min + (base_lr - self.lr_min) * cos_scale for base_lr in self.base_lrs]
    
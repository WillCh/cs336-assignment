import torch
import torch.nn as nn
import math
import numpy as np
from einops import rearrange, einsum
from torch import Tensor
from jaxtyping import Bool, Float, Int


class Linear(nn.Module):
  def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
    # 1. 必须首先调用父类的初始化，激活 PyTorch 的参数追踪魔力！
    super().__init__()

    self.in_features = in_features
    self.out_features = out_features

    # 2. init the parameters tensor
    self.weight = nn.Parameter(torch.empty(
        out_features, in_features, device=device, dtype=dtype))
    self.std = np.sqrt(2.0 / (in_features + out_features))
    torch.nn.init.normal_(self.weight, mean=0.0, std=self.std, generator=None)

  def set_weights(self, new_weights: Float[Tensor, " d_out d_in"]) -> None:
    with torch.no_grad():
      self.weight.copy_(new_weights)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
      Args:
        x: the input tensor, whose dimension should be [batch, token_num, in_features]

    """
    return einsum(
        x, self.weight, "... in_features, out_features in_features -> ... out_features")

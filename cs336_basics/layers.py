import torch
import torch.nn as nn
import math
import einops
import numpy as np
from einops import rearrange, einsum
from torch import Tensor
from jaxtyping import Bool, Float, Int, Int64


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



class Embedding(nn.Module):
  def __init__(
      self, num_embeddings: int, embedding_dim: int,
      device:torch.device | None = None,
      dtype: torch.dtype | None = None) -> None:
    """Construct an embedding module.
      Args:
        num_embeddings: int  Size of the vocabulary
        embedding_dim: int  Dimension of the embedding vectors, i.e., 𝑑model
        device: torch.device | None = None  Device to store the parameters on
        dtype: torch.dtype | None = None  Data type of the parameters
    """
    super().__init__()
    self.vocab_size = num_embeddings
    self.embedding_dim = embedding_dim
    self.embedding_matrix = nn.Parameter(
        torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
    torch.nn.init.trunc_normal_(
        self.embedding_matrix, mean=0.0, std=1.0, a=-3.0, b=3.0, generator=None)

  def forward(
      self,
      token_ids: Int64[Tensor, "batch sequence"]) -> Float[Tensor, "batch sequence d_model"]:
    """
      Return tensor dimension should be [B, L, embedding_dim]
    """
    return self.embedding_matrix[token_ids]


class RMSNorm(nn.Module):
  def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None) -> None:
    """Construct the RMSNorm module.
      Args:
        d_model: int  Hidden dimension of the model
        eps: float = 1e-5  Epsilon value for numerical stability
        device: torch.device | None = None  Device to store the parameters on
        dtype: torch.dtype | None = None  Data type of the parameters
    """
    super().__init__()
    self.d_model = d_model
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(d_model))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """ Upcast the input to torch.float32 to prevent overflow
      Return tensor dimension should be [B, L, d_model]
    """
    in_dtype = x.dtype
    x = x.to(torch.float32)
    """
    rms = torch.rsqrt(einops.reduce(
        einsum(x, x, "... d_model, ... d_model -> ... d_model"),
        "... d_model -> ... 1", "mean") + self.eps)
    """
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    output = x * rms * self.weight
    return output.to(in_dtype)


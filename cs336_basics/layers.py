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


class PositionwiseSwiGLUFF(nn.Module):
  """FFN(𝑥) = SwiGLU(𝑥, 𝑊1, 𝑊2, 𝑊3) = 𝑊2(SiLU(𝑊1𝑥) ⊙ 𝑊3𝑥)
  """
  def __init__(self, d_model: int, d_ff: int, device=None, dtype=None) -> None:
    super().__init__()
    self.d_model = d_model
    self.d_ff = d_ff # math.ceil(8.0 / 3 * d_model)
    self.weight_1 = nn.Parameter(
        torch.empty(self.d_ff, d_model, device=device, dtype=dtype))
    self.weight_2 = nn.Parameter(
        torch.empty(d_model, self.d_ff, device=device, dtype=dtype))
    self.weight_3 = nn.Parameter(
        torch.empty(self.d_ff, d_model, device=device, dtype=dtype))

    # Init the params
    std = np.sqrt(2.0 / (self.d_ff + d_model))
    torch.nn.init.trunc_normal_(
        self.weight_1, mean=0.0, std=std, a=-3.0*std, b=3.0*std, generator=None)
    torch.nn.init.trunc_normal_(
        self.weight_2, mean=0.0, std=std, a=-3.0*std, b=3.0*std, generator=None)
    torch.nn.init.trunc_normal_(
        self.weight_3, mean=0.0, std=std, a=-3.0*std, b=3.0*std, generator=None)


  def forward(self, x: torch.Tensor) -> torch.Tensor:
    gate_input = einsum(x, self.weight_1, "... d_model, d_ff d_model -> ... d_ff")
    silu = gate_input / (1 + torch.exp(-1.0 * gate_input))
    signal_input = einsum(x, self.weight_3, "... d_model, d_ff d_model -> ... d_ff")
    gate_output = einsum(silu, signal_input, "... d_ff, ... d_ff -> ... d_ff")
    return einsum(gate_output, self.weight_2, "... d_ff, d_model d_ff -> ... d_model")



class RotaryPositionalEmbedding(nn.Module):
  """Rotary Position Embeddings layer. The rotation angle for token position at
    i's k index is 2d vectors by the angle 𝜃𝑖,𝑘 = 𝑖 / Θ^{(2𝑘−2)/𝑑} for 𝑘 ∈ {1, …, 𝑑/2} and some
    constant Θ. d is the token dimension.
  """
  def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None) -> None:
    """Construct the RoPE module and create buffers if needed.
      Args:
        theta: float  Θ value for the RoPE
        d_k: int  dimension of query and key vectors
        max_seq_len: int  Maximum sequence length that will be input
        device: torch.device | None = None  Device to store the buffer on
    """
    super().__init__()
    self.theta = theta
    self.d_k = d_k
    self.max_seq_len = max_seq_len

    # Init the rotation angles for each dimension
    power = torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k
    inv_theta = 1.0 / (theta ** power) # shape is [dk/2]

    # Generate i,k rotation matrix, whose shape is [max_seq_len, dk/2]
    position_idx = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    rotation_angle = einsum(
        position_idx, inv_theta, "max_seq_len, dk_2 -> max_seq_len dk_2")
    self.register_buffer("cos_cached", rotation_angle.cos(), persistent=False)
    self.register_buffer("sin_cached", rotation_angle.sin(), persistent=False)

  def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
    """
    Args:
        x: whose dimension is (..., seq_len, d_k)
        token_positions: whose dimension is (..., seq_len) is the absolute position of each Token

    Returns:
        tensor after rotation whose shape is (..., seq_len, d_k)
    """
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos_val = self.cos_cached[token_positions].to(device=x.device, dtype=x.dtype)
    sin_val = self.sin_cached[token_positions].to(device=x.device, dtype=x.dtype)
    x_even_new = x_even * cos_val - x_odd * sin_val
    x_odd_new = x_even * sin_val + x_odd * cos_val

    # after stack the shape is [..., seq_len, d_k / 2, 2]
    return torch.stack([x_even_new, x_odd_new], dim=-1).flatten(-2)

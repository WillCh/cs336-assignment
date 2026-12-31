import torch
import torch.nn as nn
import math
import einops
import numpy as np

import torch.nn.functional as F
from einops import rearrange, einsum
from torch import Tensor
from jaxtyping import Bool, Float, Int, Int64
from cs336_basics.utils import softmax, scaled_dot_product_attention
from typing import Dict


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
    silu = F.silu(gate_input)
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
    self.device = device

    # Init the rotation angles for each dimension
    power = torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k
    inv_theta = 1.0 / (theta ** power) # shape is [dk/2]

    # Generate i,k rotation matrix, whose shape is [max_seq_len, dk/2]
    position_idx = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    rotation_angle = einsum(
        position_idx, inv_theta, "max_seq_len, dk_2 -> max_seq_len dk_2")
    self.register_buffer("cos_cached", rotation_angle.cos(), persistent=False)
    self.register_buffer("sin_cached", rotation_angle.sin(), persistent=False)

  def extend_max_seq_len(self, new_max_seq_len: int, device: torch.device):
    """Apply NTK-aware RoPE Scaling. theta'=theta*s^(d/d-2)
    """
    s = 1.0 * new_max_seq_len / self.max_seq_len
    self.theta *= math.pow(s, self.d_k / (self.d_k - 2.0)) 
    self.max_seq_len = new_max_seq_len
    # Recompute the cached cos and sin
    power = torch.arange(
      0, self.d_k, 2, device=device, dtype=torch.float32) / self.d_k
    inv_theta = 1.0 / (self.theta ** power) # shape is [dk/2]

    # Generate i,k rotation matrix, whose shape is [max_seq_len, dk/2]
    position_idx = torch.arange(
      self.max_seq_len, device=device, dtype=torch.float32)
    rotation_angle = einsum(
        position_idx, inv_theta, "max_seq_len, dk_2 -> max_seq_len dk_2")
    self.cos_cached = rotation_angle.cos()
    self.sin_cached = rotation_angle.sin()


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


class MultiHeadSelfAttention(nn.Module):
  """MultiHead(𝑄, 𝐾, 𝑉 ) = Concat(head1, …,headℎ) for head𝑖 = Attention(𝑄𝑖,𝐾𝑖,𝑉𝑖).
    MultiHeadSelfAttention(𝑥) = 𝑊𝑂MultiHead(𝑊𝑄𝑥, 𝑊𝐾𝑥, 𝑊𝑉𝑥)
  """
  def __init__(self, 
               d_model: int, 
               num_heads: int,
               max_seq_len: int = 1024,
               apply_rope: bool = False,
               theta: float | None = None,
               device: torch.device | None = None,
               conduct_kv_cache=False) -> None:
    """Construct multi-head self attention module.
      Args:
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention
        device: torch.device | None = None  Device to store the buffer on
    """
    super().__init__()
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_k = math.floor(d_model / num_heads)
    self.device = device
    self.conduct_kv_cache = conduct_kv_cache

    # Init the causal mask matrix
    # 1. 先创建一个全为 1.0 的方阵
    ones_matrix = torch.ones(
        max_seq_len, max_seq_len, dtype=torch.bool, device=device)

    # 2. 使用 torch.tril (Triangular Lower) 提取下三角部分
    # 物理效果：主对角线及其左下角保持原值 (1)，右上角全部强行抹零 (0)
    causal_mask = torch.tril(ones_matrix)
    self.register_buffer("causal_mask", causal_mask, persistent=False)
    
    # 3. define the rope layer
    if apply_rope:
      self.rope_layer = RotaryPositionalEmbedding(
          theta=theta, d_k=self.d_k, max_seq_len=max_seq_len)
    self.apply_rope = apply_rope

    # 4. Init the embedding labyers
    self.linear_q = Linear(d_model, d_model, device)
    self.linear_k = Linear(d_model, d_model, device)
    self.linear_v = Linear(d_model, d_model, device)
    self.linear_o = Linear(d_model, d_model, device)

    # 5. Init the KV cache list of (batch, hist_seq_len, d_head), the list size is num_head
    self.k_cache = None
    self.v_cache = None
    self.kv_cache_pos = 0

  def reset_kv_cache(self):
    """Make the kv cache None and reset the kv cache position
    """
    self.k_cache = None
    self.v_cache = None
    self.kv_cache_pos = 0

  def set_kv_cache_mode(self, conduct_kv_cache: bool):
    self.conduct_kv_cache = conduct_kv_cache
    self.reset_kv_cache()


  def extend_max_seq_len(self, new_max_seq_len: int, device: torch.device):
    """Apply NTK-aware RoPE Scaling. theta'=theta*s^(d/d-2)
    """
    # 1. extend the mask matrix
    ones_matrix = torch.ones(
        new_max_seq_len, new_max_seq_len, dtype=torch.bool, device=device)
    self.causal_mask = torch.tril(ones_matrix)

    # 2. extend the rope layer
    if self.apply_rope:
      self.rope_layer.extend_max_seq_len(new_max_seq_len, device)

    # 3. reset the kv cache
    self.reset_kv_cache()

  def forward(
      self, x: Float[Tensor, " ... seq_len d_model"],
      token_positions: Float[Tensor, " ... seq_len"] | None=None
  ) -> Float[Tensor, " ... seq_len d_model"]:
    """
    Args:
        x: whose dimension is (..., seq_len, d_model)

    Returns:
        tensor whose shape is (..., seq_len, d_model)
    """
    q_proj = self.linear_q(x)
    k_proj = self.linear_k(x)
    v_proj = self.linear_v(x)
    seq_len = x.shape[-2]
    # Init the position tensor
    if self.apply_rope and token_positions is None:
      if self.conduct_kv_cache:
        token_positions = torch.arange(
            self.kv_cache_pos, self.kv_cache_pos + seq_len, device=x.device)
      else:
        token_positions = torch.arange(seq_len, device=x.device)
    attention_res = []

    if self.conduct_kv_cache and self.k_cache is None:
      self.k_cache = [None] * self.num_heads
      self.v_cache = [None] * self.num_heads

    for i in range(self.num_heads):
      q_i = q_proj[..., (i * self.d_k) : ((i + 1) * self.d_k)]
      k_i = k_proj[..., (i * self.d_k) : ((i + 1) * self.d_k)]
      v_i = v_proj[..., (i * self.d_k) : ((i + 1) * self.d_k)]
      if self.apply_rope:
        q_i = self.rope_layer(q_i, token_positions)
        k_i = self.rope_layer(k_i, token_positions)

      # Get the k and v based on cache
      if self.conduct_kv_cache:
        if self.k_cache[i] is None:
          self.k_cache[i] = k_i
          self.v_cache[i] = v_i
        else:
          self.k_cache[i] = torch.cat([self.k_cache[i], k_i], dim=-2)
          self.v_cache[i] = torch.cat([self.v_cache[i], v_i], dim=-2)
        curr_k = self.k_cache[i]
        curr_v = self.v_cache[i]
      else:
        curr_k = k_i
        curr_v = v_i
      
      # Init the causal mask, because curr_k, v is [..., hist+seq_len, d_head]
      # the q is [..., seq_len, d_head]. the causal_mask should be shape of
      # [seq_len, hist+seq_len]
      if seq_len == 1:
        mask = None
      else:
        mask = self.causal_mask[0:seq_len, 0:(seq_len+self.kv_cache_pos)]
      attention_res.append(
          scaled_dot_product_attention(q_i, curr_k, curr_v, mask=mask))
    
    # Update the cache pos to show the last cached token size
    if self.conduct_kv_cache:
      self.kv_cache_pos += seq_len
    
    # Concantenate the results and do the last linear projection.
    return self.linear_o(torch.cat(attention_res, dim=-1))

  def reset_params(
      self, q_proj_weight: Float[Tensor, "d_model d_model"], 
      k_proj_weight: Float[Tensor, "d_model d_model"], 
      v_proj_weight: Float[Tensor, "d_model d_model"],
      o_proj_weight: Float[Tensor, "d_model d_model"]) -> None:
    """
      Args:
        q_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the output projection 
    """
    self.linear_q.set_weights(q_proj_weight)
    self.linear_k.set_weights(k_proj_weight)
    self.linear_v.set_weights(v_proj_weight)
    self.linear_o.set_weights(o_proj_weight)



class PositionwiseSwiGLUFFWithMoE(nn.Module):
  """Build MOE Layer with aux loss
  """
  def __init__(
      self, d_model: int, d_ff: int, num_expertise:int,
      top_k: int, device=None, dtype=None) -> None:
    super().__init__()
    self.d_model = d_model
    self.d_ff = d_ff
    self.num_expertise = num_expertise
    self.top_k = top_k

    # Init the param for the gate function
    self.gate_linear = Linear(
        d_model, num_expertise, device=device, dtype=dtype)

    # Init the expertise network
    self.expertise = nn.ModuleList([
        PositionwiseSwiGLUFF(
            d_model, d_ff, device, dtype)
         for i in range(num_expertise)])


  def forward(
      self, x: Float[Tensor, " ... seq_len d_model"]
      ) -> Float[Tensor, "... seq_len d d_model"]:
    # Use flat tensor
    orgin_shape = x.shape
    flat_x = x.view(-1, self.d_model)
    num_tokens = flat_x.shape[0]

    # Compute the gate likelihood
    gate_input = self.gate_linear(flat_x)

    # likelihood shape is [N, num_exp]
    likelihood = softmax(gate_input, dim=-1)

    # top_val and top_index shape is [N, top_k]
    topk_likelihood, top_index = torch.topk(
        likelihood, k=self.top_k, dim=-1, largest=True)

    # normalize the likelihood, shape is [N, top_k]
    norm_likelihood = topk_likelihood / torch.sum(topk_likelihood, dim=-1, keepdim=True)

    # dim is [N, d_model]
    res = torch.zeros_like(flat_x)
    for k in range(self.top_k):
      top_kth_idx = top_index[:, k] # shape is [N]
      top_kth_weight = norm_likelihood[:, k].unsqueeze(-1) # shape is [N, 1]
      for exp_id, expertise in enumerate(self.expertise):
        exp_mask = (top_kth_idx == exp_id)
        if exp_mask.any():
          selected_token = flat_x[exp_mask]
          # shape is [num_selected, d_model]
          expertise_res = expertise(selected_token)
          res[exp_mask] += expertise_res * top_kth_weight[exp_mask]

    # compute the aux loss, the formular is swtich balance loss + z-loss
    # The switch balance loss is sum (f_e * p_e)
    # f_e: 物理路由到专家 e 的 Token 比例 (离散不可导，需要 detach)
    # P_e: 模型分配给专家 e 的平均 Softmax 概率 (连续可导)
    expert_mask = F.one_hot(
        top_index, num_classes=self.num_expertise).float() # [N, top_k, num_exp]
    tokens_per_expert = expert_mask.sum(dim=(0, 1)) # [num_exp]
    f = (tokens_per_expert / (num_tokens * self.top_k)).detach()
    P = likelihood.mean(dim=0) # [E]
    balancing_loss = self.num_expertise * torch.sum(f * P)

    # compute the z-loss
    log_z = torch.logsumexp(gate_input, dim=-1)
    z_loss = torch.mean(log_z ** 2)

    # combine two aux loss
    total_aux_loss = 0.01 * balancing_loss + 0.001 * z_loss

    return res.view(orgin_shape), total_aux_loss


class TransformerBlock(nn.Module):
  """𝑦 = 𝑥 + MultiHeadSelfAttention(RMSNorm(𝑥))
  """

  def __init__(
      self, d_model: int, num_heads: int, d_ff: int,
      max_seq_len: int=2048, apply_rope: bool = True, 
      theta: float = 10000) -> None:
    """
      Args:
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        d_ff: int Dimensionality of the position-wise feed-forward inner layer.
        max_seq_len: int The max seq length, which is used for rope.
        apply_rope: bool whether apply rope for the input q and k.
        theta: float The base of the rope ratation angle.
    """
    super().__init__()
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_ff = d_ff

    # Init the layers
    self.rms_norm_attention = RMSNorm(d_model)
    self.rms_norm_ff = RMSNorm(d_model)
    self.multi_heads_attention = MultiHeadSelfAttention(
      d_model, num_heads, max_seq_len, apply_rope, theta)
    self.swi_glu_ff = PositionwiseSwiGLUFF(d_model, d_ff)

  def set_kv_cache_mode(self, conduct_kv_cache:bool):
    self.multi_heads_attention.set_kv_cache_mode(conduct_kv_cache)

  def reset_kv_cache(self):
    self.multi_heads_attention.reset_kv_cache()

  def forward(
      self, in_features: Float[Tensor, "batch sequence_length d_model"]
      ) -> Float[Tensor, "batch sequence_length d_model"]:
    x = in_features + self.multi_heads_attention(self.rms_norm_attention(in_features))
    return x + self.swi_glu_ff(self.rms_norm_ff(x))

  def extend_max_seq_len(self, new_max_seq_len: int, device: torch.device):
    """Apply NTK-aware RoPE Scaling. theta'=theta*s^(d/d-2)
    """
    self.multi_heads_attention.extend_max_seq_len(new_max_seq_len, device)
  
  def reset_params(
      self, weights: Dict) -> None:
    """
      Args:
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
    """
    self.rms_norm_attention.load_state_dict({"weight": weights["ln1.weight"]})
    self.rms_norm_ff.load_state_dict({"weight": weights["ln2.weight"]})
    self.multi_heads_attention.reset_params(
        weights["attn.q_proj.weight"],
        weights["attn.k_proj.weight"],
        weights["attn.v_proj.weight"],
        weights["attn.output_proj.weight"]
    )
    self.swi_glu_ff.load_state_dict({
        "weight_1":weights["ffn.w1.weight"],
        "weight_2":weights["ffn.w2.weight"],
        "weight_3":weights["ffn.w3.weight"]
    })

  def reset_params2(
      self, q_proj: Tensor, k_proj: Tensor, v_proj: Tensor, 
      output_proj: Tensor, ln1_weight: Tensor, ln2_weight: Tensor,
      ffn_w1: Tensor, ffn_w2: Tensor, ffn_w3: Tensor) -> None:
    """
      Args:
        - `attn.q_proj.weight`
            The query projections for all `num_heads` attention heads.
            Shape is (d_model, d_model).
            The rows are ordered by matrices of shape (num_heads, d_k),
            so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
        - `attn.k_proj.weight`
            The key projections for all `num_heads` attention heads.
            Shape is (d_model, d_model).
            The rows are ordered by matrices of shape (num_heads, d_k),
            so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
        - `attn.v_proj.weight`
            The value projections for all `num_heads` attention heads.
            Shape is (d_model, d_model).
            The rows are ordered by matrices of shape (num_heads, d_v),
            so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
        - `attn.output_proj.weight`
            Weight of the multi-head self-attention output projection
            Shape is (d_model, d_model).
        - `ln1.weight`
            Weights of affine transform for the first RMSNorm
            applied in the transformer block.
            Shape is (d_model,).
        - `ffn.w1.weight`
            Weight of the first linear transformation in the FFN.
            Shape is (d_ff, d_model).
        - `ffn.w2.weight`
            Weight of the second linear transformation in the FFN.
            Shape is (d_model, d_ff).
        - `ffn.w3.weight`
            Weight of the third linear transformation in the FFN.
            Shape is (d_ff, d_model).
        - `ln2.weight`
            Weights of affine transform for the second RMSNorm
            applied in the transformer block.
            Shape is (d_model,).
    """
    self.rms_norm_attention.load_state_dict({"weight": ln1_weight})
    self.rms_norm_ff.load_state_dict({"weight": ln2_weight})
    self.multi_heads_attention.reset_params(
        q_proj, k_proj, v_proj, output_proj
    )
    self.swi_glu_ff.load_state_dict({
        "weight_1": ffn_w1,
        "weight_2": ffn_w2,
        "weight_3": ffn_w3
    })


class TransformerLM(nn.Module):
  """𝑦 = 𝑥 + MultiHeadSelfAttention(RMSNorm(𝑥))
  """
  def __init__(
      self, vocab_size: int, context_length: int, num_layers: int,
      d_model: int, num_heads: int, d_ff: int, rope_theta: float) -> None:
    """
      Args:
        vocab_size: int The size of the vocabulary, necessary for determining the
          dimensionality of the token embedding matrix.
        context_length: int The maximum context length, necessary for determining
          the dimensionality of the RoPE sin and cos buffer.
        num_layers: int The number of Transformer blocks to use.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
          evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        rope_theta (float): The RoPE $\\Theta$ parameter.
    """
    super().__init__()
    self.vocab_size = vocab_size
    self.max_token_len = context_length
    self.num_layers = num_layers
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_ff = d_ff
    self.rope_theta = rope_theta

    self.embedding = Embedding(vocab_size, d_model)
    self.transformer_blocks = nn.ModuleList([
        TransformerBlock(
            d_model, num_heads, d_ff, context_length, apply_rope=True,
            theta=rope_theta) for i in range(num_layers)])
    self.output_norm = RMSNorm(d_model)
    self.output_projection = Linear(d_model, vocab_size)
    
  def set_kv_cache_mode(self, conduct_kv_cache:bool):
    for transformer_block in self.transformer_blocks:
      transformer_block.set_kv_cache_mode(conduct_kv_cache)

  def reset_kv_cache(self):
    for transformer_block in self.transformer_blocks:
      transformer_block.reset_kv_cache()

  def extend_max_seq_len(self, new_max_seq_len: int, device: torch.device):
    """Apply NTK-aware RoPE Scaling. theta'=theta*s^(d/d-2)
    """
    for transformer_block in self.transformer_blocks:
      transformer_block.extend_max_seq_len(new_max_seq_len, device) 
    self.max_token_len = new_max_seq_len


  def forward(
      self, in_indices: Int[Tensor, " batch_size sequence_length"]
  ) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    x = self.embedding(in_indices)
    for transformer_block in self.transformer_blocks:
      x = transformer_block(x)
    x = self.output_norm(x)
    # x shape is [batch_size seq_len d_model]
    x = self.output_projection(x)
    # x shape is [batch_size seq_len vocab_size]
    return x

  def reset_params(
      self, weights: Dict) -> None:
    """
      Args:
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
    """
    self.embedding.load_state_dict({"embedding_matrix": weights["token_embeddings.weight"]})
    self.output_norm.load_state_dict({"weight": weights["ln_final.weight"]})
    self.output_projection.load_state_dict({"weight": weights["lm_head.weight"]})
    for i in range(self.num_layers):
      self.transformer_blocks[i].reset_params2(
          weights[f"layers.{i}.attn.q_proj.weight"],
          weights[f"layers.{i}.attn.k_proj.weight"],
          weights[f"layers.{i}.attn.v_proj.weight"],
          weights[f"layers.{i}.attn.output_proj.weight"],
          weights[f"layers.{i}.ln1.weight"],
          weights[f"layers.{i}.ln2.weight"],
          weights[f"layers.{i}.ffn.w1.weight"],
          weights[f"layers.{i}.ffn.w2.weight"],
          weights[f"layers.{i}.ffn.w3.weight"])



class TransformerBlockWithMoe(nn.Module):
  """𝑦 = 𝑥 + MultiHeadSelfAttention(RMSNorm(𝑥))
  """

  def __init__(
      self, d_model: int, num_heads: int, d_ff: int,
      max_seq_len: int=2048, theta: float = 10000,
      num_expertise:int = 8, top_k: int=2) -> None:
    """
      Args:
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        d_ff: int Dimensionality of the position-wise feed-forward inner layer.
        max_seq_len: int The max seq length, which is used for rope.
        apply_rope: bool whether apply rope for the input q and k.
        theta: float The base of the rope ratation angle.
    """
    super().__init__()
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_ff = d_ff

    # Init the layers
    self.rms_norm_attention = RMSNorm(d_model)
    self.rms_norm_ff = RMSNorm(d_model)
    self.multi_heads_attention = MultiHeadSelfAttention(
      d_model, num_heads, max_seq_len, apply_rope=True, theta=theta)
    self.swi_glu_ff_moe = PositionwiseSwiGLUFFWithMoE(
        d_model, d_ff, num_expertise, top_k)

  def set_kv_cache_mode(self, conduct_kv_cache:bool):
    self.multi_heads_attention.set_kv_cache_mode(conduct_kv_cache)

  def reset_kv_cache(self):
    self.multi_heads_attention.reset_kv_cache()

  def forward(
      self, in_features: Float[Tensor, "batch sequence_length d_model"]
      ) -> Float[Tensor, "batch sequence_length d_model"]:
    x = in_features + self.multi_heads_attention(self.rms_norm_attention(in_features))
    res, aux_loss = self.swi_glu_ff_moe(self.rms_norm_ff(x))
    return x + res, aux_loss

  def extend_max_seq_len(self, new_max_seq_len: int, device: torch.device):
    """Apply NTK-aware RoPE Scaling. theta'=theta*s^(d/d-2)
    """
    self.multi_heads_attention.extend_max_seq_len(new_max_seq_len, device)
  

class TransformerLMWithMoe(nn.Module):
  """𝑦 = 𝑥 + MultiHeadSelfAttention(RMSNorm(𝑥))
  """
  def __init__(
      self, vocab_size: int, context_length: int, num_layers: int,
      d_model: int, num_heads: int, d_ff: int, rope_theta: float,
      num_expertise:int, top_k) -> None:
    """
      Args:
        vocab_size: int The size of the vocabulary, necessary for determining the
          dimensionality of the token embedding matrix.
        context_length: int The maximum context length, necessary for determining
          the dimensionality of the RoPE sin and cos buffer.
        num_layers: int The number of Transformer blocks to use.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
          evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        rope_theta (float): The RoPE $\\Theta$ parameter.
    """
    super().__init__()
    self.vocab_size = vocab_size
    self.max_token_len = context_length
    self.num_layers = num_layers
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_ff = d_ff
    self.rope_theta = rope_theta
    self.num_expertise = num_expertise
    self.top_k = top_k

    self.embedding = Embedding(vocab_size, d_model)
    self.transformer_blocks = nn.ModuleList([
        TransformerBlockWithMoe(
            d_model, num_heads, d_ff, context_length,
            theta=rope_theta,
            num_expertise=num_expertise, 
            top_k=top_k) for i in range(num_layers)])
    self.output_norm = RMSNorm(d_model)
    self.output_projection = Linear(d_model, vocab_size)
    
  def set_kv_cache_mode(self, conduct_kv_cache:bool):
    for transformer_block in self.transformer_blocks:
      transformer_block.set_kv_cache_mode(conduct_kv_cache)

  def reset_kv_cache(self):
    for transformer_block in self.transformer_blocks:
      transformer_block.reset_kv_cache()

  def extend_max_seq_len(self, new_max_seq_len: int, device: torch.device):
    """Apply NTK-aware RoPE Scaling. theta'=theta*s^(d/d-2)
    """
    for transformer_block in self.transformer_blocks:
      transformer_block.extend_max_seq_len(new_max_seq_len, device) 
    self.max_token_len = new_max_seq_len


  def forward(
      self, in_indices: Int[Tensor, " batch_size sequence_length"]
  ) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    x = self.embedding(in_indices)
    aux_loss_total = 0.0
    for transformer_block in self.transformer_blocks:
      x, aux_loss = transformer_block(x)
      aux_loss_total += aux_loss
    x = self.output_norm(x)
    # x shape is [batch_size seq_len d_model]
    x = self.output_projection(x)
    # x shape is [batch_size seq_len vocab_size]
    return x, aux_loss_total


class HeadwiseGatedLinearAttention(nn.Module):
  """Implement the headwise GLA. It has two forward mode: chunk based and token based.
  The chunk based is used in the training process to utilize the GPU and use the learnt
  degration matrix. The token based is used in the inference stage like LSTM.
  The headwise means the distance dependent decay param is the same for all the dimension.
  Note, given we will learn the postion impacts in the gate function, we don't need
  postional embedding. We also assume the RMSNorm will be applied by the caller.
  """
  def __init__(
      self, d_model: int, num_heads: int, chunk_size: int = 64,
      device: torch.device | None = None):
    """Constructor for the class.
      Args:
        d_model: the total dimension of the attention layer
        num_heads: the num of the attention heads
        chunk_size: the token size of the sub_chunk
        device: the type of the device
    """
    super().__init__()
    self.d_model = d_model
    self.num_heads = num_heads
    self.chunk_size = chunk_size
    self.d_head = int(d_model / num_heads)

    # Init the projection layer
    self.q_proj = Linear(d_model, d_model, device)
    self.k_proj = Linear(d_model, d_model, device)
    self.v_proj = Linear(d_model, d_model, device)
    self.o_proj = Linear(d_model, d_model, device)
    # Init the gate projection layer, note: each heads have different gate func.
    self.gate_proj = Linear(d_model, num_heads, device)

    # Adds a RMS norma for the lga output
    self.rms_norm = RMSNorm(d_model, device=device)

    # Init the casulity mask for each chunk
    ones_matrix = torch.ones(
        chunk_size, chunk_size, dtype=torch.bool, device=device)

    # 2. 使用 torch.tril (Triangular Lower) 提取下三角部分
    # 物理效果：主对角线及其左下角保持原值 (1)，右上角全部强行抹零 (0)
    causal_mask = torch.tril(ones_matrix)
    self.register_buffer("causal_mask", causal_mask, persistent=False)
    self.apply_chunk_forward = True
    self.state = None

  def forward(
      self, x: Float[Tensor, "batch seq_len d_model"]
      ) -> Float[Tensor, "batch seq_len d_model"]:
    if self.apply_chunk_forward:
      return self.chunk_forward(x)

    return self.lstm_forward(x)

  def set_apply_chunk_forward(self, apply_chunk_forward: bool):
    self.apply_chunk_forward = apply_chunk_forward

  def chunk_forward(
      self, x: Float[Tensor, "batch seq_len d_model"],
      save_final_state: bool = False
      ) -> Float[Tensor, "batch seq_len d_model"]:
    """Compute the forward chunk by chunk, inside each chunk, we computes the
    decay mask matrix, and apply attention. Across the chunk, we pass the state
    to the next chunk as the initial state.
    if save_final_state, we store the final state Bxdxd tensor in memory.
    """
    batch_size, seq_len, _ = x.shape
    assert seq_len % self.chunk_size == 0
    num_chunk = int(seq_len / self.chunk_size)
    gate = rearrange(
        self.gate_proj(x),
        'batch (num_chunk chunk_size) num_heads -> batch num_heads num_chunk chunk_size',
        num_chunk=num_chunk, chunk_size=self.chunk_size)
    # The shape of the g is [batch, num_heads, num_chunk, chunk_size]
    g = -F.softplus(gate)
    # step 1: project the input to get the QKV matrix for the inputs, and reshape
    # them into the chunk size [batch, num_heads, num_chunk, chunk_size, d_head]
    q = rearrange(
        self.q_proj(x), 
        'batch (num_chunk chunk_size) (num_heads d_head) -> batch num_heads num_chunk chunk_size d_head',
        num_chunk=num_chunk, chunk_size=self.chunk_size, num_heads=self.num_heads, d_head=self.d_head)
    k = rearrange(
        self.k_proj(x), 
        'batch (num_chunk chunk_size) (num_heads d_head) -> batch num_heads num_chunk chunk_size d_head',
        num_chunk=num_chunk, chunk_size=self.chunk_size, num_heads=self.num_heads, d_head=self.d_head)
    v = rearrange(
        self.v_proj(x), 
        'batch (num_chunk chunk_size) (num_heads d_head) -> batch num_heads num_chunk chunk_size d_head',
        num_chunk=num_chunk, chunk_size=self.chunk_size, num_heads=self.num_heads, d_head=self.d_head)

    # Construct the gate matrix:
    # step 1: get the cumsum of the gate rate, which notated as G, whose shape is
    # [batch, num_heads, num_chunk, chunk_size]
    G_cum = torch.cumsum(g, dim = -1)

    # step 2: use the G_i - G_j and torch's boardcast to get the sum_k_ij g_k
    # Shape of decay is [batch, num_heads, num_chunk, chunk_size, chunk_size]
    decay = (
        rearrange(G_cum,
                  'batch num_heads num_chunk chun_size -> batch num_heads num_chunk chun_size 1') -
        rearrange(G_cum,
                  'batch num_heads num_chunk chun_size -> batch num_heads num_chunk 1 chun_size'))

    # step 3: use the causality mask to make it as a lower trangle matrix
    # we fill the masked out element as -inf first
    decay = decay.masked_fill(~self.causal_mask, float("-inf"))
    chunk_mask = torch.exp(decay)

    # compute the intra chunk attention.
    qk = einsum(q, k, "... chunk_size_q d, ... chunk_size_k d -> ... chunk_size_q chunk_size_k")
    intra_attention = einsum(
        einsum(
            qk, chunk_mask,
            '... chunk_size_q chunk_size_k, ... chunk_size_q chunk_size_k -> ... chunk_size_q chunk_size_k'),
        v, '... chunk_size_q chunk_size_k, ... chunk_size_k d -> ... chunk_size_q d')

    # Compute the inter-chunk attention. We need to compute the S_t = S_t-1 * decay + k_t*v_t
    # step 1: we compute the sum_i k_i*v_i*decay_i for each intra chunk component to get the
    # state contribution to the end of the chunk for each chunk. The shape should be
    # [batch, num_heads, num_chunk, d, d]
    # step 1.1: we first to get the last chunk decay [batch, num_heads, num_chunk]
    end_chunk_decay = G_cum[:, :, :, -1]
    # step 1.2: we subtract the G_cum to get the each token's decay from current idx to end of the chunk
    chunk_decay_from_i_to_end = torch.exp(end_chunk_decay.unsqueeze(-1) - G_cum)
    # step 1.3: we then multiple the k v with chunk decay from i to end of chunk
    k_to_chunk_end = einsum(
        k, chunk_decay_from_i_to_end,
        "batch num_heads num_chunk chunk_size d_head, batch num_heads num_chunk chunk_size -> batch num_heads num_chunk chunk_size d_head")
    delta_S = einsum(k_to_chunk_end, v, "... chunk_size d_head_k, ... chunk_size d_head_q -> ... d_head_k d_head_q")

    # step 2: we iterate from t = 0 to end to get the S_t (each S_t has shape:
    # [batch, num_heads, d, d])
    # step 2.1: get the total chunk decay, whose shape is [batch num_heads num_chunk]
    end_chunk_decay_rate = torch.exp(end_chunk_decay)
    # step 2.2: have the for loop to iterate to get the State_t and compute the outer_attention
    # contributions
    inter_chunk_attention_list = []
    state_at_beginning_chunk = torch.zeros(
        batch_size, self.num_heads, self.d_head, self.d_head,
        device=x.device, dtype=x.dtype)
    for i in range(num_chunk):
      # step 2.3: we multiple the q with above decayed States to get the final inter-chunk attention
      # the shape should be [batch, num_heads, chunk_size, d]. the q[:, :, i] we get tensor slice
      # [batch, num_heads, chunk_size, d_head] and G_cum is [batch, num_heads, chunk_size]. We need to
      # first decay the q in the current the chunk from beginning to current intra chunk index.
      q_decay = q[:, :, i] * torch.exp(G_cum[:, :, i]).unsqueeze(-1)
      inter_chunk_attention_list.append(einsum(
          q_decay, state_at_beginning_chunk,
          "batch num_heads chunk_size d, batch num_heads d d_output -> batch num_heads chunk_size d_output"))

      # we iterate to get the next state at beginning of current chunk
      state_at_beginning_chunk = state_at_beginning_chunk * end_chunk_decay_rate[:, :, i].unsqueeze(-1).unsqueeze(-1) + delta_S[:, :, i]

    if save_final_state:
      self.state = state_at_beginning_chunk.detach().clone()
    # Step 3: stack the inter_chunk_attention as tensor and sum with intra_chunk_attention
    # shape is batch num_heads num_chunk chunk_size d_head
    inter_chunk_attention = torch.stack(inter_chunk_attention_list, dim=2)
    final_attention = intra_attention + inter_chunk_attention
    final_attention = rearrange(final_attention, "batch num_heads num_chunk chunk_size d_head -> batch (num_chunk chunk_size) (num_heads d_head)")
    return self.o_proj(self.rms_norm(final_attention))


  def reset_state(self) -> None:
    """Reset the interal state tensor as zero for the new query decoding.
    """
    self.state = None
  
  def lstm_forward(
      self, x: Float[Tensor, "batch 1 d_model"]
      ) -> Float[Tensor, "batch 1 d_model"]:
    """The previous state is stored as the internal variable of this class.
    """
    batch, _, _ = x.shape
    x = x.squeeze(1)  # shape of x is [batch d_model]
    # The shape of q/k/v is batch 1 num_heads d_head
    q = rearrange(
        self.q_proj(x),
        "batch (num_heads d_heads) -> batch num_heads d_heads", 
        d_heads=self.d_head, num_heads=self.num_heads)
    k = rearrange(
        self.k_proj(x),
        "batch (num_heads d_heads) -> batch num_heads d_heads", 
        d_heads=self.d_head, num_heads=self.num_heads)
    v = rearrange(
        self.v_proj(x),
        "batch (num_heads d_heads) -> batch num_heads d_heads", 
        d_heads=self.d_head, num_heads=self.num_heads)
    
    # Get the gate and decay for the current steps
    gate = self.gate_proj(x)
    # The shape of the decay is [batch, num_heads, 1, 1]
    g = -F.softplus(gate)
    decay = torch.exp(g).unsqueeze(-1).unsqueeze(-1)
    if self.state is None:
      self.state = torch.zeros(
          batch, self.num_heads, self.d_head, self.d_head,
          device=x.device, dtype=x.dtype)
    self.state = self.state * decay + einsum(k, v, "batch num_heads d_k, batch num_heads d_v -> batch num_heads d_k d_v")
    attention = einsum(q, self.state, "batch num_heads d_heads, batch num_heads d_heads d_v -> batch num_heads d_v")
    attention = rearrange(attention, "batch num_heads d_v -> batch (num_heads d_v)").unsqueeze(1)
    return self.o_proj(self.rms_norm(attention))

  def prefill(self, x: torch.Tensor) -> torch.Tensor:
    """we need to cut the input tensor by time of chunk size
    """
    batch_size, seq_len, _ = x.shape
    c = self.chunk_size
    num_full_chunks = seq_len // c
    tail_len = seq_len % c

    out_chunks = []

    # 1. use chunk matrix operation to get the full chunk attention
    if num_full_chunks > 0:
      full_len = num_full_chunks * c
      x_main = x[:, :full_len, :]
      out_main = self.chunk_forward(x_main, save_final_state=True)
      out_chunks.append(out_main)
    else:
      self.reset_state()

    # 2. use lstm forward to handle residules
    if tail_len > 0:
      x_tail = x[:, -tail_len:, :]
      tail_outputs = []

      for t in range(tail_len):
        x_t = x_tail[:, t:t+1, :]
        out_t = self.lstm_forward(x_t)
        tail_outputs.append(out_t)

      out_tail = torch.cat(tail_outputs, dim=1)
      out_chunks.append(out_tail)

    # 3. output the whole
    return torch.cat(out_chunks, dim=1)


class TransformerLinearGateAttentionBlock(nn.Module):
  """y = x + MultiHeadSelfAttention(RMSNorm(x))
    output = y + positionwise swiGLUFF(RMSNorm(y))
  """
  def __init__(
      self, d_model: int, num_heads: int, d_ff: int,
      chunk_size: int, num_expertise: int, top_k: int,
      device: torch.device | None = None) -> None:
    """
      Args:
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        d_ff: int Dimensionality of the position-wise feed-forward inner layer.
        chunk_size: The size of chunk in linear gate attention
        device: the type of device
    """
    super().__init__()
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_ff = d_ff
    self.chunk_size = chunk_size

    # Init the layers
    self.rms_norm_attention = RMSNorm(d_model)
    self.rms_norm_ff = RMSNorm(d_model)
    self.linear_gated_multi_heads_attention = HeadwiseGatedLinearAttention(
      d_model, num_heads, chunk_size, device)
    self.swi_glu_ff_moe = PositionwiseSwiGLUFFWithMoE(
        d_model, d_ff, num_expertise, top_k)

  def set_inference_state(self, conduct_inference:bool):
    self.linear_gated_multi_heads_attention.set_apply_chunk_forward(
        not conduct_inference)
  
  def reset_state(self):
    self.linear_gated_multi_heads_attention.reset_state()

  def forward(
      self, in_features: Float[Tensor, "batch sequence_length d_model"]
      ) -> Float[Tensor, "batch sequence_length d_model"]:
    x = in_features + self.linear_gated_multi_heads_attention(
        self.rms_norm_attention(in_features))
    res, aux_loss = self.swi_glu_ff_moe(self.rms_norm_ff(x))
    return x + res, aux_loss

  def prefill(self, in_features: torch.Tensor) -> torch.Tensor:
    x = in_features + self.linear_gated_multi_heads_attention.prefill(
        self.rms_norm_attention(in_features))
    res, _ = self.swi_glu_ff_moe(self.rms_norm_ff(x))
    return x + res


class TransformerLMWithLgaMoe(nn.Module):
  """we assume the number of the tranfomer block is time of 4, and there are
  3 lga and 1 full attention layer for every 4 layers.
  """
  def __init__(
      self, vocab_size: int, context_length: int, num_layers: int,
      d_model: int, num_heads: int, d_ff: int, rope_theta: float,
      num_expertise:int, top_k: int, chunk_size: int,
      device: torch.device | None = None) -> None:
    """
      Args:
        vocab_size: int The size of the vocabulary, necessary for determining the
          dimensionality of the token embedding matrix.
        context_length: int The maximum context length, necessary for determining
          the dimensionality of the RoPE sin and cos buffer.
        num_layers: int The number of Transformer blocks to use.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
          evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        rope_theta (float): The RoPE $\\Theta$ parameter.
        num_expertise: the size of MOE expertise
        top_k: how many expertise to activate in MOE
        chunk_size: the size of the linear gate attention chunk
    """
    super().__init__()
    self.vocab_size = vocab_size
    self.max_token_len = context_length
    self.num_layers = num_layers
    self.d_model = d_model
    self.num_heads = num_heads
    self.d_ff = d_ff
    self.rope_theta = rope_theta
    self.num_expertise = num_expertise
    self.top_k = top_k
    self.chunk_size = chunk_size
    assert num_layers % 4 == 0

    self.embedding = Embedding(vocab_size, d_model)
    transformer_list = []
    for i in range(int(num_layers / 4)):
      transformer_list.append(
          TransformerLinearGateAttentionBlock(
              d_model, num_heads, d_ff, chunk_size, num_expertise, 
              top_k, device))
      transformer_list.append(
          TransformerLinearGateAttentionBlock(
              d_model, num_heads, d_ff, chunk_size, num_expertise, 
              top_k, device))
      transformer_list.append(
          TransformerLinearGateAttentionBlock(
              d_model, num_heads, d_ff, chunk_size, num_expertise, 
              top_k, device))
      transformer_list.append(
          TransformerBlockWithMoe(
            d_model, num_heads, d_ff, context_length, theta=rope_theta,
            num_expertise=num_expertise, top_k=top_k))
    self.transformer_blocks = nn.ModuleList(transformer_list)
    self.output_norm = RMSNorm(d_model)
    self.output_projection = Linear(d_model, vocab_size)
    

  def set_inference_mode(self):
    """Make full attention layer kv cache mode, make the linear attention layer
    lstm decode.
    """
    for transformer_block in self.transformer_blocks:
      if isinstance(transformer_block, TransformerBlockWithMoe):
        transformer_block.set_kv_cache_mode(True)
        transformer_block.reset_kv_cache()
      if isinstance(transformer_block, TransformerLinearGateAttentionBlock):
        transformer_block.set_inference_state(True)

  def set_training_mode(self):
    for transformer_block in self.transformer_blocks:
      if isinstance(transformer_block, TransformerBlockWithMoe):
        transformer_block.set_kv_cache_mode(False)
        transformer_block.reset_kv_cache()
      if isinstance(transformer_block, TransformerLinearGateAttentionBlock):
        transformer_block.set_inference_state(False)

  def extend_max_seq_len(self, new_max_seq_len: int, device: torch.device):
    """Apply NTK-aware RoPE Scaling. theta'=theta*s^(d/d-2)
    """
    for transformer_block in self.transformer_blocks:
      if isinstance(transformer_block, TransformerBlockWithMoe):
        transformer_block.extend_max_seq_len(new_max_seq_len, device) 
    self.max_token_len = new_max_seq_len


  def forward(
      self, in_indices: Int[Tensor, " batch_size sequence_length"]
  ) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    x = self.embedding(in_indices)
    aux_loss_total = 0.0
    for transformer_block in self.transformer_blocks:
      x, aux_loss = transformer_block(x)
      aux_loss_total += aux_loss
    x = self.output_norm(x)
    # x shape is [batch_size seq_len d_model]
    x = self.output_projection(x)
    # x shape is [batch_size seq_len vocab_size]
    return x, aux_loss_total

  def prefill(self, in_indices: torch.Tensor) -> torch.Tensor:
    """prefill the whole Prompt and build KV Cache and LGA State"""
    x = self.embedding(in_indices)
    for block in self.transformer_blocks:
        if isinstance(block, TransformerLinearGateAttentionBlock):
            x = block.prefill(x)
        else:
            # Full Attention Block: 一次性并行跑完整序列，建好初始的 k_cache 和 v_cache
            x, _ = block(x)
    x = self.output_norm(x)
    return self.output_projection(x)
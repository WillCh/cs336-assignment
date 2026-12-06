import torch, math

from jaxtyping import Bool, Float, Int, Int64
from torch import Tensor
from einops import rearrange, einsum


def softmax(
    in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
  """Compute softmax with rescale the input tensor to prevent overflow.
    Args:
      in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
      dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
      Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
      softmax normalizing the specified `dim`.
  """
  max_input = torch.amax(in_features, dim, keepdim=True)
  rescale_input_exp = torch.exp(in_features - max_input)
  return rescale_input_exp / torch.sum(rescale_input_exp, dim, keepdim=True)


def scaled_dot_product_attention(
    query: Float[Tensor, "batch_size ... seq_len d_k"],
    key: Float[Tensor, "batch_size ... seq_len d_k"],
    value: Float[Tensor, "batch_size ... seq_len d_v"],
    mask: Bool[Tensor, "seq_len seq_len"] | None = None
) -> Float[Tensor, "batch_size ... seq_len d_v"]:
  """Apply the softmax(𝑄𝐾/√𝑑𝑘)V with masking only on ture pairs.
  """
  d_k = query.shape[-1]
  qk = einsum(
    query, key, 
    "B ... seq_q d_k, B ... seq_k d_k -> B ... seq_q seq_k") / math.sqrt(d_k)
  if mask is not None:
    qk = qk.masked_fill(~mask, float("-inf"))
  softmax_val = softmax(qk, dim=-1)
  # print(softmax_val)
  return einsum(
      softmax_val, value, 
      "B ... seq_q seq_k, B ... seq_k d_v -> B ... seq_q d_v")
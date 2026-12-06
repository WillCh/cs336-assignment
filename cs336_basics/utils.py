import torch

from jaxtyping import Bool, Float, Int, Int64
from torch import Tensor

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


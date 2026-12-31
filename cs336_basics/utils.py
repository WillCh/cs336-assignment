import torch, math
import numpy.typing as npt
import numpy as np
import os

from collections.abc import Iterable
from jaxtyping import Bool, Float, Int, Int64
from torch import Tensor
from einops import rearrange, einsum
from typing import IO, Any, BinaryIO
from cs336_basics.bpe_tokenlizer import BPETokenlizer, FastBPETokenlizer
from torch.distributions import Categorical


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


def cross_entropy(
    logit: Float[Tensor, "batch_size vocab"],
    label: Int[Tensor, "batch_size"]) -> Float[Tensor, ""]:
  """ compute the cross-entropy loss, which takes in predicted logits
    (𝑜𝑖) and targets (𝑥𝑖+1) and computes the cross-entropy ℓ𝑖 = − log softmax(𝑜𝑖
    )[𝑥𝑖+1]. 
  """
  # rescale the logit by subtract the max value
  max_logit = torch.amax(logit, dim=-1, keepdim=True)
  rescale_logit = logit - max_logit
  rescale_base = torch.sum(torch.exp(rescale_logit), dim=-1, keepdim=True)
  selected_logit = torch.gather(
      rescale_logit, dim=-1, index=label.unsqueeze(-1))
  neg_loglikelihood = torch.log(rescale_base) - selected_logit
  return torch.mean(neg_loglikelihood)


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
  """
  Given the parameters of a cosine learning rate decay schedule (with linear
  warmup) and an iteration number, return the learning rate at the given
  iteration under the specified schedule.

  Args:
      it (int): Iteration number to get learning rate for.
      max_learning_rate (float): alpha_max, the maximum learning rate for
          cosine learning rate schedule (with warmup).
      min_learning_rate (float): alpha_min, the minimum / final learning rate for
          the cosine learning rate schedule (with warmup).
      warmup_iters (int): T_w, the number of iterations to linearly warm-up
          the learning rate.
      cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

  Returns:
      Learning rate at the given iteration under the specified schedule.
  """
  if it < warmup_iters:
    return max_learning_rate * it / warmup_iters
  if it > cosine_cycle_iters:
    return min_learning_rate
  decay_param = math.pi * (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
  return min_learning_rate + 0.5 * (1 + math.cos(decay_param)) * (max_learning_rate - min_learning_rate)
  

def gradient_clipping(
  parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float=1e-6) -> None:
  """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

  Args:
      parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
      max_l2_norm (float): a positive value containing the maximum l2-norm.

  The gradients of the parameters (parameter.grad) should be modified in-place.
  """
  # Get the grad which is not None
  grads = [p.grad for p in parameters if p.grad is not None]
  if len(grads) == 0: return

  # compute the global norm
  total_norm_sq = 0.0
  for g in grads:
    # Note we need to use detach to prevent creating more grads
    total_norm_sq += torch.sum(g.detach().pow(2))
  total_norm = torch.sqrt(total_norm_sq).item()

  clip_coef = max_l2_norm / (total_norm + eps)
  if clip_coef < 1.0:
    for g in grads:
      g.mul_(clip_coef)

  return total_norm


def data_loading(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
  """
  Given a dataset (a 1D numpy array of integers) and a desired batch size and
  context length, sample language modeling input sequences and their corresponding
  labels from the dataset.

  Args:
      dataset (np.array): 1D numpy array of integer token IDs in the dataset.
      batch_size (int): Desired batch size to sample.
      context_length (int): Desired context length of each sampled example.
      device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
          to place the sampled input sequences and labels on.

  Returns:
      Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
      is the sampled input sequences, and the second tuple item is the corresponding
      language modeling labels.
  """

  # Check the input data is longer than the context length
  n = len(dataset)
  assert n >= context_length + 1

  # Get the sampling start and end idx
  max_start_idx = n - context_length
  starts_indexes = np.random.randint(
      low=0, high=max_start_idx, size=batch_size, dtype=np.int64)
  offsets = np.arange(context_length, dtype=np.int64)
  input_indices = starts_indexes[:, None] + offsets
  label_indexes = input_indices + 1
  inputs_np = dataset[input_indices].astype(np.int64)
  targets_np = dataset[label_indexes].astype(np.int64)
  inputs = torch.from_numpy(inputs_np).to(dtype=torch.long, device=device)
  targets = torch.from_numpy(targets_np).to(dtype=torch.long, device=device)
  return inputs, targets


def save_checkpoint(
    model: torch.nn.Module, 
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes]):
  """dump all the state from the model, optimizer and iteration into the file-like object out. 
    Args:
      model: torch.nn.Module  
      optimizer: torch.optim.Optimizer  
      iteration: int  
      out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
  """
  output_map = {}
  output_map["model_dict"] = model.state_dict()
  output_map["opt_dict"] = optimizer.state_dict()
  output_map["iteration"] = iteration
  torch.save(output_map, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module, 
    optimizer: torch.optim.Optimizer,
    device: torch.device=torch.device("cpu")) -> int:
  """Load a checkpoint from src (path or file-like object), and then recover the
    model and optimizer states from that checkpoint.
    Args:
      src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]  
      model: torch.nn.Module  
      optimizer: torch.optim.Optimizer
    Returns: iteration number
  """
  model_data = torch.load(src, map_location=device)
  model.load_state_dict(model_data["model_dict"])
  optimizer.load_state_dict(model_data["opt_dict"])
  return model_data["iteration"]


def _top_p_sampling(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    对给定的 Logits 执行 Top-p (Nucleus) 过滤，并从中采样一个 Token ID。

    Args:
        logits: 形状为 (vocab_size,) 的 1D 张量，代表当前预测步的 Logits 分布。
        p: 累积概率阈值 (0 < p <= 1.0)。

    Returns:
        torch.Tensor: 根据top p 算出来的prob
    """
    # 1. 拷贝一份 logits 避免原地污染
    logits = logits.clone()

    # 📌 防守性保障：如果传入了 [1, vocab_size]，降为 1D [vocab_size]
    if logits.dim() > 1:
      logits = logits.squeeze(0)

    # 2. 降序排列 (从大到小)
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)

    # 3. 计算对应的 Softmax 概率，并计算累积和 (Cumulative Sum)
    sorted_probs = softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # 4. 寻找截断掩码：
    # 我们要保留累积概率刚刚达到或超过 p 的那些 Token。
    # 也就是说，如果累积和【已经超过了 p】（例如当前已经是 0.96，而 p=0.9），
    # 那么当前这个位置之后的元素应该被剔除。
    # 为了保留刚刚超过 p 的那一个边缘元素，我们需要将累积和序列向右平移一位。
    sorted_indices_to_remove = cumulative_probs > p

    # 强行将移除标记右移一位，确保累积和刚刚超过 p 的那【第一个】元素能被安全保留下来！
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False  # 第一个概率最大的 Token 无论如何绝对不能被剔除！

    # 5. 物理抹杀：将不合格的低频 Token Logits 直接涂抹为负无穷，使其在 Softmax 时概率归零
    indices_to_remove = sorted_indices[sorted_indices_to_remove]
    logits[indices_to_remove] = -float("Inf")

    # 6. 在残留的、合规的黄金候选词集上，重新计算 Softmax 并进行多项式采样
    probs = softmax(logits, dim=-1)

    return probs


def decoding(
    prompt: str, 
    max_token: int, 
    temp: float, 
    model: torch.nn.Module, 
    decoder: BPETokenlizer,
    stop_sequence:str ="\n\n",
    top_p_threshold:float=-1,
    has_moe:bool=False) -> str:
  """
  """
  # to make the layers in the model in the inference status
  model.eval()
  device = next(model.parameters()).device
  context_length = getattr(model, "max_token_len", 128)
  model.set_kv_cache_mode(False)
  model.reset_kv_cache()

  # 1. encode Prompt and convert to PyTorch Tensor: [1, seq_len]
  prompt_ids = decoder.encode(prompt)
  curr_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

  output_vocab_ids = []
  
  for _ in range(max_token):
    # 2. cut the inference context window if the total length > context_length
    cond_ids = curr_ids if curr_ids.size(1) <= context_length else curr_ids[:, -context_length:]

    # 3. get Logits: [1, seq_len, vocab_size]
    if has_moe:
      logit_output, _ = model(cond_ids)
    else:
      logit_output = model(cond_ids)

    # 4. get the last inference position's Logit: [vocab_size]
    next_token_logits = logit_output[0, -1, :]

    if temp > 0:
        next_token_logits = next_token_logits / max(temp, 1e-5)
        # 5. get the likelihood
        if top_p_threshold > 0:
          probs = _top_p_sampling(next_token_logits, top_p_threshold)
        else:
          probs = softmax(next_token_logits, dim=-1)
        sample_idx = torch.multinomial(probs, num_samples=1)
    else:
        # temp == 0 Greedy Search
        sample_idx = torch.argmax(next_token_logits, dim=-1)

    token_id = sample_idx.item()
    output_vocab_ids.append(token_id)

    # 6. check whehter we should stop
    if decoder.decode([token_id]) == stop_sequence:
        break

    # 7. put the inference results back to inference input
    next_token_tensor = sample_idx.view(1, 1)
    curr_ids = torch.cat([curr_ids, next_token_tensor], dim=-1)

  return decoder.decode(output_vocab_ids)


def decoding_with_kv_cache(
    prompt: str, 
    max_token: int, 
    temp: float, 
    model: torch.nn.Module, 
    decoder: BPETokenlizer,
    stop_sequence:str ="\n\n",
    top_p_threshold:float=-1,
    has_moe:bool=False) -> str:
  """
  """
  # to make the layers in the model in the inference status
  model.eval()
  device = next(model.parameters()).device
  context_length = getattr(model, "max_token_len", 128)

  # 1. encode Prompt and convert to PyTorch Tensor: [1, seq_len]
  prompt_ids = decoder.encode(prompt)
  curr_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

  output_vocab_ids = []

  model.set_kv_cache_mode(True)
  model.reset_kv_cache()
  curr_pos = len(prompt_ids)
  for _ in range(max_token):
    if curr_pos >= context_length:
      print(f"decoding stops because the current pos is above max context length {context_length}")
      break
    # 2. cut the inference context window if the total length > context_length
    cond_ids = curr_ids if curr_ids.size(1) <= context_length else curr_ids[:, -context_length:]

    # 3. get Logits: [1, seq_len, vocab_size]
    if has_moe:
      logit_output, _ = model(cond_ids)
    else:
      logit_output = model(cond_ids)

    # 4. get the last inference position's Logit: [vocab_size]
    next_token_logits = logit_output[0, -1, :]

    if temp > 0:
        next_token_logits = next_token_logits / max(temp, 1e-5)
        # 5. get the likelihood
        if top_p_threshold > 0:
          probs = _top_p_sampling(next_token_logits, top_p_threshold)
        else:
          probs = softmax(next_token_logits, dim=-1)
        sample_idx = torch.multinomial(probs, num_samples=1)
    else:
        # temp == 0 Greedy Search
        sample_idx = torch.argmax(next_token_logits, dim=-1)

    token_id = sample_idx.item()
    output_vocab_ids.append(token_id)

    # 6. check whehter we should stop
    if decoder.decode([token_id]) == stop_sequence:
        break

    # 7. put the inference results back to inference input
    next_token_tensor = sample_idx.view(1, 1)
    curr_ids = torch.tensor([[token_id]], dtype=torch.long, device=device)
    curr_pos += 1
  # Turn off the kv cache mode
  model.set_kv_cache_mode(False)
  return decoder.decode(output_vocab_ids)


def sample_next_token(
  next_token_logits: Float[Tensor, "vocab_size"], 
  temp: float,
  top_p_threshold: float) -> int:
  if next_token_logits.dim() > 1:
    next_token_logits = next_token_logits.squeeze(0)

  if temp > 0:
    next_token_logits = next_token_logits / max(temp, 1e-5)
    # 5. get the likelihood
    if top_p_threshold > 0:
      probs = _top_p_sampling(next_token_logits, top_p_threshold)
    else:
      probs = softmax(next_token_logits, dim=-1)
    sample_idx = torch.multinomial(probs, num_samples=1)
  else:
    # temp == 0 Greedy Search
    sample_idx = torch.argmax(next_token_logits, dim=-1)
  return sample_idx.item()

  

def lga_moe_decoding_with_kv_cache(
    prompt: str, 
    max_token: int, 
    temp: float, 
    model: torch.nn.Module, 
    decoder: BPETokenlizer,
    stop_sequence:str ="\n\n",
    top_p_threshold:float=-1) -> str:
  """Decoder for the Linear gated attention with MOE and KV cache
  """
  # to make the layers in the model in the inference status
  model.eval()
  device = next(model.parameters()).device
  context_length = getattr(model, "max_token_len", 256)
  # Extend the model max token size if the input max_token is larger than default.
  if max_token > context_length:
    model.extend_max_seq_len(max_token, device)
    context_length = max_token

  # Set model as inference status
  model.set_inference_mode()

  # 1. encode Prompt and convert to PyTorch Tensor: [1, seq_len]
  prompt_ids = decoder.encode(prompt)
  input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

  output_vocab_ids = []

  curr_pos = len(prompt_ids)

  model.set_inference_mode()  # use training mode to make the tensor computing
  
  with torch.no_grad():
    prefill_logits = model.prefill(input_ids)  # [1, seq_len, vocab_size]
    next_token_logits = prefill_logits[:, -1, :]  # get the last token prediction

  next_token = sample_next_token(next_token_logits, temp, top_p_threshold)
  generated_tokens = [next_token]

  # 3. 【阶段二：Decode 阶段】逐词单步快速迭代
  curr_token = torch.tensor([[next_token]], dtype=torch.long, device=device)
  with torch.no_grad():
    for _ in range(max_token - 1):
      # 只有单个 Token [1, 1] 参与前向
      # LGA 使用 lstm_forward 从已有状态更新；Full Attention 从已有 KV Cache 增量追加
      logits, _ = model(curr_token)
      next_token_logits = logits[:, -1, :]

      next_token = sample_next_token(next_token_logits, temp, top_p_threshold)
      generated_tokens.append(next_token)

      # 检查停止符
      decoded_text = decoder.decode(generated_tokens)
      if stop_sequence and stop_sequence in decoded_text:
        break

      curr_token = torch.tensor([[next_token]], dtype=torch.long, device=device)

  full_output = prompt + decoder.decode(generated_tokens)
  return full_output


def save_tokenizer(
    tokenizer: BPETokenlizer,
    out: str | os.PathLike | BinaryIO | IO[bytes]):
  """dump all the state from the model, optimizer and iteration into the file-like object out. 
    Args:
      tokenizer: BPETokenlizer
      out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
  """
  torch.save(tokenizer, out)


def load_tokenizer(
  src: str | os.PathLike | BinaryIO | IO[bytes],
  device: torch.device=torch.device("cpu")) -> BPETokenlizer:
  """dump all the state from the model, optimizer and iteration into the file-like object out. 
    Args:
      src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
  """
  return torch.load(src, weights_only=False, map_location=device)
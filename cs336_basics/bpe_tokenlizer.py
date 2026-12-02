import regex as re
import os
import multiprocessing as mp
from typing import BinaryIO, Dict, Tuple, Set, List, Mapping, Iterable, Iterator
from collections import Counter, defaultdict

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
  """
  Chunk the file into parts that can be counted independently.
  May return fewer chunks if the boundaries end up overlapping.
  """
  assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

  # Get total file size in bytes
  file.seek(0, os.SEEK_END)
  file_size = file.tell()
  file.seek(0)

  chunk_size = file_size // desired_num_chunks

  # Initial guesses for chunk boundary locations, uniformly spaced
  # Chunks start on previous index, don't include last index
  chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
  chunk_boundaries[-1] = file_size

  mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

  for bi in range(1, len(chunk_boundaries) - 1):
      initial_position = chunk_boundaries[bi]
      file.seek(initial_position)  # Start at boundary guess
      while True:
          mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

          # If EOF, this boundary should be at the end of the file
          if mini_chunk == b"":
              chunk_boundaries[bi] = file_size
              break

          # Find the special token in the mini chunk
          found_at = mini_chunk.find(split_special_token)
          if found_at != -1:
              chunk_boundaries[bi] = initial_position + found_at
              break
          initial_position += mini_chunk_size

  # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
  return sorted(set(chunk_boundaries))


def _count_pre_token(
    args: tuple[str, int, int, list[str] | None]) -> Counter:
  """For a given file, read its trunk from start to end position, and do the pre-token.
    Args:
      file_path: the string to the text file path
      start_idx: the position which our file reader should start
      end_idx: the end postion of the read
    Return:
      The Counter object whose key is the raw bytes words, and val is freq
  """
  file_path, start_idx, end_idx, special_tokens = args
  bytes_count = Counter()
  if special_tokens:
    escaped_special_tokens = [re.escape(special_token) for special_token in special_tokens]
    special_token_pattern = re.compile(f"({'|'.join(escaped_special_tokens)})")
  else:
    special_token_pattern = None
  with open(file_path, "rb") as f:
    f.seek(start_idx)
    chunk = f.read(end_idx - start_idx).decode("utf-8", errors="ignore")
    if special_token_pattern:
      segments = special_token_pattern.split(chunk)
    else:
      segments = [chunk]

    for segment in segments:
      if special_tokens and segment in special_tokens:
        continue
      matches = re.finditer(PAT, segment)
      for word in matches:
        bytes_count[word.group().encode("utf-8", errors="ignore")] += 1
  return bytes_count

def _generate_pairs(pre_tokens: Dict[Tuple[bytes, ...], int]) -> Counter:
  """Iterate each words and construct the bytes pairs with freq.
    Args:
      pre_tokens: a dict whose key is tuple of bytes and value is freq

    Returns: a counter whose key is a tuple with 2 bytes, and value is their freq
  """
  pair_counter = Counter()
  for word, freq in pre_tokens.items():
    for i in range(len(word) - 1):
      pair = (word[i], word[i + 1])
      pair_counter[pair] += freq
  return pair_counter

def _update_word_with_new_pair(
    word: Tuple[bytes, ...], pair: Tuple[bytes, bytes]) -> Tuple[bytes, ...]:
  """Update the word by combining the adjascant bytes.
    Args:
      word: a tuple with bytes
      pair: a tuple with two bytes

    Returns: a new word tuple
  """
  new_word = []
  i = 0
  while i < len(word):
    if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
      new_word.append(pair[0] + pair[1])
      i += 2
    else:
      new_word.append(word[i])
      i += 1
  return tuple(new_word)

def _generate_pair_to_word(
    pre_tokens: Dict[Tuple[bytes, ...], int]) -> Dict[Tuple[bytes, bytes], Set[Tuple[bytes, ...]]]:
  """Process the word counter and generate the pair to word map.
    Args:
      pre_tokens: map of word to its freq

    Returns: a dict, whose key is the pair, and the value is set of tokens.
  """
  pair_to_words = defaultdict(set)
  for word in pre_tokens:
    for i in range(len(word) - 1):
      pair = (word[i], word[i + 1])
      pair_to_words[pair].add(word)
  return pair_to_words


class BPETokenlizer:
  def init_training(self, input_path: str, vocab_size: int, special_tokens: list[str]) -> None:
    """Constructor of the BPE Tokenlizer. It will do the special token pattern pre-compile.
      Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.
    """
    self.input_path = input_path
    self.vocab_size = vocab_size
    self.special_tokens = special_tokens
    # revser the special token to ensure the repeated one can be split correctly.
    if self.special_tokens:
      sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
      escaped_special_tokens = [re.escape(st) for st in sorted_specials]
      self.special_token_pattern = re.compile(f"({'|'.join(escaped_special_tokens)})")
    else:
      self.special_token_pattern = None
    self.init_vocab()
    self.pre_tokenlization(num_processes=16)
    #self.debug_print()

  def __init__(
      self,
      vocab: dict[int, bytes] | None,
      merges: list[tuple[bytes, bytes]] | None,
      special_token: list[str] | None):
    self.special_tokens = special_token
    self.vocab = vocab
    if self.vocab:
      self.reverse_vocab = {token : idx for idx, token in vocab.items()}
    self.merge_history = merges
    if merges:
      self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merge_history)}

    # revser the special token to ensure the repeated one can be split correctly.
    if self.special_tokens:
      sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
      escaped_special_tokens = [re.escape(st) for st in sorted_specials]
      self.special_token_pattern = re.compile(f"({'|'.join(escaped_special_tokens)})")
    else:
      self.special_token_pattern = None

  def pre_tokenlization(self, num_processes: int) -> None:
    """Pre tokenlization method, which should be called in constructor and includes:
      1）split the file by num_processors and special token [0]
      1) split the raw input by special tokens;
      2) split the above text by re regex-based pre-tokenizer
      3) convert split words by a map with freq
      4) init the vocab by special tokens and the basic bytes

    """
    if self.special_tokens and len(self.special_tokens) > 0:
      with open(self.input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            f, num_processes, self.special_tokens[0].encode("utf-8"))
    else:
      boundaries = [0, os.path.getsize(self.input_path)]

    tasks = [
        (self.input_path, start, end, self.special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
        ]
    with mp.Pool(processes=num_processes) as pool:
      counters = pool.map(_count_pre_token, tasks)

      raw_bytes_count = Counter()
      for c in counters:
        raw_bytes_count.update(c)
    # Then we convert the raw bytes map {bytes, int} to a {tuple(bytes), int}
    self.pre_tokens = Counter()
    for raw_bytes in raw_bytes_count:
      byte_tuple = tuple(bytes([b]) for b in raw_bytes)
      self.pre_tokens[byte_tuple] = raw_bytes_count[raw_bytes]

  def init_vocab(self) -> None:
    """Inilitizate the orginal vocab
    """
    self.vocab = {i : bytes([i]) for i in range(256)}
    self.reverse_vocab = {bytes([i]) : i for i in range(256)}
    if self.special_tokens:
      idx = 256
      for token in self.special_tokens:
        self.vocab[idx] = token.encode("utf-8")
        self.reverse_vocab[token.encode("utf-8")] = idx
        idx += 1

  def train_bpe(
      self, 
      input_path: str, 
      vocab_size: int, 
      special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    self.init_training(input_path, vocab_size, special_tokens)
    iteration_steps = self.vocab_size - len(self.vocab)
    self.merge_history = []
    for step in range(iteration_steps):
      pair_counter = _generate_pairs(self.pre_tokens)
      # 1 Get the highest freq pair
      if len(pair_counter) == 0:
        break
      best_pair = max(
        pair_counter.keys(),
        key=lambda p: (pair_counter[p], p))
      # 2 Inject into the vocab and merges
      vocab_idx = len(self.vocab)
      self.vocab[vocab_idx] = best_pair[0] + best_pair[1]
      self.reverse_vocab[best_pair[0] + best_pair[1]] = vocab_idx
      self.merge_history.append(best_pair)

      # 3 updates the pre-tokens words
      new_pre_tokens = Counter()
      for token, freq in self.pre_tokens.items():
        if best_pair[0] in token and best_pair[1] in token:
          new_token = _update_word_with_new_pair(token, best_pair)
          new_pre_tokens[new_token] = freq
        else:
          new_pre_tokens[token] = freq
      self.pre_tokens = new_pre_tokens

    # Update the merge_rank for encoder
    self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merge_history)}
    return (self.vocab, self.merge_history)

  def encode_for_a_word(self, word: str) -> List[int]:
    """Encode a splitted word, it iteratively look up the merges rank to combine
      the bytes in this word.
    """
    if len(word) == 0:
      return []
    word_bytes = [bytes([b]) for b in word.encode("utf-8")]

    while len(word_bytes) >= 2:
      # Find the best pair to merge
      min_rank = float("inf")
      best_pair = None
      for i in range(len(word_bytes) - 1):
        pair = (word_bytes[i], word_bytes[i + 1])
        rank = self.merge_ranks.get(pair, float("inf"))
        if rank < min_rank:
          min_rank = rank
          best_pair = pair
      # 如果没有任何相邻对在合并表中，合并终止
      if best_pair is None or min_rank == float("inf"):
        break

      # Update the word_bytes
      new_word_bytes = []
      i = 0
      while i < len(word_bytes):
        if (i < len(word_bytes) - 1
            and word_bytes[i] == best_pair[0]
            and word_bytes[i + 1] == best_pair[1]):
          new_word_bytes.append(word_bytes[i] + word_bytes[i + 1])
          i += 2
        else:
          new_word_bytes.append(word_bytes[i])
          i += 1
      word_bytes = new_word_bytes
    # Get the vocab for the final merged word
    encode_res = []
    for word_byte in word_bytes:
      encode_res.append(self.reverse_vocab[word_byte])
    return encode_res

  def encode(self, texts: str) -> List[int]:
    # Split the string by special tokens
    if self.special_tokens and len(self.special_tokens) > 0:
      segments = self.special_token_pattern.split(texts)
    else:
      segments = [texts]

    # Split each segments by GPT2 RE
    encode_tokens = []
    for segment in segments:
      if self.special_tokens and segment in self.special_tokens:
        encode_tokens.append(self.reverse_vocab[segment.encode("utf-8")])
        continue
      matches = re.finditer(PAT, segment)
      for word in matches:
        encode_tokens.extend(self.encode_for_a_word(word.group()))
    return encode_tokens

  def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
    """流式生成器，避免常驻大内存"""
    for line in iterable:
      yield from self.encode(line)

  def decode(self, tokens: List[int]) -> str:
    if not tokens:
      return ""
    bytes_list = [self.vocab[token] for token in tokens]
    return b"".join(bytes_list).decode("utf-8", errors="replace")

  def debug_print(self) -> None:
    """Print the internal items for the debug purose
    """
    print("the vocab is ", self.vocab)
    print("the special tokens are ", self.special_tokens)
    print("the raw_bytes_count is ", self.pre_tokens)
    print("the merge history is ", self.merge_history)


class FastBPETokenlizer(BPETokenlizer):
  def update_counters_for_best_pair(
      self,
      best_pair: Tuple[bytes, bytes],
      pair_to_words: Dict[Tuple[bytes, bytes], Set[Tuple[bytes, ...]]],
      pair_counter: Counter,
      words_counter: Dict[Tuple[bytes, ...], int]
  ) -> None:
    """基于 Counter 差分法原子级更新所有索引与频次"""
    # 1. 拷贝一份当前受影响的单词列表，避免在遍历中动态修改 set 报错
    affect_token_set = list(pair_to_words.get(best_pair, set()))

    for word in affect_token_set:
      if word not in words_counter:
        continue
      freq = words_counter[word]

      # 2. 统计合并前该词中的所有相邻 pair
      old_pairs = Counter()
      for i in range(len(word) - 1):
        old_pairs[(word[i], word[i + 1])] += 1

      # 3. 执行合并得到 new_word
      new_word = _update_word_with_new_pair(word, best_pair)

      # 4. 统计合并后该词中的所有相邻 pair
      new_pairs = Counter()
      for i in range(len(new_word) - 1):
        new_pairs[(new_word[i], new_word[i + 1])] += 1

      # 5. 精确差分更新 pair_counter 和 pair_to_words
      all_affected = set(old_pairs.keys()) | set(new_pairs.keys())
      for p in all_affected:
        diff = new_pairs[p] - old_pairs[p]
        # 修复 Bug 1：新 pair 的频次会被正确加上 (diff > 0)
        # 旧邻居的频次会被正确扣除 (diff < 0)
        if diff != 0:
            pair_counter[p] += diff * freq
            if pair_counter[p] <= 0:
                del pair_counter[p]
        # 同步维护倒排索引
        if p not in new_pairs:
            pair_to_words[p].discard(word)
            if not pair_to_words[p]:
                del pair_to_words[p]
        elif p not in old_pairs:
            pair_to_words[p].add(new_word)
        else:
            # p 依然存在，把引用的旧 word 换成 new_word
            pair_to_words[p].discard(word)
            pair_to_words[p].add(new_word)
      # 更新词表记录
      del words_counter[word]
      words_counter[new_word] = freq

    # 修复 Bug 2：彻底清除本轮已经合并完毕的 best_pair，防止下一轮重复选择！
    if best_pair in pair_counter:
        del pair_counter[best_pair]
    if best_pair in pair_to_words:
        del pair_to_words[best_pair]

  def train_bpe(
      self, 
      input_path: str, 
      vocab_size: int, 
      special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    self.init_training(input_path, vocab_size, special_tokens)
    iteration_steps = self.vocab_size - len(self.vocab)
    self.merge_history = []
    pair_to_words = _generate_pair_to_word(self.pre_tokens)
    pair_counter = _generate_pairs(self.pre_tokens)

    for step in range(iteration_steps):
      # 1 Get the highest freq pair
      if len(pair_counter) == 0:
        break
      best_pair = max(
          pair_counter.keys(),
          key=lambda p: (pair_counter[p], p))
      # 2 Inject into the vocab and merges
      vocab_idx = len(self.vocab)
      self.vocab[vocab_idx] = best_pair[0] + best_pair[1]
      self.reverse_vocab[best_pair[0] + best_pair[1]] = vocab_idx
      self.merge_history.append(best_pair)

      # 3 updates the pre-tokens words

      self.update_counters_for_best_pair(
          best_pair, pair_to_words, pair_counter, self.pre_tokens)

    # Update the merge_rank for encoder
    self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merge_history)}
    return (self.vocab, self.merge_history)
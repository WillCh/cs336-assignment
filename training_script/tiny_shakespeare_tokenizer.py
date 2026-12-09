import os
import urllib.request
import numpy as np

from cs336_basics.bpe_tokenlizer import FastBPETokenlizer

DATA_DIR = "data"
TEXT_PATH = os.path.join(DATA_DIR, "tiny_shakespeare.txt")
TRAIN_BIN_PATH = os.path.join(DATA_DIR, "shakespeare_bpe_train.bin")
VALID_BIN_PATH = os.path.join(DATA_DIR, "shakespeare_bpe_valid.bin")

TARGET_VOCAB_SIZE = 1000
SPECIAL_TOKENS = ["<|endoftext|>"]

def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. download the original txt
    if not os.path.exists(TEXT_PATH):
        print(f"downloading shakespear txt...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, TEXT_PATH)
        print(f"download finished: {TEXT_PATH}")

    # 2. train bpe
    print(f"\ntraining the BPE Tokenizer (the target size is : {TARGET_VOCAB_SIZE})...")
    bpe_tokenizer = FastBPETokenlizer(None, None, None)
    vocab, merges = bpe_tokenizer.train_bpe(
      input_path=TEXT_PATH,
      vocab_size=TARGET_VOCAB_SIZE,
      special_tokens=SPECIAL_TOKENS)

    print(f"BPE training done, the vocab size is : {len(vocab)}")

    # 3. encoding the txt
    print(f"\nencoding the txt...")
    with open(TEXT_PATH, "r", encoding="utf-8") as f:
        raw_text = f.read()

    token_ids = bpe_tokenizer.encode(raw_text)
    total_tokens = len(token_ids)
    print(f"encoding done, the orginal doc {len(raw_text):,} is compressed as {total_tokens:,} Token (compress rate: {len(raw_text)/total_tokens:.2f}x)")

    # 5. check the token id is within the vocab size
    max_id = max(token_ids)
    assert max_id < len(vocab), f"fate error Token ID: {max_id} >= {len(vocab)}"
    print(f"\n the max token id is {max_id}")

    # 6. cut training and validation
    split_idx = int(total_tokens * 0.9)
    train_ids = np.array(token_ids[:split_idx], dtype=np.uint16)
    valid_ids = np.array(token_ids[split_idx:], dtype=np.uint16)

    # 7. save the training and validation tensors
    train_ids.tofile(TRAIN_BIN_PATH)
    valid_ids.tofile(VALID_BIN_PATH)

    print(f"\nthe training and validation data is saved as：")
    print(f" - training ({TRAIN_BIN_PATH}): {len(train_ids):,} Tokens")
    print(f" - validation ({VALID_BIN_PATH}): {len(valid_ids):,} Tokens")

if __name__ == "__main__":
    main()

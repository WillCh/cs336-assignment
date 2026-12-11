import os
import numpy as np
import torch

DATA_DIR = "data"
COMBINED_TEXT_PATH = os.path.join(DATA_DIR, "wuxia_classics_combined.txt")
TOKENIZER_PATH = "checkpoints/wuxia/tokenizer.pt"

TRAIN_BIN_PATH = os.path.join(DATA_DIR, "wuxia_balanced_train.bin")
VALID_BIN_PATH = os.path.join(DATA_DIR, "wuxia_balanced_valid.bin")

def main():
    print("🦁 启动「分层均衡采样（Stratified Splitting）」数据构建工程...\n")

    # 1. 载入 5000 词表分词器
    print(f"📖 载入 Tokenizer: {TOKENIZER_PATH}...")
    tokenizer = torch.load(TOKENIZER_PATH, weights_only=False)

    # 2. 读取合并后的大文本
    print(f"📂 读取合并大文本: {COMBINED_TEXT_PATH}...")
    with open(COMBINED_TEXT_PATH, "r", encoding="utf-8") as f:
        full_raw_text = f.read()

    # 3. 🌟 按照 <|endoftext|> 拆解为每本独立的小说/文档
    books = full_raw_text.split("<|endoftext|>")
    # 过滤掉首尾可能的纯空字符串
    books = [b.strip() for b in books if len(b.strip()) > 1000]

    print(f"📚 成功识别到 {len(books)} 部独立作品，开始执行单书 9:1 分层切分...\n")

    all_train_tokens = []
    all_valid_tokens = []

    # 获取 <|endoftext|> 的 Token ID (通常是 0)
    eos_token_id = tokenizer.encode("<|endoftext|>")[0]

    for idx, book_text in enumerate(books, 1):
        first_line = book_text.splitlines()[0][:25].strip()
        print(f" └─ [{idx:2d}/{len(books)}] 正在分词: 《{first_line}》...")
        
        # 对单本书独立进行 BPE 编码
        book_tokens = tokenizer.encode(book_text)
        n = len(book_tokens)
        
        # 🌟 每本书独立切分 90% 训练，10% 验证
        split_point = int(n * 0.9)
        train_part = book_tokens[:split_point]
        valid_part = book_tokens[split_point:]

        # 在每本书末尾追加一个 EOS 标记
        train_part.append(eos_token_id)
        valid_part.append(eos_token_id)

        all_train_tokens.extend(train_part)
        all_valid_tokens.extend(valid_part)

    print("\n" + "="*50)
    print("📊 分层切分统计结果：")
    print(f" - 训练集总 Tokens: {len(all_train_tokens):,} (占比: {len(all_train_tokens)/(len(all_train_tokens)+len(all_valid_tokens))*100:.1f}%)")
    print(f" - 验证集总 Tokens: {len(all_valid_tokens):,} (占比: {len(all_valid_tokens)/(len(all_train_tokens)+len(all_valid_tokens))*100:.1f}%)")
    print("="*50)

    # 4. 导出为防溢出的 int32 二进制文件
    print("\n💾 正在将数据写入磁盘 (np.int32 格式)...")
    train_arr = np.array(all_train_tokens, dtype=np.int32)
    valid_arr = np.array(all_valid_tokens, dtype=np.int32)

    train_arr.tofile(TRAIN_BIN_PATH)
    valid_arr.tofile(VALID_BIN_PATH)

    print(f"✅ 训练集已落盘: {TRAIN_BIN_PATH} ({os.path.getsize(TRAIN_BIN_PATH)/(1024*1024):.2f} MB)")
    print(f"✅ 验证集已落盘: {VALID_BIN_PATH} ({os.path.getsize(VALID_BIN_PATH)/(1024*1024):.2f} MB)")
    print("\n🎉 数据集分层构建圆满成功！")

if __name__ == "__main__":
    main()

import os
import urllib.request
import urllib.parse

# 1. 声明数据存放目录
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# 2. 🌟 收集 GitHub 精校版金庸武侠小说 raw 文本链接 (采用标准的 URL 编码防乱码) [source: 21, 22]
GITHUB_BASE_URL = "https://raw.githubusercontent.com/agnJason/word2vec/master/%E5%85%A8%E9%9B%86/"

NOVELS = [
    "金庸-天龙八部txt精校版.txt",
    "金庸-笑傲江湖txt精校版.txt",
    "金庸-倚天屠龙记txt精校版.txt",
    "金庸-射雕英雄传txt精校版.txt",
    "金庸-神雕侠侣txt精校版.txt",
    "金庸-鹿鼎记txt精校版.txt",
    "金庸-雪山飞狐txt精校版.txt",
    "金庸-飞狐外传txt精校版.txt",
    "金庸-连城诀txt精校版.txt",
    "金庸-侠客行txt精校版.txt",
    "金庸-越女剑txt精校版.txt"
]

MERGED_FILE_PATH = os.path.join(DATA_DIR, "jinyong.txt")

def read_text_with_fallback(file_path: str) -> str:
    """自适应编码读取器"""
    for enc in ["utf-8", "gb18030", "gbk"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(file_path, "r", encoding="gb18030", errors="ignore") as f:
        return f.read()

def main():
    print("⚔️ 开始构建金庸武侠小说预训练语料库...")
    
    # 临时存放下载的小说文本文件列表
    downloaded_files = []

    for novel_name in NOVELS:
        # 对中文文件名进行 URL 编码
        encoded_name = urllib.parse.quote(novel_name)
        download_url = GITHUB_BASE_URL + encoded_name
        local_path = os.path.join(DATA_DIR, novel_name)
        
        print(f"📥 正在从 GitHub 极速抓取 《{novel_name.split('txt')[0]}》...")
        try:
            # 下载原始文本
            urllib.request.urlretrieve(download_url, local_path)
            downloaded_files.append(local_path)
        except Exception as e:
            print(f"⚠️ 下载《{novel_name}》失败，跳过。错误信息: {e}")

    # 3. 🌟 核心：多文档拼接 (Document Packing)
    # 我们用标准的终止符 "<|endoftext|>" 来首尾拼接各本小说，让模型学会场景切换
    print("\n📦 正在合并小说并进行 Document Packing 预处理...")
    
    total_chars = 0
    with open(MERGED_FILE_PATH, "w", encoding="utf-8") as outfile:
        # 首部注入一个 BOS 标记
        outfile.write("<|endoftext|>\n")
        
        for file_path in downloaded_files:
            try:
                # 🌟 使用多编码自动回退读取
                content = read_text_with_fallback(file_path)
                total_chars += len(content)
                    
                # 写入一部书的内容
                outfile.write(content)
                # 🌟 书的尾部强行注入 "<|endoftext|>" 终止符
                outfile.write("\n<|endoftext|>\n")
                    
                # 写入后删除单本的临时文件，保持目录整洁
                os.remove(file_path)
            except Exception as e:
                print(f"⚠️ 合并 {file_path} 失败: {e}")

    print(f"\n👑 金庸全集语料库合并构建完成！")
    print(f" - 输出路径: {MERGED_FILE_PATH}")
    print(f" - 总字数 (字符数): {total_chars:,} 汉字")

if __name__ == "__main__":
    main()

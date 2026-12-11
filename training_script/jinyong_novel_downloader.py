import os
import glob
import shutil
import subprocess

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

MERGED_OUT_PATH = os.path.join(DATA_DIR, "wuxia_classics_combined.txt")
TMP_DIR = os.path.join(DATA_DIR, "tmp_repos")
os.makedirs(TMP_DIR, exist_ok=True)

# 🌟 精选开源小说仓库（包含金庸全集与古典四大名著）
REPOS = [
    {
        "name": "金庸全集精校库",
        "url": "https://github.com/agnJason/word2vec.git",
        "target_dir": os.path.join(TMP_DIR, "jinyong_repo"),
        "sub_dir": "全集"  # 金庸所有小说集中在此目录下
    },
    {
        "name": "古典四大名著库",
        "url": "https://github.com/tennessine/corpus.git",
        "target_dir": os.path.join(TMP_DIR, "mingzhu_repo"),
        "sub_dir": ""      # 名著 txt 平铺在根目录下
    }
]


def read_text_with_fallback(file_path: str) -> str:
    """自动兼容 UTF-8、GB18030、GBK 等编码，彻底杜绝解码崩溃"""
    for enc in ["utf-8", "gb18030", "gbk"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(file_path, "r", encoding="gb18030", errors="ignore") as f:
        return f.read()


def main():
    print("🦁 启动「大一统武侠与古典英雄宇宙」语料库构建工程 (Git Clone 极速模式)...\n")

    # 1. 🌟 利用浅克隆直接拉取完整仓库
    for repo in REPOS:
        target = repo["target_dir"]
        if not os.path.exists(target):
            print(f"📥 正在快速克隆 {repo['name']}...")
            cmd = ["git", "clone", "--depth", "1", repo["url"], target]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0:
                print(f" └─ ✅ {repo['name']} 获取成功！")
            else:
                print(f" └─ ⚠️ 克隆失败: {res.stderr.decode('utf-8')}")
        else:
            print(f"✅ {repo['name']} 已存在于本地缓存。")

    # 2. 🌟 收集所有小说 txt 文件路径
    collected_txt_files = []
    
    # 2.1 收集金庸全集
    jinyong_dir = os.path.join(TMP_DIR, "jinyong_repo", "全集")
    if os.path.exists(jinyong_dir):
        collected_txt_files.extend(glob.glob(os.path.join(jinyong_dir, "*.txt")))

    # 2.2 收集四大名著
    mingzhu_dir = os.path.join(TMP_DIR, "mingzhu_repo")
    if os.path.exists(mingzhu_dir):
        for mz in ["水浒传.txt", "三国演义.txt", "西游记.txt", "红楼梦.txt"]:
            f = os.path.join(mingzhu_dir, mz)
            if os.path.exists(f):
                collected_txt_files.append(f)

    # 3. 🌟 执行 Document Packing 物理合并
    print(f"\n📦 扫描到 {len(collected_txt_files)} 本小说，开始使用 <|endoftext|> 进行标准封箱合并...")
    total_chars = 0

    with open(MERGED_OUT_PATH, "w", encoding="utf-8") as outfile:
        outfile.write("<|endoftext|>\n")
        
        for fpath in sorted(collected_txt_files):
            try:
                content = read_text_with_fallback(fpath)
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                cleaned = "\n".join(lines)
                
                outfile.write(cleaned)
                outfile.write("\n<|endoftext|>\n")
                
                total_chars += len(cleaned)
                print(f" └─ 成功拼入: {os.path.basename(fpath)} ({len(cleaned):,} 字)")
            except Exception as e:
                print(f"⚠️ 合并 {fpath} 异常: {e}")

    # 4. 清理克隆的临时大文件夹，保持磁盘整洁
    print("\n🧹 正在清理中间缓存文件...")
    shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("\n" + "="*50)
    print(f"👑 「武侠古典语料宇宙」构建圆满完成！")
    print(f" ─ 最终产出: {MERGED_OUT_PATH}")
    print(f" ─ 物理大小: {os.path.getsize(MERGED_OUT_PATH) / (1024*1024):.2f} MB")
    print(f" ─ 最终总字数: {total_chars:,} 汉字 (约合 1100 万 ~ 1200 万 Tokens！)")
    print("="*50)


if __name__ == "__main__":
    main()

import os
import re
import time
import urllib.request
from bs4 import BeautifulSoup

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

CIJIAN_LOCAL_PATH = os.path.join(DATA_DIR, "此间的少年.txt")
MERGED_ALL_PATH = os.path.join(DATA_DIR, "wuxia_classics_combined.txt")

# 努努书坊《此间的少年》静态章节目录主页
BASE_URL = "https://www.kanunu8.com/book/4486/"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def fetch_html(url: str) -> str:
    """抓取页面并自动解码 GBK/UTF-8"""
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=10) as resp:
        content = resp.read()
        for enc in ["gbk", "gb18030", "utf-8"]:
            try:
                return content.decode(enc)
            except UnicodeDecodeError:
                continue
        return content.decode("gb18030", errors="ignore")

def main():
    print("🎓 启动《此间的少年》（江南著）自动化抓取与文本净化工程...\n")
    
    # 1. 解析目录页，提取所有章节链接
    try:
        index_html = fetch_html(BASE_URL)
    except Exception as e:
        print(f"❌ 目录访问失败: {e}")
        return

    # 匹配正文章节 html 路径 (如 57912.html)
    chapter_links = re.findall(r'href="(57\d+\.html)"', index_html)
    # 去重并按原书逻辑顺序排序
    seen = set()
    ordered_links = []
    for link in chapter_links:
        if link not in seen:
            seen.add(link)
            ordered_links.append(link)

    print(f"📖 成功解析到全书共 {len(ordered_links)} 个正文章节，开始逐章拉取...")

    all_chapters_text = []

    for idx, link in enumerate(ordered_links, 1):
        chap_url = BASE_URL + link
        try:
            chap_html = fetch_html(chap_url)
            soup = BeautifulSoup(chap_html, "html.parser")
            
            # 提取正文区域 (努努书坊正文通常在 <td> 且带有具体段落文字)
            # 提取所有 <p> 标签或纯文本
            tds = soup.find_all("td")
            content_td = None
            for td in tds:
                # 寻找篇幅最长的 td 单元格，即为小说正文
                if len(td.text) > 400:
                    content_td = td
                    break

            if content_td:
                # 清洗多余脚本与网页杂质
                raw_text = content_td.text
                lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
                
                # 过滤版权信息与导航字符
                cleaned_lines = [
                    l for l in lines 
                    if not any(k in l for k in ["努努书坊", "上一页", "下一页", "回目录", "line", "kanunu8"])
                ]
                chap_clean = "\n".join(cleaned_lines)
                all_chapters_text.append(chap_clean)
                print(f" └─ [{idx:2d}/{len(ordered_links)}] 成功获取章节: {chap_clean.splitlines()[0][:20]}... ({len(chap_clean)} 字)")
            
            time.sleep(0.1)  # 礼貌性延时
        except Exception as e:
            print(f"⚠️ 章节 {link} 抓取异常: {e}")

    # 2. 导出《此间的少年》本地纯文本
    full_novel_text = "\n\n".join(all_chapters_text)
    with open(CIJIAN_LOCAL_PATH, "w", encoding="utf-8") as f:
        f.write(full_novel_text)
    
    print(f"\n✅ 《此间的少年》本地保存成功: {CIJIAN_LOCAL_PATH} (共 {len(full_novel_text):,} 字)")

    # 3. 🌟 将其注入「大一统武侠古典宇宙」总文本 (Document Packing)
    if os.path.exists(MERGED_ALL_PATH):
        print("\n📦 正在将《此间的少年》注入你的大一统武侠预训练总库...")
        with open(MERGED_ALL_PATH, "a", encoding="utf-8") as outfile:
            # 独立封箱隔离，防止跨篇章语义污染
            outfile.write(full_novel_text)
            outfile.write("\n<|endoftext|>\n")
        print(f"🎉 成功追加合并至: {MERGED_ALL_PATH}！")
    else:
        print(f"⚠️ 未检测到 {MERGED_ALL_PATH}，已保留单本在 data/ 目录下。")

if __name__ == "__main__":
    main()

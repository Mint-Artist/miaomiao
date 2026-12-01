# %% [markdown]
# # 导出抽样页面的全部 url（Jupyter 版）
#
# 从 sample_offline_jupyter.py / sample_real_jupyter.py 导出的抽样文件里取出所有 url，用来去线上索引批量取数据做 diff。
# 在同一个 notebook 里跑完抽样后直接运行即可（自动沿用 SAMPLE_OUT）；单独运行时改下面的 SAMPLE_FILE。
#
# 输出（与抽样文件同目录）：
#   sample_urls.txt  每行一个 url，去重、保持原顺序 —— 拿去线上索引批量取
#   sample_urls.tsv  表头 id / source / url，每页一行，与抽样文件逐页对应 —— 取回结果后按 url 关联回 expected 做 diff
#
# 注意：url 是原始数据里的原样字符串，未归一化；若线上索引按归一化 url 存（去协议、www、末尾斜杠），
#       两边先用 recall_pipeline_v2.py 的 norm_url 处理再对。
#       输出含真实网页 url，只在内网使用，不要提交到公开仓库。

# %% 1. 运行：导出 url
import gzip
import json
import os

SAMPLE_FILE = SAMPLE_OUT if "SAMPLE_OUT" in globals() else "/path/to/golden_offline.jsonl.gz"  # 抽样导出的文件
URL_OUT_DIR = os.path.dirname(os.path.abspath(SAMPLE_FILE))                                     # 输出目录

rows, seen, n_empty = [], set(), 0
opener = gzip.open if SAMPLE_FILE.endswith(".gz") else open
with opener(SAMPLE_FILE, "rt", encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        if p.get("type") != "page":
            continue
        u = (p.get("url") or "").strip()
        if not u:
            n_empty += 1
            continue
        rows.append((p["id"], p.get("source", ""), u))

with open(os.path.join(URL_OUT_DIR, "sample_urls.txt"), "w", encoding="utf-8") as fu, \
     open(os.path.join(URL_OUT_DIR, "sample_urls.tsv"), "w", encoding="utf-8") as ft:
    ft.write("id\tsource\turl\n")
    for pid, src, u in rows:
        ft.write(f"{pid}\t{src}\t{u}\n")
        if u not in seen:          # txt 去重，保持原顺序
            seen.add(u)
            fu.write(u + "\n")

print(f"页面 {len(rows)} 个，去重后 url {len(seen)} 个，没有 url 的页 {n_empty} 个")
print("→", os.path.join(URL_OUT_DIR, "sample_urls.txt"), "（每行一个 url，去重）")
print("→", os.path.join(URL_OUT_DIR, "sample_urls.tsv"), "（id、批次前缀、url，与抽样文件逐页对应）")

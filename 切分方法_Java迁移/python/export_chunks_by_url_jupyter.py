# %% [markdown]
# # 按 url 列表取离线评测落盘的切分结果（Jupyter 版）
#
# 输入：一个 url 文件（jsonl，每行一个对象，url 在 URL_FIELD 字段；也可以是每行一个 url 的纯文本）。
# 做法：不重新切分。在 CU_OUT_ROOT/方法/chunks/*.urls.txt 里找到每个 url 所在的分片和行号，按 lineidx 直接读出那一行的块；
#       需要原始数据时，只扫描命中的那几个原始分片，按与 v2 align_drop 相同的对齐方式取出对应记录。
# url 按 norm_url 归一化后匹配（忽略协议、www.、末尾斜杠）；同一 url 出现在多个分片时取第一个（与 chunk_compare_export.export_urls 一致）。
#
# 用法：独立运行，不依赖 recall_pipeline_v2 或其他 notebook。在第 1 段填好路径，依次运行第 1–3 段。
#       只需要标准库 + numpy（有 lineidx.npy 时用）。变量、函数都带 CU_ / cu_ 前缀，和其他 notebook 放在一起也不会冲突。
#
# 输出（与 make_golden / sample_offline_jupyter 相同的格式，可以直接给 Java 的 GoldenRunner / mvn test 用）：
#   第 1 行 meta；之后每个找到的 url 一行（顺序与输入一致）：
#   {"type": "page", "id": "分片名:行号", "url": 输入的 url, "matched_url": 库里的 url, "part", "line", "n_occurrences",
#    "content", "markdown", "html", "extra",            ← 原始数据（CU_WITH_RAW=False 时没有）
#    "expected": {方法: [块, ...]}}
#   没找到的 url 写到 <输出文件名>.missing.txt。
# 注意：输出里是真实网页数据，只在内网使用，不要提交到公开仓库。

# %% 1. 配置（按需修改）
# —— 路径（必须填）——
# 离线评测的输出根目录（即 recall_pipeline_v2 里的 OUT_ROOT），下面有 方法名/chunks/part-xxxxx.{jsonl,urls.txt,lineidx.npy,done}
CU_OUT_ROOT = "/path/to/output/chunk_eval"

# 原始数据分片：前缀必须与当初切分时一致（决定 chunks 下的分片名，如 inj-part-00000）。
# 只取块、不取原始数据（CU_WITH_RAW = False）时可以不填。
CU_DATA_SOURCES = [
    {"name": "随机网页库",                 "glob": "/path/to/random/part-*",              "prefix": ""},
    {"name": "自己引擎的精排与向量召回网页", "glob": "/path/to/inj/part-*",                 "prefix": "inj-"},
    {"name": "谷歌精排网页",               "glob": "/path/to/google_pages_parts/part-*", "prefix": "ggl-"},
]

URL_FILE = "/path/to/your_urls.jsonl"          # 输入的 url 文件（jsonl；或每行一个 url 的纯文本）
CU_OUT = "/path/to/chunks_by_url.jsonl.gz"     # 输出文件（.gz 结尾则压缩）

# —— 选项 ——
URL_FIELD = "url"                              # jsonl 里 url 所在的字段名
CU_METHODS = ["md_struct_secmerge_t512", "html_struct_secmerge_t512"]   # CU_OUT_ROOT 下的方法目录名；想多取可加 "content_br"、"html_container"
CU_WITH_RAW = True                             # 是否同时取原始数据（markdown、html、content 等）；False 只取块，快很多
CU_PROC = 16                                   # 扫描原始分片的进程数

import glob
import os
print("离线结果：", CU_OUT_ROOT, "（存在）" if os.path.isdir(CU_OUT_ROOT) else "（目录不存在！）")
for _m in CU_METHODS:
    print(f"  {_m:32s}", "有" if os.path.isdir(os.path.join(CU_OUT_ROOT, _m, "chunks")) else "没有这个目录！")
if CU_WITH_RAW:
    for _s in CU_DATA_SOURCES:
        print(f"  原始数据 {_s['name']}（前缀 {_s['prefix']!r}）：{len(glob.glob(_s['glob']))} 个文件")
print("输入：", URL_FILE, "（存在）" if os.path.exists(URL_FILE) else "（文件不存在！）")
print("输出：", CU_OUT)

# %% 2. 定义
import glob
import gzip
import json
import multiprocessing as mp
import time
from urllib.parse import urlsplit


def cu_norm_url(u: str) -> str:
    """与 v2 的 norm_url 相同：去协议、www、末尾斜杠。"""
    try:
        s = urlsplit(u.strip())
        host = (s.netloc or "").lower()
        host = host[4:] if host.startswith("www.") else host
        return host + (s.path.rstrip("/") or "/") + ("?" + s.query if s.query else "")
    except Exception:
        return u.strip().lower()


def cu_read_urls(path, field=URL_FIELD):
    """读输入 url：jsonl 取 field 字段；不是 json 的行当作 url 本身。空行、# 开头的行忽略。"""
    out = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("{"):
                u = (json.loads(line).get(field) or "").strip()
            else:
                u = line
            if u:
                out.append(u)
    return out


def cu_part_name(path, prefix):
    base = os.path.basename(path)
    for ext in (".gz", ".jsonl", ".json"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    return prefix + base


def cu_iter_records(path):
    """与 v2 的 iter_records 相同。"""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict):
                yield d


def cu_locate(method, want):
    """在某方法的全部 urls.txt 里找 want（归一化 url 集合）：{归一化 url: [(分片名, 行号, 库里的 url), ...]}（按分片名排序）。"""
    cdir = os.path.join(CU_OUT_ROOT, method, "chunks")
    hits = {}
    for f in sorted(glob.glob(os.path.join(cdir, "*.urls.txt"))):
        name = os.path.basename(f)[: -len(".urls.txt")]
        if not os.path.exists(os.path.join(cdir, name + ".done")):
            continue
        with open(f, encoding="utf-8") as fu:
            for p, u in enumerate(fu):
                u = u.rstrip("\n")
                nu = cu_norm_url(u)
                if nu in want:
                    hits.setdefault(nu, []).append((name, p, u))
    return hits


def cu_read_lines(method, name, line_nos):
    """读某方法某分片 chunks jsonl 的指定行：{行号: {"url", "chunks"}}。"""
    base = os.path.join(CU_OUT_ROOT, method, "chunks", name)
    out = {}
    with open(base + ".jsonl", "rb") as f:
        if os.path.exists(base + ".lineidx.npy"):
            import numpy as np
            lineidx = np.load(base + ".lineidx.npy")
            for p in sorted(line_nos):
                f.seek(int(lineidx[p]))
                out[p] = json.loads(f.readline())
        else:
            need = set(line_nos)
            for p, line in enumerate(f):
                if p in need:
                    out[p] = json.loads(line)
    return out


def cu_raw_from_part(item):
    """扫描一个原始分片，按 urls.txt 对齐（与 v2 align_drop 相同的贪心规则），取出指定行号对应的原始记录：{行号: 记录}。"""
    raw_path, urls_txt, need = item
    with open(urls_txt, encoding="utf-8") as fu:
        want = fu.read().split("\n")
    want = want[:-1] if want and want[-1] == "" else want
    out, p = {}, 0
    for rec in cu_iter_records(raw_path):
        if p >= len(want):
            break
        url = (rec.get("url") or "").replace("\n", " ")
        if url == want[p]:
            if p in need:
                out[p] = rec
                if len(out) == len(need):
                    break
            p += 1
    return raw_path, out


def cu_run(url_file=None, methods=None, with_raw=None, out_path=None, n_proc=None):
    url_file, out_path = url_file or URL_FILE, out_path or CU_OUT
    methods = methods or CU_METHODS
    with_raw = CU_WITH_RAW if with_raw is None else with_raw
    n_proc = n_proc or CU_PROC
    t0 = time.time()
    for m in methods:
        if not os.path.isdir(os.path.join(CU_OUT_ROOT, m, "chunks")):
            raise ValueError(f"{CU_OUT_ROOT}/{m}/chunks 不存在")

    urls = cu_read_urls(url_file)
    want = {cu_norm_url(u) for u in urls}
    print(f"输入 url {len(urls)} 个（归一化后不重复 {len(want)} 个）", flush=True)

    # 1) 每个方法各自定位（各方法的文档集合本应相同，分别定位更稳妥）
    loc = {}
    for m in methods:
        loc[m] = cu_locate(m, want)
        print(f"  {m}：找到 {len(loc[m])} 个（{time.time() - t0:.0f}s）", flush=True)
    found = [nu for nu in want if all(nu in loc[m] for m in methods)]
    found_set = set(found)

    # 2) 读块：按分片分组，每个分片只打开一次
    chunks = {m: {} for m in methods}  # {方法: {归一化 url: chunks}}
    for m in methods:
        by_part = {}
        for nu in found:
            name, p, _ = loc[m][nu][0]
            by_part.setdefault(name, []).append((p, nu))
        for name, items in by_part.items():
            lines = cu_read_lines(m, name, [p for p, _ in items])
            for p, nu in items:
                chunks[m][nu] = lines[p].get("chunks") or []
    ref = methods[0]
    print(f"块已读出（{time.time() - t0:.0f}s）", flush=True)

    # 3) 原始数据：只扫命中的原始分片
    raw = {}
    if with_raw:
        name2path = {}
        for s in CU_DATA_SOURCES:
            for path in sorted(p for p in glob.glob(s["glob"]) if not p.endswith((".crc", "_SUCCESS")) and os.path.isfile(p)):
                name2path[cu_part_name(path, s["prefix"])] = path
        need = {}
        for nu in found:
            name, p, _ = loc[ref][nu][0]
            need.setdefault(name, {})[p] = nu
        items, no_raw = [], []
        for name, mp_ in need.items():
            if name in name2path:
                items.append((name2path[name], os.path.join(CU_OUT_ROOT, ref, "chunks", name + ".urls.txt"), set(mp_)))
            else:
                no_raw.append(name)
        if no_raw:
            print(f"警告：{len(no_raw)} 个分片在 CU_DATA_SOURCES 里找不到原始文件（前缀或路径不一致？），例如 {no_raw[:3]}")
        print(f"扫描 {len(items)} 个原始分片取原始数据 …", flush=True)
        path2name = {v: k for k, v in name2path.items()}
        with mp.get_context("fork").Pool(min(n_proc, max(1, len(items)))) as pool:
            for k, (raw_path, got) in enumerate(pool.imap_unordered(cu_raw_from_part, items), 1):
                name = path2name[raw_path]
                for p, rec in got.items():
                    raw[need[name][p]] = rec
                if k % 10 == 0 or k == len(items):
                    print(f"  {k}/{len(items)} 个分片（{time.time() - t0:.0f}s）", flush=True)

    # 4) 写出：顺序与输入一致；同一个 url 重复输入只写一次
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    opener = gzip.open if out_path.endswith(".gz") else open
    missing, written, done = [], 0, set()
    with opener(out_path, "wt", encoding="utf-8") as fout:
        meta = {"type": "meta", "kind": "chunks_by_url", "methods": methods, "with_raw": with_raw,
                "n_input": len(urls), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        fout.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for u in urls:
            nu = cu_norm_url(u)
            if nu not in found_set:
                missing.append(u)
                continue
            if nu in done:
                continue
            done.add(nu)
            name, p, lib_url = loc[ref][nu][0]
            page = {"type": "page", "id": f"{name}:{p}", "url": u, "matched_url": lib_url, "part": name, "line": p,
                    "n_occurrences": len(loc[ref][nu])}
            if with_raw:
                rec = raw.get(nu)
                if rec is None:
                    page["raw_missing"] = True
                else:
                    page.update({"content": rec.get("content"), "markdown": rec.get("markdown"), "html": rec.get("html")})
                    extra = {k: v for k, v in rec.items() if k not in ("url", "content", "markdown", "html")}
                    if extra:
                        page["extra"] = extra
            page["expected"] = {m: chunks[m][nu] for m in methods}
            fout.write(json.dumps(page, ensure_ascii=False) + "\n")
            written += 1
    miss_path = out_path[:-3] if out_path.endswith(".gz") else out_path
    miss_path = (miss_path[:-6] if miss_path.endswith(".jsonl") else miss_path) + ".missing.txt"
    with open(miss_path, "w", encoding="utf-8") as fm:
        fm.write("".join(u + "\n" for u in missing))

    n_raw_missing = sum(1 for nu in done if with_raw and nu not in raw)
    n_multi = sum(1 for nu in done if len(loc[ref][nu]) > 1)
    print(f"\n写入 {written} 个网页 → {out_path}（{os.path.getsize(out_path) / 2**20:.1f} MB，{time.time() - t0:.0f}s）")
    print(f"没找到 {len(missing)} 个 url → {miss_path}" + (f"，例如 {missing[:3]}" if missing else ""))
    if n_multi:
        print(f"{n_multi} 个 url 在库里出现多次，取的是第一个分片里的（n_occurrences 字段记了次数）")
    if with_raw and n_raw_missing:
        print(f"警告：{n_raw_missing} 个网页没取到原始数据（raw_missing=true）")
    for m in methods:
        cs = [chunks[m][nu] for nu in done]
        n_c = sum(len(c) for c in cs)
        print(f"  {m:32s} 块/页 {n_c / max(len(cs), 1):6.2f}  平均块长 {sum(len(x) for c in cs for x in c) / max(n_c, 1):7.1f}"
              f"  无块页 {sum(1 for c in cs if not c)}")
    return {"written": written, "missing": missing}


# %% 3. 运行
CU_SUMMARY = cu_run()

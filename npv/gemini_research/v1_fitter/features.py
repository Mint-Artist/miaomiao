#!/usr/bin/env python3
"""现网全量特征抽取与体检模块（含 35 位 pc 字典、ugcq 离散编码、Mundlak 站点分解与 URL 形态）。"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit

import numpy as np

# 完整 pcLong 位图字典（35 种已知页面类型 + 现网 Java 用到但字典未列的 bit 18）
PC_DICT: Dict[int, Tuple[str, str]] = {
    1: ("VIDEO_LIST_PAGE", "视频列表页"),
    2: ("MUSIC_LIST_PAGE", "音乐列表页"),
    10: ("INDEX_PAGE", "索引页"),
    11: ("NEWS_PAGE", "新闻页"),
    12: ("QUALITY_VIDEO_PAGE", "优质视频"),
    13: ("FORUM_PAGE", "论坛页"),
    14: ("QUESTION_ANSWER_PAGE", "问答页"),
    15: ("DOWNLOAD_PAGE", "下载页"),
    16: ("PRODUCT_PAGE", "商品页"),
    17: ("ARTICLE_PAGE", "文章页"),
    18: ("LEGACY_BIT_18_UNKNOWN", "历史未知位(老Java×0.9)"),
    19: ("IMAGE_PAGE", "图片页"),
    20: ("HOME_PAGE", "首页"),
    21: ("HOME_CHANNEL_TYPE", "首页级别"),
    22: ("TRANSLATE_PAGE", "翻译页"),
    23: ("ENCYCLOPEDIA_PAGE", "百科页"),
    24: ("IMG_LIST_PAGE", "list图片页"),
    25: ("AMP_PAGE", "amp页"),
    26: ("VIDEO_UPER_PAGE", "youtube网站up主页面"),
    27: ("PWA_PAGE", "pwa支持manifest页面"),
    28: ("DOCUMENT_PAGE", "文档类型"),
    29: ("AUDIO_PAGE", "音乐详情/播放页"),
    30: ("APPLICATION_PAGE", "手机端app"),
    31: ("SOFTWARE_PAGE", "pc端software"),
    32: ("BOOK_DETAIL_PAGE", "小说详情页"),
    33: ("BOOK_ARTICLE_PAGE", "小说内容页"),
    34: ("AUDIO_ALBUM_PAGE", "音乐专辑页"),
    35: ("MOVIE_DETAIL_PAGE", "影视详情页"),
    36: ("APP_DOWNLOAD_PAGE", "app下载页"),
    37: ("SHOPPING_LIST_PAGE", "商品列表页"),
    38: ("USER_PAGE", "用户页"),
    39: ("MODE_RATE_TYPE_PAGE", "内容审核特殊处理页面"),
    40: ("POI_PAGE", "包含地理信息页面"),
    41: ("OTHER_FILTER_PAGE", "其他gpt过滤页面"),
    42: ("QUIZ_NO_ANSWER_PAGE", "搜题付费查看页面"),
    43: ("SHADOW_INDEX_PAGE", "用于降权的索引页"),
}

# 现网 Java adjustScorePc 使用的 14 个位
LEGACY_PC_BITS = (20, 10, 19, 13, 18, 16, 33, 24, 38, 22, 11, 26, 29, 32)

# 按业务语义聚合的 pc 家族（全部拆开并保留家族汇总，防止长尾位稀疏）
PC_GROUPS: Dict[str, Tuple[int, ...]] = {
    "pc_grp_positive": (17, 23, 28, 12),          # 文章 / 百科 / 文档 / 优质视频
    "pc_grp_list_index": (10, 43, 37, 24, 1, 2),  # 索引 / 降权索引 / 商品列表 / 图片列表 / 音视频列表
    "pc_grp_low_util": (38, 26, 15, 36, 42, 22, 16, 19, 30, 31),  # 用户 / 下载 / 搜题付费 / 翻译 / 商品 / 图片 / 应用
    "pc_grp_risk_filter": (39, 41),               # 内容审核特殊页 / GPT 过滤页
    "pc_grp_ugc_comm": (13, 14),                  # 论坛 / 问答
    "pc_grp_entertainment": (29, 32, 33, 34, 35), # 音乐 / 小说 / 影视
    "pc_grp_home": (20, 21),                      # 首页 / 首页级别
}

# 常见自媒体 / UGC / 社区子域前缀（零成本 URL 信号）
UGC_SUBDOMAIN_PREFIXES = (
    "caifuhao.", "baijiahao.", "mp.", "blog.", "bbs.", "tieba.",
    "zhidao.", "wenwen.", "club.", "forum.", "home.", "i.", "u.",
    "space.", "my.", "user.", "me.", "ask.", "wenda.", "dy.",
)

LIST_PATH_RE = re.compile(
    r"/(list|tag|tags|search|page|index|category|cat|channel|catalog|product|products|shop|item_list|topic)(/|$|\.|_|-|\?)",
    re.IGNORECASE,
)
USER_PATH_RE = re.compile(r"/(u|user|users|member|space|author|people|profile|uid)(/|$)", re.IGNORECASE)


def _to_float(val: Any, default: float = float("nan")) -> float:
    if val is None or val == "" or val == "null" or val == "None":
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (ValueError, TypeError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or val == "" or val == "null" or val == "None":
        return default
    try:
        if isinstance(val, dict):
            val = val.get("level", default)
        elif isinstance(val, str) and val.strip().startswith("{"):
            val = json.loads(val).get("level", default)
        return int(float(val))
    except (ValueError, TypeError, json.JSONDecodeError):
        return default


def _pick(rec: Dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for k in keys:
        if k in rec and rec[k] not in (None, ""):
            return rec[k]
    return default


def extract_host(url: str, fallback: str = "") -> str:
    if fallback:
        return fallback.strip().lower()
    try:
        return urlsplit(url).netloc.strip().lower()
    except Exception:
        return ""


def load_pages_snapshot(path: str) -> List[Dict[str, Any]]:
    """读取页面特征快照，自动兼容 JSONL 与带表头 TSV。"""
    records: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        first = ""
        for line in f:
            if line.strip():
                first = line
                break
        f.seek(0)
        if first.lstrip().startswith("{"):
            for line in f:
                s = line.strip()
                if not s:
                    continue
                records.append(json.loads(s))
        else:
            reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in reader:
                records.append(dict(row))
    return records


def compute_legacy_spr_sr(sr: float, spr: float, spr_max: float) -> float:
    """复刻原 Java 的 getSrSprScore（用于 V1-a 保结构调权与基线对照）。"""
    if math.isnan(sr) or sr < 0:
        return 0.25
    sr_norm = sr / 100.0
    spr_val = 0.0 if (math.isnan(spr) or spr < 0) else spr
    spr_norm = spr_val / max(spr_max, 1e-9)
    # 与原 Java 对齐：若输入 spr 已归一化到 [0,1] 则 spr_max 近似 1
    th1, th2 = 0.36, 0.20
    if spr_norm > th1:
        spr_norm = (spr_norm - th1) * (0.1 / (1.0 - th1)) + 0.9
    elif spr_norm > th2:
        spr_norm = (spr_norm - th2) * (0.7 / (th1 - th2)) + 0.2
    if spr_norm == 0.0:
        spr_norm = 0.1
    return (sr_norm + 0.25 * spr_norm) / 1.1


def extract_url_features(url: str, host: str) -> Dict[str, float]:
    try:
        sp = urlsplit(url)
        path = sp.path or ""
        query = sp.query or ""
    except Exception:
        path, query = "", ""
    h = host.lower()
    segs = [s for s in path.split("/") if s]
    is_root = 1.0 if (len(segs) == 0 or (len(segs) == 1 and segs[0].lower() in ("index.html", "index.htm", "index.shtml", "default.aspx"))) else 0.0
    return {
        "url_is_root": is_root,
        "url_path_depth": float(min(len(segs), 8)),
        "url_has_query": 1.0 if len(query) > 0 else 0.0,
        "url_is_user_path": 1.0 if USER_PATH_RE.search(path) else 0.0,
        "url_is_list_path": 1.0 if LIST_PATH_RE.search(path) else 0.0,
        "url_is_news_path": 1.0 if "news" in url.lower() else 0.0,
        "url_is_gov": 1.0 if (h.endswith(".gov.cn") or h.endswith(".gov")) else 0.0,
        "url_is_edu": 1.0 if (h.endswith(".edu.cn") or h.endswith(".edu")) else 0.0,
        "url_is_ugc_sub": 1.0 if any(h.startswith(p) for p in UGC_SUBDOMAIN_PREFIXES) else 0.0,
    }


def build_feature_table(
    records: List[Dict[str, Any]],
    host_stats: Optional[Dict[str, Dict[str, float]]] = None,
    spr_max: Optional[float] = None,
    min_pc_bit_count: int = 30,
    active_pc_bits: Optional[List[int]] = None,
) -> Tuple[Dict[str, np.ndarray], List[str], np.ndarray, Dict[str, Any], Dict[str, Dict[str, float]]]:
    """将原始页面记录转为标准化数值特征字典 + 元数据 + 体检报告。

    注意：为防止信息泄漏，host_stats（Mundlak 站点均值等）应只用训练/全量特征（不含标签）计算；
    若传入已有 host_stats，则直接复用（用于测试集或全量池）。
    """
    n = len(records)
    urls: List[str] = []
    hosts: List[str] = []

    raw_sr = np.full(n, np.nan)
    raw_spr = np.full(n, np.nan)
    raw_dr = np.full(n, np.nan)
    raw_ow = np.full(n, np.nan)
    raw_adc = np.zeros(n, dtype=int)
    raw_pc = np.zeros(n, dtype=np.int64)
    raw_len = np.full(n, np.nan)
    raw_ugcq = np.zeros(n, dtype=int)
    raw_online_npv = np.full(n, np.nan)
    raw_npv_ori = np.full(n, np.nan)

    # 先扫一遍基础字段
    for i, r in enumerate(records):
        u = str(_pick(r, ("url", "page_url", "URL"), "")).strip()
        h = extract_host(u, str(_pick(r, ("host", "site", "domain"), "") or ""))
        urls.append(u)
        hosts.append(h)

        raw_sr[i] = _to_float(_pick(r, ("sr", "siterank", "site_rank")))
        raw_spr[i] = _to_float(_pick(r, ("spr",)))
        raw_dr[i] = _to_float(_pick(r, ("dr",)))
        raw_ow[i] = _to_float(_pick(r, ("ow",)))
        raw_adc[i] = _to_int(_pick(r, ("adc", "adc_level", "adc_new")), 0)
        raw_pc[i] = _to_int(_pick(r, ("pcLong", "pc", "pc_long")), 0)
        ln = _to_float(_pick(r, ("pureTextLen", "pure_text_len", "text_len", "len", "body_len")))
        if math.isnan(ln):
            body = _pick(r, ("body", "body_truncated", "text", "content"), "")
            ln = float(len(body)) if isinstance(body, str) else 0.0
        raw_len[i] = max(0.0, ln)
        raw_ugcq[i] = _to_int(_pick(r, ("ugcq",)), 0)
        raw_online_npv[i] = _to_float(_pick(r, ("online_npv", "npv", "npv_level")))
        raw_npv_ori[i] = _to_float(_pick(r, ("npv_ori", "ori_score", "old_score")))

    hosts_arr = np.array(hosts, dtype=object)
    valid_spr = raw_spr[np.isfinite(raw_spr) & (raw_spr > 0)]
    if spr_max is None:
        spr_max = float(np.max(valid_spr)) if len(valid_spr) else 1.0
        if spr_max <= 0:
            spr_max = 1.0

    # 统计全部 36 个 pc 位命中数
    pc_hit_counts: Dict[int, int] = {}
    pc_bit_arrays: Dict[int, np.ndarray] = {}
    for b in sorted(PC_DICT):
        arr = ((raw_pc >> b) & 1).astype(float)
        pc_bit_arrays[b] = arr
        pc_hit_counts[b] = int(arr.sum())

    if active_pc_bits is None:
        active_pc_bits = [b for b, cnt in sorted(pc_hit_counts.items()) if cnt >= min_pc_bit_count]

    # URL 形态
    url_feats: Dict[str, np.ndarray] = {
        k: np.zeros(n, dtype=float)
        for k in (
            "url_is_root", "url_path_depth", "url_has_query", "url_is_user_path",
            "url_is_list_path", "url_is_news_path", "url_is_gov", "url_is_edu", "url_is_ugc_sub",
        )
    }
    for i, (u, h) in enumerate(zip(urls, hosts)):
        uf = extract_url_features(u, h)
        for k, v in uf.items():
            url_feats[k][i] = v

    # pc 家族特征
    grp_arrays: Dict[str, np.ndarray] = {}
    for gname, bits in PC_GROUPS.items():
        mask = np.zeros(n, dtype=float)
        for b in bits:
            mask = np.maximum(mask, pc_bit_arrays[b])
        grp_arrays[gname] = mask

    # 计算或复用 Mundlak host 聚合特征（无标签，仅基于页面自身基础字段）
    log_len = np.log1p(np.maximum(raw_len, 0.0))
    if host_stats is None:
        host_stats = {}
        by_h: Dict[str, List[int]] = defaultdict(list)
        for i, h in enumerate(hosts):
            by_h[h].append(i)
        global_mean_len = float(np.nanmean(log_len)) if n else 0.0
        global_list_ratio = float(np.mean(grp_arrays["pc_grp_list_index"])) if n else 0.0
        host_stats["__global__"] = {
            "mean_log_len": global_mean_len,
            "list_ratio": global_list_ratio,
        }
        for h, idxs in by_h.items():
            # 经验贝叶斯平滑：小站向全局均值收缩，避免单页站点 delta 恒为 0 且均值过噪
            m = len(idxs)
            shrink = m / (m + 3.0)
            h_len = shrink * float(np.mean(log_len[idxs])) + (1.0 - shrink) * global_mean_len
            h_list = shrink * float(np.mean(grp_arrays["pc_grp_list_index"][idxs])) + (1.0 - shrink) * global_list_ratio
            host_stats[h] = {
                "mean_log_len": h_len,
                "list_ratio": h_list,
                "page_count": float(m),
            }

    gstat = host_stats["__global__"]
    host_mean_log_len = np.array([host_stats.get(h, gstat)["mean_log_len"] for h in hosts], dtype=float)
    host_list_ratio = np.array([host_stats.get(h, gstat)["list_ratio"] for h in hosts], dtype=float)
    page_delta_log_len = log_len - host_mean_log_len

    # 归一化 spr_sr（兼容原公式特征）
    spr_sr = np.array([compute_legacy_spr_sr(raw_sr[i], raw_spr[i], spr_max) for i in range(n)], dtype=float)
    spr_norm = np.where(np.isfinite(raw_spr) & (raw_spr > 0), np.clip(raw_spr / spr_max, 0.0, 1.0), np.nan)

    # 组装总特征表
    T: Dict[str, np.ndarray] = {
        # 站点层
        "sr": raw_sr,
        "spr_norm": spr_norm,
        "spr_sr": spr_sr,
        "dr": raw_dr,
        "ow": raw_ow,
        "adc_ge2": (raw_adc >= 2).astype(float),
        "adc_eq3": (raw_adc == 3).astype(float),
        "url_is_gov": url_feats["url_is_gov"],
        "url_is_edu": url_feats["url_is_edu"],
        "url_is_ugc_sub": url_feats["url_is_ugc_sub"],
        "host_mean_log_len": host_mean_log_len,
        "host_list_ratio": host_list_ratio,
        # 页面层（长度与形态）
        "pure_text_len": raw_len,
        "log_text_len": log_len,
        "page_delta_log_len": page_delta_log_len,
        "is_short_lt150": (raw_len < 150).astype(float),
        "is_short_lt300": (raw_len < 300).astype(float),
        # URL 页面层
        "url_is_root": url_feats["url_is_root"],
        "url_path_depth": url_feats["url_path_depth"],
        "url_has_query": url_feats["url_has_query"],
        "url_is_user_path": url_feats["url_is_user_path"],
        "url_is_list_path": url_feats["url_is_list_path"],
        "url_is_news_path": url_feats["url_is_news_path"],
        # ugcq 离散化（绝不把 -1 当连续值）
        "ugcq_is_neg1": (raw_ugcq == -1).astype(float),
        "ugcq_has_score": ((raw_ugcq >= 1) & (raw_ugcq <= 4)).astype(float),
        "ugcq_level": np.where((raw_ugcq >= 1) & (raw_ugcq <= 4), raw_ugcq.astype(float), 0.0),
        # 线上基线参照列（严禁入模，仅做评估对照）
        "__online_npv__": raw_online_npv,
        "__npv_ori__": raw_npv_ori,
    }

    # 加入 pc 家族特征
    for gname, arr in grp_arrays.items():
        T[gname] = arr

    # 加入命中数达标的独立 pc 位特征
    for b in active_pc_bits:
        T[f"pc_bit_{b}"] = pc_bit_arrays[b]

    # 生成字段体检报告
    ugcq_dist = Counter(int(v) for v in raw_ugcq)
    audit = {
        "n_pages": n,
        "n_hosts": len(set(hosts)),
        "spr_max": spr_max,
        "coverage": {
            "sr": float(np.isfinite(raw_sr).mean()) if n else 0.0,
            "spr": float(np.isfinite(raw_spr).mean()) if n else 0.0,
            "dr": float(np.isfinite(raw_dr).mean()) if n else 0.0,
            "ow": float(np.isfinite(raw_ow).mean()) if n else 0.0,
            "online_npv": float(np.isfinite(raw_online_npv).mean()) if n else 0.0,
            "npv_ori": float(np.isfinite(raw_npv_ori).mean()) if n else 0.0,
            "adc_ge2_rate": float((raw_adc >= 2).mean()) if n else 0.0,
            "pc_nonzero_rate": float((raw_pc != 0).mean()) if n else 0.0,
        },
        "ugcq_distribution": {str(k): int(v) for k, v in sorted(ugcq_dist.items())},
        "pc_bit_counts": {
            f"bit_{b}_{PC_DICT[b][0]}": {
                "bit": b,
                "cn": PC_DICT[b][1],
                "count": pc_hit_counts[b],
                "rate": round(pc_hit_counts[b] / max(n, 1), 5),
                "in_legacy_java": b in LEGACY_PC_BITS,
                "active_in_v1": b in active_pc_bits,
            }
            for b in sorted(PC_DICT)
        },
        "active_pc_bits": active_pc_bits,
        "bit18_count": pc_hit_counts.get(18, 0),
    }

    return T, urls, hosts_arr, audit, host_stats

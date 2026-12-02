#!/usr/bin/env python3
"""Carbon-06 特征抽取、全池站点统计与线上字段边界体检模块。

核心改进（相比 v1_fitter）：
1. 严格区分「线上必有结构化+纯URL特征（online_strict）」与「依赖 title/mdc 的扩展文档规则（doc_rules）」，
   杜绝离线快照有 title、线上 Spark 作业无 title 导致的无法上线风险。
2. 站点统计（host_stats: mean_log_len, list_ratio）优先在全量随机池（pop_sample_100k / 112w 池）上计算，
   消除 20k 快照与全量池之间的分布漂移。
3. 所有连续辅助特征归一化到合理有界区间，配合一阶单调折线基（ramp），消除阶梯跳变与同分扎堆。
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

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

LEGACY_PC_BITS = (20, 10, 19, 13, 18, 16, 33, 24, 38, 22, 11, 26, 29, 32)

PC_GROUPS: Dict[str, Tuple[int, ...]] = {
    "pc_grp_positive": (17, 23, 28, 12),          # 文章 / 百科 / 文档 / 优质视频
    "pc_grp_doc_encyc": (23, 28, 17),             # 文档 / 百科 / 文章（高权威正文形态）
    "pc_grp_list_index": (10, 43, 37, 24, 1, 2),  # 索引 / 降权索引 / 商品列表 / 图片列表 / 音视频列表
    "pc_grp_low_util": (38, 26, 15, 36, 42, 22, 16, 19, 30, 31),
    "pc_grp_risk_filter": (39, 41),
    "pc_grp_ugc_comm": (13, 14),
    "pc_grp_entertainment": (29, 32, 33, 34, 35),
    "pc_grp_home": (20, 21),
}

UGC_SUBDOMAIN_PREFIXES = (
    "caifuhao.", "baijiahao.", "mp.", "blog.", "bbs.", "tieba.",
    "zhidao.", "wenwen.", "club.", "forum.", "home.", "i.", "u.",
    "space.", "my.", "user.", "me.", "ask.", "wenda.", "dy.", "chejiahao.",
)

LIST_PATH_RE = re.compile(
    r"/(list|lists|tag|tags|search|page|index|category|cat|channel|catalog|product|products|shop|item_list|topic|topics)(/|$|\.|_|-|\?)",
    re.IGNORECASE,
)
USER_PATH_RE = re.compile(r"/(u|user|users|member|space|author|people|profile|uid|blogger)(/|$)", re.IGNORECASE)

# 纯 URL 路径即可识别的高价值披露/法规/文档 vs 事务性招投标招聘 vs 日常专题（100% 线上可用，不依赖 title）
DOC_FILE_EXT_RE = re.compile(r"\.(pdf|doc|docx|wps)($|\?|#)", re.IGNORECASE)
DISCLOSURE_PATH_RE = re.compile(
    r"/(zwgk|xxgk|gkml|zhengce|gongbao|zcfg|fagui|fgk|disclosure|listedinfo|announcement|announcements|bulletin|biaozhun|standard|standards|guideline|guidelines)(/|$|_|-|\.)",
    re.IGNORECASE,
)
TRANSACT_PATH_RE = re.compile(
    r"/(zbgg|zfcg|zhaobiao|toubiao|zhongbiao|caigou|cgxx|bid|bids|bidding|tender|tenders|zhaopin|hr|job|jobs|recruit|campus|renshi)(/|$|_|-|\.)",
    re.IGNORECASE,
)
ROUTINE_PATH_RE = re.compile(
    r"/(dangjian|dj|ztzl|zhuanti|huodong|fengcai|studying|dangwu)(/|$|_|-|\.)",
    re.IGNORECASE,
)

# 标题 / MDC / URL 解码文本文件类型规则词表（优先级：transact > routine > formal）
KW_TRANSACT = (
    "招标", "投标", "中标", "采购", "询价", "比选", "磋商", "竞争性谈判",
    "成交公告", "流标", "废标", "候选人公示", "招聘", "诚聘", "值班",
)
KW_ROUTINE = (
    "召开", "举办", "开展", "调研", "座谈", "学习贯彻", "党建", "主题教育",
    "慰问", "走访", "党风廉政", "联欢", "培训班", "宣讲",
)
KW_FORMAL = (
    "办法", "条例", "规定", "细则", "决定", "通知", "通告", "公告", "批复",
    "意见", "标准", "规范", "年度报告", "半年度报告", "季度报告", "招股说明书",
    "审计报告", "统计公报", "白皮书", "诊疗指南", "专家共识", "技术规范",
)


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


def compute_legacy_spr_sr(sr: float, spr: float, spr_max: float, double_div: bool = True) -> float:
    """复刻原 Java 的 getSrSprScore（默认含线上 preProcessSpr + getSrSprScore 双重除 sprMax 的真实行为）。"""
    if math.isnan(sr) or sr < 0:
        return 0.25
    sr_norm = sr / 100.0
    spr_val = 0.0 if (math.isnan(spr) or spr < 0) else spr
    denom = max(spr_max, 1e-9)
    spr_norm = (spr_val / denom) / denom if double_div else (spr_val / denom)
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
    is_root = 1.0 if (
        len(segs) == 0
        or (len(segs) == 1 and segs[0].lower() in ("index.html", "index.htm", "index.shtml", "default.aspx", "home.html"))
    ) else 0.0
    is_gov = 1.0 if (h.endswith(".gov.cn") or h.endswith(".gov") or ".gov." in h) else 0.0
    is_edu = 1.0 if (h.endswith(".edu.cn") or h.endswith(".edu") or ".edu." in h) else 0.0
    return {
        "url_is_root": is_root,
        "url_path_depth_norm": float(min(len(segs), 8)) / 8.0,
        "url_has_query": 1.0 if len(query) > 0 else 0.0,
        "url_is_user_path": 1.0 if USER_PATH_RE.search(path) else 0.0,
        "url_is_list_path": 1.0 if LIST_PATH_RE.search(path) else 0.0,
        "url_is_news_path": 1.0 if "news" in url.lower() else 0.0,
        "url_is_gov": is_gov,
        "url_is_edu": is_edu,
        "url_is_gov_or_edu": max(is_gov, is_edu),
        "url_is_ugc_sub": 1.0 if any(h.startswith(p) for p in UGC_SUBDOMAIN_PREFIXES) else 0.0,
        "url_is_pdf_or_doc": 1.0 if DOC_FILE_EXT_RE.search(path) else 0.0,
        "url_is_disclosure_path": 1.0 if DISCLOSURE_PATH_RE.search(path) else 0.0,
        "url_is_transact_path": 1.0 if TRANSACT_PATH_RE.search(path) else 0.0,
        "url_is_routine_path": 1.0 if ROUTINE_PATH_RE.search(path) else 0.0,
    }


def classify_doc_rules(url: str, title: str = "", mdc: str = "") -> Tuple[float, float, float]:
    """按优先级（事务性公告 > 工作动态 > 正式文件）从 URL路径 + 标题/MDC 提取 0/1 规则特征。"""
    try:
        path_dec = unquote(urlsplit(url).path or "")
    except Exception:
        path_dec = url
    text = f"{path_dec} {title or ''} {mdc or ''}"

    is_tr = bool(TRANSACT_PATH_RE.search(path_dec)) or any(k in text for k in KW_TRANSACT)
    if is_tr:
        return 0.0, 1.0, 0.0
    is_rt = bool(ROUTINE_PATH_RE.search(path_dec)) or any(k in text for k in KW_ROUTINE)
    if is_rt:
        return 0.0, 0.0, 1.0
    is_fm = bool(DOC_FILE_EXT_RE.search(path_dec)) or bool(DISCLOSURE_PATH_RE.search(path_dec)) or any(k in text for k in KW_FORMAL)
    if is_fm:
        return 1.0, 0.0, 0.0
    return 0.0, 0.0, 0.0


def build_host_stats_from_records(records: List[Dict[str, Any]], shrink_k: float = 3.0) -> Dict[str, Dict[str, float]]:
    """在全量随机池（或给定无标签页面池）上流式统计每个 host 的平均对数长度与列表页占比。"""
    n = len(records)
    if n == 0:
        return {"__global__": {"mean_log_len": 6.0, "list_ratio": 0.2, "page_count": 0.0}}

    hosts: List[str] = []
    log_lens = np.zeros(n, dtype=float)
    is_list = np.zeros(n, dtype=float)
    list_bits = PC_GROUPS["pc_grp_list_index"]

    for i, r in enumerate(records):
        u = str(_pick(r, ("url", "page_url", "URL"), "")).strip()
        h = extract_host(u, str(_pick(r, ("host", "site", "domain"), "") or ""))
        hosts.append(h)
        ln = _to_float(_pick(r, ("pureTextLen", "pure_text_len", "text_len", "len", "body_len")))
        if math.isnan(ln):
            body = _pick(r, ("body", "body_truncated", "text", "content"), "")
            ln = float(len(body)) if isinstance(body, str) else 0.0
        log_lens[i] = math.log1p(max(0.0, ln))
        pc = _to_int(_pick(r, ("pcLong", "pc", "pc_long")), 0)
        is_list[i] = 1.0 if any(((pc >> b) & 1) == 1 for b in list_bits) else 0.0

    g_len = float(np.mean(log_lens))
    g_lst = float(np.mean(is_list))
    stats: Dict[str, Dict[str, float]] = {
        "__global__": {"mean_log_len": g_len, "list_ratio": g_lst, "page_count": float(n)},
    }
    by_h: Dict[str, List[int]] = defaultdict(list)
    for i, h in enumerate(hosts):
        if h:
            by_h[h].append(i)
    for h, idxs in by_h.items():
        m = len(idxs)
        sh = m / (m + shrink_k)
        stats[h] = {
            "mean_log_len": sh * float(np.mean(log_lens[idxs])) + (1.0 - sh) * g_len,
            "list_ratio": sh * float(np.mean(is_list[idxs])) + (1.0 - sh) * g_lst,
            "page_count": float(m),
        }
    return stats


def build_feature_table(
    records: List[Dict[str, Any]],
    host_stats: Optional[Dict[str, Dict[str, float]]] = None,
    spr_max: Optional[float] = None,
    min_pc_bit_count: int = 50,
    active_pc_bits: Optional[List[int]] = None,
) -> Tuple[Dict[str, np.ndarray], List[str], np.ndarray, Dict[str, Any], Dict[str, Dict[str, float]]]:
    """抽取标准化特征表、URL/Host 数组、数据体检与站点统计字典。"""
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
    raw_pct_str: List[str] = []
    raw_pt_str: List[str] = []

    rule_formal = np.zeros(n, dtype=float)
    rule_transact = np.zeros(n, dtype=float)
    rule_routine = np.zeros(n, dtype=float)
    has_title_cnt = 0
    has_mdc_cnt = 0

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
        raw_npv_ori[i] = _to_float(_pick(r, ("npv_ori", "ori_score", "old_score", "npv_ori_computed")))
        raw_pct_str.append(str(_pick(r, ("pct",), "") or ""))
        raw_pt_str.append(str(_pick(r, ("pt",), "") or ""))

        title = str(_pick(r, ("title",), "") or "").strip()
        mdc_val = _pick(r, ("mdc", "keywords"), "")
        if isinstance(mdc_val, list):
            mdc_str = " ".join(str(x) for x in mdc_val)
        else:
            mdc_str = str(mdc_val or "").strip()
        if title:
            has_title_cnt += 1
        if mdc_str:
            has_mdc_cnt += 1
        rf, rt, rr = classify_doc_rules(u, title, mdc_str)
        rule_formal[i], rule_transact[i], rule_routine[i] = rf, rt, rr

    hosts_arr = np.array(hosts, dtype=object)
    valid_spr = raw_spr[np.isfinite(raw_spr) & (raw_spr > 0)]
    if spr_max is None:
        # 线上 sprMax 若接近 12.3808 或 2.6605 则自动采用样本上确界
        spr_max = float(np.max(valid_spr)) if len(valid_spr) else 1.0
        if spr_max <= 0:
            spr_max = 1.0

    # 自动归一化 dr 到 [0, 1]（兼容原始 1..3 或已除以 3 的 0.33..1.0）
    valid_dr = raw_dr[np.isfinite(raw_dr)]
    dr_norm = raw_dr / 3.0 if (len(valid_dr) > 0 and float(np.nanmax(valid_dr)) > 1.05) else raw_dr.copy()

    # 36 个 pc 位
    pc_hit_counts: Dict[int, int] = {}
    pc_bit_arrays: Dict[int, np.ndarray] = {}
    for b in sorted(PC_DICT):
        arr = ((raw_pc >> b) & 1).astype(float)
        pc_bit_arrays[b] = arr
        pc_hit_counts[b] = int(arr.sum())

    if active_pc_bits is None:
        active_pc_bits = [b for b, cnt in sorted(pc_hit_counts.items()) if cnt >= min_pc_bit_count]

    # URL 特征
    url_keys = (
        "url_is_root", "url_path_depth_norm", "url_has_query", "url_is_user_path",
        "url_is_list_path", "url_is_news_path", "url_is_gov", "url_is_edu",
        "url_is_gov_or_edu", "url_is_ugc_sub", "url_is_pdf_or_doc",
        "url_is_disclosure_path", "url_is_transact_path", "url_is_routine_path",
    )
    url_feats: Dict[str, np.ndarray] = {k: np.zeros(n, dtype=float) for k in url_keys}
    for i, (u, h) in enumerate(zip(urls, hosts)):
        uf = extract_url_features(u, h)
        for k in url_keys:
            url_feats[k][i] = uf[k]

    # pc 家族
    grp_arrays: Dict[str, np.ndarray] = {}
    for gname, bits in PC_GROUPS.items():
        mask = np.zeros(n, dtype=float)
        for b in bits:
            mask = np.maximum(mask, pc_bit_arrays[b])
        grp_arrays[gname] = mask

    # 站点级无标签聚合统计（优先外部传入的全量池 host_stats）
    if host_stats is None:
        host_stats = build_host_stats_from_records(records)

    gstat = host_stats["__global__"]
    log_len = np.log1p(np.maximum(raw_len, 0.0))
    host_mean_log_len = np.array([host_stats.get(h, gstat)["mean_log_len"] for h in hosts], dtype=float)
    host_list_ratio = np.array([host_stats.get(h, gstat)["list_ratio"] for h in hosts], dtype=float)
    page_delta_log_len = log_len - host_mean_log_len
    in_host_stats_rate = float(np.mean([1.0 if h in host_stats else 0.0 for h in hosts])) if n else 0.0

    spr_sr_double = np.array([compute_legacy_spr_sr(raw_sr[i], raw_spr[i], spr_max, double_div=True) for i in range(n)], dtype=float)
    spr_sr_single = np.array([compute_legacy_spr_sr(raw_sr[i], raw_spr[i], spr_max, double_div=False) for i in range(n)], dtype=float)
    spr_norm = np.where(np.isfinite(raw_spr) & (raw_spr >= 0), np.clip(raw_spr / spr_max, 0.0, 1.0), np.nan)

    # 复合权威主体指示（gov / edu / ow / adc>=2），供正向文档交互使用
    is_auth_site = np.maximum.reduce([
        url_feats["url_is_gov_or_edu"],
        np.where(np.isfinite(raw_ow) & (raw_ow > 0), 1.0, 0.0),
        (raw_adc >= 2).astype(float),
    ])

    T: Dict[str, np.ndarray] = {
        "sr": raw_sr,
        "sr_norm": np.where(np.isfinite(raw_sr), np.clip(raw_sr / 100.0, 0.0, 1.0), np.nan),
        "spr_norm": spr_norm,
        "spr_sr": spr_sr_double,
        "__spr_sr_single__": spr_sr_single,
        "dr": dr_norm,
        "ow": np.where(np.isfinite(raw_ow), np.clip(raw_ow, 0.0, 1.0), 0.0),
        "adc_raw": raw_adc.astype(float),
        "adc_ge2": (raw_adc >= 2).astype(float),
        "adc_eq3": (raw_adc == 3).astype(float),
        "is_auth_site": is_auth_site,
        "host_mean_log_len": host_mean_log_len,
        "host_list_ratio": host_list_ratio,
        # 页面长度
        "pure_text_len": raw_len,
        "log_text_len": log_len,
        "page_delta_log_len": page_delta_log_len,
        "is_short_lt50": (raw_len < 50).astype(float),
        "is_short_lt150": (raw_len < 150).astype(float),
        "is_short_lt300": (raw_len < 300).astype(float),
        # URL 全部特征
        **url_feats,
        # 扩展文件类型规则（含 title/mdc）
        "rule_formal": rule_formal,
        "rule_transact": rule_transact,
        "rule_routine": rule_routine,
        # ugcq（若非零命中不足 50 页将在模型端自动剔除，绝不爆权重）
        "ugcq_is_neg1": (raw_ugcq == -1).astype(float),
        "ugcq_has_score": ((raw_ugcq >= 1) & (raw_ugcq <= 4)).astype(float),
        "ugcq_level_norm": np.where((raw_ugcq >= 1) & (raw_ugcq <= 4), raw_ugcq.astype(float) / 4.0, 0.0),
        # 原始辅助字段（仅用于基线核对与评估）
        "__raw_pc__": raw_pc.astype(float),
        "__online_npv__": raw_online_npv,
        "__npv_ori__": raw_npv_ori,
    }

    for gname, arr in grp_arrays.items():
        T[gname] = arr
    for b in active_pc_bits:
        T[f"pc_bit_{b}"] = pc_bit_arrays[b]

    audit = {
        "n_pages": n,
        "n_hosts": len(set(hosts)),
        "spr_max": spr_max,
        "in_host_stats_rate": round(in_host_stats_rate, 5),
        "short_rates": {
            "lt50": round(float((raw_len < 50).mean()), 5) if n else 0.0,
            "lt150": round(float((raw_len < 150).mean()), 5) if n else 0.0,
            "lt300": round(float((raw_len < 300).mean()), 5) if n else 0.0,
        },
        "field_presence": {
            "title_rate": round(has_title_cnt / max(n, 1), 5),
            "mdc_rate": round(has_mdc_cnt / max(n, 1), 5),
            "pct_nonempty_rate": round(sum(1 for s in raw_pct_str if s and s != "0") / max(n, 1), 5),
            "pt_nonempty_rate": round(sum(1 for s in raw_pt_str if s and s != "0") / max(n, 1), 5),
        },
        "doc_rule_hit_rates": {
            "url_only_formal": round(float(np.maximum(url_feats["url_is_pdf_or_doc"], url_feats["url_is_disclosure_path"]).mean()), 5) if n else 0.0,
            "url_only_transact": round(float(url_feats["url_is_transact_path"].mean()), 5) if n else 0.0,
            "url_only_routine": round(float(url_feats["url_is_routine_path"].mean()), 5) if n else 0.0,
            "with_title_formal": round(float(rule_formal.mean()), 5) if n else 0.0,
            "with_title_transact": round(float(rule_transact.mean()), 5) if n else 0.0,
            "with_title_routine": round(float(rule_routine.mean()), 5) if n else 0.0,
        },
        "active_pc_bits": active_pc_bits,
        "ugcq_distribution": {str(k): int(v) for k, v in sorted(Counter(int(v) for v in raw_ugcq).items())},
    }
    return T, urls, hosts_arr, audit, host_stats

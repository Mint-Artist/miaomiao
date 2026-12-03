#!/usr/bin/env python3
"""Carbon-06 全套评估、分差层级验收、语义/真实档位校验、防扎堆体检与白盒 Java 导出模块。"""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata

from models import ColSpec, OrdinalFastGAM, build_design_matrix, fit_scalar_ordinal_scale, ordinal_logloss


# ================================================================ 1. 原始标签无模型直接审计（对应 Part A1）


def audit_raw_pair_features(
    T: Dict[str, np.ndarray],
    ia: np.ndarray,
    ib: np.ndarray,
    y: np.ndarray,
    subsets: np.ndarray,
) -> List[Dict[str, Any]]:
    """不经过任何模型，直接统计 train 对子中『恰好一侧命中某特征』时命中侧的五档胜负分布。"""
    check_feats = [
        ("is_short_lt150", "正文<150字"),
        ("is_short_lt300", "正文<300字"),
        ("pc_grp_entertainment", "娱乐类(音/小/影)"),
        ("pc_bit_43", "pc43影子索引页"),
        ("pc_bit_28", "pc28文档页"),
        ("pc_bit_20", "pc20首页"),
        ("url_is_gov", ".gov政务后缀"),
        ("url_is_edu", ".edu教育后缀"),
        ("ow", "ow官网命中"),
        ("url_is_ugc_sub", "UGC自媒体子域"),
        ("url_is_disclosure_path", "URL政务/披露路径"),
        ("url_is_transact_path", "URL招投标/招聘路径"),
        ("ugcq_has_score", "ugcq正分(1~4)"),
    ]
    rows: List[Dict[str, Any]] = []

    def summarize_oriented(yv: np.ndarray, label: str, scope: str) -> Optional[Dict[str, Any]]:
        n = int(yv.size)
        if n == 0:
            return None
        dec = yv != 0
        win_dec = float(np.mean(yv[dec] > 0)) if np.any(dec) else float("nan")
        return {
            "feature": label,
            "scope": scope,
            "n_rows": n,
            "much_win": round(float(np.mean(yv == 2)), 4),
            "slight_win": round(float(np.mean(yv == 1)), 4),
            "tie": round(float(np.mean(yv == 0)), 4),
            "slight_loss": round(float(np.mean(yv == -1)), 4),
            "much_loss": round(float(np.mean(yv == -2)), 4),
            "decided_win_rate": round(win_dec, 4) if not math.isnan(win_dec) else None,
        }

    for fname, cn in check_feats:
        if fname not in T:
            continue
        fa = T[fname][ia] > 0.5
        fb = T[fname][ib] > 0.5
        xor_m = fa ^ fb
        if not np.any(xor_m):
            continue
        # 统一换算到“命中侧”视角：若 A 命中则取 +y，若 B 命中则取 -y
        y_hit = np.where(fa[xor_m], y[xor_m], -y[xor_m])
        sub_xor = subsets[xor_m]
        for sc_name, mask in (
            ("all", np.ones(len(y_hit), dtype=bool)),
            ("in_site", sub_xor == "in_site"),
            ("cross_random", sub_xor == "cross_random"),
        ):
            r = summarize_oriented(y_hit[mask], f"{fname} ({cn})", sc_name)
            if r:
                rows.append(r)

    # 长短文反差对：|log((len_a+1)/(len_b+1))| > 0.7，换算到较长一侧视角
    la = T["log_text_len"][ia]
    lb = T["log_text_len"][ib]
    contrast = np.abs(la - lb) > 0.7
    if np.any(contrast):
        y_longer = np.where(la[contrast] > lb[contrast], y[contrast], -y[contrast])
        sub_c = subsets[contrast]
        for sc_name, mask in (
            ("all", np.ones(len(y_longer), dtype=bool)),
            ("in_site", sub_c == "in_site"),
            ("cross_random", sub_c == "cross_random"),
        ):
            r = summarize_oriented(y_longer[mask], "len_contrast>|0.7| (较长侧)", sc_name)
            if r:
                rows.append(r)

    return rows


# ================================================================ 2. 标准两两比较指标 & 带分差层级的一致率


def directional_agreement(d: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None, band: float = 0.0) -> Tuple[float, int]:
    keep = y != 0
    if not np.any(keep):
        return float("nan"), 0
    dk, yk = d[keep], y[keep]
    wk = np.ones(len(yk)) if w is None else np.asarray(w, float)[keep]
    ok = np.where(np.abs(dk) <= band, 0.5, ((dk > 0) == (yk > 0)).astype(float))
    return float(np.average(ok, weights=wk)), int(keep.sum())


def strong_pair_agreement(d: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> Tuple[float, int]:
    keep = np.abs(y) == 2
    if not np.any(keep):
        return float("nan"), 0
    dk, yk = d[keep], y[keep]
    wk = np.ones(len(yk)) if w is None else np.asarray(w, float)[keep]
    ok = ((dk > 0) == (yk > 0)).astype(float)
    return float(np.average(ok, weights=wk)), int(keep.sum())


def ordinal_within1_agreement(d: np.ndarray, y: np.ndarray, delta1: float, delta2: float, w: Optional[np.ndarray] = None) -> float:
    pred = np.where(
        d >= delta2, 2,
        np.where(d >= delta1, 1, np.where(d <= -delta2, -2, np.where(d <= -delta1, -1, 0))),
    )
    ok = (np.abs(pred - y) <= 1).astype(float)
    return float(np.mean(ok) if w is None else np.average(ok, weights=w)) if len(ok) else float("nan")


def paired_host_bootstrap(
    d_new: np.ndarray,
    d_old: np.ndarray,
    y: np.ndarray,
    host_a: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    keep = y != 0
    if not np.any(keep):
        return float("nan"), float("nan"), float("nan")
    c_new = np.where(d_new[keep] == 0, 0.5, ((d_new[keep] > 0) == (y[keep] > 0)).astype(float))
    c_old = np.where(d_old[keep] == 0, 0.5, ((d_old[keep] > 0) == (y[keep] > 0)).astype(float))
    ids, inv = np.unique(host_a[keep], return_inverse=True)
    s_new = np.bincount(inv, weights=c_new)
    s_old = np.bincount(inv, weights=c_old)
    cnt = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    diff = (s_new[pick].sum(axis=1) - s_old[pick].sum(axis=1)) / cnt[pick].sum(axis=1)
    return float(c_new.mean() - c_old.mean()), float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))


def evaluate_model_slices(
    scores: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    y: np.ndarray,
    subsets: np.ndarray,
    sr_buckets: np.ndarray,
    ipw_weights: Optional[np.ndarray] = None,
    delta1: Optional[float] = None,
    delta2: Optional[float] = None,
) -> Dict[str, Any]:
    valid_score = np.isfinite(scores[ia]) & np.isfinite(scores[ib])
    if not np.all(valid_score):
        ia, ib, y = ia[valid_score], ib[valid_score], y[valid_score]
        subsets, sr_buckets = subsets[valid_score], sr_buckets[valid_score]
        if ipw_weights is not None:
            ipw_weights = ipw_weights[valid_score]

    if delta1 is None or delta2 is None:
        k, d1, d2, ll_all = fit_scalar_ordinal_scale(scores, ia, ib, y)
        d = k * (scores[ia] - scores[ib])
    else:
        d = scores[ia] - scores[ib]
        d1, d2 = delta1, delta2
        ll_all = ordinal_logloss(d, y, d1, d2)

    acc_all, n_dec = directional_agreement(d, y)
    acc_much, _ = strong_pair_agreement(d, y)
    w1_all = ordinal_within1_agreement(d, y, d1, d2)

    out: Dict[str, Any] = {
        "overall": {
            "n_rows": int(len(y)),
            "n_decided": n_dec,
            "dir_acc": round(acc_all, 4),
            "much_acc": round(acc_much, 4),
            "within1_acc": round(w1_all, 4),
            "logloss": round(ll_all, 4),
        },
        "slices": {},
    }

    if ipw_weights is not None and len(ipw_weights) == len(y) and float(ipw_weights.sum()) > 0:
        acc_ipw, _ = directional_agreement(d, y, ipw_weights)
        ll_ipw = ordinal_logloss(d, y, d1, d2, ipw_weights)
        out["overall_ipw"] = {
            "dir_acc_ipw": round(acc_ipw, 4),
            "logloss_ipw": round(ll_ipw, 4),
        }

    slice_masks: List[Tuple[str, np.ndarray]] = []
    for sub in sorted(set(subsets.tolist())):
        slice_masks.append((f"subset:{sub}", subsets == sub))
    cross_mask = subsets == "cross_random"
    if np.any(cross_mask):
        for bk in ("<=10", "10~30", "30~50", ">50"):
            m = cross_mask & (sr_buckets == bk)
            if np.any(m):
                slice_masks.append((f"cross_sr:{bk}", m))

    for name, m in slice_masks:
        acc_s, n_s = directional_agreement(d[m], y[m])
        acc_m, _ = strong_pair_agreement(d[m], y[m])
        ll_s = ordinal_logloss(d[m], y[m], d1, d2)
        out["slices"][name] = {
            "n_rows": int(m.sum()),
            "n_decided": n_s,
            "dir_acc": round(acc_s, 4) if not math.isnan(acc_s) else None,
            "much_acc": round(acc_m, 4) if not math.isnan(acc_m) else None,
            "logloss": round(ll_s, 4),
        }
    return out


def evaluate_margin_bands(
    levels: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    y: np.ndarray,
    subsets: np.ndarray,
    thresholds_list: Sequence[Tuple[int, int]] = ((30, 100), (50, 150), (50, 200)),
) -> Dict[str, Any]:
    """在 1~1000 等级上按分差层级评估（拒绝『赢 1 分也算赢』的虚高一致率）。

    同时输出两套互补指标：
    1. at_least_margin_acc（保底分差达标率，主看指标）：
       - 判 much (|y|=2)：胜方等级领先 >= T2（如 150 分）
       - 判 slight (|y|=1)：胜方等级领先 >= T1（如 50 分，超过也算达标，不因拉开更大差距反判错）
       - 判 tie (y=0)：双方等级差绝对值 < T1
    2. exact_band_acc（严格区间对号入座率，对应 claude_06 F4.2）：
       - tie -> |Δ| < T1；slight -> T1 <= Δ_signed < T2；much -> Δ_signed >= T2
    """
    valid = np.isfinite(levels[ia]) & np.isfinite(levels[ib])
    ia, ib, y, subsets = ia[valid], ib[valid], y[valid], subsets[valid]
    lv_a = levels[ia].astype(float)
    lv_b = levels[ib].astype(float)

    # 对决断对子取“判官胜方等级 - 判官负方等级”；tie 取绝对分差
    signed_gap = np.where(y > 0, lv_a - lv_b, np.where(y < 0, lv_b - lv_a, np.abs(lv_a - lv_b)))
    abs_y = np.abs(y)

    out: Dict[str, Any] = {}
    for t1, t2 in thresholds_list:
        key = f"T1={t1}_T2={t2}"
        by_scope: Dict[str, Any] = {}
        for sc_name, mask in (
            ("overall", np.ones(len(y), dtype=bool)),
            ("in_site", subsets == "in_site"),
            ("cross_random", subsets == "cross_random"),
        ):
            if not np.any(mask):
                continue
            sg = signed_gap[mask]
            ay = abs_y[mask]

            m_tie = ay == 0
            m_sli = ay == 1
            m_mch = ay == 2

            ok_at_least = (
                (m_tie & (sg < t1))
                | (m_sli & (sg >= t1))
                | (m_mch & (sg >= t2))
            )
            ok_exact = (
                (m_tie & (sg < t1))
                | (m_sli & (sg >= t1) & (sg < t2))
                | (m_mch & (sg >= t2))
            )

            # 决断对子（|y|>=1）中胜方至少领先 T1 分的比例（剔除 1~49 分侥幸微胜）
            dec = ay >= 1
            dec_ge_t1 = float(np.mean(sg[dec] >= t1)) if np.any(dec) else float("nan")
            much_ge_t2 = float(np.mean(sg[m_mch] >= t2)) if np.any(m_mch) else float("nan")
            tie_lt_t1 = float(np.mean(sg[m_tie] < t1)) if np.any(m_tie) else float("nan")

            # 3x4 分布表
            matrix = {}
            for rname, rmask in (("much", m_mch), ("slight", m_sli), ("tie", m_tie)):
                n_r = int(rmask.sum())
                if n_r == 0:
                    continue
                s_r = sg[rmask]
                if rname == "tie":
                    matrix[rname] = {
                        "n": n_r,
                        "abs_lt_T1": round(float(np.mean(s_r < t1)), 4),
                        "abs_T1_T2": round(float(np.mean((s_r >= t1) & (s_r < t2))), 4),
                        "abs_ge_T2": round(float(np.mean(s_r >= t2)), 4),
                    }
                else:
                    matrix[rname] = {
                        "n": n_r,
                        "wrong_or_0": round(float(np.mean(s_r <= 0)), 4),
                        "pos_lt_T1": round(float(np.mean((s_r > 0) & (s_r < t1))), 4),
                        "pos_T1_T2": round(float(np.mean((s_r >= t1) & (s_r < t2))), 4),
                        "pos_ge_T2": round(float(np.mean(s_r >= t2)), 4),
                    }

            by_scope[sc_name] = {
                "n": int(mask.sum()),
                "at_least_margin_acc": round(float(np.mean(ok_at_least)), 4),
                "exact_band_acc": round(float(np.mean(ok_exact)), 4),
                "decided_win_ge_T1": round(dec_ge_t1, 4) if not math.isnan(dec_ge_t1) else None,
                "much_win_ge_T2": round(much_ge_t2, 4) if not math.isnan(much_ge_t2) else None,
                "tie_within_T1": round(tie_lt_t1, 4) if not math.isnan(tie_lt_t1) else None,
                "matrix": matrix,
            }
        out[key] = by_scope
    return out


# ================================================================ 3. 1~1000 定级甲（正态）与定级乙（按真实档位占比）


def fit_level_map_normal(
    scores: np.ndarray,
    z_start: float = -2.0,
    z_end: float = 3.0,
    buckets: int = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    """定级甲（现网正态 [-2σ, +3σ] 面积切 1000 段）：返回 (score_thresholds[1000], cum_rank_ratios[1001])。"""
    ok = np.isfinite(scores)
    s_desc = np.sort(scores[ok])[::-1]
    n = len(s_desc)
    z_edges = z_start + (z_end - z_start) * np.arange(buckets, -1, -1) / buckets
    cum_ratios = (ndtr(z_end) - ndtr(z_edges)) / (ndtr(z_end) - ndtr(z_start))
    cum_ratios[0] = 0.0
    cum_ratios[-1] = 1.0
    # level L (1..1000) 对应 rank 区间 [cum_ratios[1000-L], cum_ratios[1001-L])
    upper_rank_for_lv = cum_ratios[1:]  # idx 0 is level 1000, idx 999 is level 1
    k = np.minimum(np.floor(upper_rank_for_lv * n).astype(int), max(n - 1, 0))
    thr_desc = s_desc[k]  # level 1000 -> level 1
    thr_asc = np.minimum.accumulate(thr_desc)[::-1]
    return thr_asc, cum_ratios


def fit_level_map_tier(
    scores: np.ndarray,
    tier_shares_0_to_4: Sequence[float],
    buckets: int = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    """定级乙（代码仍按名次查表，仅将 800/600/400/200 累计名次占比对齐随机样本 0~4 档自然占比）。

    在 800~1000 段内采用平滑正态尾分布细分（而非生硬均分），保证真 4 档中的头部权威页自然升入 900+/950+。
    返回 (score_thresholds[1000], cum_rank_ratios[1001])。
    """
    p0, p1, p2, p3, p4 = [max(0.0, float(x)) for x in tier_shares_0_to_4]
    tot = max(p0 + p1 + p2 + p3 + p4, 1e-9)
    p0, p1, p2, p3, p4 = p0 / tot, p1 / tot, p2 / tot, p3 / tot, p4 / tot

    c_800 = np.clip(p4, 0.002, 0.25)
    c_600 = np.clip(c_800 + p3, c_800 + 0.01, 0.65)
    c_400 = np.clip(c_600 + p2, c_600 + 0.02, 0.95)

    # 构造从 level 1000 到 level 1 的 1001 个累计名次比例点（cum_ratios[0]=0, cum_ratios[1000]=1）
    cum_ratios = np.zeros(buckets + 1, dtype=float)

    # Top 段 (idx 0..200 -> level 1000..800): 按正态尾 [2.0, 3.2] 形状平滑分配 [0, c_800]
    z_top = np.linspace(3.2, 1.8, 201)
    w_top = (ndtr(3.2) - ndtr(z_top)) / (ndtr(3.2) - ndtr(1.8))
    cum_ratios[0:201] = c_800 * w_top

    # 600~800 段 (idx 200..400)
    cum_ratios[200:401] = np.linspace(c_800, c_600, 201)

    # 400~600 段 (idx 400..600)
    cum_ratios[400:601] = np.linspace(c_600, c_400, 201)

    # 400 以下：若 0 档占比 >= 1%，单独切出 200 分界；否则 1~399 均匀铺满剩余页面
    if p0 >= 0.01 and (c_400 + p1) < 0.995:
        c_200 = np.clip(1.0 - p0, c_400 + 0.01, 0.995)
        cum_ratios[600:801] = np.linspace(c_400, c_200, 201)
        cum_ratios[800:1001] = np.linspace(c_200, 1.0, 201)
    else:
        cum_ratios[600:1001] = np.linspace(c_400, 1.0, 401)

    cum_ratios[0] = 0.0
    cum_ratios[-1] = 1.0
    cum_ratios = np.maximum.accumulate(cum_ratios)

    ok = np.isfinite(scores)
    s_desc = np.sort(scores[ok])[::-1]
    n = len(s_desc)
    k = np.minimum(np.floor(cum_ratios[1:] * n).astype(int), max(n - 1, 0))
    thr_desc = s_desc[k]
    thr_asc = np.minimum.accumulate(thr_desc)[::-1]
    return thr_asc, cum_ratios


def map_to_level(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    out = np.full(len(scores), np.nan, dtype=float)
    ok = np.isfinite(scores)
    out[ok] = np.maximum(1, np.searchsorted(thresholds, scores[ok], side="right")).astype(float)
    return out


# ================================================================ 4. 零调用分带健康度 & 防扎堆体检 & 真实档位评估


def semantic_cohort_and_band_report(
    levels_new: np.ndarray,
    levels_old: np.ndarray,
    T: Dict[str, np.ndarray],
    page_meta: Dict[str, Dict[str, str]],
    urls: Sequence[str],
    eval_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """用已有的 2.1 万页 5 维语义副产物，零成本检验各业务分群在 1~1000 分上的落位与高分纯度。"""
    by_pub: Dict[str, List[int]] = defaultdict(list)
    by_cohort: Dict[str, List[int]] = defaultdict(list)

    n = len(urls)
    for i in range(n):
        if eval_mask is not None and not eval_mask[i]:
            continue
        if not np.isfinite(levels_new[i]):
            continue
        m = page_meta.get(urls[i])
        if not m:
            continue
        pub = m.get("publisher_type", "")
        form = m.get("page_form", "")
        promo = m.get("promotion", "")
        orig = m.get("original", "")
        fits = m.get("publisher_fits_topic", "")
        sr_val = float(T["sr"][i]) if np.isfinite(T["sr"][i]) else 0.0

        if pub:
            by_pub[pub].append(i)

        is_sub_body = form == "实质正文页"
        no_promo = promo == "否"

        if is_sub_body and no_promo and orig == "原创" and fits == "是" and pub == "政府或事业单位":
            by_cohort["1_准4档_政务一手实质原创"].append(i)
        elif is_sub_body and no_promo and orig == "原创" and fits == "是" and pub in ("企业官方", "行业或专业机构"):
            by_cohort["2_准4档_企业官网或专业机构一手原创"].append(i)
        elif is_sub_body and no_promo and fits == "是":
            by_cohort["3_准3档_媒体及合规专业正文"].append(i)
        elif is_sub_body and no_promo:
            by_cohort["4_准2档_转载或跨界普通正文"].append(i)

        if sr_val >= 70.0 and (promo == "是" or (form and form != "实质正文页")):
            by_cohort["5_痛点_高sr站(>=70)软文或列表导航"].append(i)
        if promo == "是":
            by_cohort["6_全量_推广软文页"].append(i)
        if form in ("列表或聚合页", "导航或目录页", "稀疏产品或参数页", "工具或空白模板页"):
            by_cohort["7_全量_列表导航稀疏页"].append(i)

    def summarize(gdict: Dict[str, List[int]], sort_by_key: bool = False) -> List[Dict[str, Any]]:
        items = sorted(gdict.items(), key=(lambda kv: kv[0]) if sort_by_key else (lambda kv: -len(kv[1])))
        rows = []
        for k, idxs in items:
            if not idxs:
                continue
            arr = levels_new[idxs]
            arr_o = levels_old[idxs]
            ok_o = np.isfinite(arr_o)
            rows.append({
                "group": k,
                "n": len(idxs),
                "new_p10": int(np.percentile(arr, 10)),
                "new_p50": int(np.percentile(arr, 50)),
                "new_p90": int(np.percentile(arr, 90)),
                "old_p50": int(np.percentile(arr_o[ok_o], 50)) if np.any(ok_o) else None,
                "ge950": round(float((arr >= 950).mean()), 3),
                "ge900": round(float((arr >= 900).mean()), 3),
                "ge800": round(float((arr >= 800).mean()), 3),
                "b600_800": round(float(((arr >= 600) & (arr < 800)).mean()), 3),
                "b400_600": round(float(((arr >= 400) & (arr < 600)).mean()), 3),
                "lt400": round(float((arr < 400).mean()), 3),
            })
        return rows

    # 高分门槛纯度审计（>=800, >=900, >=950 里面究竟是什么页面）
    purity: Dict[str, Any] = {}
    for thr_lv in (800, 900, 950):
        idxs = [
            i for i in range(n)
            if (eval_mask is None or eval_mask[i]) and np.isfinite(levels_new[i]) and levels_new[i] >= thr_lv and urls[i] in page_meta
        ]
        if not idxs:
            continue
        forms = Counter(page_meta[urls[i]].get("page_form", "") for i in idxs)
        promos = Counter(page_meta[urls[i]].get("promotion", "") for i in idxs)
        pubs = Counter(page_meta[urls[i]].get("publisher_type", "") for i in idxs)
        m_cnt = len(idxs)
        purity[f"ge_{thr_lv}"] = {
            "n_pages": m_cnt,
            "substantive_body_rate": round(forms.get("实质正文页", 0) / m_cnt, 4),
            "promotion_yes_rate": round(promos.get("是", 0) / m_cnt, 4),
            "gov_rate": round(pubs.get("政府或事业单位", 0) / m_cnt, 4),
            "non_gov_rate": round(1.0 - pubs.get("政府或事业单位", 0) / m_cnt, 4),
            "top_publishers": dict(pubs.most_common(5)),
        }

    return {
        "by_cohort": summarize(by_cohort, sort_by_key=True),
        "by_publisher_type": summarize(by_pub, sort_by_key=False),
        "high_score_purity": purity,
    }


def bunching_and_tie_audit(raw_scores: np.ndarray, levels: np.ndarray) -> Dict[str, Any]:
    """50 分一格直方图 + 原始分完全相同的 Top 10 最大同分组及等级跨度检查。"""
    ok = np.isfinite(raw_scores) & np.isfinite(levels)
    sc = raw_scores[ok]
    lv = levels[ok].astype(int)
    n = len(sc)
    if n == 0:
        return {}

    bins = list(range(0, 1001, 50))
    bins[0] = 1
    hist_counts, _ = np.histogram(lv, bins=bins[:-1] + [1001])
    hist = [
        {
            "band": f"{bins[i]}~{bins[i+1]-1 if i < len(bins)-2 else 1000}",
            "count": int(hist_counts[i]),
            "share": round(float(hist_counts[i] / n), 4),
        }
        for i in range(len(hist_counts))
    ]
    max_bin = max(hist, key=lambda r: r["share"])

    # 按 1e-7 精度统计原始分完全相同的同分组
    rounded = np.round(sc, 7)
    vals, inv, cnts = np.unique(rounded, return_inverse=True, return_counts=True)
    order = np.argsort(-cnts)[:10]
    top_ties = []
    for idx in order:
        c = int(cnts[idx])
        if c <= 1:
            break
        lv_grp = lv[inv == idx]
        top_ties.append({
            "raw_score": round(float(vals[idx]), 6),
            "n_pages": c,
            "share": round(c / n, 5),
            "min_level": int(np.min(lv_grp)),
            "max_level": int(np.max(lv_grp)),
            "level_span_if_ranked": int(round(c / n * 1000)),
        })

    return {
        "n_pages": n,
        "max_50pt_bin": max_bin,
        "histogram_50pt": hist,
        "top10_raw_score_ties": top_ties,
    }


def sample_spotcheck_pages(
    urls: Sequence[str],
    hosts: np.ndarray,
    records: Sequence[Dict[str, Any]],
    T: Dict[str, np.ndarray],
    levels_new: np.ndarray,
    levels_old: np.ndarray,
    page_meta: Dict[str, Dict[str, str]],
    mask: np.ndarray,
    lo_lv: int,
    hi_lv: int,
    k: int = 30,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """随机抽取指定分数段（如 >=900 或 580~620）的脱敏真实页面清单供人工直看。"""
    cand = np.flatnonzero(mask & np.isfinite(levels_new) & (levels_new >= lo_lv) & (levels_new <= hi_lv))
    if len(cand) == 0:
        return []
    rng = np.random.default_rng(seed + lo_lv)
    chosen = rng.choice(cand, size=min(k, len(cand)), replace=False)
    chosen = chosen[np.argsort(-levels_new[chosen])]
    out = []
    for idx in chosen:
        u = urls[idx]
        m = page_meta.get(u, {})
        title = str(records[idx].get("title", "") or "").replace("\t", " ").replace("\n", " ")[:42]
        out.append({
            "host": str(hosts[idx]),
            "sr": None if math.isnan(T["sr"][idx]) else int(round(float(T["sr"][idx]))),
            "len": int(T["pure_text_len"][idx]),
            "new_npv": int(levels_new[idx]),
            "old_npv": int(levels_old[idx]) if np.isfinite(levels_old[idx]) else None,
            "publisher_type": m.get("publisher_type", ""),
            "page_form": m.get("page_form", ""),
            "promotion": m.get("promotion", ""),
            "title": title,
        })
    return out


# ================================================================ 5. Stage 2 真实单页 0~4 档评估


def _pairwise_auc(hi_scores: np.ndarray, lo_scores: np.ndarray) -> Optional[float]:
    if len(hi_scores) < 3 or len(lo_scores) < 3:
        return None
    r = rankdata(np.concatenate([hi_scores, lo_scores]))
    auc = (float(r[: len(hi_scores)].sum()) - len(hi_scores) * (len(hi_scores) + 1) / 2.0) / (len(hi_scores) * len(lo_scores))
    return round(auc, 4)


def evaluate_true_tiers(
    raw_scores: np.ndarray,
    levels: np.ndarray,
    tier_by_idx: Dict[int, int],
    hosts: np.ndarray,
    T: Dict[str, np.ndarray],
    eval_mask: np.ndarray,
) -> Dict[str, Any]:
    """当提供单页 0~4 档标签时，计算每档 P10/P50/P90、相邻档区分度 AUC、高分纯度与同站内排对率。"""
    idxs = np.array([i for i in sorted(tier_by_idx) if eval_mask[i] and np.isfinite(levels[i])], dtype=int)
    if len(idxs) == 0:
        return {}
    tiers = np.array([tier_by_idx[i] for i in idxs], dtype=int)
    sc = raw_scores[idxs]
    lv = levels[idxs]
    is_gov = T["url_is_gov_or_edu"][idxs] > 0.5

    by_tier = []
    for t in (4, 3, 2, 1, 0):
        m = tiers == t
        if not np.any(m):
            continue
        arr = lv[m]
        by_tier.append({
            "tier": t,
            "n": int(m.sum()),
            "p10": int(np.percentile(arr, 10)),
            "p50": int(np.percentile(arr, 50)),
            "p90": int(np.percentile(arr, 90)),
            "ge950": round(float((arr >= 950).mean()), 4),
            "ge900": round(float((arr >= 900).mean()), 4),
            "ge800": round(float((arr >= 800).mean()), 4),
            "lt400": round(float((arr < 400).mean()), 4),
        })

    def adj_aucs(sub_m: np.ndarray) -> Dict[str, Optional[float]]:
        s_sub, t_sub = sc[sub_m], tiers[sub_m]
        return {
            "4_vs_3": _pairwise_auc(s_sub[t_sub == 4], s_sub[t_sub == 3]),
            "3_vs_2": _pairwise_auc(s_sub[t_sub == 3], s_sub[t_sub == 2]),
            "2_vs_1": _pairwise_auc(s_sub[t_sub == 2], s_sub[t_sub == 1]),
            "4_vs_2": _pairwise_auc(s_sub[t_sub == 4], s_sub[t_sub == 2]),
            "3_vs_1": _pairwise_auc(s_sub[t_sub == 3], s_sub[t_sub == 1]),
        }

    # 同站内不同档位页面排对率
    by_h: Dict[str, List[int]] = defaultdict(list)
    for pos, page_i in enumerate(idxs):
        by_h[str(hosts[page_i])].append(pos)
    ok_pairs = 0.0
    tot_pairs = 0
    for pos_list in by_h.values():
        if len(pos_list) < 2:
            continue
        p_arr = np.array(pos_list, dtype=int)
        dt = tiers[p_arr][:, None] - tiers[p_arr][None, :]
        ds = sc[p_arr][:, None] - sc[p_arr][None, :]
        up = dt > 0
        if np.any(up):
            ok_pairs += float((ds[up] > 0).sum() + 0.5 * (ds[up] == 0).sum())
            tot_pairs += int(up.sum())

    # 档位 × 分数段命中率（4->800+, 3->600~799, 2->400~599, 1->200~399/1~399）
    pred_band = np.where(lv >= 800, 4, np.where(lv >= 600, 3, np.where(lv >= 400, 2, np.where(lv >= 200, 1, 0))))
    m_14 = tiers >= 1
    pred_14 = np.maximum(pred_band[m_14], 1)
    exact_band_14 = float(np.mean(pred_14 == tiers[m_14])) if np.any(m_14) else float("nan")
    off2_rate_14 = float(np.mean(np.abs(pred_14 - tiers[m_14]) >= 2)) if np.any(m_14) else float("nan")

    top800 = lv >= 800
    top900 = lv >= 900

    return {
        "n_eval_pages": int(len(idxs)),
        "by_tier": by_tier,
        "adjacent_auc_all": adj_aucs(np.ones(len(idxs), dtype=bool)),
        "adjacent_auc_gov_edu": adj_aucs(is_gov),
        "adjacent_auc_non_gov": adj_aucs(~is_gov),
        "intra_site_tier_concordance": round(ok_pairs / tot_pairs, 4) if tot_pairs > 0 else None,
        "intra_site_diff_tier_pairs": tot_pairs,
        "band_exact_match_tier1_4": round(exact_band_14, 4) if not math.isnan(exact_band_14) else None,
        "band_off_ge2_tier1_4": round(off2_rate_14, 4) if not math.isnan(off2_rate_14) else None,
        "purity_ge800_tier4": round(float((tiers[top800] == 4).mean()), 4) if np.any(top800) else None,
        "purity_ge800_tier3plus": round(float((tiers[top800] >= 3).mean()), 4) if np.any(top800) else None,
        "purity_ge900_tier4": round(float((tiers[top900] == 4).mean()), 4) if np.any(top900) else None,
    }


# ================================================================ 6. 方差分解 & 系数审计 & 白盒 Java 代码导出


def variance_contributions(T: Dict[str, np.ndarray], model: OrdinalFastGAM) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    Z = build_design_matrix(T, model.cols)
    s = Z @ model.theta
    s_c = s - float(np.mean(s))
    var_s = float(np.mean(s_c * s_c))

    term_order: List[str] = []
    term_idxs: Dict[str, List[int]] = defaultdict(list)
    term_layer: Dict[str, str] = {}
    for j, c in enumerate(model.cols):
        if c.term not in term_idxs:
            term_order.append(c.term)
            term_layer[c.term] = c.layer
        term_idxs[c.term].append(j)

    rows = []
    layer_sum: Dict[str, float] = defaultdict(float)
    for t in term_order:
        idx = term_idxs[t]
        g = Z[:, idx] @ model.theta[idx]
        g_c = g - float(np.mean(g))
        share = float(np.mean(g_c * s_c) / var_s) if var_s > 1e-12 else 0.0
        lo, hi = np.percentile(g, [1, 99])
        rows.append({
            "term": t,
            "layer": term_layer[t],
            "var_share": round(share, 4),
            "span_p01_p99": round(float(hi - lo), 4),
        })
        layer_sum[term_layer[t]] += share

    rows.sort(key=lambda r: -abs(r["var_share"]))
    return rows, {k: round(v, 4) for k, v in layer_sum.items()}


def column_audit_table(model: OrdinalFastGAM, Z_train: np.ndarray) -> List[Dict[str, Any]]:
    """逐列输出训练非零数、scale、原始系数与边界贴合情况（彻底透明化 Part A2）。"""
    rows = []
    for j, c in enumerate(model.cols):
        arr = Z_train[:, j]
        w = float(model.theta[j])
        at_lo = c.lo is not None and abs(w - c.lo) < 1e-6
        at_hi = c.hi is not None and abs(w - c.hi) < 1e-6
        rows.append({
            "col": c.label(),
            "layer": c.layer,
            "kind": c.kind,
            "train_nonzero": int(np.sum(np.abs(arr) > 1e-6)),
            "train_sd": round(float(np.std(arr)), 4),
            "applied_scale": round(float(model.col_scales[j]), 4),
            "theta": round(w, 6),
            "at_bound": "lo" if at_lo else ("hi" if at_hi else ""),
        })
    return rows


def export_fast_java(model: OrdinalFastGAM, out_dir: str, tag: str = "v1_ga2m_fix") -> Dict[str, Any]:
    """将修复版单调折线 GAM/GA²M 导出为 JSON 查表与可直接嵌入 PageValueScore.java 的白盒方法。"""
    linear_terms: Dict[str, Dict[str, Any]] = {}
    ramp_groups: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    missing_terms: Dict[str, float] = {}
    inter_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for c, w in zip(model.cols, model.theta.tolist()):
        if c.kind == "linear":
            if abs(w) >= 1e-8:
                linear_terms[c.term] = {"layer": c.layer, "weight": round(w, 6)}
        elif c.kind == "ramp":
            ramp_groups[c.term].append((float(c.x_lo), float(c.x_hi), float(w)))
        elif c.kind == "missing":
            if abs(w) >= 1e-8:
                missing_terms[c.term] = round(w, 6)
        elif c.kind == "inter2d_ramp":
            if abs(w) >= 1e-8:
                inter_groups[c.term].append({
                    "x": c.inter_x, "y": c.inter_y,
                    "x_lo": c.x_lo, "x_hi": c.x_hi, "weight": round(w, 6),
                })

    # 将一维 ramp 展开为 (knots, cumulative_values) 线性插值表
    interp_1d: Dict[str, Dict[str, List[float]]] = {}
    for term, segs in ramp_groups.items():
        segs.sort(key=lambda t: t[0])
        knots = [segs[0][0]]
        vals = [0.0]
        acc = 0.0
        for lo, hi, w in segs:
            if abs(lo - knots[-1]) > 1e-6:
                knots.append(lo)
                vals.append(round(acc, 6))
            acc += w
            knots.append(hi)
            vals.append(round(acc, 6))
        if max( abs(v) for v in vals ) >= 1e-8:
            interp_1d[term] = {"knots": knots, "values": [round(v, 6) for v in vals]}

    java = [
        f"// 自动导出：Carbon-06 白盒静态权威度公式 ({tag})",
        f"// 收敛={model.converged}, delta1={model.delta1:.4f}, delta2={model.delta2:.4f}",
        "// 辅助函数：一维分段线性插值（单调连续，消除阶梯跳变与同分扎堆）",
        "private static double lerp1D(double x, double[] knots, double[] vals) {",
        "    if (Double.isNaN(x)) return 0.0;",
        "    if (x <= knots[0]) return vals[0];",
        "    int last = knots.length - 1;",
        "    if (x >= knots[last]) return vals[last];",
        "    for (int i = 0; i < last; i++) {",
        "        if (x <= knots[i + 1]) {",
        "            double t = (x - knots[i]) / (knots[i + 1] - knots[i]);",
        "            return vals[i] + t * (vals[i + 1] - vals[i]);",
        "        }",
        "    }",
        "    return vals[last];",
        "}",
        "private static double ramp(double x, double lo, double hi) {",
        "    if (Double.isNaN(x) || x <= lo) return 0.0;",
        "    if (x >= hi) return 1.0;",
        "    return (x - lo) / (hi - lo);",
        "}",
        "",
        "public static double computeStaticAuthScore(/* 线上特征输入 */) {",
        "    double s = 0.0;",
        "    // 1. 一维单调连续查表项",
    ]
    for term, kv in interp_1d.items():
        ks = ", ".join(f"{x:g}" for x in kv["knots"])
        vs = ", ".join(f"{v:.5f}" for v in kv["values"])
        java.append(f"    s += lerp1D(f_{term}, new double[]{{{ks}}}, new double[]{{{vs}}});")

    java.append("\n    // 2. 线性/0-1 特征项")
    for term, info in sorted(linear_terms.items(), key=lambda kv: -abs(kv[1]["weight"])):
        java.append(f"    s += ({info['weight']:+.5f}) * f_{term}; // [{info['layer']}]")

    if missing_terms:
        java.append("\n    // 3. 缺失值指示项")
        for term, w in missing_terms.items():
            java.append(f"    if (Double.isNaN(f_{term})) s += ({w:+.5f});")

    if inter_groups:
        java.append("\n    // 4. 二维白盒交互项（高权威站低质扣分 & 权威主体披露文档加分）")
        for term, segs in inter_groups.items():
            for sg in segs:
                if sg["x_lo"] == 0.0 and sg["x_hi"] == 1.0:
                    java.append(f"    s += ({sg['weight']:+.5f}) * (f_{sg['x']} * f_{sg['y']}); // {term}")
                else:
                    java.append(
                        f"    s += ({sg['weight']:+.5f}) * ramp(f_{sg['x']}, {sg['x_lo']:g}, {sg['x_hi']:g}) * f_{sg['y']}; // {term}"
                    )

    java.append("    return s;")
    java.append("}")

    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "model_tag": tag,
        "converged": model.converged,
        "delta1": round(model.delta1, 6),
        "delta2": round(model.delta2, 6),
        "tau": {
            "site": model.tau_site, "page": model.tau_page,
            "inter": model.tau_inter, "u": model.tau_u, "lam_tier": model.lam_tier,
        },
        "interp_1d": interp_1d,
        "linear": linear_terms,
        "missing": missing_terms,
        "inter_2d": dict(inter_groups),
    }
    with open(os.path.join(out_dir, f"java_lut_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, f"formula_{tag}.java.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(java) + "\n")
    return payload


def evaluate_head_diagnostics(
    raw_scores: np.ndarray,
    levels_new: np.ndarray,
    levels_old: np.ndarray,
    T: Dict[str, np.ndarray],
    urls: Sequence[str],
    hosts: np.ndarray,
    records: Sequence[Dict[str, Any]],
    page_meta: Dict[str, Dict[str, str]],
    ia_dev: np.ndarray,
    ib_dev: np.ndarray,
    y_dev: np.ndarray,
    dev_page_mask: np.ndarray,
    top_k: int = 20,
) -> Dict[str, Any]:
    """Carbon-07 头部专项体检：强强对一致率、900+/800+ 招投标/软文/后缀混入率、Top 20 最高分明细与旧900+大跌页复核。

    注意：rule_transact（标题+URL关键词）和 page_meta 在此函数内**仅作离线体检标尺**，绝不进入模型特征。
    """
    d_dev = raw_scores[ia_dev] - raw_scores[ib_dev]
    old_a = np.nan_to_num(levels_old[ia_dev], nan=-1.0)
    old_b = np.nan_to_num(levels_old[ib_dev], nan=-1.0)
    sr_a = np.nan_to_num(T["sr"][ia_dev], nan=0.0)
    sr_b = np.nan_to_num(T["sr"][ib_dev], nan=0.0)

    head_slices: Dict[str, Any] = {}
    for sname, mask in (
        ("dev_npv900_all", (old_a >= 900) | (old_b >= 900)),
        ("dev_npv900_vs_700", ((old_a >= 900) & (old_b >= 700)) | ((old_b >= 900) & (old_a >= 700))),
        ("dev_both_sr75", (sr_a >= 75.0) & (sr_b >= 75.0)),
        ("dev_both_sr85", (sr_a >= 85.0) & (sr_b >= 85.0)),
    ):
        acc, n_dec = directional_agreement(d_dev[mask], y_dev[mask])
        macc, n_mch = strong_pair_agreement(d_dev[mask], y_dev[mask])
        head_slices[sname] = {
            "n_rows": int(mask.sum()),
            "n_decided": n_dec,
            "dir_acc": round(acc, 4) if not math.isnan(acc) else None,
            "much_acc": round(macc, 4) if not math.isnan(macc) else None,
            "n_much": n_mch,
        }

    # 800+ / 900+ 离线纯度与招投标/长文/后缀泄漏检查
    leakage: Dict[str, Any] = {}
    for thr in (800, 900):
        idxs = np.flatnonzero(dev_page_mask & np.isfinite(levels_new) & (levels_new >= thr))
        if len(idxs) == 0:
            leakage[f"ge_{thr}"] = {"n_pages": 0}
            continue
        m_cnt = len(idxs)
        transact_rate = float(np.mean(T["rule_transact"][idxs] > 0.5)) if "rule_transact" in T else float("nan")
        gov_rate = float(np.mean(T["url_is_gov"][idxs] > 0.5))
        edu_rate = float(np.mean(T["url_is_edu"][idxs] > 0.5))
        ow_rate = float(np.mean(T["ow"][idxs] > 0.5))
        med_sr = float(np.nanmedian(T["sr"][idxs]))
        med_len = float(np.nanmedian(T["pure_text_len"][idxs]))
        promo_cnt = sum(1 for i in idxs if page_meta.get(urls[int(i)], {}).get("promotion") == "是")
        non_body_cnt = sum(
            1 for i in idxs
            if page_meta.get(urls[int(i)], {}).get("page_form", "实质正文页") not in ("实质正文页", "")
        )
        leakage[f"ge_{thr}"] = {
            "n_pages": m_cnt,
            "bidding_transact_rate_offline": round(transact_rate, 4) if not math.isnan(transact_rate) else None,
            "promotion_yes_rate": round(promo_cnt / m_cnt, 4),
            "non_body_form_rate": round(non_body_cnt / m_cnt, 4),
            "gov_suffix_rate": round(gov_rate, 4),
            "edu_suffix_rate": round(edu_rate, 4),
            "ow_rate": round(ow_rate, 4),
            "median_sr": round(med_sr, 1),
            "median_text_len": int(round(med_len)),
        }

    def fmt_page(idx: int, rank_no: Optional[int] = None) -> Dict[str, Any]:
        u = urls[idx]
        m = page_meta.get(u, {})
        title = str(records[idx].get("title", "") or "").replace("\t", " ").replace("\n", " ")[:44]
        row = {
            "host": str(hosts[idx]),
            "sr": None if math.isnan(T["sr"][idx]) else int(round(float(T["sr"][idx]))),
            "ow": int(T["ow"][idx] > 0.5),
            "adc": int(T["adc_raw"][idx]),
            "len": int(T["pure_text_len"][idx]),
            "old_npv": int(levels_old[idx]) if np.isfinite(levels_old[idx]) else None,
            "new_npv": int(levels_new[idx]) if np.isfinite(levels_new[idx]) else None,
            "raw_score": round(float(raw_scores[idx]), 4),
            "offline_is_bidding": int(T["rule_transact"][idx] > 0.5) if "rule_transact" in T else 0,
            "publisher_type": m.get("publisher_type", ""),
            "page_form": m.get("page_form", ""),
            "promotion": m.get("promotion", ""),
            "title": title,
        }
        if rank_no is not None:
            row["rank"] = rank_no
        return row

    dev_valid = np.flatnonzero(dev_page_mask & np.isfinite(raw_scores) & np.isfinite(levels_new))
    top_order = dev_valid[np.argsort(-raw_scores[dev_valid])[:top_k]]
    top_pages = [fmt_page(int(i), rank_no=k + 1) for k, i in enumerate(top_order)]

    # 现网 900+ 中在新模型下跌幅最大的 Top K 页（核查跌下去的是水页还是真权威页）
    old_head = np.flatnonzero(dev_page_mask & np.isfinite(levels_old) & (levels_old >= 900) & np.isfinite(levels_new))
    old_head_drops = []
    if len(old_head) > 0:
        deltas = levels_new[old_head] - levels_old[old_head]
        drop_ord = old_head[np.argsort(deltas)[:top_k]]
        for idx in drop_ord:
            r = fmt_page(int(idx))
            r["delta"] = int(levels_new[int(idx)] - levels_old[int(idx)])
            old_head_drops.append(r)

    return {
        "head_pair_slices": head_slices,
        "head_leakage_audit": leakage,
        "top20_highest_dev_pages": top_pages,
        "top20_old900_biggest_drops": old_head_drops,
    }

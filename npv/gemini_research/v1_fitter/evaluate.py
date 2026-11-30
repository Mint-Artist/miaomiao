#!/usr/bin/env python3
"""V1 全套验收评估模块：多切片指标、IPW 大盘加权、方差分解、1~1000 映射、语义分带、Top 30 涨跌审计与 Java LUT 导出。"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import ndtr

from ordinal_gam import ColSpec, OrdinalGAMModel, build_design_matrix, fit_scalar_ordinal_scale, ordinal_logloss

# ---------------------------------------------------------------- 1. 核心评测指标


def directional_agreement(d: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None, band: float = 0.0) -> Tuple[float, int]:
    """严格方向一致率（只看非 tie 对；分差 <= band 记 0.5）。"""
    keep = y != 0
    if not np.any(keep):
        return float("nan"), 0
    dk, yk = d[keep], y[keep]
    wk = np.ones(len(yk)) if w is None else np.asarray(w, float)[keep]
    ok = np.where(np.abs(dk) <= band, 0.5, ((dk > 0) == (yk > 0)).astype(float))
    return float(np.average(ok, weights=wk)), int(keep.sum())


def strong_pair_agreement(d: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> Tuple[float, int]:
    """仅看明确大幅领先的对子（A_much / B_much，|y|==2）的方向一致率。"""
    keep = np.abs(y) == 2
    if not np.any(keep):
        return float("nan"), 0
    dk, yk = d[keep], y[keep]
    wk = np.ones(len(yk)) if w is None else np.asarray(w, float)[keep]
    ok = ((dk > 0) == (yk > 0)).astype(float)
    return float(np.average(ok, weights=wk)), int(keep.sum())


def ordinal_within1_agreement(d: np.ndarray, y: np.ndarray, delta1: float, delta2: float, w: Optional[np.ndarray] = None) -> float:
    """将模型连续分差按 (delta1, delta2) 离散为五档后，与真实五档标签相差 <= 1 档的比例。"""
    pred = np.where(
        d >= delta2, 2,
        np.where(d >= delta1, 1, np.where(d <= -delta2, -2, np.where(d <= -delta1, -1, 0))),
    )
    ok = (np.abs(pred - y) <= 1).astype(float)
    if w is None:
        return float(np.mean(ok)) if len(ok) else float("nan")
    return float(np.average(ok, weights=w)) if len(ok) else float("nan")


def paired_host_bootstrap(
    d_new: np.ndarray,
    d_old: np.ndarray,
    y: np.ndarray,
    host_a: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """按 host 整簇重抽样，估计新减旧严格方向一致率的 95% 置信区间。"""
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
    """输出全局未加权、IPW 大盘加权、以及各子切片的完整评测指标。"""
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
    acc_much, n_much = strong_pair_agreement(d, y)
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

    # 按子集与跨站 sr 差档拆分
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


# ---------------------------------------------------------------- 2. 全量方差贡献分解


def weighted_quantile(x: np.ndarray, w: np.ndarray, qs: List[float]) -> List[float]:
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / max(float(w.sum()), 1e-12)
    return [float(x[o][min(int(np.searchsorted(cw, q)), len(x) - 1)]) for q in qs]


def variance_contributions(
    T: Dict[str, np.ndarray],
    model: OrdinalGAMModel,
    weights: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """计算全量样本上每项特征与每层（站点 / 页面 / 交互）的方差占比 Cov(g_j, s) / Var(s)。"""
    Z = build_design_matrix(T, model.cols)
    n = Z.shape[0]
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = w / max(float(w.sum()), 1e-12)
    s = Z @ model.theta
    s_c = s - float(np.dot(w, s))
    var_s = float(np.dot(w, s_c * s_c))

    term_order: List[str] = []
    term_idxs: Dict[str, List[int]] = defaultdict(list)
    term_layer: Dict[str, str] = {}
    for j, c in enumerate(model.cols):
        if c.term not in term_idxs:
            term_order.append(c.term)
            term_layer[c.term] = c.layer
        term_idxs[c.term].append(j)

    rows: List[Dict[str, Any]] = []
    layer_sum: Dict[str, float] = defaultdict(float)
    for t in term_order:
        idx = term_idxs[t]
        g = Z[:, idx] @ model.theta[idx]
        g_c = g - float(np.dot(w, g))
        share = float(np.dot(w, g_c * s_c) / var_s) if var_s > 1e-12 else 0.0
        lo, hi = weighted_quantile(g, w, [0.01, 0.99])
        rows.append({
            "term": t,
            "layer": term_layer[t],
            "var_share": round(share, 4),
            "span_p01_p99": round(hi - lo, 4),
        })
        layer_sum[term_layer[t]] += share

    rows.sort(key=lambda r: -abs(r["var_share"]))
    return rows, {k: round(v, 4) for k, v in layer_sum.items()}


# ---------------------------------------------------------------- 3. 截断逆正态 1~1000 映射与语义分带检查


def fit_level_map(
    scores: np.ndarray,
    weights: Optional[np.ndarray] = None,
    z_start: float = -2.0,
    z_end: float = 3.0,
    buckets: int = 1000,
) -> np.ndarray:
    """与现网 Java 完全一致的正态 [-2σ, +3σ] 面积切 1,000 段加权分位映射。"""
    w = np.ones(len(scores), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    ok = np.isfinite(scores)
    sc, wk = scores[ok], w[ok]
    o = np.argsort(-sc, kind="stable")
    s_desc = sc[o]
    cw = np.cumsum(wk[o]) / max(float(wk.sum()), 1e-12)
    z = z_start + (z_end - z_start) * np.arange(buckets - 1, -1, -1) / buckets
    top = (ndtr(z_end) - ndtr(z)) / (ndtr(z_end) - ndtr(z_start))
    k = np.minimum(np.searchsorted(cw, top - 1e-12), len(s_desc) - 1)
    thr = s_desc[k][::-1]
    return np.minimum.accumulate(thr[::-1])[::-1]


def map_to_level(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.maximum(1, np.searchsorted(thresholds, scores, side="right")).astype(int)


def semantic_band_report(
    levels_new: np.ndarray,
    levels_old: np.ndarray,
    page_meta: Dict[str, Dict[str, str]],
    urls: List[str],
) -> Dict[str, Any]:
    """用 2 万对副产物 publisher_type 与 page_form 检验新旧公式在 1~1000 分带上的真实落点。"""
    by_pub: Dict[str, List[int]] = defaultdict(list)
    by_form: Dict[str, List[int]] = defaultdict(list)
    by_promo: Dict[str, List[int]] = defaultdict(list)
    for i, u in enumerate(urls):
        m = page_meta.get(u)
        if not m:
            continue
        if m.get("publisher_type"):
            by_pub[m["publisher_type"]].append(i)
        if m.get("page_form"):
            by_form[m["page_form"]].append(i)
        if m.get("promotion"):
            by_promo[m["promotion"]].append(i)

    def summarize(group_dict: Dict[str, List[int]]) -> List[Dict[str, Any]]:
        rows = []
        for k, idxs in sorted(group_dict.items(), key=lambda kv: -len(kv[1])):
            arr_n = levels_new[idxs]
            arr_o = levels_old[idxs]
            ok_o = np.isfinite(arr_o)
            rows.append({
                "group": k,
                "n": len(idxs),
                "new_p10": int(np.percentile(arr_n, 10)),
                "new_p50": int(np.percentile(arr_n, 50)),
                "new_p90": int(np.percentile(arr_n, 90)),
                "new_ge800": round(float((arr_n >= 800).mean()), 3),
                "new_600_800": round(float(((arr_n >= 600) & (arr_n < 800)).mean()), 3),
                "new_400_600": round(float(((arr_n >= 400) & (arr_n < 600)).mean()), 3),
                "new_lt400": round(float((arr_n < 400).mean()), 3),
                "old_p50": int(np.percentile(arr_o[ok_o], 50)) if np.any(ok_o) else None,
            })
        return rows

    return {
        "by_publisher_type": summarize(by_pub),
        "by_page_form": summarize(by_form),
        "by_promotion": summarize(by_promo),
    }


# ---------------------------------------------------------------- 4. Top 30 涨分最多 & 跌分最多真实 URL 审计


def top_movers_audit(
    urls: List[str],
    hosts: np.ndarray,
    records: List[Dict[str, Any]],
    T: Dict[str, np.ndarray],
    levels_new: np.ndarray,
    levels_old: np.ndarray,
    page_meta: Dict[str, Dict[str, str]],
    top_k: int = 30,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ok = np.isfinite(levels_old) & np.isfinite(levels_new)
    idxs = np.flatnonzero(ok)
    if len(idxs) == 0:
        return [], []
    deltas = levels_new[idxs] - levels_old[idxs]

    def build_rows(chosen: np.ndarray) -> List[Dict[str, Any]]:
        out = []
        for idx in chosen:
            u = urls[idx]
            r = records[idx]
            m = page_meta.get(u, {})
            title = str(r.get("title", "") or "")[:40]
            out.append({
                "url": u,
                "host": str(hosts[idx]),
                "sr": None if math.isnan(T["sr"][idx]) else round(float(T["sr"][idx]), 1),
                "len": int(T["pure_text_len"][idx]),
                "old_npv": int(levels_old[idx]),
                "new_npv": int(levels_new[idx]),
                "delta": int(levels_new[idx] - levels_old[idx]),
                "page_form": m.get("page_form", ""),
                "publisher_type": m.get("publisher_type", ""),
                "promotion": m.get("promotion", ""),
                "title": title,
            })
        return out

    order = np.argsort(deltas)
    drops = idxs[order[:top_k]]
    gains = idxs[order[::-1][:top_k]]
    return build_rows(gains), build_rows(drops)


# ---------------------------------------------------------------- 5. 导出白盒 Java 查表与 JSON 资源包


def export_java_lut(model: OrdinalGAMModel, out_dir: str) -> Dict[str, Any]:
    """将学到的 1D/2D 分段权重导出为白盒查表 JSON 与可直接参考的 Java 伪代码。"""
    lut_1d_linear: Dict[str, Dict[str, Any]] = {}
    lut_1d_steps: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    lut_missing: Dict[str, float] = {}
    lut_2d: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for c, w in zip(model.cols, model.theta.tolist()):
        if abs(w) < 1e-9:
            continue
        if c.kind == "linear":
            lut_1d_linear[c.term] = {"layer": c.layer, "weight": round(w, 6)}
        elif c.kind == "step":
            lut_1d_steps[c.term].append({"edge": c.edge, "inc": round(w, 6)})
        elif c.kind == "missing":
            lut_missing[c.term] = round(w, 6)
        elif c.kind == "inter2d":
            lut_2d[c.term].append({
                "x": c.inter_x, "y": c.inter_y, "x_edge": c.x_edge, "y_edge": c.y_edge, "inc": round(w, 6),
            })

    # 把累积 step 展开成直观的区间值表
    step_tables: Dict[str, List[Dict[str, Any]]] = {}
    java_lines = [
        "// 自动导出：NPV V1 白盒 GA²M 静态权威分（纯静态分，时效衰减外置）",
        f"// 五档有序对比阈值: delta1={model.delta1:.4f}, delta2={model.delta2:.4f}",
        "double sAuth = 0.0;",
        "",
        "// 1. 线性特征项",
    ]
    for k, info in sorted(lut_1d_linear.items(), key=lambda kv: -abs(kv[1]["weight"])):
        java_lines.append(f"sAuth += ({info['weight']:+.5f}) * f_{k}; // [{info['layer']}]")

    java_lines.append("\n// 2. 一维单调分段查表（累积区间值）")
    for term, items in lut_1d_steps.items():
        items.sort(key=lambda d: d["edge"])
        acc = 0.0
        tbl = [{"range": f"< {items[0]['edge']:g}", "value": 0.0}]
        java_lines.append(f"// {term}:")
        for i, it in enumerate(items):
            acc += it["inc"]
            nxt = items[i + 1]["edge"] if i + 1 < len(items) else None
            rng = f"[{it['edge']:g}, {nxt:g})" if nxt is not None else f">= {it['edge']:g}"
            tbl.append({"range": rng, "edge": it["edge"], "value": round(acc, 6)})
            cond = f"f_{term} >= {it['edge']:g}" + (f" && f_{term} < {nxt:g}" if nxt is not None else "")
            java_lines.append(f"if ({cond}) sAuth += ({acc:+.5f});")
        step_tables[term] = tbl

    if lut_missing:
        java_lines.append("\n// 3. 缺失指示项")
        for k, v in lut_missing.items():
            java_lines.append(f"if (isMissing_{k}) sAuth += ({v:+.5f});")

    if lut_2d:
        java_lines.append("\n// 4. 二维交互查表（高 sr × 页面低质/特征）")
        for term, items in lut_2d.items():
            items.sort(key=lambda d: d["x_edge"])
            acc = 0.0
            java_lines.append(f"// {term}:")
            for i, it in enumerate(items):
                acc += it["inc"]
                nxt = items[i + 1]["x_edge"] if i + 1 < len(items) else None
                cond_x = f"f_{it['x']} >= {it['x_edge']:g}" + (f" && f_{it['x']} < {nxt:g}" if nxt is not None else "")
                java_lines.append(f"if ({cond_x} && f_{it['y']} >= {it['y_edge']:g}) sAuth += ({acc:+.5f});")

    java_lines.append("\n// 5. 查冻结 level_map.tsv -> 1~1000 级（外置时效衰减可在此前叠加）")
    java_lines.append("int npvLevel = lookupLevelMap(levelMapThresholds, sAuth);")

    payload = {
        "delta1": round(model.delta1, 6),
        "delta2": round(model.delta2, 6),
        "tau": {
            "site": model.tau_site, "page": model.tau_page, "inter": model.tau_inter, "u": model.tau_u,
        },
        "linear": lut_1d_linear,
        "step_tables": step_tables,
        "missing": lut_missing,
        "inter_2d": dict(lut_2d),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "java_lut_export.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "formula_ga2m.java.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(java_lines) + "\n")
    return payload

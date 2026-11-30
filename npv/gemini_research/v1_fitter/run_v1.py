#!/usr/bin/env python3
"""NPV V1 一键拟合与四方同台对比入口（原生五档有序对比 + 全量 pc/ugcq + Mundlak + GA²M + 浅层树上限）。

用法示例：
  python3 run_v1.py \
      --pairs prod_20k/master_20k_pairs.tsv \
      --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
      --snapshot prod_20k/master_20k_pages_snapshot.jsonl \
      --out prod_20k/v1_fit_out \
      [--population pool_112w_sample.jsonl] \
      [--old-test old_ranked_test_4034.tsv]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evaluate import (
    evaluate_model_slices,
    export_java_lut,
    fit_level_map,
    map_to_level,
    paired_host_bootstrap,
    semantic_band_report,
    top_movers_audit,
    variance_contributions,
)
from features import build_feature_table, load_pages_snapshot
from ordinal_gam import (
    ShallowTreeCeiling,
    build_design_matrix,
    build_gam_spec,
    expand_columns,
    fit_ordinal_gam,
    tune_ordinal_gam,
)

VERDICT_MAP = {
    "a_much": 2, "a_slight": 1, "tie": 0, "b_slight": -1, "b_much": -2,
    "a": 1, "b": -1,
}


def flip_verdict(v: int) -> int:
    return -v


def load_pairs_and_labels(
    pairs_path: str,
    labels_path: str,
    url_to_idx: Dict[str, int],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, str]], Dict[str, Any]]:
    """读取 master_20k_pairs.tsv 与 raw_labels_*.jsonl，双向原样展开并提取页面 6 维语义副产物。"""
    pair_meta: Dict[str, Dict[str, str]] = {}
    with open(pairs_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for r in reader:
            pair_meta[r["pair_id"].strip()] = {k: (v.strip() if isinstance(v, str) else "") for k, v in r.items()}

    ia, ib, y, splits, batches, subsets, sr_buckets = [], [], [], [], [], [], []
    # 页面语义副产物投票表（去重多对聚合）
    page_votes: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

    stats = Counter()
    with open(labels_path, encoding="utf-8") as f:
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
                rec = json.loads(s)
                stats["raw_rows"] += 1
                status = str(rec.get("status", "ok")).lower()
                if status not in ("ok", "success", ""):
                    stats["status_fail"] += 1
                    continue
                pid = str(rec.get("pair_id", "")).strip()
                pm = pair_meta.get(pid)
                if pm is None:
                    stats["missing_pair_meta"] += 1
                    continue
                ua, ub = pm["url_a"], pm["url_b"]
                if ua not in url_to_idx or ub not in url_to_idx:
                    stats["missing_url_in_snapshot"] += 1
                    continue

                parsed = rec.get("parsed") if isinstance(rec.get("parsed"), dict) else rec
                raw_v = str(parsed.get("verdict") or rec.get("raw_verdict") or rec.get("verdict") or "").strip().lower()
                order = str(rec.get("order", "AB")).strip().upper()

                # 收集单页语义副产物（无论是否 unjudgeable 均可收集）
                pa_meta = parsed.get("page_a") if isinstance(parsed.get("page_a"), dict) else {}
                pb_meta = parsed.get("page_b") if isinstance(parsed.get("page_b"), dict) else {}
                u_first, u_second = (ua, ub) if order == "AB" else (ub, ua)
                for u_target, p_obj in ((u_first, pa_meta), (u_second, pb_meta)):
                    for fld in ("page_form", "publisher_type", "publisher_fits_topic", "original", "promotion"):
                        val = p_obj.get(fld)
                        if isinstance(val, str) and val.strip():
                            page_votes[u_target][fld][val.strip()] += 1

                if raw_v in ("unjudgeable", "not_comparable", "na", ""):
                    stats["unjudgeable"] += 1
                    continue
                if raw_v not in VERDICT_MAP:
                    stats["unknown_verdict"] += 1
                    continue

                yv = VERDICT_MAP[raw_v]
                if order == "BA":
                    yv = flip_verdict(yv)

                ia.append(url_to_idx[ua])
                ib.append(url_to_idx[ub])
                y.append(yv)
                splits.append(pm.get("split", "train"))
                batches.append(int(pm.get("batch", "1") or 1))
                sub = pm.get("type") or pm.get("subset") or "unknown"
                if pm.get("purpose") == "slice":
                    sub = pm.get("subset") or pm.get("type") or "slice"
                subsets.append(sub)
                sr_buckets.append(pm.get("sr_gap_bucket", ""))
                stats["kept_rows"] += 1
        else:
            # 兼容 TSV 格式标签文件
            reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            for rec in reader:
                stats["raw_rows"] += 1
                pid = str(rec.get("pair_id", "")).strip()
                pm = pair_meta.get(pid, rec)
                ua, ub = pm.get("url_a", "").strip(), pm.get("url_b", "").strip()
                if ua not in url_to_idx or ub not in url_to_idx:
                    stats["missing_url_in_snapshot"] += 1
                    continue
                raw_v = str(rec.get("verdict") or rec.get("raw_verdict") or rec.get("pref") or "").strip().lower()
                order = str(rec.get("order", "AB")).strip().upper()
                if raw_v not in VERDICT_MAP:
                    stats["unjudgeable"] += 1
                    continue
                yv = VERDICT_MAP[raw_v]
                if order == "BA":
                    yv = flip_verdict(yv)
                ia.append(url_to_idx[ua])
                ib.append(url_to_idx[ub])
                y.append(yv)
                splits.append(pm.get("split", "train"))
                batches.append(int(pm.get("batch", "1") or 1))
                subsets.append(pm.get("type") or pm.get("subset") or "unknown")
                sr_buckets.append(pm.get("sr_gap_bucket", ""))
                stats["kept_rows"] += 1

    # 聚合每页多数票语义标签
    page_semantic: Dict[str, Dict[str, str]] = {}
    for u, flds in page_votes.items():
        page_semantic[u] = {fld: cnt.most_common(1)[0][0] for fld, cnt in flds.items() if cnt}

    data = {
        "ia": np.array(ia, dtype=int),
        "ib": np.array(ib, dtype=int),
        "y": np.array(y, dtype=int),
        "split": np.array(splits, dtype=object),
        "batch": np.array(batches, dtype=int),
        "subset": np.array(subsets, dtype=object),
        "sr_bucket": np.array(sr_buckets, dtype=object),
    }
    return data, page_semantic, dict(stats)


def compute_ipw_weights(
    sr_pages: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    pop_sr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """按 20 个 sr 层估算逆概率大盘权重，将均衡分层抽样还原到全量 sr 分布。"""
    if pop_sr is None or len(pop_sr) == 0:
        return np.ones(len(ia), dtype=float)
    def tier(x):
        return np.clip(np.floor((np.nan_to_num(x, nan=50.0) - 1e-9) / 5.0), 0, 19).astype(int)
    t_pop = tier(pop_sr)
    pop_freq = np.bincount(t_pop, minlength=20).astype(float)
    pop_freq = (pop_freq + 1.0) / (pop_freq.sum() + 20.0)

    t_samp = tier(sr_pages[np.concatenate([ia, ib])])
    samp_freq = np.bincount(t_samp, minlength=20).astype(float)
    samp_freq = (samp_freq + 1.0) / (samp_freq.sum() + 20.0)

    ratio = np.clip(pop_freq / samp_freq, 0.1, 10.0)
    wa = ratio[tier(sr_pages[ia])]
    wb = ratio[tier(sr_pages[ib])]
    w = np.sqrt(wa * wb)
    return w / max(float(np.mean(w)), 1e-12)


def render_markdown_report(summary: Dict[str, Any]) -> str:
    lines = [
        "# NPV V1 真实数据四方同台拟合与诊断报告",
        "",
        "## 1. 数据与特征体检",
        f"- 快照页面数：**{summary['feature_audit']['n_pages']:,}**，去重 host：**{summary['feature_audit']['n_hosts']:,}**",
        f"- 标签展开行数（AB/BA 双向）：有效 **{summary['label_stats'].get('kept_rows', 0):,}** / 原始 {summary['label_stats'].get('raw_rows', 0):,}（unjudgeable: {summary['label_stats'].get('unjudgeable', 0)}）",
        f"- 跨划分 host 泄漏检查：**{summary['split_leakage_hosts']}**（必须为 0）",
        f"- 有效入模独立 `pc` 位：**{len(summary['feature_audit']['active_pc_bits'])} 个**（`bit 18` 命中数：{summary['feature_audit']['bit18_count']}）",
        f"- `ugcq` 分布：`{summary['feature_audit']['ugcq_distribution']}`",
        "",
        "## 2. 四方同台核心指标对比（Dev 与锁定 Test）",
        "",
        "### 2.1 Dev 集（用于选型与调参）",
        "| 模型 | 全局方向一致率 | `much` 一致率 | ±1 档一致率 | 五档 LogLoss | IPW 大盘一致率 | 站内一致率 | 跨站一致率 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname in ("baseline_online_npv", "v1a_legacy_reweight", "v1b1_gam", "v1b2_ga2m", "v1c_tree_ceiling"):
        r = summary["dev_eval"].get(mname)
        if not r:
            continue
        ov = r["overall"]
        ipw = r.get("overall_ipw", {}).get("dir_acc_ipw", "—")
        ins = r["slices"].get("subset:in_site", {}).get("dir_acc", "—")
        crs = r["slices"].get("subset:cross_random", {}).get("dir_acc", "—")
        lines.append(
            f"| `{mname}` | {ov['dir_acc']:.4f} | {ov['much_acc']:.4f} | {ov['within1_acc']:.4f} | "
            f"{ov['logloss']:.4f} | {ipw} | {ins} | {crs} |"
        )

    lines += [
        "",
        "### 2.2 锁定 Test 集（终评一次，按 host 隔离）",
        "| 模型 | 全局方向一致率 | `much` 一致率 | ±1 档一致率 | 五档 LogLoss | 站内一致率 | 跨站一致率 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname in ("baseline_online_npv", "v1a_legacy_reweight", "v1b1_gam", "v1b2_ga2m", "v1c_tree_ceiling"):
        r = summary["test_eval"].get(mname)
        if not r:
            continue
        ov = r["overall"]
        ins = r["slices"].get("subset:in_site", {}).get("dir_acc", "—")
        crs = r["slices"].get("subset:cross_random", {}).get("dir_acc", "—")
        lines.append(
            f"| `{mname}` | {ov['dir_acc']:.4f} | {ov['much_acc']:.4f} | {ov['within1_acc']:.4f} | "
            f"{ov['logloss']:.4f} | {ins} | {crs} |"
        )

    if summary.get("bootstrap_ga2m_vs_baseline"):
        b = summary["bootstrap_ga2m_vs_baseline"]
        lines.append(
            f"\n> **Test 配对整簇 Bootstrap（`v1b2_ga2m` − `现网 baseline`）**："
            f"`{b['diff']:+.4f}`，95% 区间 `[{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}]`"
        )

    lines += [
        "",
        "## 3. 数据量收敛学习曲线（`v1b2_ga2m` 在 Dev 上）",
        "| 训练批次 | 训练行数 | Dev 方向一致率 | Dev 五档 LogLoss | 站点层方差占比 | 页面层方差占比 | 交互层方差占比 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lc in summary.get("learning_curve", []):
        ls = lc["layer_shares"]
        lines.append(
            f"| {lc['stage']} | {lc['n_train_rows']:,} | {lc['dev_dir_acc']:.4f} | {lc['dev_logloss']:.4f} | "
            f"{ls.get('站点', 0):.1%} | {ls.get('页面', 0):.1%} | {ls.get('交互', 0):.1%} |"
        )

    lines += [
        "",
        "## 4. 全量方差贡献分解（`v1b2_ga2m` Top 15 特征）",
        f"- **各层合计**：`{summary['variance_layers']}`",
        "",
        "| 特征 | 层 | 方差占比 | P1~P99 分值跨度 |",
        "| --- | :---: | :---: | :---: |",
    ]
    for row in summary["variance_terms"][:15]:
        lines.append(f"| `{row['term']}` | {row['layer']} | {row['var_share']:.1%} | {row['span_p01_p99']:.3f} |")

    sem = summary.get("semantic_bands", {})
    if sem.get("by_publisher_type"):
        lines += [
            "",
            "## 5. 1~1000 映射语义分带校验（基于 2 万对副产物）",
            "| 发布者类型 | 页数 | 新 P10 / P50 / P90 | 旧 P50 | ≥800 | 600~800 | 400~600 | <400 |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in sem["by_publisher_type"]:
            lines.append(
                f"| {r['group']} | {r['n']} | {r['new_p10']} / **{r['new_p50']}** / {r['new_p90']} | "
                f"{r['old_p50']} | {r['new_ge800']:.1%} | {r['new_600_800']:.1%} | {r['new_400_600']:.1%} | {r['new_lt400']:.1%} |"
            )

    if summary.get("top_drops"):
        lines += [
            "",
            "## 6. Top 10 跌分最多真实页面抽览（完整 Top 30 见 `top_movers.json`）",
            "| host | sr | 字数 | 旧 NPV → 新 NPV (差) | page_form | promotion | 标题 |",
            "| --- | :---: | :---: | :---: | :---: | :---: | --- |",
        ]
        for r in summary["top_drops"][:10]:
            lines.append(
                f"| `{r['host']}` | {r['sr']} | {r['len']} | {r['old_npv']} → **{r['new_npv']}** ({r['delta']:+d}) | "
                f"{r['page_form']} | {r['promotion']} | {r['title']} |"
            )

    return "\n".join(lines) + "\n"


def run_pipeline(
    pairs_path: str,
    labels_path: str,
    snapshot_path: str,
    out_dir: str,
    population_path: Optional[str] = None,
    seed: int = 42,
    min_pc_bit_count: int = 30,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    records = load_pages_snapshot(snapshot_path)
    T, urls, hosts, feat_audit, host_stats = build_feature_table(
        records, min_pc_bit_count=min_pc_bit_count,
    )
    url_to_idx = {u: i for i, u in enumerate(urls)}
    data, page_semantic, label_stats = load_pairs_and_labels(pairs_path, labels_path, url_to_idx)

    # 切分掩码（仅主集 batch > 0 参与主训练/评估；batch == 0 痛点切片单独统计）
    is_main = data["batch"] > 0
    tr_m = is_main & (data["split"] == "train")
    dv_m = is_main & (data["split"] == "dev")
    te_m = is_main & (data["split"] == "test")
    sl_m = data["batch"] == 0

    # 严格验证 host 零跨划分泄漏
    tr_hosts = set(hosts[np.concatenate([data["ia"][tr_m], data["ib"][tr_m]])])
    te_hosts = set(hosts[np.concatenate([data["ia"][te_m], data["ib"][te_m]])])
    dv_hosts = set(hosts[np.concatenate([data["ia"][dv_m], data["ib"][dv_m]])])
    leak_hosts = len((tr_hosts & te_hosts) | (tr_hosts & dv_hosts) | (dv_hosts & te_hosts))

    train_page_idx = np.unique(np.concatenate([data["ia"][tr_m], data["ib"][tr_m]]))
    w_all = np.ones(len(data["y"]), dtype=float)

    # 全量池（用于 IPW、方差分解与 1~1000 映射；若未提供单独池则退回快照本身）
    if population_path and os.path.exists(population_path):
        pop_records = load_pages_snapshot(population_path)
        T_pop, _, _, _, _ = build_feature_table(
            pop_records, host_stats=host_stats, spr_max=feat_audit["spr_max"],
            active_pc_bits=feat_audit["active_pc_bits"],
        )
    else:
        T_pop = T

    ipw_dev = compute_ipw_weights(T["sr"], data["ia"][dv_m], data["ib"][dv_m], T_pop["sr"])
    ipw_test = compute_ipw_weights(T["sr"], data["ia"][te_m], data["ib"][te_m], T_pop["sr"])

    # ---------- 拟合 4 套候选模型 + 基线 ----------
    models_scores: Dict[str, Tuple[np.ndarray, Optional[float], Optional[float]]] = {}

    # 0. 基线：现网线上 npv（缺省回退 npv_ori 或 sr）
    base_sc = np.where(np.isfinite(T["__online_npv__"]), T["__online_npv__"], T["__npv_ori__"])
    if not np.any(np.isfinite(base_sc)):
        base_sc = T["sr"]
    models_scores["baseline_online_npv"] = (base_sc, None, None)

    # 1. V1-a: 保结构重拟合
    spec_v1a = build_gam_spec(T, train_page_idx, mode="legacy_reweight")
    cols_v1a = expand_columns(spec_v1a, T, train_page_idx)
    Z_v1a = build_design_matrix(T, cols_v1a)
    m_v1a, hist_v1a = tune_ordinal_gam(
        Z_v1a, cols_v1a,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_all[tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_all[dv_m],
        hosts,
    )
    models_scores["v1a_legacy_reweight"] = (m_v1a.score_matrix(Z_v1a), m_v1a.delta1, m_v1a.delta2)

    # 2. V1-b1: 全量特征纯加法单调 GAM
    spec_gam = build_gam_spec(T, train_page_idx, mode="gam", active_pc_bits=feat_audit["active_pc_bits"])
    cols_gam = expand_columns(spec_gam, T, train_page_idx)
    Z_gam = build_design_matrix(T, cols_gam)
    m_gam, hist_gam = tune_ordinal_gam(
        Z_gam, cols_gam,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_all[tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_all[dv_m],
        hosts,
    )
    models_scores["v1b1_gam"] = (m_gam.score_matrix(Z_gam), m_gam.delta1, m_gam.delta2)

    # 3. V1-b2: 主力白盒 GA²M（1D 单调查表 + 核心 2D 交互表）
    spec_ga2m = build_gam_spec(T, train_page_idx, mode="ga2m", active_pc_bits=feat_audit["active_pc_bits"])
    cols_ga2m = expand_columns(spec_ga2m, T, train_page_idx)
    Z_ga2m = build_design_matrix(T, cols_ga2m)
    m_ga2m, hist_ga2m = tune_ordinal_gam(
        Z_ga2m, cols_ga2m,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_all[tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_all[dv_m],
        hosts,
    )
    models_scores["v1b2_ga2m"] = (m_ga2m.score_matrix(Z_ga2m), m_ga2m.delta1, m_ga2m.delta2)

    # 4. V1-c: 浅层树上限参考
    tree_feats = [
        k for k in T.keys()
        if not k.startswith("__") and k != "pure_text_len"
    ]
    tree = ShallowTreeCeiling(max_depth=3, seed=seed).fit(
        T, tree_feats,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
    )
    models_scores["v1c_tree_ceiling"] = (tree.score(T), tree.delta1, tree.delta2)

    # ---------- 评估 Dev / Test / 痛点切片 ----------
    dev_eval: Dict[str, Any] = {}
    test_eval: Dict[str, Any] = {}
    slice_eval: Dict[str, Any] = {}
    for name, (sc, d1, d2) in models_scores.items():
        dev_eval[name] = evaluate_model_slices(
            sc, data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
            data["subset"][dv_m], data["sr_bucket"][dv_m], ipw_dev, d1, d2,
        )
        if np.any(te_m):
            test_eval[name] = evaluate_model_slices(
                sc, data["ia"][te_m], data["ib"][te_m], data["y"][te_m],
                data["subset"][te_m], data["sr_bucket"][te_m], ipw_test, d1, d2,
            )
        if np.any(sl_m):
            slice_eval[name] = evaluate_model_slices(
                sc, data["ia"][sl_m], data["ib"][sl_m], data["y"][sl_m],
                data["subset"][sl_m], data["sr_bucket"][sl_m], None, d1, d2,
            )

    boot_res = None
    if np.any(te_m):
        sc_new = models_scores["v1b2_ga2m"][0]
        sc_old = models_scores["baseline_online_npv"][0]
        ok_b = np.isfinite(sc_old[data["ia"][te_m]]) & np.isfinite(sc_old[data["ib"][te_m]])
        if np.any(ok_b):
            ia_t = data["ia"][te_m][ok_b]
            ib_t = data["ib"][te_m][ok_b]
            y_t = data["y"][te_m][ok_b]
            diff, lo, hi = paired_host_bootstrap(
                sc_new[ia_t] - sc_new[ib_t], sc_old[ia_t] - sc_old[ib_t], y_t, hosts[ia_t], seed=seed,
            )
            boot_res = {"diff": round(diff, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}

    # ---------- 5k / 10k / 20k 学习曲线 ----------
    learning_curve = []
    for stage_name, max_b in (("Batch 1 (5k)", 1), ("Batch 1+2 (10k)", 2), ("Full (20k)", 99)):
        sub_tr = tr_m & (data["batch"] <= max_b)
        if int(sub_tr.sum()) < 50:
            continue
        ml = fit_ordinal_gam(
            Z_ga2m, cols_ga2m,
            data["ia"][sub_tr], data["ib"][sub_tr], data["y"][sub_tr], w_all[sub_tr],
            hosts, m_ga2m.tau_site, m_ga2m.tau_page, m_ga2m.tau_inter, m_ga2m.tau_u,
        )
        ev = evaluate_model_slices(
            ml.score_matrix(Z_ga2m), data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
            data["subset"][dv_m], data["sr_bucket"][dv_m], None, ml.delta1, ml.delta2,
        )
        _, l_shares = variance_contributions(T_pop, ml)
        learning_curve.append({
            "stage": stage_name,
            "n_train_rows": int(sub_tr.sum()),
            "dev_dir_acc": ev["overall"]["dir_acc"],
            "dev_logloss": ev["overall"]["logloss"],
            "layer_shares": l_shares,
        })

    # ---------- 用 Train+Dev 全量重训最终可上线 GA²M（仅用于最终导出，不污染 Test 评估） ----------
    var_terms, var_layers = variance_contributions(T_pop, m_ga2m)
    pop_scores = m_ga2m.score(T_pop)
    thr = fit_level_map(pop_scores)
    with open(os.path.join(out_dir, "level_map.tsv"), "w", encoding="utf-8") as f:
        f.write("# method: v1_ga2m_truncated_normal_-2_3\nlevel\tmin_score\n")
        for lv_i, tval in enumerate(thr.tolist(), 1):
            f.write(f"{lv_i}\t{tval!r}\n")

    snap_scores_new = models_scores["v1b2_ga2m"][0]
    snap_levels_new = map_to_level(snap_scores_new, thr)
    snap_levels_old = T["__online_npv__"]
    if not np.any(np.isfinite(snap_levels_old)):
        old_thr = fit_level_map(base_sc)
        snap_levels_old = map_to_level(base_sc, old_thr).astype(float)

    sem_bands = semantic_band_report(snap_levels_new, snap_levels_old, page_semantic, urls)
    top_gains, top_drops = top_movers_audit(
        urls, hosts, records, T, snap_levels_new, snap_levels_old, page_semantic, top_k=30,
    )
    export_java_lut(m_ga2m, out_dir)

    summary = {
        "feature_audit": feat_audit,
        "label_stats": label_stats,
        "split_leakage_hosts": leak_hosts,
        "tree_backend": tree.backend,
        "tuning_history": {"v1a": hist_v1a, "gam": hist_gam, "ga2m": hist_ga2m},
        "dev_eval": dev_eval,
        "test_eval": test_eval,
        "slice_eval": slice_eval,
        "bootstrap_ga2m_vs_baseline": boot_res,
        "learning_curve": learning_curve,
        "variance_layers": var_layers,
        "variance_terms": var_terms,
        "semantic_bands": sem_bands,
        "top_gains": top_gains,
        "top_drops": top_drops,
    }

    with open(os.path.join(out_dir, "v1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "top_movers.json"), "w", encoding="utf-8") as f:
        json.dump({"top_gains": top_gains, "top_drops": top_drops}, f, ensure_ascii=False, indent=2)
    md = render_markdown_report(summary)
    with open(os.path.join(out_dir, "v1_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", required=True, help="master_20k_pairs.tsv 路径")
    ap.add_argument("--labels", required=True, help="raw_labels_hydrogen_v2_1_1.jsonl 路径")
    ap.add_argument("--snapshot", required=True, help="master_20k_pages_snapshot.jsonl 路径")
    ap.add_argument("--population", default=None, help="可选：全量随机样本快照，用于方差分解与 1~1000 映射")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--min-pc-count", type=int, default=30, help="独立 pc 位最小命中页数")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    summary = run_pipeline(a.pairs, a.labels, a.snapshot, a.out, a.population, a.seed, a.min_pc_count)
    print(f"V1 拟合完成 -> {a.out}/v1_report.md | tree_backend={summary['tree_backend']}")
    for m, r in summary["test_eval"].items():
        ov = r["overall"]
        print(f"  [TEST] {m:<22s} dir_acc={ov['dir_acc']:.4f} much={ov['much_acc']:.4f} logloss={ov['logloss']:.4f}")


if __name__ == "__main__":
    main()

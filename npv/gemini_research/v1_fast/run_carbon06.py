#!/usr/bin/env python3
"""NPV Carbon-06 一键主控入口（同时覆盖 Stage 1 零调用直出主力版 & Stage 2 小样本档位校准版）。

Stage 1（零大模型调用，约 1~2 分钟直出可上线候选公式与全套分层验收）：
  python3 npv/gemini_research/v1_fast/run_carbon06.py \
      --pairs prod_20k/master_20k_pairs.tsv \
      --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
      --snapshot prod_20k/master_20k_pages_full.jsonl \
      --population prod_20k/pop_sample_100k.jsonl \
      --out round06/stage1

Stage 2（接入 3,500 页轻量单页档位标注后，完成真实五档验收、定级甲/乙对比与联合微调）：
  python3 npv/gemini_research/v1_fast/run_carbon06.py \
      --pairs prod_20k/master_20k_pairs.tsv \
      --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
      --snapshot prod_20k/master_20k_pages_full.jsonl \
      --population prod_20k/pop_sample_100k.jsonl \
      --tiers round06/raw_tier_labels_fast.jsonl \
      --empty-pop round06/pop_empty_lt50.jsonl \
      --out round06/stage2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evaluate import (
    audit_raw_pair_features,
    bunching_and_tie_audit,
    column_audit_table,
    evaluate_margin_bands,
    evaluate_model_slices,
    evaluate_true_tiers,
    export_fast_java,
    fit_level_map_normal,
    fit_level_map_tier,
    map_to_level,
    paired_host_bootstrap,
    sample_spotcheck_pages,
    semantic_cohort_and_band_report,
    variance_contributions,
)
from features import build_feature_table, build_host_stats_from_records, load_pages_snapshot
from models import (
    LEGACY_ONLINE,
    build_design_matrix,
    build_fast_spec,
    expand_and_filter_columns,
    fit_fast_gam,
    fit_legacy_refit,
    prepare_legacy_arrays,
    score_legacy_formula,
    tune_fast_gam,
)
from tier_pack import host_split, load_tier_labels

VERDICT_MAP = {
    "a_much": 2, "a_slight": 1, "tie": 0, "b_slight": -1, "b_much": -2,
    "a": 1, "b": -1,
}


def load_pairs_and_labels(
    pairs_path: str,
    labels_path: str,
    url_to_idx: Dict[str, int],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, str]], Dict[str, Any]]:
    pair_meta: Dict[str, Dict[str, str]] = {}
    with open(pairs_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for r in reader:
            pair_meta[r["pair_id"].strip()] = {k: (v.strip() if isinstance(v, str) else "") for k, v in r.items()}

    ia, ib, y, splits, batches, subsets, sr_buckets = [], [], [], [], [], [], []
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
                    yv = -yv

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
                    yv = -yv
                ia.append(url_to_idx[ua])
                ib.append(url_to_idx[ub])
                y.append(yv)
                splits.append(pm.get("split", "train"))
                batches.append(int(pm.get("batch", "1") or 1))
                subsets.append(pm.get("type") or pm.get("subset") or "unknown")
                sr_buckets.append(pm.get("sr_gap_bucket", ""))
                stats["kept_rows"] += 1

    page_semantic: Dict[str, Dict[str, str]] = {}
    for u, flds in page_votes.items():
        page_semantic[u] = {fld: cnt.most_common(1)[0][0] for fld, cnt in flds.items() if cnt}

    return {
        "ia": np.array(ia, dtype=int),
        "ib": np.array(ib, dtype=int),
        "y": np.array(y, dtype=int),
        "split": np.array(splits, dtype=object),
        "batch": np.array(batches, dtype=int),
        "subset": np.array(subsets, dtype=object),
        "sr_bucket": np.array(sr_buckets, dtype=object),
    }, page_semantic, dict(stats)


def compute_ipw_weights(
    sr_pages: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    pop_sr: Optional[np.ndarray] = None,
) -> np.ndarray:
    if pop_sr is None or len(pop_sr) == 0:
        return np.ones(len(ia), dtype=float)

    def tier(x: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((np.nan_to_num(x, nan=50.0) - 1e-9) / 5.0), 0, 19).astype(int)

    pop_freq = np.bincount(tier(pop_sr), minlength=20).astype(float)
    pop_freq = (pop_freq + 1.0) / (pop_freq.sum() + 20.0)
    samp_freq = np.bincount(tier(sr_pages[np.concatenate([ia, ib])]), minlength=20).astype(float)
    samp_freq = (samp_freq + 1.0) / (samp_freq.sum() + 20.0)
    ratio = np.clip(pop_freq / samp_freq, 0.1, 10.0)
    w = np.sqrt(ratio[tier(sr_pages[ia])] * ratio[tier(sr_pages[ib])])
    return w / max(float(np.mean(w)), 1e-12)


def inject_oracle_semantic_columns(
    T: Dict[str, np.ndarray],
    urls: List[str],
    page_semantic: Dict[str, Dict[str, str]],
) -> List[str]:
    """仅供 Part D1 上限试验使用：把判官 5 维副产物编码为 0/1 特征（绝不进入任何可上线模型）。"""
    n = len(urls)
    cols_map = {
        "sem_promo_yes": lambda m: m.get("promotion") == "是",
        "sem_form_list": lambda m: m.get("page_form") == "列表或聚合页",
        "sem_form_nav": lambda m: m.get("page_form") == "导航或目录页",
        "sem_form_sparse": lambda m: m.get("page_form") == "稀疏产品或参数页",
        "sem_form_tool": lambda m: m.get("page_form") in ("工具或空白模板页", "不可识别脏页"),
        "sem_fits_no": lambda m: m.get("publisher_fits_topic") == "否",
        "sem_repost": lambda m: m.get("original") == "转载",
        "sem_pub_gov": lambda m: m.get("publisher_type") == "政府或事业单位",
        "sem_pub_inst": lambda m: m.get("publisher_type") == "行业或专业机构",
        "sem_pub_corp": lambda m: m.get("publisher_type") == "企业官方",
        "sem_pub_media": lambda m: m.get("publisher_type") == "新闻媒体",
        "sem_pub_self": lambda m: m.get("publisher_type") == "个人或自媒体",
        "sem_pub_ugc_agg": lambda m: m.get("publisher_type") in ("用户生成内容", "聚合或采集"),
    }
    added: List[str] = []
    for cname, fn in cols_map.items():
        arr = np.zeros(n, dtype=float)
        for i, u in enumerate(urls):
            meta = page_semantic.get(u)
            if meta and fn(meta):
                arr[i] = 1.0
        T[cname] = arr
        added.append(cname)
    return added


def evaluate_doc_rules_vs_judge(
    T: Dict[str, np.ndarray],
    urls: List[str],
    page_tiers: Dict[str, Dict[str, Any]],
    split_mask: np.ndarray,
) -> Dict[str, Any]:
    """当有单页标注 doc_type 时，评估 F1 规则特征对判官 doc_type 的准确率与召回率。"""
    idxs = [i for i in range(len(urls)) if split_mask[i] and urls[i] in page_tiers]
    if not idxs:
        return {}
    formal_set = {"政策法规或标准", "正式公告或披露文件", "统计数据或报告", "研究论文或专业指南"}
    y_fm = np.array([1 if page_tiers[urls[i]]["doc_type"] in formal_set else 0 for i in idxs])
    y_tr = np.array([1 if page_tiers[urls[i]]["doc_type"] == "事务性公告" else 0 for i in idxs])
    y_rt = np.array([1 if page_tiers[urls[i]]["doc_type"] == "工作或活动动态" else 0 for i in idxs])

    out = {}
    for name, pred_col, truth in (
        ("rule_formal", T["rule_formal"][idxs] > 0.5, y_fm),
        ("rule_transact", T["rule_transact"][idxs] > 0.5, y_tr),
        ("rule_routine", T["rule_routine"][idxs] > 0.5, y_rt),
        ("url_only_formal", np.maximum(T["url_is_pdf_or_doc"][idxs], T["url_is_disclosure_path"][idxs]) > 0.5, y_fm),
        ("url_only_transact", T["url_is_transact_path"][idxs] > 0.5, y_tr),
    ):
        tp = int(np.sum(pred_col & (truth == 1)))
        n_pred = int(np.sum(pred_col))
        n_pos = int(np.sum(truth == 1))
        out[name] = {
            "n_pred": n_pred,
            "n_truth_pos": n_pos,
            "precision": round(tp / n_pred, 4) if n_pred else None,
            "recall": round(tp / n_pos, 4) if n_pos else None,
        }
    return out


def save_level_map_tsv(path: str, thresholds: np.ndarray, header_comment: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {header_comment}\nlevel\tmin_score\n")
        for lv_i, tval in enumerate(thresholds.tolist(), 1):
            f.write(f"{lv_i}\t{tval!r}\n")


def save_url_intervals_tsv(path: str, cum_ratios: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# cumulative_top_rank_ratio (index 0 -> level 1000 upper=0.0; index 1000 -> level 1 lower=1.0)\nidx\tcum_ratio\n")
        for idx, r in enumerate(cum_ratios.tolist()):
            f.write(f"{idx}\t{r:.8f}\n")


def render_report_md(summary: Dict[str, Any]) -> str:
    lines = [
        "# NPV Carbon-06 快速上线版修复、分层验收与档位校准自动报告",
        "",
        "## 1. 数据底数与全池口径体检（严禁触碰 Test，本报告仅含 Train / Dev / Population）",
        f"- 快照页数：**{summary['snapshot_audit']['n_pages']:,}**（host: **{summary['snapshot_audit']['n_hosts']:,}**），跨划分 host 泄漏：**{summary['split_leakage_hosts']}**",
        f"- 全量池页数：**{summary['population_audit']['n_pages']:,}**（全量池页面命中快照 6,525 站点的比例：`{summary['pop_in_snapshot_hosts_rate']:.2%}`；本轮 `host_stats` 已统一改为全量池统计）",
        f"- 短正文占比（快照 / 全量池）：`<150字` = `{summary['snapshot_audit']['short_rates']['lt150']:.2%}` / `{summary['population_audit']['short_rates']['lt150']:.2%}`；`<300字` = `{summary['snapshot_audit']['short_rates']['lt300']:.2%}` / `{summary['population_audit']['short_rates']['lt300']:.2%}`",
        f"- `v1_ga2m_fix` 因训练支撑不足自动剔除的稀疏列数：**{len(summary['dropped_columns']['v1_ga2m_fix'])}** 列（彻底杜绝 5 页命中爆出 −6.93/−10.22）",
        "",
        "## 2. Dev 集核心两两比较指标同台对比",
        "| 模型 | 说明 | Dev 方向一致率 | `much` 一致率 | ±1 档 | 五档 LogLoss | IPW 大盘 | 站内 | 跨站 | 软文切片 | 跨界政务切片 |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    model_desc = {
        "baseline_online_npv": "现网线上 NPV",
        "legacy_refit": "老Java形式只改20常数",
        "v1_gam_fix": "修复版1D单调折线表(纯线上字段)",
        "v1_ga2m_fix": "**主力上线候选**(1D+2D交互,纯线上字段)",
        "v1_ga2m_doc": "主力+标题/MDC文件规则(条件上线)",
        "v1_ga2m_joint": "Stage2单页档位联合微调版",
        "oracle_d1_semantic": "⚠️上限参考(含判官5维语义,禁上线)",
    }
    for mname in (
        "baseline_online_npv", "legacy_refit", "v1_gam_fix",
        "v1_ga2m_fix", "v1_ga2m_doc", "v1_ga2m_joint", "oracle_d1_semantic",
    ):
        ev = summary["dev_eval"].get(mname)
        if not ev:
            continue
        ov = ev["overall"]
        ipw = ev.get("overall_ipw", {}).get("dir_acc_ipw", "—")
        ins = ev["slices"].get("subset:in_site", {}).get("dir_acc", "—")
        crs = ev["slices"].get("subset:cross_random", {}).get("dir_acc", "—")
        sl = summary["slice_eval"].get(mname, {}).get("slices", {})
        ad_s = sl.get("subset:slice_ad_soft", {}).get("dir_acc", "—")
        gv_s = sl.get("subset:slice_cross_gov", {}).get("dir_acc", "—")
        lines.append(
            f"| `{mname}` | {model_desc.get(mname, '')} | **{ov['dir_acc']:.4f}** | {ov['much_acc']:.4f} | "
            f"{ov['within1_acc']:.4f} | {ov['logloss']:.4f} | {ipw} | {ins} | {crs} | {ad_s} | {gv_s} |"
        )

    lines += [
        "",
        "## 3. 带分差层级的一致率（Dev 集，1~1000 等级，拒绝『赢 1 分也算对』）",
        "| 模型（定级甲） | `(T1=30, T2=100)` 保底达标 / 严格对号 | `(T1=50, T2=150)` 保底达标 / 严格对号 | `(T1=50, T2=150)` 决断对领先≥50 | `(T1=50, T2=150)` 大胜对领先≥150 |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    for mname, mb in summary["margin_bands_normal"].items():
        b30 = mb["T1=30_T2=100"]["overall"]
        b50 = mb["T1=50_T2=150"]["overall"]
        lines.append(
            f"| `{mname}` | {b30['at_least_margin_acc']:.4f} / {b30['exact_band_acc']:.4f} | "
            f"**{b50['at_least_margin_acc']:.4f}** / {b50['exact_band_acc']:.4f} | "
            f"{b50['decided_win_ge_T1']} | {b50['much_win_ge_T2']} |"
        )

    sem_main = summary["semantic_cohorts_dev"].get("v1_ga2m_fix", {})
    if sem_main.get("by_cohort"):
        lines += [
            "",
            "## 4. 1~1000 业务分群落位校验（Dev 页面，`v1_ga2m_fix` 定级甲 vs 现网旧分）",
            "| 业务语义分群（零调用副产物核验） | 页数 | 新 P10 / **P50** / P90 | 旧 P50 | ≥900 | ≥800 | 600~800 | <400 |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in sem_main["by_cohort"]:
            lines.append(
                f"| {r['group']} | {r['n']} | {r['new_p10']} / **{r['new_p50']}** / {r['new_p90']} | "
                f"{r['old_p50']} | {r['ge900']:.1%} | {r['ge800']:.1%} | {r['b600_800']:.1%} | {r['lt400']:.1%} |"
            )

    if sem_main.get("by_publisher_type"):
        lines += [
            "",
            "### 按发布者类型落位（核验企业官方/专业机构不再被压在自媒体/采集站之下）",
            "| 发布者类型 | 页数 | 新 P10 / **P50** / P90 | 旧 P50 | ≥900 | ≥800 | <400 |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in sem_main["by_publisher_type"]:
            lines.append(
                f"| {r['group']} | {r['n']} | {r['new_p10']} / **{r['new_p50']}** / {r['new_p90']} | "
                f"{r['old_p50']} | {r['ge900']:.1%} | {r['ge800']:.1%} | {r['lt400']:.1%} |"
            )

    if summary.get("stage2_true_tier_eval"):
        lines += [
            "",
            "## 5. Stage 2 真实 0~4 单页档位校准结果（Dev 集，定级甲 vs 定级乙）",
            f"- 全量随机池 0~4 档自然占比：`{summary['tier_label_audit']['pop_tier_shares_0_to_4']}` vs 现网正态固定占比：`{summary['tier_label_audit']['normal_fixed_shares_0_to_4']}`",
            f"- 200 页重复标注自检：`{summary['tier_label_audit']['repeat_consistency']}`",
            "",
            "| 模型 + 定级表 | 相邻档 AUC (4v3 / 3v2 / 2v1) | 同站内排对率 | 1~4档落本段率 | ≥800 中 3~4 档纯度 | ≥900 中 4 档纯度 |",
            "| --- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for k_eval, tv in summary["stage2_true_tier_eval"].items():
            if not tv:
                continue
            aucs = tv["adjacent_auc_all"]
            lines.append(
                f"| `{k_eval}` | {aucs.get('4_vs_3')} / {aucs.get('3_vs_2')} / {aucs.get('2_vs_1')} | "
                f"{tv.get('intra_site_tier_concordance')} | {tv.get('band_exact_match_tier1_4')} | "
                f"{tv.get('purity_ge800_tier3plus')} | {tv.get('purity_ge900_tier4')} |"
            )

    return "\n".join(lines) + "\n"


def run_carbon06(
    pairs_path: str,
    labels_path: str,
    snapshot_path: str,
    out_dir: str,
    population_path: Optional[str] = None,
    tiers_path: Optional[str] = None,
    empty_pop_path: Optional[str] = None,
    prev_top_movers_path: Optional[str] = None,
    spr_max: Optional[float] = None,
    min_col_support: int = 50,
    unlock_test: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    snap_records = load_pages_snapshot(snapshot_path)

    # 1. 先在全量池上构建无偏 host_stats（若无单独 population 则退回快照）
    if population_path and os.path.exists(population_path):
        pop_records = load_pages_snapshot(population_path)
        host_stats = build_host_stats_from_records(pop_records)
    else:
        pop_records = snap_records
        host_stats = build_host_stats_from_records(snap_records)

    if spr_max is None:
        # 自动联合快照与全量池取最大 spr（若已知线上全表 sprMax 如 12.3808 可通过 --spr-max 显式传入）
        all_sprs = []
        for r in snap_records:
            if r.get("spr") not in (None, "", "null"):
                try:
                    all_sprs.append(float(r["spr"]))
                except (ValueError, TypeError):
                    pass
        for r in pop_records:
            if r.get("spr") not in (None, "", "null"):
                try:
                    all_sprs.append(float(r["spr"]))
                except (ValueError, TypeError):
                    pass
        spr_max = max(all_sprs) if all_sprs else 1.0
        if spr_max <= 0:
            spr_max = 1.0

    with open(os.path.join(out_dir, "host_stats_pool.json"), "w", encoding="utf-8") as f:
        json.dump(host_stats, f, ensure_ascii=False)

    T, urls, hosts, snap_audit, _ = build_feature_table(
        snap_records, host_stats=host_stats, spr_max=spr_max, min_pc_bit_count=min_col_support,
    )
    T_pop, pop_urls, pop_hosts, pop_audit, _ = build_feature_table(
        pop_records, host_stats=host_stats, spr_max=spr_max,
        active_pc_bits=snap_audit["active_pc_bits"],
    )

    snap_host_set = set(str(h) for h in hosts)
    pop_in_snap_rate = float(np.mean([1.0 if str(h) in snap_host_set else 0.0 for h in pop_hosts])) if len(pop_hosts) else 0.0

    url_to_idx = {u: i for i, u in enumerate(urls)}
    data, page_semantic, label_stats = load_pairs_and_labels(pairs_path, labels_path, url_to_idx)

    is_main = data["batch"] > 0
    tr_m = is_main & (data["split"] == "train")
    dv_m = is_main & (data["split"] == "dev")
    te_m = is_main & (data["split"] == "test")
    sl_m = data["batch"] == 0

    tr_hosts = set(hosts[np.concatenate([data["ia"][tr_m], data["ib"][tr_m]])])
    dv_hosts = set(hosts[np.concatenate([data["ia"][dv_m], data["ib"][dv_m]])])
    te_hosts = set(hosts[np.concatenate([data["ia"][te_m], data["ib"][te_m]])])
    leak_hosts = len((tr_hosts & dv_hosts) | (tr_hosts & te_hosts) | (dv_hosts & te_hosts))

    train_page_idx = np.unique(np.concatenate([data["ia"][tr_m], data["ib"][tr_m]]))
    dev_page_mask = np.array([str(h) in dv_hosts or host_split(str(h)) == "dev" for h in hosts], dtype=bool)
    w_all = np.ones(len(data["y"]), dtype=float)
    ipw_dev = compute_ipw_weights(T["sr"], data["ia"][dv_m], data["ib"][dv_m], T_pop["sr"])

    # 2. 原始标签无模型审计（Part A1）
    raw_feat_audit = audit_raw_pair_features(
        T, data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], data["subset"][tr_m],
    )

    # 3. 候选模型拟合
    models_raw_snap: Dict[str, Tuple[np.ndarray, Optional[float], Optional[float]]] = {}
    models_raw_pop: Dict[str, np.ndarray] = {}
    dropped_columns: Dict[str, List[Dict[str, Any]]] = {}
    tuning_histories: Dict[str, Any] = {}

    # 3.0 现网基线
    base_snap = np.where(np.isfinite(T["__online_npv__"]), T["__online_npv__"], T["__npv_ori__"])
    if not np.any(np.isfinite(base_snap)):
        F_tmp = prepare_legacy_arrays(T, urls, use_double_div_spr=True)
        base_snap = score_legacy_formula(F_tmp, LEGACY_ONLINE)
    models_raw_snap["baseline_online_npv"] = (base_snap, None, None)

    base_pop = np.where(np.isfinite(T_pop["__online_npv__"]), T_pop["__online_npv__"], T_pop["__npv_ori__"])
    if not np.any(np.isfinite(base_pop)):
        F_pop_tmp = prepare_legacy_arrays(T_pop, pop_urls, use_double_div_spr=True)
        base_pop = score_legacy_formula(F_pop_tmp, LEGACY_ONLINE)
    models_raw_pop["baseline_online_npv"] = base_pop

    # 3.1 legacy_refit（严格保留老 Java 形式，只重拟 20 常数）
    leg_snap, leg_info = fit_legacy_refit(
        T, urls,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
    )
    F_pop_leg = prepare_legacy_arrays(T_pop, pop_urls, use_double_div_spr=leg_info["use_double_div_spr"])
    leg_pop = score_legacy_formula(F_pop_leg, np.array(leg_info["fitted_vector"], dtype=float))
    models_raw_snap["legacy_refit"] = (leg_snap, None, None)
    models_raw_pop["legacy_refit"] = leg_pop
    with open(os.path.join(out_dir, "legacy_refit_constants.tsv"), "w", encoding="utf-8") as f:
        f.write("name\tonline\tfitted\tfrozen\n")
        for r in leg_info["constants_table"]:
            f.write(f"{r['name']}\t{r['online']}\t{r['fitted']}\t{r['frozen']}\n")

    # 3.2 v1_gam_fix / v1_ga2m_fix / v1_ga2m_doc
    fitted_gam_objs: Dict[str, Any] = {}
    for m_tag, spec_mode in (
        ("v1_gam_fix", "gam_strict"),
        ("v1_ga2m_fix", "ga2m_strict"),
        ("v1_ga2m_doc", "ga2m_doc"),
    ):
        spec = build_fast_spec(T, mode=spec_mode, active_pc_bits=snap_audit["active_pc_bits"])
        cols, dropped = expand_and_filter_columns(spec, T, train_page_idx, min_col_support=min_col_support)
        Z_s = build_design_matrix(T, cols)
        m_obj, hist = tune_fast_gam(
            Z_s, cols,
            data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_all[tr_m],
            data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_all[dv_m],
            hosts,
        )
        fitted_gam_objs[m_tag] = (m_obj, Z_s)
        dropped_columns[m_tag] = dropped
        tuning_histories[m_tag] = hist
        models_raw_snap[m_tag] = (m_obj.score_matrix(Z_s), m_obj.delta1, m_obj.delta2)
        models_raw_pop[m_tag] = m_obj.score(T_pop)
        export_fast_java(m_obj, out_dir, tag=m_tag)
        if m_tag == "v1_ga2m_fix":
            with open(os.path.join(out_dir, "column_audit_v1_ga2m_fix.json"), "w", encoding="utf-8") as f:
                json.dump(column_audit_table(m_obj, Z_s[train_page_idx]), f, ensure_ascii=False, indent=2)

    # 3.3 Oracle D1 语义上限试验（仅在快照评估，不入全量池与线上导出）
    sem_cols = inject_oracle_semantic_columns(T, urls, page_semantic)
    spec_d1 = build_fast_spec(T, mode="oracle_d1", active_pc_bits=snap_audit["active_pc_bits"], semantic_cols=sem_cols)
    cols_d1, drop_d1 = expand_and_filter_columns(spec_d1, T, train_page_idx, min_col_support=max(10, min_col_support // 2))
    Z_d1 = build_design_matrix(T, cols_d1)
    m_d1, hist_d1 = tune_fast_gam(
        Z_d1, cols_d1,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_all[tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_all[dv_m],
        hosts,
    )
    models_raw_snap["oracle_d1_semantic"] = (m_d1.score_matrix(Z_d1), m_d1.delta1, m_d1.delta2)
    dropped_columns["oracle_d1_semantic"] = drop_d1
    tuning_histories["oracle_d1_semantic"] = hist_d1
    oracle_d1_weights = {
        c.label(): round(float(w), 5)
        for c, w in zip(m_d1.cols, m_d1.theta)
        if c.term.startswith("sem_") and abs(w) > 1e-6
    }

    # 3.4 若提供 Stage 2 单页档位标签：执行自检、联合微调 v1_ga2m_joint 与定级乙
    tier_label_audit: Dict[str, Any] = {}
    stage2_true_tier_eval: Dict[str, Any] = {}
    doc_rule_pr: Dict[str, Any] = {}
    pop_tier_shares: Optional[List[float]] = None
    tier_by_snap_idx: Dict[int, int] = {}

    if tiers_path and os.path.exists(tiers_path):
        page_tiers, pop_tier_shares, tier_label_audit = load_tier_labels(tiers_path, empty_pop_path)
        for u, info in page_tiers.items():
            if u in url_to_idx:
                tier_by_snap_idx[url_to_idx[u]] = int(info["tier"])

        # 两两比较 vs 单页档差自检
        both_m = np.array([
            (int(a) in tier_by_snap_idx) and (int(b) in tier_by_snap_idx)
            for a, b in zip(data["ia"][is_main], data["ib"][is_main])
        ], dtype=bool)
        if np.any(both_m):
            ia_b = data["ia"][is_main][both_m]
            ib_b = data["ib"][is_main][both_m]
            y_b = data["y"][is_main][both_m]
            tdiff = np.array([tier_by_snap_idx[int(a)] - tier_by_snap_idx[int(b)] for a, b in zip(ia_b, ib_b)])
            ge2 = np.abs(tdiff) >= 2
            eq0 = tdiff == 0
            tier_label_audit["vs_pairwise"] = {
                "n_pairs_both_labeled": int(len(y_b)),
                "gap_ge2_dir_concordance": round(float(np.mean(np.sign(tdiff[ge2]) == np.sign(y_b[ge2]))), 4) if np.any(ge2 & (y_b != 0)) else None,
                "gap_eq0_tie_or_slight_rate": round(float(np.mean(np.abs(y_b[eq0]) <= 1)), 4) if np.any(eq0) else None,
            }

        doc_rule_pr = {
            "train": evaluate_doc_rules_vs_judge(T, urls, page_tiers, ~dev_page_mask),
            "dev": evaluate_doc_rules_vs_judge(T, urls, page_tiers, dev_page_mask),
        }

        # 训练页单页档位数组（严格只取 train_hosts 内的页面！）
        ti_tr = np.array([i for i in sorted(tier_by_snap_idx) if str(hosts[i]) in tr_hosts], dtype=int)
        ty_tr = np.array([tier_by_snap_idx[int(i)] for i in ti_tr], dtype=int)
        if len(ti_tr) >= 20:
            m_base_ga2m, Z_ga2m = fitted_gam_objs["v1_ga2m_fix"]
            base_dv_acc = evaluate_model_slices(
                m_base_ga2m.score_matrix(Z_ga2m), data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
                data["subset"][dv_m], data["sr_bucket"][dv_m], ipw_dev, m_base_ga2m.delta1, m_base_ga2m.delta2,
            )["overall"]["dir_acc"]
            joint_hist = []
            best_joint = None
            best_j_key = (-1.0, -1.0)
            for lam in (0.5, 1.0, 2.0):
                mj = fit_fast_gam(
                    Z_ga2m, m_base_ga2m.cols,
                    data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_all[tr_m],
                    hosts, m_base_ga2m.tau_site, m_base_ga2m.tau_page, m_base_ga2m.tau_inter, m_base_ga2m.tau_u,
                    tier_idx=ti_tr, tier_y=ty_tr, lam_tier=lam,
                )
                sc_j_snap = mj.score_matrix(Z_ga2m)
                ev_j = evaluate_model_slices(
                    sc_j_snap, data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
                    data["subset"][dv_m], data["sr_bucket"][dv_m], ipw_dev, mj.delta1, mj.delta2,
                )
                # 用原始分在 Dev 单页档位上算相邻档平均区分度 AUC（不依赖映射表）
                tv_tmp = evaluate_true_tiers(
                    sc_j_snap, np.zeros_like(sc_j_snap), tier_by_snap_idx, hosts, T, dev_page_mask,
                )
                adj_vals = [v for k, v in tv_tmp.get("adjacent_auc_all", {}).items() if k in ("4_vs_3", "3_vs_2", "2_vs_1") and v is not None]
                mean_adj = round(float(np.mean(adj_vals)), 4) if adj_vals else 0.0
                dv_acc = ev_j["overall"]["dir_acc"]
                joint_hist.append({
                    "lam_tier": lam,
                    "converged": mj.converged,
                    "tier_kappa": round(mj.tier_kappa or 0.0, 4),
                    "tier_cuts": mj.tier_cuts,
                    "dev_dir_acc": dv_acc,
                    "dev_logloss": ev_j["overall"]["logloss"],
                    "dev_mean_adj_tier_auc": mean_adj,
                })
                # 在两两方向一致率退让不超过 0.5pt 的前提下，优先选相邻档区分度最高者
                feasible = 1.0 if dv_acc >= (base_dv_acc - 0.005) else 0.0
                cand_key = (feasible, mean_adj + 0.2 * dv_acc)
                if cand_key > best_j_key:
                    best_j_key = cand_key
                    best_joint = mj
            if best_joint is not None:
                tuning_histories["v1_ga2m_joint"] = joint_hist
                models_raw_snap["v1_ga2m_joint"] = (best_joint.score_matrix(Z_ga2m), best_joint.delta1, best_joint.delta2)
                models_raw_pop["v1_ga2m_joint"] = best_joint.score(T_pop)
                export_fast_java(best_joint, out_dir, tag="v1_ga2m_joint")

    # 4. 评估 Dev 与痛点切片（默认锁定 Test 不看）
    dev_eval: Dict[str, Any] = {}
    slice_eval: Dict[str, Any] = {}
    test_eval: Dict[str, Any] = {}
    for mname, (sc, d1, d2) in models_raw_snap.items():
        dev_eval[mname] = evaluate_model_slices(
            sc, data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
            data["subset"][dv_m], data["sr_bucket"][dv_m], ipw_dev, d1, d2,
        )
        if np.any(sl_m):
            slice_eval[mname] = evaluate_model_slices(
                sc, data["ia"][sl_m], data["ib"][sl_m], data["y"][sl_m],
                data["subset"][sl_m], data["sr_bucket"][sl_m], None, d1, d2,
            )
        if unlock_test and np.any(te_m):
            ipw_te = compute_ipw_weights(T["sr"], data["ia"][te_m], data["ib"][te_m], T_pop["sr"])
            test_eval[mname] = evaluate_model_slices(
                sc, data["ia"][te_m], data["ib"][te_m], data["y"][te_m],
                data["subset"][te_m], data["sr_bucket"][te_m], ipw_te, d1, d2,
            )

    # Dev 整簇 Bootstrap CI
    sc_fix = models_raw_snap["v1_ga2m_fix"][0]
    sc_base = models_raw_snap["baseline_online_npv"][0]
    sc_leg = models_raw_snap["legacy_refit"][0]
    ok_dv = np.isfinite(sc_base[data["ia"][dv_m]]) & np.isfinite(sc_base[data["ib"][dv_m]])
    boot_dev = {}
    if np.any(ok_dv):
        ia_d, ib_d, y_d = data["ia"][dv_m][ok_dv], data["ib"][dv_m][ok_dv], data["y"][dv_m][ok_dv]
        df1, lo1, hi1 = paired_host_bootstrap(sc_fix[ia_d] - sc_fix[ib_d], sc_base[ia_d] - sc_base[ib_d], y_d, hosts[ia_d], seed=seed)
        df2, lo2, hi2 = paired_host_bootstrap(sc_fix[ia_d] - sc_fix[ib_d], sc_leg[ia_d] - sc_leg[ib_d], y_d, hosts[ia_d], seed=seed)
        boot_dev = {
            "v1_ga2m_fix_vs_baseline_dev": {"diff": round(df1, 4), "ci_lo": round(lo1, 4), "ci_hi": round(hi1, 4)},
            "v1_ga2m_fix_vs_legacy_refit_dev": {"diff": round(df2, 4), "ci_lo": round(lo2, 4), "ci_hi": round(hi2, 4)},
        }

    # 5. 1~1000 定级映射（定级甲 & 可选定级乙）、带分差一致率、业务分群落位与防扎堆检查
    levels_snap_normal: Dict[str, np.ndarray] = {}
    levels_pop_normal: Dict[str, np.ndarray] = {}
    margin_bands_normal: Dict[str, Any] = {}
    semantic_cohorts_dev: Dict[str, Any] = {}
    bunching_pop: Dict[str, Any] = {}

    # 现网线上等级直接取 __online_npv__（若快照部分缺失则用正态表补齐）
    thr_base_norm, cum_norm = fit_level_map_normal(models_raw_pop["baseline_online_npv"])
    lv_old_snap = np.where(np.isfinite(T["__online_npv__"]), T["__online_npv__"], map_to_level(sc_base, thr_base_norm))
    levels_snap_normal["baseline_online_npv"] = lv_old_snap
    margin_bands_normal["baseline_online_npv"] = evaluate_margin_bands(
        lv_old_snap, data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], data["subset"][dv_m],
    )
    semantic_cohorts_dev["baseline_online_npv"] = semantic_cohort_and_band_report(
        lv_old_snap, lv_old_snap, T, page_semantic, urls, eval_mask=dev_page_mask,
    )

    for mname in ("legacy_refit", "v1_gam_fix", "v1_ga2m_fix", "v1_ga2m_doc", "v1_ga2m_joint"):
        if mname not in models_raw_pop:
            continue
        thr_n, cum_n = fit_level_map_normal(models_raw_pop[mname])
        if mname == "v1_ga2m_fix":
            save_level_map_tsv(os.path.join(out_dir, "level_map_normal.tsv"), thr_n, "method: carbon06_v1_ga2m_fix_normal_-2_3")
            save_url_intervals_tsv(os.path.join(out_dir, "url_intervals_normal.tsv"), cum_n)
        elif mname == "v1_ga2m_joint":
            save_level_map_tsv(os.path.join(out_dir, "level_map_joint_normal.tsv"), thr_n, "method: carbon06_v1_ga2m_joint_normal_-2_3")

        lv_s = map_to_level(models_raw_snap[mname][0], thr_n)
        lv_p = map_to_level(models_raw_pop[mname], thr_n)
        levels_snap_normal[mname] = lv_s
        levels_pop_normal[mname] = lv_p

        margin_bands_normal[mname] = evaluate_margin_bands(
            lv_s, data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], data["subset"][dv_m],
        )
        semantic_cohorts_dev[mname] = semantic_cohort_and_band_report(
            lv_s, lv_old_snap, T, page_semantic, urls, eval_mask=dev_page_mask,
        )
        if mname in ("legacy_refit", "v1_ga2m_fix"):
            bunching_pop[mname] = bunching_and_tie_audit(models_raw_pop[mname], lv_p)

        if tier_by_snap_idx:
            stage2_true_tier_eval[f"{mname}__定级甲(正态)"] = evaluate_true_tiers(
                models_raw_snap[mname][0], lv_s, tier_by_snap_idx, hosts, T, dev_page_mask,
            )
            if pop_tier_shares is not None:
                thr_t, cum_t = fit_level_map_tier(models_raw_pop[mname], pop_tier_shares)
                if mname in ("v1_ga2m_fix", "v1_ga2m_joint"):
                    save_level_map_tsv(os.path.join(out_dir, f"level_map_tier_{mname}.tsv"), thr_t, f"method: tier_matched_{mname}")
                    save_url_intervals_tsv(os.path.join(out_dir, "url_intervals_tier.tsv"), cum_t)
                lv_s_tier = map_to_level(models_raw_snap[mname][0], thr_t)
                stage2_true_tier_eval[f"{mname}__定级乙(按档位占比)"] = evaluate_true_tiers(
                    models_raw_snap[mname][0], lv_s_tier, tier_by_snap_idx, hosts, T, dev_page_mask,
                )

    if tier_by_snap_idx:
        stage2_true_tier_eval["baseline_online_npv__现网"] = evaluate_true_tiers(
            sc_base, lv_old_snap, tier_by_snap_idx, hosts, T, dev_page_mask,
        )

    # 6. 全量方差分解 & 900+/580~620 真实页面抽样清单（供用户直看）
    m_main_obj, _ = fitted_gam_objs["v1_ga2m_fix"]
    var_terms, var_layers = variance_contributions(T_pop, m_main_obj)

    spotchecks: Dict[str, Any] = {
        "v1_ga2m_fix_ge900_dev30": sample_spotcheck_pages(
            urls, hosts, snap_records, T, levels_snap_normal["v1_ga2m_fix"], lv_old_snap,
            page_semantic, dev_page_mask, 900, 1000, k=30, seed=seed,
        ),
        "v1_ga2m_fix_580_620_dev30": sample_spotcheck_pages(
            urls, hosts, snap_records, T, levels_snap_normal["v1_ga2m_fix"], lv_old_snap,
            page_semantic, dev_page_mask, 580, 620, k=30, seed=seed,
        ),
        "legacy_refit_ge900_dev30": sample_spotcheck_pages(
            urls, hosts, snap_records, T, levels_snap_normal["legacy_refit"], lv_old_snap,
            page_semantic, dev_page_mask, 900, 1000, k=30, seed=seed,
        ),
    }

    if prev_top_movers_path and os.path.exists(prev_top_movers_path):
        with open(prev_top_movers_path, encoding="utf-8") as f:
            pmov = json.load(f)
        recheck = {}
        for grp in ("top_drops", "top_gains"):
            rows_re = []
            for item in pmov.get(grp, [])[:15]:
                u = item.get("url", "")
                if u in url_to_idx:
                    ii = url_to_idx[u]
                    rows_re.append({
                        "host": item.get("host", ""),
                        "sr": item.get("sr"),
                        "len": item.get("len"),
                        "old_npv": item.get("old_npv"),
                        "r05_npv": item.get("new_npv"),
                        "r06_ga2m_fix_npv": int(levels_snap_normal["v1_ga2m_fix"][ii]),
                        "r06_legacy_refit_npv": int(levels_snap_normal["legacy_refit"][ii]),
                        "tier_if_labeled": tier_by_snap_idx.get(ii),
                        "page_form": item.get("page_form", ""),
                        "title": item.get("title", ""),
                    })
            recheck[grp] = rows_re
        spotchecks["r05_top_movers_recheck"] = recheck

    summary = {
        "test_locked": not unlock_test,
        "split_leakage_hosts": leak_hosts,
        "pop_in_snapshot_hosts_rate": round(pop_in_snap_rate, 5),
        "snapshot_audit": snap_audit,
        "population_audit": pop_audit,
        "label_stats": label_stats,
        "raw_pair_feature_audit_train": raw_feat_audit,
        "legacy_refit_audit": {k: v for k, v in leg_info.items() if k != "fitted_vector"},
        "dropped_columns": dropped_columns,
        "tuning_histories": tuning_histories,
        "oracle_d1_semantic_weights": oracle_d1_weights,
        "dev_eval": dev_eval,
        "slice_eval": slice_eval,
        "test_eval": test_eval if unlock_test else "LOCKED_UNTIL_FINAL_SIGNOFF",
        "bootstrap_dev": boot_dev,
        "margin_bands_normal": margin_bands_normal,
        "semantic_cohorts_dev": semantic_cohorts_dev,
        "bunching_population": bunching_pop,
        "variance_layers_v1_ga2m_fix": var_layers,
        "variance_terms_v1_ga2m_fix": var_terms[:20],
        "spotcheck_lists": spotchecks,
        "tier_label_audit": tier_label_audit,
        "doc_rule_precision_recall": doc_rule_pr,
        "stage2_true_tier_eval": stage2_true_tier_eval,
    }

    with open(os.path.join(out_dir, "carbon06_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    md = render_report_md(summary)
    with open(os.path.join(out_dir, "carbon06_auto_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help="prod_20k/master_20k_pairs.tsv")
    ap.add_argument("--labels", required=True, help="prod_20k/raw_labels_hydrogen_v2_1_1.jsonl")
    ap.add_argument("--snapshot", required=True, help="prod_20k/master_20k_pages_full.jsonl")
    ap.add_argument("--population", default=None, help="prod_20k/pop_sample_100k.jsonl（强烈建议提供）")
    ap.add_argument("--tiers", default=None, help="可选：Stage 2 单页档位结果 round06/raw_tier_labels_fast.jsonl")
    ap.add_argument("--empty-pop", default=None, help="可选：Stage 2 全量随机 <50 字空页记录 round06/pop_empty_lt50.jsonl")
    ap.add_argument("--prev-top-movers", default=None, help="可选：第05轮 prod_20k/v1_fit_out/top_movers.json 复查")
    ap.add_argument("--spr-max", type=float, default=None, help="可选：显式指定线上全表 sprMax（如 lastest.csv 的 12.3808）")
    ap.add_argument("--out", required=True, help="输出目录（如 round06/stage1）")
    ap.add_argument("--min-col-support", type=int, default=50, help="训练页最小有效支撑数（默认 50）")
    ap.add_argument("--unlock-test", action="store_true", help="默认锁定 Test 不看；仅在最终定稿拍板后可显式开启")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    summary = run_carbon06(
        pairs_path=a.pairs,
        labels_path=a.labels,
        snapshot_path=a.snapshot,
        out_dir=a.out,
        population_path=a.population,
        tiers_path=a.tiers,
        empty_pop_path=a.empty_pop,
        prev_top_movers_path=a.prev_top_movers,
        spr_max=a.spr_max,
        min_col_support=a.min_col_support,
        unlock_test=a.unlock_test,
        seed=a.seed,
    )
    print(f"Carbon-06 执行完成 -> {a.out}/carbon06_auto_report.md (test_locked={summary['test_locked']})")
    for m, r in summary["dev_eval"].items():
        ov = r["overall"]
        print(f"  [DEV] {m:<22s} dir_acc={ov['dir_acc']:.4f} much={ov['much_acc']:.4f} logloss={ov['logloss']:.4f}")


if __name__ == "__main__":
    main()

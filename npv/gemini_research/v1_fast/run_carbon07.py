#!/usr/bin/env python3
"""NPV Carbon-07 头部回正减法与强强对提权主控入口（100% 纯线上 Spark 字段，零 title/mdc，兼顾头部纯度与中端精度）。

Stage 1（零大模型调用，约 2 分钟，立刻对比上一轮 r06 vs 本轮头部回正减法/提权版）：
  python3 npv/gemini_research/v1_fast/run_carbon07.py \
      --pairs prod_20k/master_20k_pairs.tsv \
      --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
      --snapshot prod_20k/master_20k_pages_full.jsonl \
      --population prod_20k/pop_sample_100k.jsonl \
      --spr-max 12.3808 \
      --out round07/stage1

Stage 2（等 DeepSeek-V4.1-Flash-1017 的 3,470 页五档标注跑完后，接入 --tiers 完成五档联合锚定与定级甲/乙终验）：
  python3 npv/gemini_research/v1_fast/run_carbon07.py \
      --pairs prod_20k/master_20k_pairs.tsv \
      --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
      --snapshot prod_20k/master_20k_pages_full.jsonl \
      --population prod_20k/pop_sample_100k.jsonl \
      --tiers round06/raw_tier_labels_fast.jsonl \
      --empty-pop round06/pop_empty_lt50.jsonl \
      --spr-max 12.3808 \
      --out round07/stage2
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evaluate import (
    bunching_and_tie_audit,
    column_audit_table,
    evaluate_head_diagnostics,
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
    build_clean_head_spec,
    build_design_matrix,
    build_fast_spec,
    compute_head_pair_weights,
    expand_and_filter_columns,
    fit_fast_gam,
    fit_legacy_refit,
    fit_legacy_refit_v2,
    prepare_legacy_arrays,
    prepare_legacy_v2_arrays,
    score_legacy_formula,
    score_legacy_v2_formula,
    tune_fast_gam,
)
from run_carbon06 import (
    compute_ipw_weights,
    load_pairs_and_labels,
    save_level_map_tsv,
    save_url_intervals_tsv,
)
from tier_pack import host_split, load_tier_labels


def render_carbon07_md(summary: Dict[str, Any]) -> str:
    lines = [
        "# NPV Carbon-07 头部回正减法与强强对提权自动报告",
        "",
        "> 严格约束：100% 仅使用线上 Spark 必有字段（零 `title` / 零 `mdc`）；`Test` 集状态：`LOCKED`。",
        f"> 头部提权统计（train）：双边高权威强强对（5x）共 **{summary['head_weight_stats']['both_head_count']:,}** 行（权重占比 `{summary['head_weight_stats']['both_head_weight_share']:.1%}`），单边顶级涉头对（2.5x）共 **{summary['head_weight_stats']['one_head_count']:,}** 行（权重占比 `{summary['head_weight_stats']['one_head_weight_share']:.1%}`），中低端（1x）占比 `{summary['head_weight_stats']['mid_low_weight_share']:.1%}`。",
        "",
        "## 1. Dev 全局 + 痛点切片同台对比（确认减法与提权不伤中端精度）",
        "| 模型 | 说明 | Dev 方向一致率 | `much` 一致率 | ±1 档 | LogLoss | IPW 大盘 | 站内 | 跨站 | 软文切片 | 跨界政务切片 |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    descs = {
        "baseline_online_npv": "现网线上 NPV",
        "legacy_refit": "老Java形式(等权/无界对照)",
        "legacy_refit_v2": "**路线A主力**(受控乘法+护高端边界+3项纯降权+头部提权)",
        "legacy_refit_v2_joint": "**路线A Stage2**(受控乘法+五档联合锚定)",
        "v1_ga2m_r06_ref": "上轮r06对照(含edu/gov/path_depth/长文未封顶)",
        "v1_gam_clean": "纯1D头部回正GAM(等权)",
        "v1_ga2m_clean_eq": "头部回正GAM+负向交互(等权)",
        "v1_ga2m_clean_hw": "**路线B主力**(对数乘法式GAM+负向交互+头部提权)",
        "v1_ga2m_clean_joint": "**路线B Stage2**(头部回正GAM+五档联合锚定)",
    }
    order_models = [
        "baseline_online_npv", "legacy_refit", "legacy_refit_v2", "legacy_refit_v2_joint",
        "v1_ga2m_r06_ref", "v1_gam_clean", "v1_ga2m_clean_eq", "v1_ga2m_clean_hw", "v1_ga2m_clean_joint",
    ]
    for m in order_models:
        ev = summary["dev_eval"].get(m)
        if not ev:
            continue
        ov = ev["overall"]
        ipw = ev.get("overall_ipw", {}).get("dir_acc_ipw", "—")
        ins = ev["slices"].get("subset:in_site", {}).get("dir_acc", "—")
        crs = ev["slices"].get("subset:cross_random", {}).get("dir_acc", "—")
        sl = summary["slice_eval"].get(m, {}).get("slices", {})
        ad_s = sl.get("subset:slice_ad_soft", {}).get("dir_acc", "—")
        gv_s = sl.get("subset:slice_cross_gov", {}).get("dir_acc", "—")
        lines.append(
            f"| `{m}` | {descs.get(m, '')} | **{ov['dir_acc']:.4f}** | {ov['much_acc']:.4f} | "
            f"{ov['within1_acc']:.4f} | {ov['logloss']:.4f} | {ipw} | {ins} | {crs} | {ad_s} | {gv_s} |"
        )

    lines += [
        "",
        "## 2. 头部强强对专项对比 & 900+ 离线纯度体检（核心看：招投标/软文/edu 混入是否被清退）",
        "| 模型 | 涉旧900+全对 | **旧900+ vs 700+强强对** | 双边 `sr≥75` | `≥900` 招投标混入(离线标题查) | `≥900` 软文率 | `≥900` `.edu` 占比 | `≥900` 中位 `sr` / 字数 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in order_models:
        hd = summary["head_diagnostics"].get(m)
        if not hd:
            continue
        hs = hd["head_pair_slices"]
        lk = hd["head_leakage_audit"].get("ge_900", {})
        lines.append(
            f"| `{m}` | {hs['dev_npv900_all']['dir_acc']} | **{hs['dev_npv900_vs_700']['dir_acc']}** | "
            f"{hs['dev_both_sr75']['dir_acc']} | **{lk.get('bidding_transact_rate_offline')}** | "
            f"{lk.get('promotion_yes_rate')} | {lk.get('edu_suffix_rate')} | "
            f"{lk.get('median_sr')} / {lk.get('median_text_len')} |"
        )

    lines += [
        "",
        "## 3. 带分差层级的一致率（Dev，定级甲，`(T1=50, T2=150)`）",
        "| 模型 | 保底达标率 | 严格对号率 | 决断对领先 ≥50 分 | 大胜对领先 ≥150 分 |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    for m in order_models:
        mb = summary["margin_bands_normal"].get(m)
        if not mb:
            continue
        b50 = mb["T1=50_T2=150"]["overall"]
        lines.append(
            f"| `{m}` | **{b50['at_least_margin_acc']:.4f}** | {b50['exact_band_acc']:.4f} | "
            f"{b50['decided_win_ge_T1']} | {b50['much_win_ge_T2']} |"
        )

    lines += [
        "",
        "## 4. `v1_ga2m_clean_hw` 方差贡献分解（核验 `sr` / `ow` / `adc` 重回第一主导）",
        f"- **各层方差占比**：`{summary['variance_layers_main']}`",
        "",
        "| 特征 | 层 | 方差占比 | P1~P99 跨度 |",
        "| --- | :---: | :---: | :---: |",
    ]
    for r in summary["variance_terms_main"][:15]:
        lines.append(f"| `{r['term']}` | {r['layer']} | **{r['var_share']:.1%}** | {r['span_p01_p99']:.3f} |")

    for tag_t20, title_t20 in (
        ("legacy_refit_v2", "路线 A 主力 `legacy_refit_v2`"),
        ("v1_ga2m_clean_hw", "路线 B 主力 `v1_ga2m_clean_hw`"),
    ):
        top20 = summary["head_diagnostics"].get(tag_t20, {}).get("top20_highest_dev_pages", [])
        if top20:
            lines += [
                "",
                f"## 5. {title_t20} Dev 最高分 Top 20 页面直看清单（核验招投标已退位）",
                "| 排名 | host | sr | ow/adc | 字数 | 旧→新 | 离线查招标 | 发布者 | 形态 | 标题 |",
                "| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |",
            ]
            for r in top20:
                lines.append(
                    f"| {r['rank']} | `{r['host']}` | {r['sr']} | {r['ow']}/{r['adc']} | {r['len']} | "
                    f"{r['old_npv']}→**{r['new_npv']}** | {r['offline_is_bidding']} | {r['publisher_type']} | "
                    f"{r['page_form']} | {r['title']} |"
                )

    if summary.get("stage2_true_tier_eval"):
        lines += [
            "",
            "## 6. Stage 2 真实 0~4 单页档位终验（Dev，定级甲 vs 定级乙）",
            f"- 全量随机池 0~4 档自然占比：`{summary['tier_label_audit']['pop_tier_shares_0_to_4']}` vs 现网正态固定占比：`{summary['tier_label_audit']['normal_fixed_shares_0_to_4']}`",
            "",
            "| 模型 + 定级表 | 相邻档 AUC (4v3 / 3v2 / 2v1) | 同站内排对率 | 1~4档落本段率 | ≥800 中 3~4 档纯度 | ≥900 中 4 档纯度 |",
            "| --- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for k_ev, tv in summary["stage2_true_tier_eval"].items():
            if not tv:
                continue
            aucs = tv["adjacent_auc_all"]
            lines.append(
                f"| `{k_ev}` | {aucs.get('4_vs_3')} / {aucs.get('3_vs_2')} / {aucs.get('2_vs_1')} | "
                f"{tv.get('intra_site_tier_concordance')} | {tv.get('band_exact_match_tier1_4')} | "
                f"{tv.get('purity_ge800_tier3plus')} | {tv.get('purity_ge900_tier4')} |"
            )

    return "\n".join(lines) + "\n"


def run_carbon07(
    pairs_path: str,
    labels_path: str,
    snapshot_path: str,
    out_dir: str,
    population_path: Optional[str] = None,
    tiers_path: Optional[str] = None,
    empty_pop_path: Optional[str] = None,
    spr_max: Optional[float] = None,
    min_col_support: int = 50,
    w_both_head: float = 5.0,
    w_one_head: float = 2.5,
    unlock_test: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    snap_records = load_pages_snapshot(snapshot_path)
    if population_path and os.path.exists(population_path):
        pop_records = load_pages_snapshot(population_path)
        host_stats = build_host_stats_from_records(pop_records)
    else:
        pop_records = snap_records
        host_stats = build_host_stats_from_records(snap_records)

    if spr_max is None:
        all_sprs = []
        for recs in (snap_records, pop_records):
            for r in recs:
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
    # 同步给 T 与 T_pop 注入 is_ow_or_adc（纯线上字段）
    for tbl in (T, T_pop):
        tbl["is_ow_or_adc"] = np.maximum(
            np.where(np.isfinite(tbl["ow"]) & (tbl["ow"] > 0.5), 1.0, 0.0),
            np.where(np.isfinite(tbl["adc_ge2"]) & (tbl["adc_ge2"] > 0.5), 1.0, 0.0),
        )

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
    w_eq = np.ones(len(data["y"]), dtype=float)
    w_tr_head, head_w_stats = compute_head_pair_weights(
        T, data["ia"][tr_m], data["ib"][tr_m], w_both_head=w_both_head, w_one_head=w_one_head,
    )
    ipw_dev = compute_ipw_weights(T["sr"], data["ia"][dv_m], data["ib"][dv_m], T_pop["sr"])

    models_raw_snap: Dict[str, Tuple[np.ndarray, Optional[float], Optional[float]]] = {}
    models_raw_pop: Dict[str, np.ndarray] = {}
    dropped_columns: Dict[str, List[Dict[str, Any]]] = {}
    tuning_histories: Dict[str, Any] = {}
    fitted_objs: Dict[str, Tuple[Any, np.ndarray]] = {}

    # 1. 基线与 legacy_refit
    base_snap = np.where(np.isfinite(T["__online_npv__"]), T["__online_npv__"], T["__npv_ori__"])
    if not np.any(np.isfinite(base_snap)):
        base_snap = score_legacy_formula(prepare_legacy_arrays(T, urls, True), LEGACY_ONLINE)
    base_pop = np.where(np.isfinite(T_pop["__online_npv__"]), T_pop["__online_npv__"], T_pop["__npv_ori__"])
    if not np.any(np.isfinite(base_pop)):
        base_pop = score_legacy_formula(prepare_legacy_arrays(T_pop, pop_urls, True), LEGACY_ONLINE)
    models_raw_snap["baseline_online_npv"] = (base_snap, None, None)
    models_raw_pop["baseline_online_npv"] = base_pop

    leg_snap, leg_info = fit_legacy_refit(
        T, urls,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
    )
    F_pop_leg = prepare_legacy_arrays(T_pop, pop_urls, use_double_div_spr=leg_info["use_double_div_spr"])
    leg_pop = score_legacy_formula(F_pop_leg, np.array(leg_info["fitted_vector"], dtype=float))
    models_raw_snap["legacy_refit"] = (leg_snap, None, None)
    models_raw_pop["legacy_refit"] = leg_pop

    # 1.2 路线 A 主力：legacy_refit_v2（护高端边界 + 头部提权 + 3项纯降权）
    leg2_snap, leg2_info = fit_legacy_refit_v2(
        T, urls,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
        w_tr=w_tr_head,
        use_double_div_spr=leg_info["use_double_div_spr"],
    )
    F_pop_leg2 = prepare_legacy_v2_arrays(T_pop, pop_urls, use_double_div_spr=leg_info["use_double_div_spr"])
    leg2_pop = score_legacy_v2_formula(F_pop_leg2, np.array(leg2_info["fitted_vector"], dtype=float))
    models_raw_snap["legacy_refit_v2"] = (leg2_snap, None, None)
    models_raw_pop["legacy_refit_v2"] = leg2_pop
    with open(os.path.join(out_dir, "legacy_refit_v2_constants.tsv"), "w", encoding="utf-8") as f:
        f.write("name\tonline\tfitted\tlo\thi\tfrozen\n")
        for r in leg2_info["constants_table"]:
            f.write(f"{r['name']}\t{r['online']}\t{r['fitted']}\t{r['bounds'][0]}\t{r['bounds'][1]}\t{r['frozen']}\n")

    # 2. 上轮 r06 参照版（仅作对照，看减法前后头部纯度变化）
    spec_r06 = build_fast_spec(T, mode="ga2m_strict", active_pc_bits=snap_audit["active_pc_bits"])
    cols_r06, drop_r06 = expand_and_filter_columns(spec_r06, T, train_page_idx, min_col_support=min_col_support)
    Z_r06 = build_design_matrix(T, cols_r06)
    m_r06, hist_r06 = tune_fast_gam(
        Z_r06, cols_r06,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_eq[tr_m],
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_eq[dv_m],
        hosts,
    )
    models_raw_snap["v1_ga2m_r06_ref"] = (m_r06.score_matrix(Z_r06), m_r06.delta1, m_r06.delta2)
    models_raw_pop["v1_ga2m_r06_ref"] = m_r06.score(T_pop)
    dropped_columns["v1_ga2m_r06_ref"] = drop_r06
    tuning_histories["v1_ga2m_r06_ref"] = hist_r06

    # 3. 本轮三大头部回正候选（100% 纯线上字段，零 title/mdc）
    for m_tag, clean_mode, tr_weights in (
        ("v1_gam_clean", "gam_clean", w_eq[tr_m]),
        ("v1_ga2m_clean_eq", "ga2m_clean", w_eq[tr_m]),
        ("v1_ga2m_clean_hw", "ga2m_clean", w_tr_head),
    ):
        spec = build_clean_head_spec(T, mode=clean_mode, active_pc_bits=snap_audit["active_pc_bits"])
        cols, dropped = expand_and_filter_columns(spec, T, train_page_idx, min_col_support=min_col_support)
        Z_c = build_design_matrix(T, cols)
        m_obj, hist = tune_fast_gam(
            Z_c, cols,
            data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], tr_weights,
            data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_eq[dv_m],
            hosts,
        )
        fitted_objs[m_tag] = (m_obj, Z_c)
        dropped_columns[m_tag] = dropped
        tuning_histories[m_tag] = hist
        models_raw_snap[m_tag] = (m_obj.score_matrix(Z_c), m_obj.delta1, m_obj.delta2)
        models_raw_pop[m_tag] = m_obj.score(T_pop)
        export_fast_java(m_obj, out_dir, tag=m_tag)
        if m_tag == "v1_ga2m_clean_hw":
            with open(os.path.join(out_dir, "column_audit_v1_ga2m_clean_hw.json"), "w", encoding="utf-8") as f:
                json.dump(column_audit_table(m_obj, Z_c[train_page_idx]), f, ensure_ascii=False, indent=2)

    # 4. 可选 Stage 2：接入 3,470 页五档标签做联合微调 v1_ga2m_clean_joint
    tier_label_audit: Dict[str, Any] = {}
    stage2_true_tier_eval: Dict[str, Any] = {}
    pop_tier_shares: Optional[List[float]] = None
    tier_by_snap_idx: Dict[int, int] = {}

    if tiers_path and os.path.exists(tiers_path):
        page_tiers, pop_tier_shares, tier_label_audit = load_tier_labels(tiers_path, empty_pop_path)
        for u, info in page_tiers.items():
            if u in url_to_idx:
                tier_by_snap_idx[url_to_idx[u]] = int(info["tier"])

        ti_tr = np.array([i for i in sorted(tier_by_snap_idx) if str(hosts[i]) in tr_hosts], dtype=int)
        ty_tr = np.array([tier_by_snap_idx[int(i)] for i in ti_tr], dtype=int)
        if len(ti_tr) >= 20:
            # 路线 A Stage 2：legacy_refit_v2_joint（受控乘法 + 五档联合锚定）
            leg2j_snap, leg2j_info = fit_legacy_refit_v2(
                T, urls,
                data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m],
                data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
                w_tr=w_tr_head,
                tier_idx=ti_tr, tier_y=ty_tr, lam_tier=1.0,
                use_double_div_spr=leg_info["use_double_div_spr"],
            )
            models_raw_snap["legacy_refit_v2_joint"] = (leg2j_snap, None, None)
            models_raw_pop["legacy_refit_v2_joint"] = score_legacy_v2_formula(
                F_pop_leg2, np.array(leg2j_info["fitted_vector"], dtype=float),
            )
            with open(os.path.join(out_dir, "legacy_refit_v2_joint_constants.tsv"), "w", encoding="utf-8") as f:
                f.write("name\tonline\tfitted\tlo\thi\tfrozen\n")
                for r in leg2j_info["constants_table"]:
                    f.write(f"{r['name']}\t{r['online']}\t{r['fitted']}\t{r['bounds'][0]}\t{r['bounds'][1]}\t{r['frozen']}\n")

            # 路线 B Stage 2：v1_ga2m_clean_joint（头部回正 GAM + 五档联合锚定）
            m_hw, Z_hw = fitted_objs["v1_ga2m_clean_hw"]
            base_dv_acc = evaluate_model_slices(
                m_hw.score_matrix(Z_hw), data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
                data["subset"][dv_m], data["sr_bucket"][dv_m], ipw_dev, m_hw.delta1, m_hw.delta2,
            )["overall"]["dir_acc"]
            joint_hist = []
            best_joint = None
            best_key = (-1.0, -1.0)
            for lam in (0.5, 1.0, 2.0):
                mj = fit_fast_gam(
                    Z_hw, m_hw.cols,
                    data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_tr_head,
                    hosts, m_hw.tau_site, m_hw.tau_page, m_hw.tau_inter, m_hw.tau_u,
                    tier_idx=ti_tr, tier_y=ty_tr, lam_tier=lam,
                )
                sc_j = mj.score_matrix(Z_hw)
                ev_j = evaluate_model_slices(
                    sc_j, data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m],
                    data["subset"][dv_m], data["sr_bucket"][dv_m], ipw_dev, mj.delta1, mj.delta2,
                )
                tv_tmp = evaluate_true_tiers(sc_j, np.zeros_like(sc_j), tier_by_snap_idx, hosts, T, dev_page_mask)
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
                feasible = 1.0 if dv_acc >= (base_dv_acc - 0.005) else 0.0
                cand_key = (feasible, mean_adj + 0.2 * dv_acc)
                if cand_key > best_key:
                    best_key = cand_key
                    best_joint = mj
            if best_joint is not None:
                tuning_histories["v1_ga2m_clean_joint"] = joint_hist
                models_raw_snap["v1_ga2m_clean_joint"] = (best_joint.score_matrix(Z_hw), best_joint.delta1, best_joint.delta2)
                models_raw_pop["v1_ga2m_clean_joint"] = best_joint.score(T_pop)
                export_fast_java(best_joint, out_dir, tag="v1_ga2m_clean_joint")

    # 5. 全套 Dev 评估 + 头部专项体检 + 定级映射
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

    thr_base, _ = fit_level_map_normal(base_pop)
    lv_old_snap = np.where(np.isfinite(T["__online_npv__"]), T["__online_npv__"], map_to_level(base_snap, thr_base))

    levels_snap_normal: Dict[str, np.ndarray] = {"baseline_online_npv": lv_old_snap}
    margin_bands_normal: Dict[str, Any] = {}
    semantic_cohorts_dev: Dict[str, Any] = {}
    head_diagnostics: Dict[str, Any] = {}
    bunching_pop: Dict[str, Any] = {}

    for mname in models_raw_snap:
        if mname == "baseline_online_npv":
            lv_s = lv_old_snap
            lv_p = map_to_level(base_pop, thr_base)
        else:
            thr_n, cum_n = fit_level_map_normal(models_raw_pop[mname])
            if mname == "v1_ga2m_clean_hw":
                save_level_map_tsv(os.path.join(out_dir, "level_map_normal.tsv"), thr_n, "method: carbon07_v1_ga2m_clean_hw_normal_-2_3")
                save_url_intervals_tsv(os.path.join(out_dir, "url_intervals_normal.tsv"), cum_n)
            elif mname == "v1_ga2m_clean_joint":
                save_level_map_tsv(os.path.join(out_dir, "level_map_joint_normal.tsv"), thr_n, "method: carbon07_v1_ga2m_clean_joint_normal_-2_3")
            lv_s = map_to_level(models_raw_snap[mname][0], thr_n)
            lv_p = map_to_level(models_raw_pop[mname], thr_n)
            levels_snap_normal[mname] = lv_s

        margin_bands_normal[mname] = evaluate_margin_bands(
            lv_s, data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], data["subset"][dv_m],
        )
        semantic_cohorts_dev[mname] = semantic_cohort_and_band_report(
            lv_s, lv_old_snap, T, page_semantic, urls, eval_mask=dev_page_mask,
        )
        head_diagnostics[mname] = evaluate_head_diagnostics(
            models_raw_snap[mname][0], lv_s, lv_old_snap, T, urls, hosts, snap_records,
            page_semantic, data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], dev_page_mask, top_k=20,
        )
        if mname in ("v1_ga2m_r06_ref", "v1_ga2m_clean_hw"):
            bunching_pop[mname] = bunching_and_tie_audit(models_raw_pop[mname], lv_p)

        if tier_by_snap_idx:
            stage2_true_tier_eval[f"{mname}__定级甲(正态)"] = evaluate_true_tiers(
                models_raw_snap[mname][0], lv_s, tier_by_snap_idx, hosts, T, dev_page_mask,
            )
            if pop_tier_shares is not None and mname != "baseline_online_npv":
                thr_t, cum_t = fit_level_map_tier(models_raw_pop[mname], pop_tier_shares)
                if mname in ("v1_ga2m_clean_hw", "v1_ga2m_clean_joint"):
                    save_level_map_tsv(os.path.join(out_dir, f"level_map_tier_{mname}.tsv"), thr_t, f"method: tier_matched_{mname}")
                    save_url_intervals_tsv(os.path.join(out_dir, "url_intervals_tier.tsv"), cum_t)
                lv_t = map_to_level(models_raw_snap[mname][0], thr_t)
                stage2_true_tier_eval[f"{mname}__定级乙(按档位占比)"] = evaluate_true_tiers(
                    models_raw_snap[mname][0], lv_t, tier_by_snap_idx, hosts, T, dev_page_mask,
                )

    m_main, _ = fitted_objs["v1_ga2m_clean_hw"]
    var_terms, var_layers = variance_contributions(T_pop, m_main)

    # Bootstrap CI on Dev
    sc_hw = models_raw_snap["v1_ga2m_clean_hw"][0]
    ok_dv = np.isfinite(base_snap[data["ia"][dv_m]]) & np.isfinite(base_snap[data["ib"][dv_m]])
    boot_dev = {}
    if np.any(ok_dv):
        ia_d, ib_d, y_d = data["ia"][dv_m][ok_dv], data["ib"][dv_m][ok_dv], data["y"][dv_m][ok_dv]
        d1, l1, h1 = paired_host_bootstrap(sc_hw[ia_d] - sc_hw[ib_d], base_snap[ia_d] - base_snap[ib_d], y_d, hosts[ia_d], seed=seed)
        d2, l2, h2 = paired_host_bootstrap(
            sc_hw[ia_d] - sc_hw[ib_d],
            models_raw_snap["v1_ga2m_r06_ref"][0][ia_d] - models_raw_snap["v1_ga2m_r06_ref"][0][ib_d],
            y_d, hosts[ia_d], seed=seed,
        )
        boot_dev = {
            "v1_ga2m_clean_hw_vs_baseline_dev": {"diff": round(d1, 4), "ci_lo": round(l1, 4), "ci_hi": round(h1, 4)},
            "v1_ga2m_clean_hw_vs_r06_ref_dev": {"diff": round(d2, 4), "ci_lo": round(l2, 4), "ci_hi": round(h2, 4)},
        }

    spotchecks = {
        "v1_ga2m_clean_hw_ge900_dev30": sample_spotcheck_pages(
            urls, hosts, snap_records, T, levels_snap_normal["v1_ga2m_clean_hw"], lv_old_snap,
            page_semantic, dev_page_mask, 900, 1000, k=30, seed=seed,
        ),
        "v1_ga2m_clean_hw_580_620_dev30": sample_spotcheck_pages(
            urls, hosts, snap_records, T, levels_snap_normal["v1_ga2m_clean_hw"], lv_old_snap,
            page_semantic, dev_page_mask, 580, 620, k=30, seed=seed,
        ),
    }

    summary = {
        "test_locked": not unlock_test,
        "split_leakage_hosts": leak_hosts,
        "head_weight_stats": head_w_stats,
        "legacy_refit_v2_audit": {k: v for k, v in leg2_info.items() if k != "fitted_vector"},
        "snapshot_audit": snap_audit,
        "population_audit": pop_audit,
        "label_stats": label_stats,
        "dropped_columns": dropped_columns,
        "tuning_histories": tuning_histories,
        "dev_eval": dev_eval,
        "slice_eval": slice_eval,
        "test_eval": test_eval if unlock_test else "LOCKED_UNTIL_FINAL_SIGNOFF",
        "bootstrap_dev": boot_dev,
        "margin_bands_normal": margin_bands_normal,
        "semantic_cohorts_dev": semantic_cohorts_dev,
        "head_diagnostics": head_diagnostics,
        "bunching_population": bunching_pop,
        "variance_layers_main": var_layers,
        "variance_terms_main": var_terms[:20],
        "spotcheck_lists": spotchecks,
        "tier_label_audit": tier_label_audit,
        "stage2_true_tier_eval": stage2_true_tier_eval,
    }

    with open(os.path.join(out_dir, "carbon07_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "carbon07_auto_report.md"), "w", encoding="utf-8") as f:
        f.write(render_carbon07_md(summary))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--population", default=None)
    ap.add_argument("--tiers", default=None)
    ap.add_argument("--empty-pop", default=None)
    ap.add_argument("--spr-max", type=float, default=None)
    ap.add_argument("--min-col-support", type=int, default=50)
    ap.add_argument("--w-both-head", type=float, default=5.0)
    ap.add_argument("--w-one-head", type=float, default=2.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    summary = run_carbon07(
        pairs_path=a.pairs,
        labels_path=a.labels,
        snapshot_path=a.snapshot,
        out_dir=a.out,
        population_path=a.population,
        tiers_path=a.tiers,
        empty_pop_path=a.empty_pop,
        spr_max=a.spr_max,
        min_col_support=a.min_col_support,
        w_both_head=a.w_both_head,
        w_one_head=a.w_one_head,
        unlock_test=a.unlock_test,
        seed=a.seed,
    )
    print(f"Carbon-07 执行完成 -> {a.out}/carbon07_auto_report.md (test_locked={summary['test_locked']})")
    for m, r in summary["dev_eval"].items():
        ov = r["overall"]
        h900 = summary["head_diagnostics"][m]["head_pair_slices"]["dev_npv900_vs_700"]["dir_acc"]
        print(f"  [DEV] {m:<22s} dir_acc={ov['dir_acc']:.4f} head_900v700={h900} logloss={ov['logloss']:.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""NPV V2 纯正文内容质量特征效果验证与 4 维消融评测脚本（同时适用于 Stage 2 5,000 页与 Stage 3 全量 2 万页）。

特点：
  - 不含任何小模型蒸馏代码与外部 ML 依赖（仅复用 v1_fast 白盒 GAM/GA2M 框架）；
  - 支持传入一个或多个阶段的标注 jsonl（如 Stage 1 + Stage 2 增量合并），自动锁定双边均已标注的完整偏序对子集；
  - 同屏对比 5 组模型（Test 默认封存）：
      1. baseline_online_npv  : 现网线上 NPV
      2. v1_ga2m_clean_hw     : 纯结构化 V1 头部回正版（零正文内容特征）
      3. v2_content_only_tier : V1 + 仅加单一综合内容档 content_quality_tier
      4. v2_content_4dim_1d   : V1 + 完整 4 维 + 综合档（纯 1D，无交互）
      5. v2_content_4dim_ga2m : V1 + 完整 4 维 + 综合档 + 高 sr/官方站二维交互（主力验证版）
  - 并行输出 4 维逐项消融（Leave-One-Out Ablation）：量化体裁 / 投入深度 / 商业意图 / 一手原创各自真实贡献。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_V1_FAST_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "v1_fast"))
for _p in (_THIS_DIR, _V1_FAST_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evaluate import (  # noqa: E402
    evaluate_head_diagnostics,
    evaluate_model_slices,
    fit_level_map_normal,
    map_to_level,
    paired_host_bootstrap,
    variance_contributions,
)
from features import (  # noqa: E402
    build_feature_table,
    build_host_stats_from_records,
    load_pages_snapshot,
)
from models import (  # noqa: E402
    LEGACY_ONLINE,
    build_clean_head_spec,
    build_design_matrix,
    compute_head_pair_weights,
    expand_and_filter_columns,
    prepare_legacy_arrays,
    score_legacy_formula,
    tune_fast_gam,
)
from pq_pack import load_pq_labels_by_url  # noqa: E402
from run_carbon06 import compute_ipw_weights, load_pairs_and_labels  # noqa: E402
from tier_pack import host_split  # noqa: E402


def inject_pq_teacher_columns(
    T_base: Dict[str, np.ndarray],
    urls: List[str],
    pq_labels_by_url: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """将 page_quality_v1 的 4 维 + 综合档写入特征表，并返回每个页面是否已有有效标注的布尔掩码。"""
    T = dict(T_base)
    n = len(urls)
    has_lb = np.zeros(n, dtype=bool)
    cols = {
        "pq_tier": np.zeros(n, dtype=float),
        "pq_effort": np.zeros(n, dtype=float),
        "pq_promo_any": np.zeros(n, dtype=float),
        "pq_hard_ad": np.zeros(n, dtype=float),
        "pq_primary": np.zeros(n, dtype=float),
        "pq_fmt_ref": np.zeros(n, dtype=float),
        "pq_fmt_depth": np.zeros(n, dtype=float),
        "pq_fmt_routine": np.zeros(n, dtype=float),
        "pq_fmt_list_thin": np.zeros(n, dtype=float),
    }
    for i, u in enumerate(urls):
        lb = pq_labels_by_url.get(u)
        if lb is None:
            continue
        has_lb[i] = True
        fmt = str(lb["content_format"])
        comm = int(lb["commercial_intent"])
        orig = int(lb["originality_primary"])
        cols["pq_tier"][i] = float(lb["content_quality_tier"])
        cols["pq_effort"][i] = float(lb["effort_depth"])
        cols["pq_promo_any"][i] = 1.0 if comm >= 1 else 0.0
        cols["pq_hard_ad"][i] = 1.0 if comm == 2 else 0.0
        cols["pq_primary"][i] = 1.0 if orig == 2 else 0.0
        cols["pq_fmt_ref"][i] = 1.0 if fmt == "reference_doc" else 0.0
        cols["pq_fmt_depth"][i] = 1.0 if fmt == "depth_guide" else 0.0
        cols["pq_fmt_routine"][i] = 1.0 if fmt == "routine_notice" else 0.0
        cols["pq_fmt_list_thin"][i] = 1.0 if fmt in ("listing_nav", "thin_garbage") else 0.0

    T.update(cols)
    return T, has_lb


def build_v2_spec(
    T: Dict[str, np.ndarray],
    active_pc_bits: Optional[List[int]],
    mode: str = "4dim_ga2m",
    drop_dim: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """按模式构建特征规格：
      - 'only_tier' : V1 + 单标量 pq_tier
      - '4dim_1d'   : V1 + 完整 4 维 + 综合档（纯 1D）
      - '4dim_ga2m' : V1 + 完整 4 维 + 综合档 + 高 sr/官方站 2D 交互（支持 drop_dim 消融）
    """
    terms = list(build_clean_head_spec(T, mode="ga2m_clean", active_pc_bits=active_pc_bits))
    if mode == "only_tier":
        terms.append({"name": "pq_tier", "layer": "内容", "kind": "ramps", "knots": [0.0, 1.0, 2.0, 3.0, 4.0], "mono": 1})
        return terms

    # 完整 4 维 + 综合档（消融时跳过指定维度；注意消融任一子维时也同步去掉综合档 pq_tier，否则综合档会掩盖消融效果）
    if drop_dim is None:
        terms.append({"name": "pq_tier", "layer": "内容", "kind": "ramps", "knots": [0.0, 1.0, 2.0, 3.0, 4.0], "mono": 1})
    if drop_dim != "effort":
        terms.append({"name": "pq_effort", "layer": "内容", "kind": "ramps", "knots": [0.0, 1.0, 2.0, 3.0, 4.0], "mono": 1})
    if drop_dim != "commercial":
        terms.append({"name": "pq_promo_any", "layer": "内容", "kind": "linear", "mono": -1})
        terms.append({"name": "pq_hard_ad", "layer": "内容", "kind": "linear", "mono": -1})
    if drop_dim != "originality":
        terms.append({"name": "pq_primary", "layer": "内容", "kind": "linear", "mono": 1})
    if drop_dim != "format":
        terms.append({"name": "pq_fmt_ref", "layer": "内容", "kind": "linear", "mono": 1})
        terms.append({"name": "pq_fmt_depth", "layer": "内容", "kind": "linear", "mono": 1})
        terms.append({"name": "pq_fmt_routine", "layer": "内容", "kind": "linear", "mono": -1})
        terms.append({"name": "pq_fmt_list_thin", "layer": "内容", "kind": "linear", "mono": -1})

    if mode == "4dim_ga2m":
        inter_cols: List[str] = []
        if drop_dim != "commercial":
            inter_cols.append("pq_promo_any")
        if drop_dim != "format":
            inter_cols.extend(["pq_fmt_routine", "pq_fmt_list_thin"])
        for c in inter_cols:
            terms.append({
                "name": f"sr_x_{c}",
                "layer": "交互",
                "kind": "inter2d_ramps",
                "x": "sr",
                "y": c,
                "x_knots": [40.0, 70.0, 95.0],
                "mono": -1,
            })
        for c in [x for x in ("pq_promo_any", "pq_fmt_routine") if x in inter_cols]:
            terms.append({
                "name": f"official_x_{c}",
                "layer": "交互",
                "kind": "inter2d_ramps",
                "x": "is_ow_or_adc",
                "y": c,
                "x_knots": [0.0, 1.0],
                "mono": -1,
            })
    return terms


def run_content_effect_eval(
    pairs_path: str,
    labels_path: str,
    snapshot_path: str,
    pq_labels_paths: List[str],
    out_dir: str,
    population_path: Optional[str] = None,
    pq_empty_path: Optional[str] = None,
    spr_max: Optional[float] = None,
    min_col_support: int = 20,
    w_both_head: float = 5.0,
    w_one_head: float = 2.5,
    run_ablation: bool = True,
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

    T_base, urls, hosts, snap_audit, _ = build_feature_table(
        snap_records, host_stats=host_stats, spr_max=spr_max, min_pc_bit_count=min_col_support,
    )
    T_pop, _, _, _, _ = build_feature_table(
        pop_records, host_stats=host_stats, spr_max=spr_max, active_pc_bits=snap_audit["active_pc_bits"],
    )
    for tbl in (T_base, T_pop):
        tbl["is_ow_or_adc"] = np.maximum(
            np.where(np.isfinite(tbl["ow"]) & (tbl["ow"] > 0.5), 1.0, 0.0),
            np.where(np.isfinite(tbl["adc_ge2"]) & (tbl["adc_ge2"] > 0.5), 1.0, 0.0),
        )

    pq_labels_by_url = load_pq_labels_by_url(pq_labels_paths, empty_path=pq_empty_path)
    T_v2, has_pq = inject_pq_teacher_columns(T_base, urls, pq_labels_by_url)

    url_to_idx = {u: i for i, u in enumerate(urls)}
    data, page_semantic, _ = load_pairs_and_labels(pairs_path, labels_path, url_to_idx)

    # 仅保留双边均已有 page_quality_v1 标签的完整偏序对（Stage 2 5000页 & Stage 3 2万页统一无缝适配！）
    both_labeled = has_pq[data["ia"]] & has_pq[data["ib"]]
    is_main = (data["batch"] > 0) & both_labeled
    tr_m = is_main & (data["split"] == "train")
    dv_m = is_main & (data["split"] == "dev")
    te_m = is_main & (data["split"] == "test")
    sl_m = (data["batch"] == 0) & both_labeled

    tr_hosts = set(hosts[np.concatenate([data["ia"][tr_m], data["ib"][tr_m]])]) if np.any(tr_m) else set()
    dv_hosts = set(hosts[np.concatenate([data["ia"][dv_m], data["ib"][dv_m]])]) if np.any(dv_m) else set()
    te_hosts = set(hosts[np.concatenate([data["ia"][te_m], data["ib"][te_m]])]) if np.any(te_m) else set()
    leak_hosts = len((tr_hosts & dv_hosts) | (tr_hosts & te_hosts) | (dv_hosts & te_hosts))

    train_page_idx = np.unique(np.concatenate([data["ia"][tr_m], data["ib"][tr_m]]))
    dev_page_mask = has_pq & np.array([str(h) in dv_hosts or host_split(str(h)) == "dev" for h in hosts], dtype=bool)

    w_eq = np.ones(len(data["y"]), dtype=float)
    w_tr_head, _ = compute_head_pair_weights(
        T_base, data["ia"][tr_m], data["ib"][tr_m], w_both_head=w_both_head, w_one_head=w_one_head,
    )
    ipw_dev = compute_ipw_weights(T_base["sr"], data["ia"][dv_m], data["ib"][dv_m], T_pop["sr"])

    models_raw: Dict[str, Tuple[np.ndarray, Optional[float], Optional[float]]] = {}
    var_decomp: Dict[str, Any] = {}

    # 1. 现网基线
    base_snap = np.where(np.isfinite(T_base["__online_npv__"]), T_base["__online_npv__"], T_base["__npv_ori__"])
    if not np.any(np.isfinite(base_snap)):
        base_snap = score_legacy_formula(prepare_legacy_arrays(T_base, urls, True), LEGACY_ONLINE)
    models_raw["baseline_online_npv"] = (base_snap, None, None)

    # 2. V1 纯结构化基线（在完全相同的激活偏序对子集上训练，保证绝对公平对比）
    spec_v1 = build_clean_head_spec(T_base, mode="ga2m_clean", active_pc_bits=snap_audit["active_pc_bits"])
    cols_v1, _ = expand_and_filter_columns(spec_v1, T_base, train_page_idx, min_col_support=min_col_support)
    Z_v1 = build_design_matrix(T_base, cols_v1)
    m_v1, _ = tune_fast_gam(
        Z_v1, cols_v1,
        data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_tr_head,
        data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_eq[dv_m],
        hosts,
    )
    sc_v1 = m_v1.score_matrix(Z_v1)
    models_raw["v1_ga2m_clean_hw"] = (sc_v1, m_v1.delta1, m_v1.delta2)
    t_rows_v1, l_share_v1 = variance_contributions(T_base, m_v1)
    var_decomp["v1_ga2m_clean_hw"] = {"layer_share": l_share_v1, "top_terms": t_rows_v1[:12]}

    def _fit_v2(tag: str, mode: str, drop_dim: Optional[str] = None) -> np.ndarray:
        spec = build_v2_spec(T_v2, snap_audit["active_pc_bits"], mode=mode, drop_dim=drop_dim)
        cols, _ = expand_and_filter_columns(spec, T_v2, train_page_idx, min_col_support=min_col_support)
        Z = build_design_matrix(T_v2, cols)
        m, _ = tune_fast_gam(
            Z, cols,
            data["ia"][tr_m], data["ib"][tr_m], data["y"][tr_m], w_tr_head,
            data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], w_eq[dv_m],
            hosts,
        )
        sc = m.score_matrix(Z)
        models_raw[tag] = (sc, m.delta1, m.delta2)
        tr_r, ls = variance_contributions(T_v2, m)
        var_decomp[tag] = {"layer_share": ls, "top_terms": tr_r[:12]}
        return sc

    # 3. 主线 V2 对比（单档 vs 4维1D vs 4维+交互）
    _fit_v2("v2_content_only_tier", mode="only_tier")
    _fit_v2("v2_content_4dim_1d", mode="4dim_1d")
    _fit_v2("v2_content_4dim_ga2m", mode="4dim_ga2m")

    # 4. 4 维逐项消融（先跑“仅4维不含综合档”作为消融基准，再逐一去掉 1 个维度）
    ablation_tags: List[str] = []
    if run_ablation:
        _fit_v2("v2_4dim_no_tier_ref", mode="4dim_ga2m", drop_dim="only_drop_tier")
        ablation_tags.append("v2_4dim_no_tier_ref")
        for dim in ("format", "effort", "commercial", "originality"):
            tag = f"ablate_no_{dim}"
            _fit_v2(tag, mode="4dim_ga2m", drop_dim=dim)
            ablation_tags.append(tag)

    # 5. 全套 Dev / 切片 / 头部纯度评测
    dev_eval: Dict[str, Any] = {}
    slice_eval: Dict[str, Any] = {}
    test_eval: Dict[str, Any] = {}
    boot_vs_v1: Dict[str, Any] = {}
    head_diag: Dict[str, Any] = {}
    pq_head_purity: Dict[str, Any] = {}

    d_v1_dev = sc_v1[data["ia"][dv_m]] - sc_v1[data["ib"][dv_m]]
    host_a_dev = hosts[data["ia"][dv_m]]

    for mname, (sc, d1, d2) in models_raw.items():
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
            ipw_te = compute_ipw_weights(T_base["sr"], data["ia"][te_m], data["ib"][te_m], T_pop["sr"])
            test_eval[mname] = evaluate_model_slices(
                sc, data["ia"][te_m], data["ib"][te_m], data["y"][te_m],
                data["subset"][te_m], data["sr_bucket"][te_m], ipw_te, d1, d2,
            )
        if mname != "v1_ga2m_clean_hw":
            d_m_dev = sc[data["ia"][dv_m]] - sc[data["ib"][dv_m]]
            b_diff, b_lo, b_hi = paired_host_bootstrap(
                d_m_dev, d_v1_dev, data["y"][dv_m], host_a_dev, n_boot=400, seed=seed,
            )
            boot_vs_v1[mname] = {"diff": round(b_diff, 4), "ci95": [round(b_lo, 4), round(b_hi, 4)]}

        # 仅为主线 5 模型跑头部专项体检
        if mname not in ablation_tags:
            lmap, _ = fit_level_map_normal(sc[dev_page_mask])
            lvl_snap = map_to_level(sc, lmap)
            head_diag[mname] = evaluate_head_diagnostics(
                sc, lvl_snap, base_snap, T_base, urls, hosts, snap_records, page_semantic,
                data["ia"][dv_m], data["ib"][dv_m], data["y"][dv_m], dev_page_mask, top_k=20,
            )
            dev_idxs = np.flatnonzero(dev_page_mask & np.isfinite(sc))
            top20_idx = dev_idxs[np.argsort(-sc[dev_idxs])[:20]] if len(dev_idxs) > 0 else np.array([], dtype=int)
            ge800_idx = np.flatnonzero(dev_page_mask & np.isfinite(lvl_snap) & (lvl_snap >= 800))

            def _pq_slice(idxs: np.ndarray) -> Dict[str, Any]:
                lbs = [pq_labels_by_url[urls[int(i)]] for i in idxs if urls[int(i)] in pq_labels_by_url]
                if not lbs:
                    return {"n": 0}
                nl = len(lbs)
                return {
                    "n": nl,
                    "mean_tier": round(float(np.mean([int(x["content_quality_tier"]) for x in lbs])), 3),
                    "high_value_rate": round(sum(1 for x in lbs if x["content_format"] in ("reference_doc", "depth_guide")) / nl, 4),
                    "routine_rate": round(sum(1 for x in lbs if x["content_format"] == "routine_notice") / nl, 4),
                    "promo_rate": round(sum(1 for x in lbs if int(x["commercial_intent"]) >= 1) / nl, 4),
                    "listing_thin_rate": round(sum(1 for x in lbs if x["content_format"] in ("listing_nav", "thin_garbage")) / nl, 4),
                }

            pq_head_purity[mname] = {"top20": _pq_slice(top20_idx), "ge800": _pq_slice(ge800_idx)}

    summary = {
        "split_leakage_hosts": leak_hosts,
        "test_locked": not unlock_test,
        "coverage": {
            "n_labeled_pages_in_snapshot": int(has_pq.sum()),
            "n_total_snapshot_pages": len(urls),
            "active_train_rows": int(tr_m.sum()),
            "active_dev_rows": int(dv_m.sum()),
            "active_slice_rows": int(sl_m.sum()),
            "n_dev_labeled_pages": int(dev_page_mask.sum()),
        },
        "dev_eval": dev_eval,
        "slice_eval": slice_eval,
        "test_eval": test_eval,
        "boot_vs_v1": boot_vs_v1,
        "ablation_tags": ablation_tags,
        "variance_decomp": var_decomp,
        "head_diagnostics": head_diag,
        "pq_head_purity": pq_head_purity,
    }

    with open(os.path.join(out_dir, "v2_content_effect_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "v2_content_effect_report.md"), "w", encoding="utf-8") as f:
        f.write(_render_report_md(summary))

    return summary


def _render_report_md(summary: Dict[str, Any]) -> str:
    cov = summary["coverage"]
    v1_acc = summary["dev_eval"]["v1_ga2m_clean_hw"]["overall"]["dir_acc"]
    v2_acc = summary["dev_eval"]["v2_content_4dim_ga2m"]["overall"]["dir_acc"]
    gain_pt = (v2_acc - v1_acc) * 100.0

    def _f4(v: Any) -> str:
        if v is None:
            return "—"
        fv = float(v)
        return "—" if not np.isfinite(fv) else f"{fv:.4f}"

    def _pct(d: Dict[str, Any], k: str) -> str:
        return f"{float(d[k]):.1%}" if (k in d and d[k] is not None) else "—"

    lines = [
        "# NPV V2 纯正文内容质量特征效果与 4 维消融评测报告",
        "",
        f"- 已标注匹配页数：**{cov['n_labeled_pages_in_snapshot']:,} / {cov['n_total_snapshot_pages']:,}** | "
        f"双边激活偏序行：Train **{cov['active_train_rows']:,}** / Dev **{cov['active_dev_rows']:,}** / 痛点切片 **{cov['active_slice_rows']:,}**",
        f"- Host 泄漏检查：`split_leakage_hosts = {summary['split_leakage_hosts']}` | Test 集状态：`{'LOCKED' if summary['test_locked'] else 'UNLOCKED'}`",
        f"- **核心净增益结论**：`v1_ga2m_clean_hw` (`{v1_acc:.4f}`) → `v2_content_4dim_ga2m` (`{v2_acc:.4f}`)，**Dev 方向一致率净提升 `{gain_pt:+.2f} pt`**。",
        "",
        "## 1. 主线 5 模型 Dev 同台对比（完全相同的双边激活偏序对子集）",
        "| 模型 | 方向一致率 | ΔvsV1 (95% CI) | `much` 一致率 | ±1档 | LogLoss | IPW大盘 | 站内 | 跨站 | 软文切片 | 跨界政务 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    main_order = [
        "baseline_online_npv",
        "v1_ga2m_clean_hw",
        "v2_content_only_tier",
        "v2_content_4dim_1d",
        "v2_content_4dim_ga2m",
    ]
    for mname in main_order:
        if mname not in summary["dev_eval"]:
            continue
        ev = summary["dev_eval"][mname]
        ov = ev["overall"]
        bs = ev.get("slices", {})
        sl = summary.get("slice_eval", {}).get(mname, {}).get("slices", {})
        b_info = summary["boot_vs_v1"].get(mname)
        ci_s = (
            f"{b_info['diff'] * 100:+.2f}pt [{b_info['ci95'][0] * 100:+.2f}, {b_info['ci95'][1] * 100:+.2f}]"
            if b_info else "—"
        )
        lines.append(
            f"| `{mname}` | **{_f4(ov.get('dir_acc'))}** | {ci_s} | {_f4(ov.get('much_acc'))} | {_f4(ov.get('within1_acc'))} | "
            f"{_f4(ov.get('logloss'))} | {_f4(ev.get('overall_ipw', {}).get('dir_acc_ipw'))} | "
            f"{_f4(bs.get('subset:in_site', {}).get('dir_acc'))} | {_f4(bs.get('subset:cross_random', {}).get('dir_acc'))} | "
            f"{_f4(sl.get('subset:slice_soft_ad', {}).get('dir_acc'))} | {_f4(sl.get('subset:slice_cross_gov', {}).get('dir_acc'))} |"
        )

    if summary["ablation_tags"]:
        ref_acc = summary["dev_eval"]["v2_4dim_no_tier_ref"]["overall"]["dir_acc"]
        ref_ll = summary["dev_eval"]["v2_4dim_no_tier_ref"]["overall"]["logloss"]
        lines += [
            "",
            "## 2. 4 维正交特征逐项消融（相对“纯 4 维组合”去掉单维后的变化）",
            "| 消融配置 | Dev 方向一致率 | Δvs 4维全集 | Dev LogLoss | ΔLogLoss |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for tag in summary["ablation_tags"]:
            ov = summary["dev_eval"][tag]["overall"]
            da = (ov["dir_acc"] - ref_acc) * 100.0
            dl = ov["logloss"] - ref_ll
            lines.append(f"| `{tag}` | {ov['dir_acc']:.4f} | {da:+.2f}pt | {ov['logloss']:.4f} | {dl:+.4f} |")

    lines += [
        "",
        "## 3. 方差贡献分层（核查站点底盘与 V2 内容层权重占比）",
        "| 模型 | 站点层 | 现网页面层 | **V2 纯正文内容层** | 交互层 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for mname in main_order:
        if mname not in summary["variance_decomp"]:
            continue
        ls = summary["variance_decomp"][mname].get("layer_share", {})
        lines.append(
            f"| `{mname}` | {ls.get('站点', 0.0):.1%} | {ls.get('页面', 0.0):.1%} | "
            f"**{ls.get('内容', 0.0):.1%}** | {ls.get('交互', 0.0):.1%} |"
        )

    lines += [
        "",
        "## 4. Dev 头部（Top 20 & ≥800）全网内容纯度体检",
        "| 模型 | Top20 均档 | Top20 正式/深度占比 | Top20 事务/招投标占比 | Top20 软文占比 | ≥800 事务占比 | ≥800 软文占比 | 强强对(both sr≥75)一致率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname in main_order:
        if mname not in summary["head_diagnostics"]:
            continue
        pqh = summary["pq_head_purity"].get(mname, {})
        t20 = pqh.get("top20", {})
        g800 = pqh.get("ge800", {})
        hs75 = summary["head_diagnostics"][mname].get("head_slices", {}).get("dev_both_sr75", {}).get("dir_acc")
        lines.append(
            f"| `{mname}` | {t20.get('mean_tier', '—')} | "
            f"{_pct(t20, 'high_value_rate')} | {_pct(t20, 'routine_rate')} | {_pct(t20, 'promo_rate')} | "
            f"{_pct(g800, 'routine_rate')} | {_pct(g800, 'promo_rate')} | {_f4(hs75)} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="NPV V2 纯正文内容特征效果与 4 维消融评测（支持 5,000 页与 2 万页）")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--population", default=None)
    ap.add_argument("--pq-labels", nargs="+", required=True, help="传入 1 个或多个阶段的教师标注 jsonl（如 stage1.jsonl stage2_delta.jsonl）")
    ap.add_argument("--pq-empty", default=None, help="pq_v1_empty_lt30.jsonl（可选）")
    ap.add_argument("--spr-max", type=float, default=None)
    ap.add_argument("--min-col-support", type=int, default=20)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--unlock-test", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    res = run_content_effect_eval(
        pairs_path=args.pairs,
        labels_path=args.labels,
        snapshot_path=args.snapshot,
        population_path=args.population,
        pq_labels_paths=args.pq_labels,
        pq_empty_path=args.pq_empty,
        spr_max=args.spr_max,
        min_col_support=args.min_col_support,
        run_ablation=not args.no_ablation,
        unlock_test=args.unlock_test,
        seed=args.seed,
    )
    print(json.dumps({
        "coverage": res["coverage"],
        "split_leakage_hosts": res["split_leakage_hosts"],
        "v1_dir_acc": res["dev_eval"]["v1_ga2m_clean_hw"]["overall"]["dir_acc"],
        "v2_only_tier_dir_acc": res["dev_eval"]["v2_content_only_tier"]["overall"]["dir_acc"],
        "v2_4dim_ga2m_dir_acc": res["dev_eval"]["v2_content_4dim_ga2m"]["overall"]["dir_acc"],
        "boot_v2_vs_v1": res["boot_vs_v1"]["v2_content_4dim_ga2m"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

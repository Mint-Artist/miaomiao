#!/usr/bin/env python3
"""Carbon-06 (v1_fast) 端到端单测套件：梯度精度、稀疏列防爆、单调折线、Stage1/Stage2 全链路与盲审包自检。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import (
    build_clean_head_spec,
    compute_safe_column_scales,
    ordinal_pairwise_nll_and_grad,
    ordinal_tier_nll_and_grad,
)
from run_carbon06 import run_carbon06
from run_carbon07 import run_carbon07
from tier_pack import extract_clean_json, host_split, make_blind_review_html, prepare_pack


class TestCarbon06FastSuite(unittest.TestCase):
    def test_01_pairwise_and_tier_analytical_gradients(self) -> None:
        rng = np.random.default_rng(7)
        d = rng.normal(0.0, 1.4, size=60)
        y = rng.choice([-2, -1, 0, 1, 2], size=60)
        w = rng.uniform(0.5, 2.0, size=60)
        a1, a2 = -0.35, 0.25

        nll, gd, ga1, ga2 = ordinal_pairwise_nll_and_grad(d, y, w, a1, a2)
        eps = 1e-6
        for i in (0, 11, 29, 59):
            dp = d.copy()
            dm = d.copy()
            dp[i] += eps
            dm[i] -= eps
            fd = (ordinal_pairwise_nll_and_grad(dp, y, w, a1, a2)[0] - ordinal_pairwise_nll_and_grad(dm, y, w, a1, a2)[0]) / (2 * eps)
            self.assertAlmostEqual(float(gd[i]), float(fd), places=6)

        fd_a1 = (ordinal_pairwise_nll_and_grad(d, y, w, a1 + eps, a2)[0] - ordinal_pairwise_nll_and_grad(d, y, w, a1 - eps, a2)[0]) / (2 * eps)
        fd_a2 = (ordinal_pairwise_nll_and_grad(d, y, w, a1, a2 + eps)[0] - ordinal_pairwise_nll_and_grad(d, y, w, a1, a2 - eps)[0]) / (2 * eps)
        self.assertAlmostEqual(ga1, float(fd_a1), places=6)
        self.assertAlmostEqual(ga2, float(fd_a2), places=6)
        self.assertTrue(np.isfinite(nll))

        # 单页 0~4 档有序似然解析梯度核验
        s = rng.normal(0.2, 1.1, size=50)
        tier = rng.choice([0, 1, 2, 3, 4], size=50)
        wt = rng.uniform(0.5, 1.8, size=50)
        b_kt = 0.2
        b_cuts = np.array([-1.2, -0.1, 0.3, 0.15], dtype=float)
        tnll, gs, gb_kt, gb_cuts = ordinal_tier_nll_and_grad(s, tier, wt, b_kt, b_cuts)
        self.assertTrue(np.isfinite(tnll))

        for i in (0, 17, 49):
            sp = s.copy()
            sm = s.copy()
            sp[i] += eps
            sm[i] -= eps
            fds = (ordinal_tier_nll_and_grad(sp, tier, wt, b_kt, b_cuts)[0] - ordinal_tier_nll_and_grad(sm, tier, wt, b_kt, b_cuts)[0]) / (2 * eps)
            self.assertAlmostEqual(float(gs[i]), float(fds), places=6)

        fd_kt = (ordinal_tier_nll_and_grad(s, tier, wt, b_kt + eps, b_cuts)[0] - ordinal_tier_nll_and_grad(s, tier, wt, b_kt - eps, b_cuts)[0]) / (2 * eps)
        self.assertAlmostEqual(gb_kt, float(fd_kt), places=6)

        for k in range(4):
            cp = b_cuts.copy()
            cm = b_cuts.copy()
            cp[k] += eps
            cm[k] -= eps
            fdc = (ordinal_tier_nll_and_grad(s, tier, wt, b_kt, cp)[0] - ordinal_tier_nll_and_grad(s, tier, wt, b_kt, cm)[0]) / (2 * eps)
            self.assertAlmostEqual(float(gb_cuts[k]), float(fdc), places=6)

    def test_02_safe_scales_no_sd_explosion(self) -> None:
        # 哪怕某个 0/1 列只有千分之一的页面为 1，scale 也必须恒为 1.0，绝不能取 sd≈0.03！
        Z = np.zeros((1000, 3), dtype=float)
        Z[:2, 0] = 1.0  # 极稀疏二值列
        Z[:, 1] = np.linspace(0.0, 1.0, 1000)  # [0,1] ramp 列
        Z[:, 2] = np.linspace(0.0, 20.0, 1000)  # 无界连续列
        scales = compute_safe_column_scales(Z)
        self.assertEqual(scales[0], 1.0)
        self.assertEqual(scales[1], 1.0)
        self.assertGreater(scales[2], 1.0)

    def test_03_end_to_end_stage1_and_stage2_pipeline(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            snap_path = os.path.join(tmp, "snap.jsonl")
            pool_path = os.path.join(tmp, "pool.jsonl")
            pairs_path = os.path.join(tmp, "pairs.tsv")
            labels_path = os.path.join(tmp, "labels.jsonl")

            # 构造覆盖政务正式公告、政务招投标水帖、上交所/企业正式财报披露、门户软文、小站列表页的合成数据
            pages = []
            for s_idx in range(120):
                kind = s_idx % 5
                if kind == 0:
                    host = f"dept{s_idx}.gov.cn"
                    sr, ow, adc = int(rng.integers(75, 98)), 1.0, 2
                    pub = "政府或事业单位"
                elif kind == 1:
                    host = f"ir{s_idx}.listedcorp.com"
                    sr, ow, adc = int(rng.integers(78, 99)), 1.0, 0
                    pub = "企业官方"
                elif kind == 2:
                    host = f"caifuhao.portal{s_idx}.com"
                    sr, ow, adc = int(rng.integers(75, 95)), 0.0, 0
                    pub = "个人或自媒体"
                elif kind == 3:
                    host = f"media{s_idx}.news.cn"
                    sr, ow, adc = int(rng.integers(50, 82)), 0.0, 0
                    pub = "新闻媒体"
                else:
                    host = f"small{s_idx}.site.net"
                    sr, ow, adc = int(rng.integers(5, 45)), 0.0, 0
                    pub = "聚合或采集"

                sp = host_split(host)
                for p_i in range(5):
                    is_bad_form = (p_i >= 3) or (kind in (2, 4) and p_i >= 1)
                    is_bidding = (kind == 0 and p_i == 2)
                    if is_bad_form:
                        path = f"/list/index_{p_i}.html"
                        title = f"推荐免费试用系统汇总列表_{p_i}"
                        tlen = int(rng.integers(90, 260))
                        pc = (1 << 10) | (1 << 43)
                        form, promo, orig, fits = "列表或聚合页", ("是" if kind == 2 else "否"), "转载", "否"
                        true_q = 0.25 * (sr / 100.0) - 0.8
                        true_tier = 1
                    elif is_bidding:
                        path = f"/zbgg/2026_{p_i}.html"
                        title = f"关于办公设备采购招标公告_{p_i}"
                        tlen = int(rng.integers(500, 1200))
                        pc = 1 << 17
                        form, promo, orig, fits = "实质正文页", "否", "原创", "是"
                        true_q = 1.2 * (sr / 100.0) + 0.1
                        true_tier = 3
                    else:
                        ext = ".pdf" if (kind in (0, 1) and p_i == 0) else ".html"
                        subp = "/zwgk/policy_" if kind == 0 else ("/disclosure/annual_" if kind == 1 else "/article/doc_")
                        path = f"{subp}{p_i}{ext}"
                        title = f"2026年度正式统计公报与管理办法_{p_i}" if kind in (0, 1) else f"行业观察报道_{p_i}"
                        tlen = int(rng.integers(1200, 3500))
                        pc = (1 << 28) if kind in (0, 1) else (1 << 11)
                        form, promo, orig, fits = "实质正文页", "否", "原创", "是"
                        true_q = 2.2 * (sr / 100.0) + (0.9 if ow > 0 else 0.0) + 0.6
                        true_tier = 4 if kind in (0, 1) else 3

                    # 故意塞入仅 3 页命中的极稀疏 ugcq=4，验证不会爆出异常大权重
                    ugcq = 4 if len(pages) < 3 else 0
                    url = f"https://{host}{path}"
                    pages.append({
                        "url": url, "host": host, "split": sp,
                        "title": title, "body_truncated": "正" * min(tlen, 400),
                        "sr": sr, "spr": round(sr * 0.08, 3), "dr": 1.0 if kind == 0 else 0.333,
                        "ow": ow, "adc": adc, "pcLong": pc, "pureTextLen": tlen, "ugcq": ugcq,
                        "_pub": pub, "_form": form, "_promo": promo, "_orig": orig, "_fits": fits,
                        "_q": true_q, "_tier": true_tier,
                    })

            with open(snap_path, "w", encoding="utf-8") as f:
                for r in pages:
                    f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
            with open(pool_path, "w", encoding="utf-8") as f:
                for r in pages:
                    f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
                # 额外加 20 条 <50 字空页测试 pop_empty_lt50
                for e_i in range(20):
                    f.write(json.dumps({
                        "url": f"https://empty{e_i}.site.net/404", "host": f"empty{e_i}.site.net",
                        "title": "404", "body_truncated": "err", "sr": 10, "spr": 0.1,
                        "dr": 0.333, "ow": 0.0, "adc": 0, "pcLong": 0, "pureTextLen": 10, "ugcq": 0,
                    }, ensure_ascii=False) + "\n")

            # 按 split 内部构造两两比较对
            by_sp = {"train": [], "dev": [], "test": []}
            for idx, r in enumerate(pages):
                by_sp[r["split"]].append(idx)

            pair_lines = ["pair_id\tbatch\tsplit\ttype\tpurpose\tsr_gap_bucket\turl_a\turl_b\thost_a\thost_b"]
            label_lines = []
            pid_counter = 0
            for sp, idxs in by_sp.items():
                for _ in range(350 if sp == "train" else 120):
                    a, b = rng.choice(idxs, size=2, replace=False)
                    pa, pb = pages[int(a)], pages[int(b)]
                    pid_counter += 1
                    pid = f"p_{pid_counter:05d}"
                    ptype = "in_site" if pa["host"] == pb["host"] else "cross_random"
                    gap = abs(pa["sr"] - pb["sr"])
                    gbk = "<=10" if gap <= 10 else ("10~30" if gap <= 30 else ("30~50" if gap <= 50 else ">50"))
                    pair_lines.append(f"{pid}\t1\t{sp}\t{ptype}\tmain\t{gbk}\t{pa['url']}\t{pb['url']}\t{pa['host']}\t{pb['host']}")

                    dq = pa["_q"] - pb["_q"] + float(rng.normal(0, 0.25))
                    verd = "A_much" if dq > 1.0 else ("A_slight" if dq > 0.25 else ("B_much" if dq < -1.0 else ("B_slight" if dq < -0.25 else "tie")))
                    rec_ab = {
                        "pair_id": pid, "order": "AB", "status": "ok",
                        "parsed": {
                            "verdict": verd,
                            "page_a": {"page_form": pa["_form"], "publisher_type": pa["_pub"], "publisher_fits_topic": pa["_fits"], "original": pa["_orig"], "promotion": pa["_promo"]},
                            "page_b": {"page_form": pb["_form"], "publisher_type": pb["_pub"], "publisher_fits_topic": pb["_fits"], "original": pb["_orig"], "promotion": pb["_promo"]},
                        },
                    }
                    label_lines.append(json.dumps(rec_ab, ensure_ascii=False))

            with open(pairs_path, "w", encoding="utf-8") as f:
                f.write("\n".join(pair_lines) + "\n")
            with open(labels_path, "w", encoding="utf-8") as f:
                f.write("\n".join(label_lines) + "\n")

            # Stage 1 零调用运行
            out_s1 = os.path.join(tmp, "out_s1")
            sum_s1 = run_carbon06(
                pairs_path=pairs_path, labels_path=labels_path,
                snapshot_path=snap_path, population_path=pool_path,
                out_dir=out_s1, min_col_support=15,
            )
            self.assertTrue(sum_s1["test_locked"])
            self.assertEqual(sum_s1["split_leakage_hosts"], 0)
            # 确认极稀疏 ugcq_has_score 被自动剔除
            dropped_names = [d["col"] for d in sum_s1["dropped_columns"]["v1_ga2m_fix"]]
            self.assertIn("ugcq_has_score", dropped_names)
            # 确认 v1_ga2m_fix 显著优于 legacy_refit
            self.assertGreater(
                sum_s1["dev_eval"]["v1_ga2m_fix"]["overall"]["dir_acc"],
                sum_s1["dev_eval"]["legacy_refit"]["overall"]["dir_acc"],
            )
            self.assertTrue(os.path.exists(os.path.join(out_s1, "formula_v1_ga2m_fix.java.txt")))
            self.assertTrue(os.path.exists(os.path.join(out_s1, "level_map_normal.tsv")))

            # Stage 2 单页校准包准备 + 模拟推理结果 + Stage 2 运行 + HTML 盲审生成
            pack_dir = os.path.join(tmp, "pack")
            manifest = prepare_pack(pool_path, snap_path, pack_dir, n_pop=150, n_train=80, n_dev=80, n_repeat=20)
            self.assertGreater(manifest["n_pop_empty_lt50"], 0)
            with open(manifest["prompt_file"], encoding="utf-8") as fp:
                p_cfg = json.load(fp)
            self.assertEqual(p_cfg["model"], "DeepSeek-V4.1-Flash-1017")
            self.assertEqual(extract_clean_json("<think>hmm</think>\n```json\n{\"tier\": 4}\n```")["tier"], 4)

            url_to_page = {p["url"]: p for p in pages}
            tier_labels_path = os.path.join(pack_dir, "raw_tier_labels_fast.jsonl")
            with open(manifest["tasks_file"], encoding="utf-8") as fin, open(tier_labels_path, "w", encoding="utf-8") as fout:
                for line in fin:
                    tk = json.loads(line)
                    pg = url_to_page.get(tk["url"])
                    t_val = pg["_tier"] if pg else 1
                    dt = "事务性公告" if "/zbgg/" in tk["url"] else ("正式公告或披露文件" if t_val == 4 else "其他")
                    fout.write(json.dumps({
                        "task_id": tk["task_id"], "url": tk["url"], "batch": tk["batch"], "split": tk["split"],
                        "status": "ok",
                        "parsed": {"tier": t_val, "doc_type": dt, "first_hand": "是" if t_val >= 3 else "否", "reason": "ok"},
                    }, ensure_ascii=False) + "\n")

            html_out = make_blind_review_html(manifest["tasks_file"], tier_labels_path, pack_dir, per_tier=10)
            self.assertTrue(os.path.exists(html_out))

            out_s2 = os.path.join(tmp, "out_s2")
            sum_s2 = run_carbon06(
                pairs_path=pairs_path, labels_path=labels_path,
                snapshot_path=snap_path, population_path=pool_path,
                tiers_path=tier_labels_path,
                empty_pop_path=os.path.join(pack_dir, "pop_empty_lt50.jsonl"),
                out_dir=out_s2, min_col_support=15,
            )
            self.assertIn("v1_ga2m_joint", sum_s2["dev_eval"])
            self.assertIn("v1_ga2m_fix__定级乙(按档位占比)", sum_s2["stage2_true_tier_eval"])
            self.assertEqual(sum_s2["tier_label_audit"]["repeat_consistency"]["exact_match_rate"], 1.0)
            self.assertTrue(os.path.exists(os.path.join(out_s2, "url_intervals_tier.tsv")))

            # Carbon-07 头部回正减法 + 强强对提权全链路测试（Stage 1 & Stage 2）
            out_c7_s1 = os.path.join(tmp, "out_c7_s1")
            sum_c7_s1 = run_carbon07(
                pairs_path=pairs_path, labels_path=labels_path,
                snapshot_path=snap_path, population_path=pool_path,
                out_dir=out_c7_s1, min_col_support=15,
            )
            self.assertTrue(sum_c7_s1["test_locked"])
            self.assertIn("legacy_refit_v2", sum_c7_s1["dev_eval"])
            self.assertIn("v1_ga2m_clean_hw", sum_c7_s1["dev_eval"])
            self.assertIn("v1_ga2m_clean_eq", sum_c7_s1["dev_eval"])
            self.assertIn("top20_highest_dev_pages", sum_c7_s1["head_diagnostics"]["legacy_refit_v2"])
            self.assertIn("top20_highest_dev_pages", sum_c7_s1["head_diagnostics"]["v1_ga2m_clean_hw"])
            # 确认 legacy_refit_v2 严格守住护高端上下界（w_ow <= 12, 所有页面与字数系数 <= 1.0）
            c_map = {r["name"]: r["fitted"] for r in sum_c7_s1["legacy_refit_v2_audit"]["constants_table"]}
            self.assertLessEqual(c_map["w_ow"], 12.0 + 1e-6)
            self.assertGreaterEqual(c_map["w_ow"], 2.0 - 1e-6)
            self.assertLessEqual(c_map["len_lt300"], 1.0 + 1e-6)
            self.assertGreaterEqual(c_map["len_lt300"], 0.45 - 1e-6)
            self.assertLessEqual(c_map["extra_pc_neg_factor"], 1.0 + 1e-6)
            self.assertTrue(os.path.exists(os.path.join(out_c7_s1, "legacy_refit_v2_constants.tsv")))
            self.assertTrue(os.path.exists(os.path.join(out_c7_s1, "formula_v1_ga2m_clean_hw.java.txt")))
            self.assertTrue(os.path.exists(os.path.join(out_c7_s1, "carbon07_auto_report.md")))

            # 验证干净版特征规格严禁含 url_path_depth / url_is_edu / url_is_gov / title 规则 / 正向文档交互
            dummy_T = {
                "ow": np.array([0.0, 1.0]), "adc_ge2": np.array([0.0, 1.0]),
                "pc_grp_list_index": np.array([0.0, 1.0]), "pc_grp_low_util": np.array([0.0, 1.0]),
                "url_is_list_path": np.array([0.0, 1.0]), "url_is_ugc_sub": np.array([0.0, 1.0]),
                "is_short_lt300": np.array([0.0, 1.0]), "url_is_transact_path": np.array([0.0, 1.0]),
                "url_is_routine_path": np.array([0.0, 1.0]),
            }
            c7_names = {t["name"] for t in build_clean_head_spec(dummy_T, mode="ga2m_clean", active_pc_bits=[])}
            for forbidden in (
                "url_path_depth_norm", "url_is_gov", "url_is_edu",
                "rule_formal", "rule_transact", "rule_routine",
                "url_is_pdf_or_doc", "url_is_disclosure_path",
                "sr_x_pc_grp_doc_encyc", "auth_x_url_is_pdf_or_doc", "auth_x_url_is_disclosure_path",
            ):
                self.assertNotIn(forbidden, c7_names)

            out_c7_s2 = os.path.join(tmp, "out_c7_s2")
            sum_c7_s2 = run_carbon07(
                pairs_path=pairs_path, labels_path=labels_path,
                snapshot_path=snap_path, population_path=pool_path,
                tiers_path=tier_labels_path,
                empty_pop_path=os.path.join(pack_dir, "pop_empty_lt50.jsonl"),
                out_dir=out_c7_s2, min_col_support=15,
            )
            self.assertIn("legacy_refit_v2_joint", sum_c7_s2["dev_eval"])
            self.assertIn("v1_ga2m_clean_joint", sum_c7_s2["dev_eval"])
            self.assertTrue(os.path.exists(os.path.join(out_c7_s2, "legacy_refit_v2_joint_constants.tsv")))
            self.assertTrue(os.path.exists(os.path.join(out_c7_s2, "formula_v1_ga2m_clean_joint.java.txt")))


if __name__ == "__main__":
    unittest.main()

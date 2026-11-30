#!/usr/bin/env python3
"""v1_fitter 单元测试与端到端合成验收测试（梯度校验 / 单调性 / pc与ugcq解码 / 全链路 run_v1）。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
from scipy.optimize import check_grad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from features import PC_DICT, build_feature_table  # noqa: E402
from ordinal_gam import (  # noqa: E402
    ColSpec,
    fit_ordinal_gam,
    ordinal_pairwise_nll_and_grad,
)
from run_v1 import run_pipeline  # noqa: E402


class TestV1Fitter(unittest.TestCase):
    def test_ordinal_analytical_gradient_exact(self):
        """用 scipy.optimize.check_grad 校验五档有序对比解析梯度（含极端分差 |d|=30）。"""
        rng = np.random.default_rng(7)
        n = 120
        y = rng.choice([-2, -1, 0, 1, 2], size=n)
        w = rng.uniform(0.5, 2.0, size=n)
        d0 = rng.normal(0.0, 2.5, size=n)
        d0[0], y[0] = 30.0, 2
        d0[1], y[1] = -30.0, -2
        d0[2], y[2] = 25.0, 1
        d0[3], y[3] = -25.0, -1
        d0[4], y[4] = 20.0, 0

        # 1) 检查对 d 的梯度
        a1, a2 = math.log(0.6), math.log(1.1)
        def f_d(dv):
            return ordinal_pairwise_nll_and_grad(dv, y, w, a1, a2)[0]
        def g_d(dv):
            return ordinal_pairwise_nll_and_grad(dv, y, w, a1, a2)[1]
        err_d = check_grad(f_d, g_d, d0)
        self.assertLess(err_d, 1e-4, f"d gradient mismatch: {err_d}")

        # 2) 检查对 (a1, a2) 的梯度
        def f_a(av):
            return ordinal_pairwise_nll_and_grad(d0, y, w, float(av[0]), float(av[1]))[0]
        def g_a(av):
            _, _, ga1, ga2 = ordinal_pairwise_nll_and_grad(d0, y, w, float(av[0]), float(av[1]))
            return np.array([ga1, ga2])
        err_a = check_grad(f_a, g_a, np.array([a1, a2]))
        self.assertLess(err_a, 1e-4, f"(a1,a2) gradient mismatch: {err_a}")

    def test_pc_35bits_and_ugcq_encoding(self):
        """验证全部 35 位 pc + bit 18 解码，以及 ugcq=-1 与 1~4 档分离编码。"""
        recs = []
        for i in range(60):
            pc = 0
            if i % 2 == 0:
                pc |= (1 << 17)  # ARTICLE_PAGE
            if i % 3 == 0:
                pc |= (1 << 43)  # SHADOW_INDEX_PAGE
            if i % 5 == 0:
                pc |= (1 << 37)  # SHOPPING_LIST_PAGE
            if i == 0:
                pc |= (1 << 18)  # legacy unknown bit 18
            ugcq = -1 if i < 10 else (4 if i == 11 else 0)
            recs.append({
                "url": f"https://site{i % 10}.example.com/p/{i}",
                "host": f"site{i % 10}.example.com",
                "sr": 20 + (i % 10) * 8,
                "spr": 0.5,
                "dr": 0.5,
                "ow": 0.0,
                "adc": 0,
                "pcLong": pc,
                "pureTextLen": 500 + i * 20,
                "ugcq": ugcq,
                "online_npv": 400 + i * 5,
            })
        T, urls, hosts, audit, _ = build_feature_table(recs, min_pc_bit_count=10)
        self.assertEqual(len(PC_DICT), 36)  # 35 字典位 + bit 18
        self.assertEqual(audit["bit18_count"], 1)
        self.assertEqual(int(T["pc_grp_positive"].sum()), 30)
        self.assertEqual(int(T["pc_grp_list_index"].sum()), 28)  # i%3==0 or i%5==0 in 0..59: 20+12-4=28
        self.assertEqual(int(T["ugcq_is_neg1"].sum()), 10)
        self.assertEqual(int(T["ugcq_has_score"].sum()), 1)
        self.assertEqual(float(T["ugcq_level"][11]), 4.0)
        self.assertEqual(float(T["ugcq_level"][0]), 0.0)  # -1 绝不能漏进 ugcq_level

    def test_monotonicity_and_host_random_effect(self):
        """验证单调边界严格生效，且站点随机效应 u 可收敛并降低伪长度膨胀。"""
        rng = np.random.default_rng(123)
        n_hosts = 80
        pages_per = 4
        n = n_hosts * pages_per
        hosts = np.repeat([f"h{i}.com" for i in range(n_hosts)], pages_per)
        sr_host = rng.uniform(10, 95, size=n_hosts)
        u_true = rng.normal(0, 1.5, size=n_hosts)  # 未观测站点质量
        sr = np.repeat(sr_host, pages_per)
        # 故意制造混淆：好站点文章也更长，但真实页面长度权重很小 (0.15)
        length = np.repeat(u_true * 0.8, pages_per) + rng.normal(0, 1.0, size=n)
        is_list = (rng.random(n) < 0.25).astype(float)
        true_s = 0.04 * sr + np.repeat(u_true, pages_per) + 0.15 * length - 2.0 * is_list

        # 构造站内 + 跨站对
        ia, ib, y = [], [], []
        for h in range(n_hosts):
            base = h * pages_per
            for a, b in ((0, 1), (2, 3)):
                ia.append(base + a); ib.append(base + b)
        for _ in range(600):
            a, b = rng.integers(0, n, size=2)
            if hosts[a] != hosts[b]:
                ia.append(int(a)); ib.append(int(b))
        ia, ib = np.array(ia), np.array(ib)
        d_true = true_s[ia] - true_s[ib] + rng.normal(0, 0.5, size=len(ia))
        y = np.where(d_true > 1.8, 2, np.where(d_true > 0.5, 1, np.where(d_true < -1.8, -2, np.where(d_true < -0.5, -1, 0))))

        Z = np.column_stack([sr, length, is_list])
        cols = [
            ColSpec("sr", "站点", "linear", lo=0.0),
            ColSpec("length", "页面", "linear", lo=0.0),
            ColSpec("is_list", "页面", "linear", hi=0.0),
        ]
        m_no_u = fit_ordinal_gam(Z, cols, ia, ib, y, hosts=hosts, tau_site=5.0, tau_page=5.0, tau_u=None)
        m_with_u = fit_ordinal_gam(Z, cols, ia, ib, y, hosts=hosts, tau_site=5.0, tau_page=5.0, tau_u=1.5)

        self.assertGreaterEqual(m_with_u.theta[0], 0.0)
        self.assertLessEqual(m_with_u.theta[2], 0.0)
        self.assertGreater(m_with_u.delta2, m_with_u.delta1)
        # 加站点效应 u 后，被混淆拉高的 length 权重应明显回落，更接近真实值
        self.assertLess(m_with_u.theta[1], m_no_u.theta[1])

    def test_end_to_end_pipeline(self):
        """端到端跑通 run_v1.py：校验零泄漏、GA²M 明显胜过旧基线、全部产物生成无误。"""
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            snap_path = os.path.join(tmp, "master_20k_pages_snapshot.jsonl")
            pairs_path = os.path.join(tmp, "master_20k_pairs.tsv")
            labels_path = os.path.join(tmp, "raw_labels_hydrogen_v2_1_1.jsonl")
            out_dir = os.path.join(tmp, "v1_out")

            # 生成 150 个 host × 4 页 = 600 页
            pages = []
            true_scores = {}
            host_split = {}
            for h_idx in range(150):
                host = f"site{h_idx}.gov.cn" if h_idx % 12 == 0 else (
                    f"caifuhao.fin{h_idx}.com" if h_idx % 10 == 1 else f"site{h_idx}.com"
                )
                hv = int(hashlib.md5(("npv:" + host).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                sp = "train" if hv < 0.6 else ("dev" if hv < 0.8 else "test")
                host_split[host] = sp
                sr = float(rng.integers(5, 99))
                spr = float(rng.uniform(0.05, 0.95))
                dr = 1.0 if host.endswith(".gov.cn") else float(rng.choice([0.33, 0.67, 1.0]))
                ow = 1.0 if host.endswith(".gov.cn") else 0.0
                for p_idx in range(4):
                    is_list = rng.random() < 0.25
                    is_art = (not is_list) and (rng.random() < 0.5)
                    is_short = is_list or (rng.random() < 0.15)
                    pc = (1 << 37) if is_list else ((1 << 17) if is_art else 0)
                    plen = int(rng.integers(80, 260)) if is_short else int(rng.integers(600, 3500))
                    url = f"https://{host}/{'list/' if is_list else 'article/'}{p_idx}.html"
                    # 真实权威分：sr + 高sr×列表狠扣 + 正文加分 + 短页扣分
                    ts = 0.05 * sr + 0.8 * dr + 0.7 * ow + (0.9 if is_art else 0.0) - (1.4 if is_list else 0.0)
                    if sr >= 65 and is_list:
                        ts -= 2.2  # 强交互：高 sr 站挂商品列表页大幅降权
                    if host.startswith("caifuhao."):
                        ts -= 1.5
                    # 模拟旧版 npv：主要只看 sr，忽略列表页 bit 37 与 caifuhao
                    old_npv = int(np.clip(sr * 9.5 + (60 if ow else 0) + rng.normal(0, 25), 1, 1000))
                    true_scores[url] = ts
                    pages.append({
                        "url": url, "host": host, "title": f"标题_{h_idx}_{p_idx}",
                        "sr": sr, "spr": spr, "dr": dr, "ow": ow, "adc": 3 if (ow and p_idx == 0) else 0,
                        "pcLong": pc, "pureTextLen": plen, "ugcq": -1 if p_idx == 3 else 0,
                        "online_npv": old_npv, "is_list": is_list,
                    })

            with open(snap_path, "w", encoding="utf-8") as f:
                for p in pages:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")

            # 按划分内配对：站内 + 跨站 + batch 1/2/3 + batch 0 切片
            by_split = {"train": [], "dev": [], "test": []}
            for p in pages:
                by_split[host_split[p["host"]]].append(p)

            pairs_rows = []
            label_rows = []
            pid_cnt = 0

            def add_pair(pa, pb, sp, ptype, purpose, batch):
                nonlocal pid_cnt
                pid_cnt += 1
                pid = f"P{pid_cnt:05d}"
                gap = abs(pa["sr"] - pb["sr"])
                bk = "in_site" if ptype == "in_site" else ("<=10" if gap <= 10 else "10~30" if gap <= 30 else "30~50" if gap <= 50 else ">50")
                pairs_rows.append([
                    pid, str(batch), sp, ptype, purpose, bk,
                    pa["url"], pb["url"], pa["host"], pb["host"],
                    str(pa["sr"]), str(pb["sr"]), str(pa["pureTextLen"]), str(pb["pureTextLen"]),
                ])
                for order in ("AB", "BA"):
                    u1, u2 = (pa, pb) if order == "AB" else (pb, pa)
                    d = true_scores[u1["url"]] - true_scores[u2["url"]] + rng.normal(0, 0.35)
                    v = "A_much" if d > 1.5 else "A_slight" if d > 0.45 else "B_much" if d < -1.5 else "B_slight" if d < -0.45 else "tie"
                    def meta_of(px):
                        return {
                            "page_form": "列表或聚合页" if px["is_list"] else "实质正文页",
                            "publisher_type": "政府或事业单位" if px["host"].endswith(".gov.cn") else ("个人或自媒体" if px["host"].startswith("caifuhao.") else "新闻媒体"),
                            "publisher_fits_topic": "是",
                            "original": "原创",
                            "promotion": "是" if px["host"].startswith("caifuhao.") else "否",
                            "assessable": True,
                        }
                    label_rows.append({
                        "pair_id": pid, "order": order, "status": "ok",
                        "parsed": {"verdict": v, "page_a": meta_of(u1), "page_b": meta_of(u2)},
                    })

            for sp, plist in by_split.items():
                # 站内
                by_h = {}
                for p in plist:
                    by_h.setdefault(p["host"], []).append(p)
                for h, hp in by_h.items():
                    add_pair(hp[0], hp[1], sp, "in_site", "main", int(rng.choice([1, 2, 3])))
                    add_pair(hp[2], hp[3], sp, "in_site", "main", int(rng.choice([1, 2, 3])))
                # 跨站
                n_cross = 600 if sp == "train" else 200
                for _ in range(n_cross):
                    a, b = rng.choice(len(plist), size=2, replace=False)
                    pa, pb = plist[a], plist[b]
                    if pa["host"] != pb["host"]:
                        add_pair(pa, pb, sp, "cross_random", "main", int(rng.choice([1, 2, 3])))
            # batch 0 切片
            tr_p = by_split["train"]
            for _ in range(20):
                a, b = rng.choice(len(tr_p), size=2, replace=False)
                if tr_p[a]["host"] != tr_p[b]["host"]:
                    add_pair(tr_p[a], tr_p[b], "train", "slice_ad_soft", "slice", 0)

            with open(pairs_path, "w", encoding="utf-8") as f:
                f.write("pair_id\tbatch\tsplit\ttype\tpurpose\tsr_gap_bucket\turl_a\turl_b\thost_a\thost_b\tsr_a\tsr_b\tlen_a\tlen_b\n")
                for row in pairs_rows:
                    f.write("\t".join(row) + "\n")
            with open(labels_path, "w", encoding="utf-8") as f:
                for rec in label_rows:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            summary = run_pipeline(pairs_path, labels_path, snap_path, out_dir, min_pc_bit_count=10)
            self.assertEqual(summary["split_leakage_hosts"], 0)
            base_acc = summary["test_eval"]["baseline_online_npv"]["overall"]["dir_acc"]
            ga2m_acc = summary["test_eval"]["v1b2_ga2m"]["overall"]["dir_acc"]
            self.assertGreater(ga2m_acc, base_acc + 0.05, f"GA²M ({ga2m_acc}) should clearly beat baseline ({base_acc})")
            for fname in ("v1_report.md", "v1_summary.json", "level_map.tsv", "java_lut_export.json", "formula_ga2m.java.txt", "top_movers.json"):
                self.assertTrue(os.path.exists(os.path.join(out_dir, fname)), f"Missing output {fname}")


if __name__ == "__main__":
    unittest.main()

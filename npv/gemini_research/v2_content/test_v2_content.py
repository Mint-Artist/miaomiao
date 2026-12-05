#!/usr/bin/env python3
"""NPV V2 全网纯正文多维标注（500→5,000→2万分阶段嵌套）与内容特征效果验证全链路单测。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_V1_FAST_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "v1_fast"))
for _p in (_THIS_DIR, _V1_FAST_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_content_effect import run_content_effect_eval  # noqa: E402
from pq_pack import (  # noqa: E402
    audit_stage,
    clean_title_strip_site,
    prepare_stages,
    truncate_body_head_tail,
    validate_pq_label,
)
from tier_pack import host_split  # noqa: E402


class TestV2ContentStaged(unittest.TestCase):
    def test_01_title_cleaning_and_truncation(self) -> None:
        self.assertEqual(clean_title_strip_site("关于进一步优化营商环境的通知 - 北京市人民政府网"), "关于进一步优化营商环境的通知")
        self.assertEqual(clean_title_strip_site("深入剖析 Linux 调度器源码 | 掘金社区"), "深入剖析 Linux 调度器源码")
        self.assertEqual(clean_title_strip_site("2026年一季度财报解读 - 财经频道 - 新浪网"), "2026年一季度财报解读")
        self.assertEqual(clean_title_strip_site("靠谱的S2B2B系统推荐_财富号_东方财富网"), "靠谱的S2B2B系统推荐")
        self.assertEqual(clean_title_strip_site("GPT-4与COVID-19临床指南对比"), "GPT-4与COVID-19临床指南对比")

        s = "头" * 3000 + "中" * 500 + "尾" * 800
        out, raw_len, is_t = truncate_body_head_tail(s, head_chars=2800, tail_chars=700)
        self.assertEqual(raw_len, 4300)
        self.assertTrue(is_t)
        self.assertTrue(out.startswith("头" * 100))
        self.assertTrue(out.endswith("尾" * 100))

    def test_02_logic_validator(self) -> None:
        good = {
            "content_format": "reference_doc",
            "effort_depth": 4,
            "commercial_intent": 0,
            "originality_primary": 2,
            "content_quality_tier": 4,
            "tier_alt": None,
            "evidence": "完整法规条文与一手披露数据",
        }
        ok, errs = validate_pq_label(good)
        self.assertTrue(ok, f"should be ok, got {errs}")

        ok, errs = validate_pq_label(dict(good, content_format="routine_notice", effort_depth=2, content_quality_tier=3))
        self.assertFalse(ok)
        self.assertTrue(any("routine_notice_capped_at_2" in e for e in errs))

        ok, errs = validate_pq_label(dict(good, content_format="promo_marketing", effort_depth=1, commercial_intent=2, content_quality_tier=2))
        self.assertFalse(ok)
        self.assertTrue(any("hard_ad_capped_at_1" in e for e in errs))

        ok, _ = validate_pq_label(dict(good, content_format="thin_garbage", effort_depth=0, originality_primary=0, content_quality_tier=1))
        self.assertFalse(ok)

    def test_03_three_stage_nested_and_effect_eval(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            pages = []
            lb_by_url = {}
            templates = [
                ("reference_doc", 4, 0, 2, 4, "国家技术规范与年度法定披露全文", ("依据国家标准条例第十二条及年度法定财报原始披露数据，全文系统列出指标细则与权威原始依据。" * 15)[:650]),
                ("depth_guide", 3, 0, 2, 3, "深度剖析分布式存储核心原理与压测实证指南", ("通过亲历工程实测与多维基准数据对比，给出完整架构推导、代码实现步骤与性能瓶颈调优方法。" * 15)[:650]),
                ("routine_notice", 2, 0, 2, 2, "2026年度设备采购公开招标与中标成交公示", ("本项目公开招标采购流程通知如下：投标截止时间、开标地点、资格审查要求及招聘值班安排详见模板。" * 15)[:650]),
                ("promo_marketing", 1, 2, 1, 1, "免费试用+上门演示！靠谱系统推荐体验再买单", ("限时优惠套餐招商加盟，免费试用预约演示，立即咨询客服扫码加微信领取专属报价与行业解决方案。" * 15)[:650]),
                ("listing_nav", 0, 0, 0, 1, "最新资讯频道列表与标签聚合首页", ("首页 财经 科技 体育 娱乐 列表目录 下一页 热门标签汇总 栏目导航 版权所有 联系我们 更多内容。" * 15)[:650]),
                ("general_article", 2, 0, 1, 2, "今日行业动态快讯与常规科普文章整理", ("据媒体常规报道与公开资料综合整理，近期市场出现若干常规变化，本文对基本事实做常规概述说明。" * 15)[:650]),
            ]
            for h_i in range(50):
                host = f"site{h_i:02d}.example.cn"
                sr = float(15 + (h_i % 9) * 10)
                spr = sr / 10.0
                ow = 1.0 if sr >= 85 else 0.0
                for p_i, (fmt, eff, comm, orig, tier, title, body) in enumerate(templates):
                    u = f"https://{host}/p/{p_i}.html"
                    pages.append({
                        "url": u, "host": host, "sr": sr, "spr": spr,
                        "dr": 0.6 if ow else 0.33, "ow": ow, "adc": 2 if ow else 0,
                        "pcLong": (1 << 10) if fmt == "listing_nav" else 0,
                        "pureTextLen": len(body), "online_npv": int(min(995, max(10, sr * 9.5))),
                        "title": f"{title} - 示例站点{h_i}网", "body": body,
                    })
                    lb_by_url[u] = {
                        "content_format": fmt, "effort_depth": eff,
                        "commercial_intent": comm, "originality_primary": orig,
                        "content_quality_tier": tier, "tier_alt": None, "evidence": "synthetic",
                    }

            snap_path = os.path.join(tmp, "snap.jsonl")
            with open(snap_path, "w", encoding="utf-8") as f:
                for r in pages:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            pairs_path = os.path.join(tmp, "pairs.tsv")
            pair_labels_path = os.path.join(tmp, "pair_labels.jsonl")
            by_split = {"train": [], "dev": [], "test": []}
            for r in pages:
                by_split[host_split(r["host"])].append(r)

            def _true_score(r: dict) -> float:
                lb = lb_by_url[r["url"]]
                return 0.03 * r["sr"] + 1.5 * lb["content_quality_tier"] - 1.5 * lb["commercial_intent"]

            pid = 0
            with open(pairs_path, "w", encoding="utf-8") as fp, open(pair_labels_path, "w", encoding="utf-8") as fl:
                fp.write("pair_id\tbatch\tsplit\tsubset\tsr_bucket\turl_a\turl_b\n")
                for sp in ("train", "dev", "test"):
                    arr = by_split[sp]
                    if len(arr) < 4:
                        continue
                    n_gen = 320 if sp == "train" else 160
                    for _ in range(n_gen):
                        i, j = rng.choice(len(arr), size=2, replace=False)
                        ra, rb = arr[int(i)], arr[int(j)]
                        pid += 1
                        subset = "in_site" if ra["host"] == rb["host"] else "cross_random"
                        sdiff = abs(ra["sr"] - rb["sr"])
                        sb = "<=10" if sdiff <= 10 else ("10~30" if sdiff <= 30 else ">50")
                        fp.write(f"p{pid}\t1\t{sp}\t{subset}\t{sb}\t{ra['url']}\t{rb['url']}\n")
                        diff = _true_score(ra) - _true_score(rb)
                        lab = "A_much" if diff > 1.8 else ("A_slight" if diff > 0.45 else ("B_much" if diff < -1.8 else ("B_slight" if diff < -0.45 else "tie")))
                        fl.write(json.dumps({"pair_id": f"p{pid}", "direction": "AB", "label": lab, "parsed": {"verdict": lab}}, ensure_ascii=False) + "\n")

            # 1) 生成三阶段严格嵌套任务包（60 → 160 → 300 缩比模拟 500 → 5,000 → 2万）
            stage_dir = os.path.join(tmp, "stages")
            man = prepare_stages(snap_path, pairs_path, stage_dir, n_stage1=60, n_repeat=20, n_stage2_total=160, seed=42)

            # 断言：Stage 1 与 Stage 2 严格不含 Test；三阶段增量页面完全互不重叠且之和等于全量
            self.assertNotIn("test", man["stage1"]["split_counts"])
            self.assertNotIn("test", man["stage2_cumulative"]["split_counts"])
            self.assertEqual(man["stage3_cumulative"]["n_cumulative_unique_pages"], len(pages))

            def _read_jsonl(p):
                with open(p, encoding="utf-8") as fh:
                    return [json.loads(x) for x in fh if x.strip()]

            t1 = _read_jsonl(os.path.join(stage_dir, "stage1_500_tasks.jsonl"))
            t2 = _read_jsonl(os.path.join(stage_dir, "stage2_5000_delta_tasks.jsonl"))
            t3 = _read_jsonl(os.path.join(stage_dir, "stage3_20k_delta_tasks.jsonl"))
            u1 = {x["url"] for x in t1 if x["batch"] != "repeat_check"}
            u2 = {x["url"] for x in t2}
            u3 = {x["url"] for x in t3}
            self.assertEqual(len(u1 & u2), 0)
            self.assertEqual(len(u1 & u3), 0)
            self.assertEqual(len(u2 & u3), 0)
            self.assertEqual(len(u1 | u2 | u3), len(pages))

            # 模拟三阶段教师推理结果
            def _write_resp(tasks_list, out_p):
                with open(out_p, "w", encoding="utf-8") as fh:
                    for t in tasks_list:
                        fh.write(json.dumps({
                            "task_id": t["task_id"], "batch": t["batch"], "url": t["url"],
                            "raw_text": "```json\n" + json.dumps(lb_by_url[t["url"]], ensure_ascii=False) + "\n```",
                        }, ensure_ascii=False) + "\n")

            r1 = os.path.join(stage_dir, "raw_s1.jsonl")
            r2 = os.path.join(stage_dir, "raw_s2_delta.jsonl")
            r3 = os.path.join(stage_dir, "raw_s3_delta.jsonl")
            _write_resp(t1, r1)
            _write_resp(t2, r2)
            _write_resp(t3, r3)

            # 2) Stage 1 自动质检 + 盲审 HTML
            aud1 = audit_stage([os.path.join(stage_dir, "stage1_500_tasks.jsonl")], [r1], os.path.join(tmp, "aud1"), n_html_sample=25)
            self.assertEqual(aud1["parse_rate"], 1.0)
            self.assertEqual(aud1["logic_rate"], 1.0)
            self.assertEqual(aud1["repeat_check"]["tier_exact_rate"], 1.0)
            self.assertTrue(os.path.exists(os.path.join(tmp, "aud1", "pq_v1_blind_review.html")))

            # 3) Stage 2（累计 5,000 缩比版）效果 + 4维消融验证
            res_s2 = run_content_effect_eval(
                pairs_path=pairs_path, labels_path=pair_labels_path, snapshot_path=snap_path,
                pq_labels_paths=[r1, r2], min_col_support=5, out_dir=os.path.join(tmp, "eval_s2"), seed=42,
            )
            self.assertEqual(res_s2["split_leakage_hosts"], 0)
            self.assertGreater(res_s2["coverage"]["active_dev_rows"], 30)
            v1_s2 = res_s2["dev_eval"]["v1_ga2m_clean_hw"]["overall"]["dir_acc"]
            v2_s2 = res_s2["dev_eval"]["v2_content_4dim_ga2m"]["overall"]["dir_acc"]
            self.assertGreater(v2_s2, v1_s2 + 0.08, f"Stage2 V2({v2_s2}) should beat V1({v1_s2})")
            self.assertTrue(os.path.exists(os.path.join(tmp, "eval_s2", "v2_content_effect_report.md")))

            # 4) Stage 3（全量 2万缩比版）效果验证
            res_s3 = run_content_effect_eval(
                pairs_path=pairs_path, labels_path=pair_labels_path, snapshot_path=snap_path,
                pq_labels_paths=[r1, r2, r3], min_col_support=5, out_dir=os.path.join(tmp, "eval_s3"), seed=42,
            )
            self.assertGreater(res_s3["coverage"]["active_dev_rows"], res_s2["coverage"]["active_dev_rows"])
            v1_s3 = res_s3["dev_eval"]["v1_ga2m_clean_hw"]["overall"]["dir_acc"]
            v2_s3 = res_s3["dev_eval"]["v2_content_4dim_ga2m"]["overall"]["dir_acc"]
            self.assertGreater(v2_s3, v1_s3 + 0.08, f"Stage3 V2({v2_s3}) should beat V1({v1_s3})")


if __name__ == "__main__":
    unittest.main(verbosity=2)

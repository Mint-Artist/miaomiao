# 任务 08：全网纯正文多维标注（`page_quality_v1`）与分阶段效果验证（500 → 5,000 → 2万）

> **文档角色**：外部任务书（`gemini_08`），日期：2026-12-05。  
> **本轮范围**：**暂不做小模型蒸馏**，先专注把内网大模型标注的 2 万页全网纯正文质量分做扎实，按 **`500 → 5,000 → 2万`** 三阶段递增验证口径、特征净增益与 4 维消融，彻底看清效果后再决定下一轮是否蒸馏落地。  
> **全部文件已统一收口在目录**：`npv/gemini_research/v2_content/`（包含本任务书、规范与 Prompt、`pq_pack.py`、`eval_content_effect.py` 与单测 `test_v2_content.py`，单测 3/3 通过）。  
> **规范全文参考**：同目录下 `全网通用页面内容质量标注规范与Prompt_page_quality_v1.md`。  
> **对应回传文件**：`codeagent_08.md`（每跑完一个阶段即可先回传该阶段结果，确认过门禁再放量下一阶段）。

---

## 一、为什么按 `500 → 5,000 → 2万` 三阶段嵌套跑（零重复调用）

`pq_pack.py prepare-stages` 会一次性把 `master_20k_pages_full.jsonl` 的 **21,155 个去重页** 划成 **严格嵌套、互不重叠的 3 个阶段包**（正文 <30 字空页自动归 0 档省调用）：

| 阶段 | 本阶段新增调用 | 累计去重页数 | Test 隔离 | 本阶段核心回答什么问题 |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1（500 页校准）** | 500 + 100 重复 = **600** | 500 | 严格不含 Test | **看标注本身准不准**：JSON 解析率、4 维逻辑自洽率、100 对重复一致率、全网体裁/档位分布不塌缩、人工盲审 60~80 页确认口径无硬伤 |
| **Stage 2（扩至 5,000 页）** | **+4,500**（零重复） | 5,000 | 严格不含 Test | **看这个特征到底有没有用**：采用**“双边成对最大化”子图贪心抽样**（而非盲目随机抽 5,000 页，避免只剩 5.6% 双边成对率！），让 5,000 页直接双边激活 **数千对** Train/Dev 偏序对，提前跑出 `V1` vs `V1 + 单档` vs `V1 + 4维+交互` 及 **4 维逐项消融**，确认哪几个维度最值钱、头部 800+/Top20 招投标与软文能否明显压下 |
| **Stage 3（补齐 2 万全量）** | **+剩余 ~16,000**（零重复） | 全量 21,155 | Test 封存 | **看扩量后的完整效果与收敛**：合并三阶段全部标注，在完整 2 万对上跑最终对比（5,000 页 vs 2 万页学习曲线、最终 Dev 上限、方差贡献与头部 Top 20 体检），作为下一轮立项决策依据 |

---

## 二、硬性红线（必须严格遵守）

1. **Test 集全程封存**：Stage 1 与 Stage 2 已自动屏蔽 `test` host；Stage 3 评测严禁传入 `--unlock-test`。
2. **严格“蒙眼输入”**：严禁向教师模型提供 URL 域名、`host`、`sr`、`spr`、`ow`、线上 `npv`；统一使用 `pq_pack.py` 生成的 `title_clean`（已剥离站点后缀）+ `body_truncated`（Head 2800 + Tail 700）+ `raw_text_len / is_truncated`。
3. **异源强教师锁死**：2 万对基准由 `gemini-4-hydrogen` 产出，本轮单页纯正文标注锁死异源模型 **`DeepSeek-V4.1-Flash-1017`**（`temperature = 0`、`max_tokens = 1000`、`thinking = False`），防止同源虚高。
4. **过门禁再放量**：Stage 1 未通过 4 条质检门禁及人工盲审前，严禁启动 Stage 2；Stage 2 看清效果与 4 维消融并确认无需改 Prompt 后，再启动 Stage 3。
5. **公开仓库脱敏**：`codeagent_08.md` 不得包含内网地址、密钥、内部路径或敏感业务数据。

---

## Part A（前置准备 + Stage 1：500 页标注口径校准，约 10 分钟）

### A1. 跑通套件单测（约 2 秒）
```bash
python3 -m unittest -v npv/gemini_research/v2_content/test_v2_content.py
```
确认 3/3 全部 `OK`。

### A2. 一次性切出三阶段严格嵌套任务清单（约 3 秒）
```bash
python3 npv/gemini_research/v2_content/pq_pack.py prepare-stages \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --pairs prod_20k/master_20k_pairs.tsv \
    --out round08/stages \
    --n-stage1 500 \
    --n-repeat 100 \
    --n-stage2-total 5000 \
    --model DeepSeek-V4.1-Flash-1017 \
    --seed 42
```
检查 `round08/stages/stages_manifest.json`，确认：
- `stage1` 与 `stage2_cumulative` 均不含 `test`；
- `stage2_cumulative.active_complete_pairs` 中 Train/Dev 双边激活对数已达到数千对规模。

### A3. 跑完 Stage 1（600 次调用）并自动质检 + 导出盲审 HTML
编写轻量推理脚本 `round08/run_pq_infer.py`（复用 `prod_20k/run_batch_infer.py` 的高可靠并发与断点续跑底座），读取 `round08/stages/prompt_pq_v1.json`，对 `round08/stages/stage1_500_tasks.jsonl` 推理输出到 `round08/raw_stage1_500.jsonl`（每行保留 `task_id / batch / url / host / raw_text`）。

然后一键质检：
```bash
python3 npv/gemini_research/v2_content/pq_pack.py audit \
    --tasks round08/stages/stage1_500_tasks.jsonl \
    --labels round08/raw_stage1_500.jsonl \
    --out round08/audit_stage1 \
    --n-html 80
```
**Stage 1 放量门禁**（查看 `round08/audit_stage1/pq_v1_audit.md`）：
- `parse_rate >= 99%`、`logic_rate >= 95%`；
- 100 对重复自检：`tier_exact_rate >= 88%`、`tier_adj_1_rate >= 99%`；
- 将 `round08/audit_stage1/pq_v1_blind_review.html` 交用户抽审 50~80 页确认口径。

> **停顿点 1**：回传 Stage 1 质检报告与盲审 HTML；若发现口径边界微调，仅改 Prompt 重跑 600 次即可，成本极低。

---

## Part B（Stage 2：增量 +4,500 页 → 累计 5,000 页，验初步标签质量与真实增益，约 30 分钟）

确认 Stage 1 口径锁死后，仅对增量清单 `round08/stages/stage2_5000_delta_tasks.jsonl`（4,500 页）运行推理 → 输出 `round08/raw_stage2_delta.jsonl`（**不重跑 Stage 1 的 500 页**）。

### B1. 5,000 页合并质检
```bash
python3 npv/gemini_research/v2_content/pq_pack.py audit \
    --tasks round08/stages/stage1_500_tasks.jsonl round08/stages/stage2_5000_delta_tasks.jsonl \
    --labels round08/raw_stage1_500.jsonl round08/raw_stage2_delta.jsonl \
    --out round08/audit_stage2 \
    --n-html 80
```

### B2. 5,000 页内容特征效果 + 4 维消融评测（约 1 分钟）
```bash
python3 npv/gemini_research/v2_content/eval_content_effect.py \
    --pairs prod_20k/master_20k_pairs.tsv \
    --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --population prod_20k/pop_sample_100k.jsonl \
    --pq-labels round08/raw_stage1_500.jsonl round08/raw_stage2_delta.jsonl \
    --pq-empty round08/stages/pq_v1_empty_lt30.jsonl \
    --spr-max 12.3808 \
    --out round08/eval_stage2_5k
```
重点查看 `round08/eval_stage2_5k/v2_content_effect_report.md`：
1. `v2_content_4dim_ga2m` 相对 `v1_ga2m_clean_hw` 的 Dev 净增益与 95% CI（以及 `only_tier` vs `4dim_1d` vs `4dim_ga2m` 差距）；
2. **4 维消融表**：哪几个维度去掉后会明显掉点，是否每个维度都在起正向作用；
3. **头部 Top 20 & ≥800 纯度**：事务/招投标、软文混入率是否大幅下降。

> **停顿点 2**：回传 Stage 2 报告，确认效果达到预期后再一键扩量到 2 万全量！

---

## Part C（Stage 3：增量补齐至 2 万全量，看扩量收敛与最终效果）

仅对剩余清单 `round08/stages/stage3_20k_delta_tasks.jsonl` 运行推理 → 输出 `round08/raw_stage3_delta.jsonl`（40~60 并发，约 2 小时，断点续跑）。

### C1. 2 万全量质检 + 完整效果评测
```bash
python3 npv/gemini_research/v2_content/pq_pack.py audit \
    --tasks round08/stages/stage1_500_tasks.jsonl round08/stages/stage2_5000_delta_tasks.jsonl round08/stages/stage3_20k_delta_tasks.jsonl \
    --labels round08/raw_stage1_500.jsonl round08/raw_stage2_delta.jsonl round08/raw_stage3_delta.jsonl \
    --out round08/audit_stage3 \
    --n-html 80

python3 npv/gemini_research/v2_content/eval_content_effect.py \
    --pairs prod_20k/master_20k_pairs.tsv \
    --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --population prod_20k/pop_sample_100k.jsonl \
    --pq-labels round08/raw_stage1_500.jsonl round08/raw_stage2_delta.jsonl round08/raw_stage3_delta.jsonl \
    --pq-empty round08/stages/pq_v1_empty_lt30.jsonl \
    --spr-max 12.3808 \
    --out round08/eval_stage3_20k
```

---

## Part D：回传总结模板（`iterations/codeagent_08.md`）

请按阶段追加/更新以下 4 块内容（保持脱敏）：

1. **Stage 1（500+100）质检快报**：解析率、逻辑自洽率、重复一致率、8 类体裁与 0~4 档分布、痛点切片落位，附 8~10 条脱敏抽样案例（公开 host + 简短标题 + 模型 5 维输出）。
2. **Stage 2（累计 5,000 页）初步质量与效果验证**：双边激活偏序对数量、主线 5 模型 Dev 对比表（含 ΔvsV1 95% CI）、**4 维逐项消融表**、方差分层与头部纯度表。
3. **Stage 3（全量 21,155 页）最终效果与扩量对比**：粘贴 `eval_stage3_20k/v2_content_effect_report.md` 核心 4 表，并与 Stage 2（5k）对照数据量扩充后的收益稳定性与方差权重变化。
4. **核心结论与遗留错例**：总结内容质量特征到底把上限拉高了多少点、哪些痛点已被彻底解决、还剩哪类错例（如跨界转载需配合站点主题匹配）。

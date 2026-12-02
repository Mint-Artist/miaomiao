# 任务 06（Carbon 版）：快速上线版 V1.1 修复、分差层级验收与 3,500 页轻量档位校准

> **文档角色**：外部任务书（`carbon_06`，替代原重资产版 `claude_06` 作为本轮实际执行准绳），日期：2026-12-02。
> **承接总结**：`codeagent_05_v2.md`。
> **配套一键套件**：`npv/gemini_research/v1_fast/`（已完成解析梯度校验与 Stage 1 / Stage 2 全链路单测，**无需手写中间转表或评测胶水脚本**）。
> **对应回传文件**：`codeagent_06.md`（按本文 **Part D 模板** 输出；若 Stage 1 先跑完而 Stage 2 正在推理，可先回传一版 Stage 1 快报，跑完 Stage 2 后更新完整版）。

---

## 一、本轮核心目标与为什么这么排（给执行者 `codeagent` 的背景对齐）

本轮聚焦**最快产出一版可直接上线、白盒可解释、同时满足以下两条业务硬指标的公式**：
1. **2 万对次序准，且按分差层级算对错**：不能“赢 1 分也算对”，大胜对（`much`）要拉开显著等级差（如 $\ge 150$ 分），略胜对（`slight`）至少拉开一个层级（如 $\ge 50$ 分），相当对（`tie`）落在同一窄带内。
2. **1~1000 分数分层合理，不挤在 600 分附近**：真正一手权威的正式文件（主管部门政策公告、交易所披露、上市公司财报/招股书、权威机构标准与诊疗指南）要能稳上 **850~950+**；同一权威站内的招投标/招聘（低一档）、日常会议党建动态（再低一档）、导航列表页与高 `sr` 站下的软文（低档）必须明显降下来，把 800+/900+ 的名额腾给真正的高价值页。

### 上一轮（`codeagent_05_v2`）暴露的根因与本套件已内置的修复
在第 05 轮 `v1b2_ga2m` 中，除政务页（P50=835）外，其余所有非政务类别全部挤在 529~601 分（甚至“企业官方” P50=529 低于“聚合采集” 539 和“个人自媒体” 572），并出现 `is_short_lt150 = -10.22`、`ugcq_has_score = -6.93`。`v1_fast` 已从数学与工程上根治以下 4 处问题：
1. **移除二值/有界列除以标准差 `sd` 的缺陷**：此前稀有 0/1 列除以极小的 `sd`，导致其原始系数上的 L2 正则惩罚被稀释 $1/\text{sd}^2$ 倍（不仅让 5 页命中的 `ugcq` 爆出 `-6.93`，还让较稀疏的 `.edu/.gov` 拿到 `+1.89` 巨额加分，而 `sr` 全程满格仅 `+0.80`）。新套件对所有 `[0, 1]` 列固定 `scale = 1.0`。
2. **训练页支撑数硬门禁（`min_col_support = 50`）**：正例或反例不足 50 页的稀疏列自动剔除并记入日志。
3. **全量池统一计算 `host_stats` + 一阶单调连续折线基（`ramp`）**：用 `pop_sample_100k` 流式统计站点均值（消除快照与全量池漂移），并用单调线性插值折线替代零阶阶梯（消除阶梯跳变与大面积原始分完全相等的同分扎堆）。
4. **严格隔离线上真实可得字段 + 补齐双向白盒交互**：
   - 主力候选 **`v1_ga2m_fix`** **100% 只用线上 Spark 必有字段 + 纯 URL 路径特征**（绝不依赖线上可能缺失的中文 `title`），同时加入**「高 `sr` × 低质/列表/自媒体/招投标路径负向扣分」「`.gov/.edu` × 列表/短页/首页/招投标/日常路径负向回收」「权威主体 × 文档百科/PDF/披露路径正向托举」**；
   - 同台输出 **`legacy_refit`**（严格保留老 `PageValueScore.score` 形式只改 20 个常数，作保底对照）、**`v1_gam_fix`**（纯一维表）、**`v1_ga2m_doc`**（叠加 `title`/`mdc` 文件类型规则，检验标题增益）与 **`oracle_d1_semantic`**（喂入第 04 轮已有的 5 维判官语义副产物，零调用直测 V2 文本小模型理论上限）。

### 两步快跑节奏（砍掉 2.4 万次阻塞式重跑，最快半小时内闭环）
- **Stage 1（零大模型调用，约 15~25 分钟）**：先核查线上 Spark 输入字段与第 05 轮遗留日志，然后一键跑完 `run_carbon06.py`，直接利用已有的 2.1 万页 5 维语义副产物完成首轮分带验收并导出可上线 Java 公式。
- **Stage 2（仅 ~3,500 次单页调用，使用高速模型 `DeepSeek-V4.1-Flash-1017`）**：用确认版五档单页 Prompt（`tier_v1`）只标 **全量随机 2,000 页 + 快照 Train/Dev 分层 1,300 页 + Dev 重复自检 200 页**，完成真实 0~4 档验收、跨模型（`DeepSeek-V4.1-Flash-1017` 单页档差 vs 第 04 轮 `gemini-4-hydrogen` 两两比较）一致性核验、**定级甲（正态）vs 定级乙（按真实档位占比）** 对照、联合微调版 `v1_ga2m_joint` 与 200 页离线盲审 HTML 生成。（剩余近 2 万页单页标注移出关键路径，本轮**不跑**。）

---

## 二、硬性红线（必须严格遵守）

1. **Test 集本轮彻底封存**：严禁传入 `--unlock-test`，严禁在 Test 上看任何数字或选参；所有评估、调参、抽样清单与定级对比一律只用 `Dev` 和 `Population`。
2. **严禁特征泄漏**：判官输出的任何字段（`page_form / promotion / publisher_type / doc_type / tier`）严禁进入 `legacy_refit / v1_gam_fix / v1_ga2m_fix / v1_ga2m_doc / v1_ga2m_joint` 的预测特征；`oracle_d1_semantic` 仅作标注“禁止上线”的上限参照。
3. **Stage 2A 单页判官配置锁死**：指定唯一模型 **`DeepSeek-V4.1-Flash-1017`**，`temperature = 0`，`max_tokens = 4000`，关闭 `thinking`（若网关返回仍含 `<think>...</think>` 或 Markdown 代码块，统一用 `tier_pack.extract_clean_json` 剥离后再解析）；输入严禁出现 `sr`、`spr`、线上 `npv`。
4. **独立目录与固定种子**：本轮全部产物写入 `round06/`，不覆盖 `prod_20k/`；全局 `seed = 42`。
5. **公开仓库脱敏红线**：回传文档 `codeagent_06.md` 不得包含内网 IP/网关地址、密钥、内部 HDFS/表路径或未脱敏业务敏感信息；抽样页面清单只保留公开 `host`、简短标题与数值指标。

---

## Part A（Stage 1，零大模型调用）：线上字段核查、遗留查证与主力候选一键拟合

### A1. 跑通套件单测（约 3 秒）
```bash
python3 -m unittest -v npv/gemini_research/v1_fast/test_v1_fast.py
```
确认 `test_01`（两两比较 + 单页五档解析梯度）、`test_02`（二值稀疏列防爆 `scale=1.0`）、`test_03`（Stage 1 + Stage 2 端到端链路）3 项全部 `OK`。

### A2. 两项 5 分钟前置核查（不跑模型，直接查代码/日志/表头）
1. **核查线上 Spark 批处理作业的真实输入 Schema（极其关键！）**：
   - 查看现网实际运行的 `PageValueScoreMain` 输入数据源（`sLine` 各列及 `sLine[5]` `multifieldJson` 里的真实 key 列表，抽 5 行看字段名即可）：
   - 明确回答线上打分时**能否直接拿到**：① `title`（网页标题）；② `mdc`（主题关键词）；③ `ugcq`；④ `pct` 与 `pt`（非空比例多少）；⑤ 112.6 万页面池是怎么从全量索引抽出来的（是否均匀随机抽样、是否过滤过 `hqw` 列 `1/2/5`）。
2. **核查第 05 轮 `codeagent_05_v2` 的两个遗留疑问**：
   - 打开 `prod_20k/v1_fit_out/v1_summary.json` 与 `java_lut_export.json`，核实第 05 轮 `v1b1_gam` / `v1b2_ga2m` 里 `is_short_lt150`、`pc_grp_entertainment`、`ugcq_has_score` 在 train 上的真实非零页数、`sd`、标准化系数与还原后系数，确认 `-10.22` 和 `-6.93` 是否确由“二值稀疏列除以 `sd` + 正则强度切换”导致。

### A3. 一键运行 Stage 1 全套拟合、分层验收与 Java 导出（约 1~2 分钟）
> 注：若第 05 轮已确认线上 `lastest.csv` 全表 `sprMax = 12.3808`，请通过 `--spr-max 12.3808` 显式传入，确保 `legacy_refit` 复算线上原始分与 `npv_ori` 严丝合缝。

```bash
python3 npv/gemini_research/v1_fast/run_carbon06.py \
    --pairs prod_20k/master_20k_pairs.tsv \
    --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --population prod_20k/pop_sample_100k.jsonl \
    --prev-top-movers prod_20k/v1_fit_out/top_movers.json \
    --spr-max 12.3808 \
    --min-col-support 50 \
    --out round06/stage1 \
    --seed 42
```

脚本将一次性自动完成并输出到 `round06/stage1/`：
- `carbon06_auto_report.md` & `carbon06_summary.json`（含原始标签无模型审计、`legacy_refit` 算分对齐校验与常数表、6 模型同台 Dev 指标、`(T1,T2)` 带分差一致率矩阵、7 大业务语义分群在 1~1000 分上的落位与 800+/900+/950+ 纯度、全量池 50 分直方图与最大同分组、Dev `>=900` 与 `580~620` 各 30 页真实抽样清单、第 05 轮涨跌页复查、`oracle_d1_semantic` 文本信号上限）；
- 可直接评审上线的白盒公式与定级表：`formula_v1_ga2m_fix.java.txt`、`java_lut_v1_ga2m_fix.json`、`level_map_normal.tsv`、`column_audit_v1_ga2m_fix.json`、`legacy_refit_constants.tsv`（以及条件版 `formula_v1_ga2m_doc.java.txt`）。

> **进度提示**：Stage 1 跑完仅需约 2 分钟。检查 `round06/stage1/carbon06_auto_report.md` 无异常后，立即启动 Part B（约 40~50 分钟）；如用户在线等待，也可先把 Stage 1 核心表发回预览。

---

## Part B（Stage 2A，约 3,500 次调用）：轻量单页五档校准集推理

### B1. 一键生成冻结 Prompt（`tier_v1`）与 3,500 条任务包
```bash
python3 npv/gemini_research/v1_fast/tier_pack.py prepare \
    --pool prod_20k/pop_sample_100k.jsonl \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --out round06 \
    --n-pop 2000 \
    --n-train 650 \
    --n-dev 650 \
    --n-repeat 200 \
    --seed 42
```
生成产物说明：
- `round06/prompt_tier_v1.json`：冻结的 `tier_v1` System Prompt 与 User Prompt 模板（0~4 共五档；招投标/采购/招聘等事务性公告比同一责任主体正式文件低一档定 3 档；日常会议/活动/党建定 2 档；导航/列表/软文定 1 档；脏页定 0 档）；
- `round06/pop_empty_lt50.jsonl`：全量随机 2,000 页中正文 `< 50` 字的空页记录（不送大模型，后续统计占比时自动归入 0 档）；
- `round06/tier_fast_3500_tasks.jsonl`：待推理任务清单（约 3,300~3,500 行，含 `pop_random`、`snap_calib` 650 train + 650 dev、以及 `dev_repeat` 200 页重复一致性自检；严格不含 `test` 页）。

### B2. 批量推理执行规范（使用 `DeepSeek-V4.1-Flash-1017`）
请复用 `prod_20k/run_batch_infer.py` 的高可靠并发底座编写轻量驱动脚本 `round06/run_tier_infer.py`，读取 `round06/tier_fast_3500_tasks.jsonl` 与 `round06/prompt_tier_v1.json`（其中 `model = "DeepSeek-V4.1-Flash-1017"`），输出到 **`round06/raw_tier_labels_fast.jsonl`**：
1. **模型调用与解析要求**：
   - 调用模型固定为 **`DeepSeek-V4.1-Flash-1017`**（`temperature = 0`，`max_tokens = 4000`，若网关支持关闭思考模式则传参关闭；解析响应时可直接调用 `from tier_pack import extract_clean_json` 自动剥离可能出现的 `<think>...</think>` 与 ```` ```json ```` 包裹）；
   - 每行输出一个 JSON 对象，保留输入任务的 `task_id, url, host, batch, split`，并写入 `status`（`"ok"` / `"api_error"` / `"parse_error"`）、`model`（`"DeepSeek-V4.1-Flash-1017"`）与解析后的字典 `parsed`（含 `tier` 整数 `0..4`、`tier_alt`、`doc_type`、`page_form`、`publisher_type`、`publisher_fits_topic`、`first_hand`、`original`、`promotion`、`evidence`、`reason`）。
2. **工程可靠性**：
   - 先跑 `--limit 20` 检查 20 条返回 JSON 字段齐全、`tier` 在 `0..4` 内且无网关参数报错，确认无误再开 `--workers 40` 全量跑（约 3,500 次 Flash 调用，预计 10~20 分钟即可跑完）；
   - 逐条落盘 `flush()`、按 `task_id` 断点续跑、指数退避重试 3 次、连续报错自动冷却 60s。

---

## Part C（Stage 2B，零调用，约 2 分钟）：真实五档验收、定级甲/乙对比与盲审包生成

`round06/raw_tier_labels_fast.jsonl` 跑完（有效率 $\ge 98\%$）后，依次执行以下两条命令：

### C1. 运行 Stage 2 真实五档评估、定级乙生成与联合微调 `v1_ga2m_joint`
```bash
python3 npv/gemini_research/v1_fast/run_carbon06.py \
    --pairs prod_20k/master_20k_pairs.tsv \
    --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --population prod_20k/pop_sample_100k.jsonl \
    --tiers round06/raw_tier_labels_fast.jsonl \
    --empty-pop round06/pop_empty_lt50.jsonl \
    --prev-top-movers prod_20k/v1_fit_out/top_movers.json \
    --spr-max 12.3808 \
    --min-col-support 50 \
    --out round06/stage2 \
    --seed 42
```

### C2. 生成 200 页单文件离线人工盲审 HTML
```bash
python3 npv/gemini_research/v1_fast/tier_pack.py make-html \
    --tasks round06/tier_fast_3500_tasks.jsonl \
    --labels round06/raw_tier_labels_fast.jsonl \
    --out round06 \
    --per-tier 40 \
    --seed 42
```
确认生成 `round06/blind_review_tier_200.html`（只展示网址、标题、时间、截断正文与五档说明，支持数字键 `0`~`4` 快速盲审并导出 `human_tier_200_filled.tsv`；对照答案单独保存在 `round06/blind_review_tier_key.tsv`）。

---

## Part D：标准化回传模板（保存为 `codeagent_06.md`）

请依据 `round06/stage2/carbon06_auto_report.md` 与 `carbon06_summary.json`（若先发快报则用 `stage1`）如实填写以下模板，保存为 `iterations/codeagent_06.md` 回传：

```markdown
# 迭代 06 回传总结：快速上线版 V1.1 修复、分差层级验收与轻量档位校准

> 对应任务书：`carbon_06_快速上线版修复与小样本档位校准.md`
> 单测状态：`test_v1_fast.py` 3/3 通过；Test 集状态：`LOCKED`（未触碰）

## 1. 前置工程与第 05 轮遗留核查（Part A1 ~ A2）
- **线上 Spark 作业真实输入字段核查**：
  - `sLine` 与 `multifieldJson` 实有字段清单（明确说明线上打分能否拿到 `title`、`mdc`、`ugcq`、`pct`、`pt`）：
  - 112.6 万页面池的抽样来源说明（是否全量均匀抽样、是否过滤过 `hqw` 列）：
- **第 05 轮异常权重核查**：
  - `is_short_lt150`、`pc_grp_entertainment`、`ugcq_has_score` 在第 05 轮的非零页数、`sd` 与还原系数核实结论：
- **本轮全池统计与稀疏过滤底数**：
  - 全量池命中快照 6,525 站点的比例、短页（`<50 / <150 / <300` 字）在快照与全量池的占比、`v1_ga2m_fix` 自动剔除的稀疏列名单：
- **原始标签无模型直接审计表**（`raw_pair_feature_audit_train` 关键行：短文、`.gov/.edu`、`ow`、`pc43/pc28/pc20`、UGC 子域、长短文反差对）：

## 2. Stage 1 六线同台核心对比与白盒权重审计（零调用直出）
- **现网公式算分对齐核验**（`legacy_refit_audit.online_score_alignment`：与 `npv_ori` 差值 `<0.05` 占比与 Spearman）及 `legacy_refit` 20 个常数新旧对照表：
- **Dev 集两两比较主表**（贴入 `baseline_online_npv` / `legacy_refit` / `v1_gam_fix` / `v1_ga2m_fix` / `v1_ga2m_doc` / `v1_ga2m_joint` / `oracle_d1_semantic` 的方向一致率、`much` 一致率、±1 档、LogLoss、IPW、站内、跨站、软文切片、跨界政务切片，以及 Dev 整簇 Bootstrap 95% CI）：
- **带分差层级的一致率表**（`(T1=30, T2=100)`、`(T1=50, T2=150)`、`(T1=50, T2=200)` 下各模型的 `at_least_margin_acc`、`exact_band_acc`、决断对领先 `>=T1` 比例、大胜对领先 `>=T2` 比例，及主力模型在 `(50, 150)` 下的 3×4 分布表）：
- **`v1_ga2m_fix` 白盒结构与方差贡献审计**：
  - 站点层 / 页面层 / 交互层方差占比与 Top 15 特征：
  - 核心一维折线表（`sr`、`page_delta_log_len`）与核心二维交互项（高 `sr` 扣分、`.gov` 水帖回收、权威披露加分）学到的实际数值摘要，是否还有任何异常极大权重：
  - `oracle_d1_semantic` 相对 `v1_ga2m_fix`（及 `v1_ga2m_doc`）的净增益与各语义列权重（评估下一轮 V2 文本小模型是否值得做、优先做哪一项）：

## 3. 1~1000 分带落位、高分纯度、防扎堆与真实抽样清单
- **7 大业务语义分群 & 发布者类型落位表**（对比 `v1_ga2m_fix` vs `legacy_refit` vs 现网旧分，重点看「政务一手原创」「企业官网/专业机构一手原创」是否拉开进入高分段、「企业官方」是否已高于「自媒体/采集站」、「高 sr 软文/列表」是否压下）：
- **800+ / 900+ / 950+ 高分门槛纯度表**（实质正文占比、软文混入率、政务 vs 非政务占比）：
- **防扎堆体检**（全量池 50 分一格直方图最高格占比、`legacy_refit` vs `v1_ga2m_fix` 的 Top 5 最大原始分同分组页数与跨越等级数）：
- **真实页面抽样直看清单**（脱敏：Dev 上 `v1_ga2m_fix` 等级 `>=900` 随机 20~30 页、`580~620` 随机 20~30 页，及第 05 轮涨跌代表页在本轮的新分对照）：

## 4. Stage 2 轻量单页五档（0~4）校准与定级甲/乙对比（Part B ~ C）
- **推理概况与标签自检**：完成条数、耗时、失败率、全量随机池 `<50` 字空页占比、200 页重复标注完全一致率 / `<=1` 档一致率、单页档差 vs 两两比较方向一致率、`doc_type × tier` 交叉摘要：
- **F1 文件类型规则准确率与召回率**（`rule_formal / rule_transact / rule_routine` 及纯 URL 版在 Train / Dev 上的 Precision & Recall）：
- **自然档位占比 vs 现网正态固定占比对照表**（`pop_tier_shares_0_to_4` vs `[13.8%, 34.9%, 35.1%, 14.0%, 2.2%]`）：
- **真实五档终验表（定级甲 vs 定级乙；`v1_ga2m_fix` vs `v1_ga2m_joint` vs `legacy_refit` vs 现网）**：
  - Dev 上 0~4 各档的 `P10 / P50 / P90`、`>=800` / `>=900` 比例：
  - 相邻档区分度 AUC（整体 / 政务教育 / 非政务）、同站内不同档排对率、`>=800` 与 `>=900` 里的真 4 档（及 3~4 档）纯度：
- **盲审包与上线交付物清单**：确认 `round06/blind_review_tier_200.html`、`formula_v1_ga2m_fix.java.txt`（及 `doc` / `joint` 版）、`level_map_normal.tsv`、`url_intervals_tier.tsv` 已落盘就绪。

## 5. 异常项与上线选型建议
- 执行过程中的任何异常或数据特殊情况，以及结合线上字段可得性给出的最终上线版本建议（`v1_ga2m_fix` 或 `v1_ga2m_doc` / `v1_ga2m_joint`，配定级甲或定级乙）：
```

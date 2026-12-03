# 任务 07（Carbon 版）：头部回正减法、强强对提权与纯线上 V1.1 定型

> **文档角色**：外部任务书（`carbon_07`，承接 `carbon_06` Stage 1 实测反馈），日期：2026-12-03。
> **已确认线上约束**：现网 Spark 批处理作业（`PageValueScoreMain`）**拿不到 `title` 和 `mdc`**；本轮所有可上线候选模型**100% 严禁使用 `title` 与 `mdc`**（仅离线体检脚本可用 `title` 核查 900+ 里的招投标混入率）。
> **配套一键入口**：`npv/gemini_research/v1_fast/run_carbon07.py`（已补全 `build_clean_head_spec`、`compute_head_pair_weights`、`evaluate_head_diagnostics`，单测 3/3 通过）。
> **对应回传文件**：`codeagent_07.md`（按本文 **Part C 模板** 输出；Part A 跑完仅需 ~2 分钟，可先发 Stage 1 对比结果，等 Part B 的 3,470 页五档标注跑完后再补齐 Stage 2 终验）。

---

## 一、本轮为什么要做“头部回正减法 + 强强对提权”

`carbon_06` Stage 1 已验证中端排序明显变好、大站软文进 900+ 已压至 0.6%，但同时暴露出**头部（900~1000）变差、甚至高校/政府招投标文档冲到第 1 名**的问题。拆解代码与 900+ 对手分析后，根因已彻底锁死在 4 处：
1. **三个原始公式没有的 URL 特征抢走了 56% 主导权**：`url_is_edu`、`url_is_gov` 和线性递增到 8 层的 `url_path_depth` 把核心站点权威 `sr` 和 `ow` 挤到次席，导致中小 `.gov/.edu` 站和多级目录（招投标 CMS 天然 6~7 层斜杠）越级冲顶；
2. **正文长度没有封顶**：招投标文档动辄 4,000~10,000 字，`page_delta_log_len` 一路加到 `+2.0`，靠字数把 800 字的正式政策/财报公告挤出全网前 0.51%（900+）；
3. **招投标 PDF / `/zwgk/` 页面蹭了正向文档交互加分**（`sr_x_pc_grp_doc_encyc`、`auth_x_url_is_pdf_or_doc`、`auth_x_url_is_disclosure_path`）；
4. **头部训练梯度太稀**：2 万对里 900+ 打 700+ 的强强对全集仅 312 对（训练梯度占比仅 ~1.5%），96% 梯度被中低端主导。

### `run_carbon07.py` 已内置的双线并行修复（纯线上字段，零 `title/mdc`，两条主力同台 PK）

#### 路线 A：受控现网乘法升级版 `legacy_refit_v2`（以及 Stage 2 `legacy_refit_v2_joint`）
保留现网 Java 的**「基础分 × 页面降权系数 + adc」**乘法骨架，专治此前 `legacy_refit` “中端变好、高端变差”的 4 个参数跑偏点：
1. **锁死高端基础分边界**：`w_dr ∈ [0, 18]`、`w_ow ∈ [2, 12]`（杜绝此前 `w_ow` 飙到 60 冲垮 `sr`）、`floor_pc20 ∈ [25, 65]`、`adc_eq2 ∈ [4, 15]`、`adc_eq3 = adc_eq2 + extra`（`extra ∈ [0, 10]`，保证严格单调）；
2. **页面与字数系数严格封顶 `<= 1.0`**：13 个老 `pc` 系数全部约束在 `[0.30, 1.00]`（只降权、绝不乘 `1.3` 倒加分），`len_lt300 ∈ [0.45, 1.00]`（防错杀简短正式公告）；
3. **补入 3 个纯降权乘法开关（全部 `<= 1.0`，对正常头部正文 0 伤害）**：① 闲置负面 `pc` 位（`bit 43 影子索引 / bit 37 / 39 / 41`）且对 `adc>=2` 的明显列表/索引页不再绝对豁免；② UGC 子域/列表 URL 降权；③ URL 招投标路径降权；
4. **接入头部强强对提权（`5x / 2.5x`）与 Stage 2 五档联合校准**，输出 `legacy_refit_v2_constants.tsv`。

#### 路线 B：头部回正“对数乘法式”白盒 GAM/$\text{GA}^2\text{M}$ `v1_ga2m_clean_hw`（以及 `v1_gam_clean`、`v1_ga2m_clean_eq`、Stage 2 `v1_ga2m_clean_joint`）
针对上一轮 GAM 特征越权、在真实页面上“错得离谱”的病根，把乘法“站点定上限、页面只降权”的数学边界直接融进白盒 GAM：
1. **特征做干净减法（`build_clean_head_spec`）**：
   - 彻底移除 `url_path_depth_norm`、`url_is_gov`、`url_is_edu`、以及全部 3 个正向文档/PDF 交互项；
   - 站点底盘完全回归现网核心信号 **`sr`（高端细化到 `75→85→92→97→100`）+ `spr_norm` + `dr` + `ow` + `adc_ge2` + `adc_eq3`**；
   - **页面层全员封顶 `<= 0`（对数乘法式护顶）**：除文章/百科（`bit 17/23`）外，全部页面形态与独立 `pc` 位、URL 形态及二维交互均严格限制 `<= 0`（干净权威正文拿 0 惩罚、完全由站点权威定头部顺序；低质/列表/软文/短页精准扣分）。
2. **正文长度严格封顶（只罚短、不无限奖长）**：
   - `log_text_len` 封顶在 `exp(6.4) ≈ 600` 字、`page_delta_log_len` 封顶在 `0.0`、`host_mean_log_len` 封顶在 `exp(6.2) ≈ 490` 字——**6,000 字招标书与 800 字正式公告拿到完全相同的字数分**。
3. **头部强强对训练提权（`compute_head_pair_weights`，零标签泄漏）**：
   - 双边高权威（`min(sr) >= 75` 或双边 `sr>=65` 且命中 `ow/adc`）给 **`5x`**，单边顶级（`max(sr) >= 85` 或 `adc>=2`）给 **`2.5x`**，其余给 `1x`。
4. **新增双线头部专项体检（`evaluate_head_diagnostics`）**：
   - 同步输出 **`legacy_refit_v2`** 与 **`v1_ga2m_clean_hw`** 的 Dev 强强对一致率（`dev_npv900_vs_700`、`dev_both_sr75`）、`≥900` 招投标/软文/`.edu` 混入率、各自 **Dev Top 20 最高分页面明细** 与 **旧 900+ 跌分最多 Top 20 页面**。

---

## 二、硬性红线

1. **Test 集继续封存**：严禁传入 `--unlock-test`，所有模型对比与抽样清单只看 `Dev` 与 `Population`。
2. **零 `title` / 零 `mdc` 入模**：不得把标题或主题词特征塞回线上候选模型。
3. **独立目录与脱敏**：产出写入 `round07/`，不覆盖 `prod_20k/` 与 `round06/`；回传 `codeagent_07.md` 不含内网地址、密钥或内部路径。

---

## Part A（立刻执行，零大模型调用，约 2 分钟）：跑通单测并出 Stage 1 头部回正对比

### A1. 跑通更新后的套件单测（约 4 秒）
```bash
python3 -m unittest -v npv/gemini_research/v1_fast/test_v1_fast.py
```
确认 3/3 全部 `OK`（含 `Carbon-07` 禁用特征白盒校验与 Stage 1/2 端到端链路）。

### A2. 一键运行 Carbon-07 Stage 1（约 2 分钟）
```bash
python3 npv/gemini_research/v1_fast/run_carbon07.py \
    --pairs prod_20k/master_20k_pairs.tsv \
    --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --population prod_20k/pop_sample_100k.jsonl \
    --spr-max 12.3808 \
    --min-col-support 50 \
    --w-both-head 5.0 \
    --w-one-head 2.5 \
    --out round07/stage1 \
    --seed 42
```

运行完成后，立即检查 `round07/stage1/carbon07_auto_report.md` 与 `carbon07_summary.json` 重点看 4 件事：
1. **Top 20 最高分页面（第 5 节）**：招投标文档是否已退出第 1 名与前 20 名？排在最前面的是不是高 `sr` + `ow/adc` 的权威实质正文页？
2. **头部强强对一致率与 900+ 混入率（第 2 节）**：对比 `v1_ga2m_r06_ref` → `v1_ga2m_clean_eq` → `v1_ga2m_clean_hw`，看 `dev_npv900_vs_700`、招投标混入率、`.edu` 占比、中位 `sr` 和中位字数的变化；
3. **中端与痛点切片是否保住（第 1 节 & 第 3 节）**：全局 Dev 方向一致率、软文切片、跨界政务切片、`(50, 150)` 带分差保底达标率是否基本持平无明显回退；
4. **方差占比（第 4 节）**：`sr` + `spr_norm` + `ow` + `adc` 是否重回站点层绝对主导，且 `column_audit_v1_ga2m_clean_hw.json` 中无任何异常膨胀系数。

---

## Part B（承接未跑完的 3,470 页五档标注）：跑完 `DeepSeek-V4.1-Flash-1017` 并完成 Stage 2 终验

### B1. 续跑完成 3,470 页单页五档标注（沿用 `round06/` 已有进度，断点续跑不重跑）
- 继续跑完 `round06/tier_fast_3500_tasks.jsonl` → `round06/raw_tier_labels_fast.jsonl`（锁定模型 **`DeepSeek-V4.1-Flash-1017`**、`temperature=0`、`max_tokens=4000`、用 `tier_pack.extract_clean_json` 清洗解析，确认最终有效率 $\ge 98\%$）。

### B2. 接入五档标签，一键出 Stage 2 联合微调与定级甲/乙终验（约 2 分钟）
```bash
python3 npv/gemini_research/v1_fast/run_carbon07.py \
    --pairs prod_20k/master_20k_pairs.tsv \
    --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --population prod_20k/pop_sample_100k.jsonl \
    --tiers round06/raw_tier_labels_fast.jsonl \
    --empty-pop round06/pop_empty_lt50.jsonl \
    --spr-max 12.3808 \
    --min-col-support 50 \
    --w-both-head 5.0 \
    --w-one-head 2.5 \
    --out round07/stage2 \
    --seed 42
```

### B3. 生成 200 页单文件离线盲审 HTML（若 `round06/` 尚未生成）
```bash
python3 npv/gemini_research/v1_fast/tier_pack.py make-html \
    --tasks round06/tier_fast_3500_tasks.jsonl \
    --labels round06/raw_tier_labels_fast.jsonl \
    --out round07 \
    --per-tier 40 \
    --seed 42
```

---

## Part C：标准化回传模板（保存为 `codeagent_07.md`）

请依据 `round07/stage1/carbon07_auto_report.md`（Part B 跑完后更新为 `round07/stage2/`）填报以下内容，保存为 `iterations/codeagent_07.md` 回传：

```markdown
# 迭代 07 回传总结：头部回正减法、强强对提权与纯线上 V1.1 验收

> 对应任务书：`carbon_07_头部回正减法与强强对提权.md`
> 单测状态：`test_v1_fast.py` 3/3 通过；线上约束：零 `title` / 零 `mdc`；Test 状态：`LOCKED`

## 1. 全局 Dev + 痛点切片对比（确认不伤中端精度）
- 贴入 `baseline_online_npv` / `legacy_refit` / **`legacy_refit_v2`** / `v1_ga2m_r06_ref` / `v1_gam_clean` / `v1_ga2m_clean_eq` / **`v1_ga2m_clean_hw`**（及 Stage 2 `legacy_refit_v2_joint` / `v1_ga2m_clean_joint`）的全局 Dev 表 + Dev Bootstrap 95% CI：
- `(T1=50, T2=150)` 带分差层级一致率表：

## 2. 双线头部强强对专项对比 & 900+ 纯度体检（本轮最核心）
- 头部强强对表（`dev_npv900_all`、`dev_npv900_vs_700`、`dev_both_sr75`）与 `≥900` 离线体检表（招投标混入率、软文率、`.edu` 占比、中位 `sr` / 中位字数），重点对比 **`legacy_refit` vs `legacy_refit_v2`** 以及 **`v1_ga2m_r06_ref` vs `v1_ga2m_clean_eq` vs `v1_ga2m_clean_hw`**：
- **`legacy_refit_v2` 23 个常数新旧对照表**（核查是否有任何常数贴边异常）：
- **`legacy_refit_v2` 与 `v1_ga2m_clean_hw` 各自的 Dev 最高分 Top 20 页面清单**（脱敏：host、sr、ow/adc、字数、旧→新、是否招标、发布者、标题）：
- 两条主力下 **旧 900+ 跌分最多 Top 15 页面清单**（判断跌下去的是水页还是被误杀的好页）：

## 3. 白盒权重与方差占比审计
- `v1_ga2m_clean_hw` 各层方差占比 & Top 15 特征表（确认 `sr / spr / ow / adc` 重回核心主导，无异常系数）：
- `sr` 分段插值表（`0→100`）与 `log_text_len / page_delta_log_len` 封顶折线实测数值摘要：
- 7 大业务语义分群 & 发布者类型落位表（对比旧分与 `r06_ref`）：

## 4. Stage 2 真实五档（0~4）终验与定级甲/乙对比（Part B 完成后填）
- `DeepSeek-V4.1-Flash-1017` 推理概况（完成数、耗时、失败率、200 页重复一致率、与第 04 轮两两比较跨模型一致率）：
- 随机池 0~4 档自然占比 vs 现网正态固定占比对照：
- `v1_ga2m_clean_hw` 与 `v1_ga2m_clean_joint` 在定级甲 / 定级乙下的真五档表现（每档 P10/P50/P90、相邻档 AUC、同站排对率、`≥800/≥900` 真 4 档纯度）：
- 上线交付产物清单（`formula_v1_ga2m_clean_hw.java.txt` / `formula_v1_ga2m_clean_joint.java.txt`、`level_map_normal.tsv`、`url_intervals_tier.tsv`、`blind_review_tier_200.html`）与最终定型建议：
```

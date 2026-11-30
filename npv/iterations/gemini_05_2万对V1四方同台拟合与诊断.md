# 任务 05：20,000 对真实数据 V1 四方同台拟合与全套上线诊断

> **文档角色**：外部任务书（`gemini_05`），日期：2026-11-30。
> **配套代码**：`npv/gemini_research/v1_fitter/`（全新自包含五档有序对比拟合套件，已通过梯度校验与端到端单测）。
> **对应回传文件**：执行完成后，请按本文 **Part D 模板** 输出总结，保存为 `codeagent_05_2万对V1四方同台拟合报告.md`（若 `codeagent_04` 尚未单独回传，直接将 2 万对体检数字合并填入本报告第 1 节即可）。
> **核心目标**：用已跑完的 20,000 对五档真实数据 + 现网全量结构化特征（含 35 位 `pc` 字典与 `ugcq`），**彻底跳出旧公式权重束缚**，在冻结切分上完成 **现网基线 vs V1-a 保结构调权 vs V1-b1 单调 GAM vs V1-b2 白盒 $\text{GA}^2\text{M}$ vs V1-c 浅层树上限** 五线同台 PK，产出第一版可评审/可上线公式、1~1000 映射表与 V2 文本蒸馏的错例量化依据。

---

## 一、硬性红线（必须遵守）

1. **Test 集只在最终定稿看一次**：所有超参网格搜索（`tau_site / tau_page / tau_inter / tau_u`）与树模型早停只在 `dev` 上执行，严禁用 `test` 选参。
2. **严禁特征泄漏**：严禁把 `online_npv`、`npv_ori`、排序位置或任何 LLM 判官输出字段（`page_form / promotion / publisher_type` 等）喂进 V1 模型特征；副产物语义字段**仅用于事后分带校验与错例归因**。
3. **跨划分 `host` 泄漏必须为 0**：确认 `split_leakage_hosts == 0`。
4. **时效外置**：`pct`、`pt` 不进入静态权威分拟合（线上单独外置衰减）。
5. **脱敏回传**：回传报告中的 Top 涨跌案例只留公开域名、简短标题与数值拆解，不放内网路径/密钥。

---

## Part A：环境自测与快照字段补全（先检查，绝不拿缺列快照硬跑）

### A1. 跑通套件单测（约 5 秒）
```bash
python3 -m unittest -v npv/gemini_research/v1_fitter/test_v1_fitter.py
```
确认 4 项单测（五档解析梯度、35 位 `pc` + `ugcq` 编码、单调性与随机效应、端到端流程）全部 `OK`。

### A2. 检查并补齐 20k 页面快照字段
检查 `prod_20k/master_20k_pages_snapshot.jsonl` 当前包含的列：
- **必须对齐的现网字段**：`url`, `host`, `title`, `sr`, `spr`, `dr`, `ow`, `adc`, `pcLong`（或 `pc`）, `pureTextLen`, `ugcq`, `online_npv`（及如有 `npv_ori`）。
- **若快照里缺少 `dr / ow / spr / pcLong / ugcq / adc / online_npv` 中的任何一列**：请先按 `url` 从全量 112 万池或离线原始特征表回表补齐，输出 `prod_20k/master_20k_pages_full.jsonl`（同时检查每列非空覆盖率；如现网表里还有其他额外结构化特征列，一并在报告中列出）。
- **全量人口参考池（强烈建议准备）**：从 112 万原始页面池随机抽 5 万~10 万页（带同样特征列，保存为 `prod_20k/pop_sample_100k.jsonl`），传给 `--population`，用于精准计算**全量方差贡献分解、IPW 大盘加权指标与 1~1000 映射表 `level_map.tsv`**。

---

## Part B：一键运行 V1 五线同台拟合与诊断

运行命令：
```bash
python3 npv/gemini_research/v1_fitter/run_v1.py \
    --pairs prod_20k/master_20k_pairs.tsv \
    --labels prod_20k/raw_labels_hydrogen_v2_1_1.jsonl \
    --snapshot prod_20k/master_20k_pages_full.jsonl \
    --population prod_20k/pop_sample_100k.jsonl \
    --out prod_20k/v1_fit_out \
    --min-pc-count 30 \
    --seed 42
```

脚本会自动完成以下全部工作并落盘到 `prod_20k/v1_fit_out/`：
1. **字段与 `pc` 36 位 + `ugcq` 体检**：打印每个 `pc` 位（含 22 个闲置位与 `bit 18`）的真实命中数及 `ugcq` 各档（`-1 / 0 / 1 / 2 / 3 / 4`）分布；
2. **原生五档有序对比模型（Cumulative Ordinal Pairwise Logit）+ 训练期站点效应 $u_{\text{host}}$** 同台跑 5 条线：
   - `baseline_online_npv`：现网线上 NPV；
   - `v1a_legacy_reweight`：仅用老 Java 特征族重拟合；
   - `v1b1_gam`：全量 35 位 `pc` + `ugcq` + Mundlak 站点均值/偏离 + URL 形态，纯一维单调分段表；
   - `v1b2_ga2m`（主力候选）：在 `v1b1_gam` 基础上增加 **`sr × (列表索引/低质工具/风控过滤/列表路径/UGC子域/短页)`** 等二维白盒交互查表；
   - `v1c_tree_ceiling`：同特征集浅层树（优先 `LightGBM lambdarank`，次选 `XGBoost rank:pairwise`，兜底 `sklearn`）作为信息上限参考；
3. **学习曲线**：自动跑 `Batch 1 (5k) → Batch 1+2 (10k) → Full (20k)`，验证权重与方差占比是否收敛；
4. **全量诊断产物**：
   - `v1_report.md` & `v1_summary.json`（完整指标、方差分解、1~1000 语义分带表）；
   - `level_map.tsv`（全量加权截断逆正态 1~1000 映射表）；
   - `top_movers.json`（Top 30 涨分最多 & Top 30 跌分最多真实 URL）；
   - `java_lut_export.json` & `formula_ga2m.java.txt`（白盒 1D/2D 查表 Java 导出）。

---

## Part C：两项高价值附加检查（脚本跑完后顺手补 2 个数）

1. **旧精排 4,034 对 Test 集回归对照（若内网本地已有该文件及对应特征）**：
   - 用本轮导出的 `v1b2_ga2m` 权重在旧精排 4,034 对上算一次严格一致率，与历史记录（现网 65.7% / 调参 67.9% / XGB 73.4%）放一起对照，确认新公式在精排头部场景不退化。
2. **V1 剩余错例归因（为明天 V2 轻量文本蒸馏提供量化靶子）**：
   - 在 Dev 集上，统计 `v1b2_ga2m` 仍然判错的明确胜负对（`y != 0`）里：
     - 至少一侧命中副产物 `promotion == 是`（软文）的占多少？
     - 至少一侧命中 `page_form != 实质正文页`（但现有 `pc` 未覆盖到的列表/稀疏页）的占多少？
     - 至少一侧命中 `publisher_fits_topic == 否` 或 `original == 转载` 的占多少？
   - 这三个数直接告诉我们：**上线 V2 轻量文本蒸馏模型能再捞回多少错例！**

---

## Part D：标准化回传模板

请将本轮结果整理并保存为 **`codeagent_05_2万对V1四方同台拟合报告.md`** 回传：

```markdown
# 迭代 05 回传总结：20,000 对 V1 五线同台拟合与诊断报告

> 对应任务书：`gemini_05_2万对V1四方同台拟合与诊断.md`

## 1. 20,000 对放量完工体检与特征覆盖
- 20k 推理最终完成进度（有效对数 / 双向行数 / `api_error` / `parse_error` / `unjudgeable` 率 / 双向邻近一致率 / 反转率）：
- 快照补齐后的总页数、去重 host 数、各基础字段覆盖率、`split_leakage_hosts`（应为 0）：
- `pc` 36 位命中 Top 15（特别注明 `bit 18` 以及闲置高价值位 `bit 17/23/28/37/39/41/42/43` 的实际命中数）：
- `ugcq` 实际取值分布（`-1 / 0 / 1 / 2 / 3 / 4`）：
- 副产物 6 维语义标签分布摘要（`page_form`、`promotion=是`、`original=转载`、`publisher_fits_topic=否` 占比）：

## 2. 五线同台核心对比（Dev / Test / 痛点切片 / 旧精排 4,034 对）
- 贴入 `v1_report.md` 中的 Dev 表与 Test 表（含 `tree_backend` 实际使用的引擎）：
- Test 集 `v1b2_ga2m − baseline` 的 host 整簇 Bootstrap 95% CI：
- 跨站 4 档 `sr` 差（`<=10 / 10~30 / 30~50 / >50`）与痛点切片（`slice_ad_soft` / `slice_cross_gov`）在 5 条线上的方向一致率对比表：
- 旧精排 4,034 对回归对照（如有）：

## 3. 收敛性、方差贡献与白盒权重审计
- 5k → 10k → 20k 学习曲线表：
- `v1b2_ga2m` 全量方差贡献分解（站点层 / 页面层 / 交互层合计 + Top 15 特征）：
- `sr`、`page_delta_log_len` 与核心 2D 交互表学到的实际分段权重摘要（是否符合直觉、正文长度是否健康）：

## 4. 1~1000 语义分带校验与 Top 涨跌真实 URL 抽览
- 按 `publisher_type`、`page_form`、`promotion` 统计的新旧 1~1000 分位与落带表：
- Top 10 跌分最多 & Top 10 涨分最多脱敏案例表：

## 5. V1 剩余错例归因（V2 文本蒸馏空间量化）
- `v1b2_ga2m` 在 Dev 上仍判错的对数，其中涉及 `promotion=是` / 未被 `pc` 覆盖的低形态页 / `publisher_fits_topic=否或转载` 的各自占比：
- 本轮发现的异常或待决策事项：
```

# NPV 迭代来回文档（`iterations/`）

本目录专门用于留存**外部任务布置（Gemini）**与**内网执行总结（codeagent）**之间的来回迭代文档，与 GitHub 仓库 `Mint-Artist/miaomiao`（分支 `agent/npv-page-value-score`，路径 `npv/iterations/`）保持同步。

## 命名与协作约定

- **任务布置（外部 → 内网）**：`gemini_<序号>_<主题>.md`
  - 例如：`gemini_01_标注口径核查与300对复测.md`
  - 包含背景、硬性红线、可执行步骤、验收门禁与回传模板。
- **执行总结（内网 → 外部）**：`codeagent_<序号>_<主题>.md`
  - 例如：`codeagent_01_标注口径核查与300对复测.md`
  - 严格对应同序号的任务书，按模板填报统计结果、抽查样例与异常项。
- **公开仓库脱敏红线**：由于同步仓库为公开仓库，所有文档仅保留方法、Prompt、统计口径与公开/脱敏页面示例，**严禁写入内网地址、密钥、内部表名路径或未脱敏业务数据**。

## 迭代台账

| 轮次 | 任务书（Gemini） | 回传总结（codeagent） | 状态 |
| --- | --- | --- | --- |
| 01 | `gemini_01_标注口径核查与300对复测.md` | `codeagent_01_标注口径核查与300对复测.md` | 已回传 |
| 02 | `gemini_02_败例核查与v2.1列表页修订.md` | `codeagent_02.md` | 已回传 |
| 03 | `gemini_03_盲审校准与hydrogen定稿验收.md` | 人工直接复核通过（确认准确） | 已通过 |
| 04 | `gemini_04_冻结2万总清单与过夜全量推理.md` | 已跑完 20,000 对（体检随 05 一并回传） | 已完成 |
| 05 | `gemini_05_2万对V1四方同台拟合与诊断.md` | `codeagent_05.md` / `codeagent_05_v2.md`（六表全齐版） | 已回传（Test 74.67% 反超 XGBoost；发现稀疏二值权重膨胀，待 V1.1 修正 + V2 文本蒸馏） |
| 06（主执行） | `carbon_06_快速上线版修复与小样本档位校准.md` + 配套套件 `gemini_research/v1_fast/` | 待回传 `codeagent_06.md`（Stage 1 已实跑，Stage 2A 3,470 页五档标注进行中） | Stage 1 实测中端变好、软文 ≥900 压至 0.6%，但头部变差（招投标文档冲到第 1 名）；另确认线上 Spark 作业拿不到 `title`/`mdc` |
| 06（参考稿） | `claude_06_单页档位标注与V1查证.md`（Claude 起草，前缀 `claude_`） | — | 保留五档 `tier_v1` 定义与问题拆解作参考 |
| 07（当前主执行） | `carbon_07_头部回正减法与强强对提权.md` + `gemini_research/v1_fast/run_carbon07.py` | 待回传 `codeagent_07.md` | 2026-12-03 已推送至 `agent/npv-page-value-score`，针对头部变差/招投标冲顶**双线并行改造**（100% 纯线上字段、零 `title/mdc`）：路线 A **`legacy_refit_v2`**（收紧 `ow/adc` 边界 + 页面系数封顶 `<=1.0` + 3 项纯降权 + 头部提权 + 五档联合）与路线 B **`v1_ga2m_clean_hw`**（删 `url_path_depth`/`url_is_gov`/`url_is_edu`/正向文档交互 + 页面层封顶 `<=0` 对数乘法式护顶 + 600 字封顶 + 头部提权 + 五档联合），同台 PK 并输出双线 Top 20 体检 |
| 08（V2 纯正文分阶段验证） | `gemini_research/v2_content/`（内含任务书 `gemini_08_全网纯正文多维标注与效果验证_500_5k_2w.md`、规范与全部脚本） | 待执行 `codeagent_08.md` | 2026-12-05 统一收口到单目录（暂不做小模型蒸馏）：全网通用“蒙眼”4维+综合档标注（`page_quality_v1`），按 **500 → 5,000 → 2万** 严格嵌套零重复调用，单测 3/3 通过 |

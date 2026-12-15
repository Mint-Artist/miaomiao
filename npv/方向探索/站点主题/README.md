# 站点主题权威度探索（方向探索 / 站点主题）

> **创建时间**：2026-12-03  
> **状态**：方向调研与方案探索阶段（文中面向 NPV 的特征与公式构想均属未定论方案，待数据核查与实验验证后决策）

## 为什么开辟这个方向

NPV 当前的核心痛点之一，是**“全局单一站点权威分（如 `sr`、`ow`、`adc`）”无法区分站点在不同主题上的权威边界**，导致两类典型现网失真：

1. **权威站点跨界发非本行内容仍拿顶级高分**：例如北京党员教育网（`bjcc.gov.cn`）转载的健康养生页《枸杞泡茶对肝有好处吗？肝脏排毒可吃这些水果》线上得分 **991**。
2. **高权威主站下的第三方频道/自媒体蹭光环**：例如东方财富“财富号”（`caifuhao.eastmoney.com`）上的 S2B2B 软文推广页线上得分 **707**。

业界主流搜索引擎（Google、Naver、Bing、百度、Yandex）在过去十余年的演进中，已普遍将单一站点分升级为**“站点/区块主题权威度（Topical Authority）+ 单页离题偏离度 + 单页内容质量”**的组合体系。本目录用于集中沉淀该方向的业界调研、现网 Case 分析、以及基于现有 300 字多 Chunk 向量与 `mdc` 字段的落地探索。

---

## 目录索引

| 文档 | 内容说明 |
| --- | --- |
| [01_业界站点主题权威度调研.md](./01_业界站点主题权威度调研.md) | 系统梳理 Topic-Sensitive PageRank、Topical TrustRank、Naver（C-Rank + D.I.A./D.I.A.+）、Google（Topic Authority / `siteFocusScore` / `siteRadius` / `siteChunk` / 站点声誉滥用政策）、Bing（主题纯度）、百度（站点领域 / 飓风算法）与 Yandex（tIC / ИКС）等代表性工作，附信息来源可靠度分级。 |
| [02_NPV现网痛点与mdc落地探索.md](./02_NPV现网痛点与mdc落地探索.md) | 复盘 NPV 现网两类跨界/外溢 Case，厘清静态 NPV 与动态精排的职责边界，梳理如何利用已有 `mdc` 关键词资产低成本复刻 `siteFocusScore` / `siteRadius` / `siteChunk`，并列出进入实验前必须核实的内网数据清单。 |
| [03_站点主题方向汇报PPT内容稿.md](./03_站点主题方向汇报PPT内容稿.md) | 面向领导汇报的 13 页 PPT 完整内容定稿草稿（含执行摘要、现网痛点、业界三代演进、Google 大规模链路、10 万站 1.0 实验与 DBSCAN 踩坑复盘、2.0 低成本升级架构、聚集度四象限用法与“党建夹杂健康”三层判定、一鱼四吃落地场景、路线图、风险护栏与备选 Q&A）。 |
| [04_Google站点主题权威与大规模工程实现深度解析.md](./04_Google站点主题权威与大规模工程实现深度解析.md) | Google 站点主题权威路线的深度技术拆解文档（严格区分官方政策、庭审披露、泄露数据结构与大规模工程推演；详述 `siteChunk` 切块、头部位置加权 + 减均值中心化、无阈值球面聚焦度、自适应多簇防塌缩、Spark 防倾斜快慢双轨流水线，以及与我们双底座资产的逐项映射）。 |
| [06_种子站清单_MVP验真用.md](./06_种子站清单_MVP验真用.md) | **MVP 验真用定向种子站清单（180 站，已去重标准化）**：覆盖 A1 综合权威大站防误伤组（40 站）、A2 垂直政务与机构权威组（40 站，含现网 991 分 Case `www.bjcc.gov.cn`）、A3 垂直专业权威组（60 站，含医疗/金融信披/高校学术法律/科技汽车消费四大子组）与 A4 自媒体及 UGC 聚合平台组（40 站，含现网 707 分 Case `caifuhao.eastmoney.com` 与多组同主域切块对照），文末附可直接复制导入内网维度表的 180 行 TSV 块。 |
| [07_站点主题项目任务拆解_活儿一至活儿七.md](./07_站点主题项目任务拆解_活儿一至活儿七.md) | **工程任务拆解清单（活儿一至活儿七，纯任务口径、无脚本绑定）**：按“一期 6 个核心活儿（数据摸底 → 3,000 站三池抽样与合向量 → $\mu_{\text{global}}$ 标定与 MVP 验真 → 全库 T+7 站点画像表 → 单页快轨回写正排 → AI 搜 / NPV 双线离线 A/B 与灰度）+ 二期预留活儿七”拆清任务目标、交付物、验收红线与 ~2 周并行排期表，可直接建任务单与分工。 |
| [08_30G样本SparkScala计算方案_内网Codeagent执行书.md](./08_30G样本SparkScala计算方案_内网Codeagent执行书.md) | **30GB HDFS 样本 Spark Scala 实施方案（直接交付内网 Codeagent）**：面向 100+ 精选站点 30GB JSON 数据，完整定义 Step 0 Schema 探测、即时剥离 `ctt` 瘦身、前 5 Chunk 加权 `page_embedding`、零 Shuffle 单站封顶采样、raw/centered 双轨 `site_embedding` 与几何特征（`site_focus_score`/`radius_med`/`MAD`/`off_topic_z`）、Broadcast Join 全量回算、3 张巡检报表与 Spark 提交调优参数及 7 项交付验收清单。 |
| [09_SparkScala精简执行指南_内网Codeagent用.md](./09_SparkScala精简执行指南_内网Codeagent用.md) | **Spark Scala 极简执行指南（每站已封顶 ≤1,000 条场景）**：去掉所有冗余采样与双轨对照字段，4 步极简流程，仅输出「站点画像表（5 字段：site / page_cnt / site_embedding / site_focus_score / site_radius）」与「页面离题表（url / site / title / page_embedding / dist / off_topic_z + 每站 Top 20 离题页 TSV）」，配合样例 JSON 可直接给内网 Codeagent 落地。 |
| [Google站点主题与权威评估体系全景详解.html](./Google站点主题与权威评估体系全景详解.html) | **纯 Google 体系全景架构、全量字段百科与 8 步流程详解**：100% 聚焦 Google 自身设计（零外部业务穿插），完整呈现五层架构总图、Proto 组装层级、**5 大模块 34 个核心字段逐条含义与真实 URL/数值例子**（`siteChunk` / `secondarySiteChunk` / `hostNsr` / `sitePr` / `chromeInTotal` / `pnav` / `clutterScore` / `siteAutopilotScore` / `ymylHealthScore` / `ymylNewsV2Score` / `isElectionAuthority` / `smallPersonalSite` / `TopicEmbeddings` / `contentEffort` / `originalContentScore` / `vlq` / `Navboost` / `Topic Authority` 等）、**8 步端到端数据流水线（Input → Processing → Output）**、3 大典型网页全链路推演与 AI Overviews 消费机制。 |
| [Google站点主题权威体系_完整架构字段与端到端流程详解.html](./Google站点主题权威体系_完整架构字段与端到端流程详解.html) | **纯 Google 体系完整架构、字段详解与端到端流程（推荐阅读）**：完全剥离内部业务映射、100% 专注 Google 自身方法的单流长文技术指南——采用「左侧固定目录 + 右侧大宽幅单栏连续阅读」排版，通过 4 个真实类型网页案例（Mayo Clinic 垂类站内页 / Forbes Advisor 声誉滥用寄生频道 / NYTimes 宽泛综合大站 / 垂直权威站跨界离题页）从头穿到尾，按生命周期顺序逐站打通 `siteChunk` & `QualityNsrNsrData` → `TopicEmbeddingsVersionedItem`（5 字段全带数值案例）→ `QualityNsrPQData`（`contentEffort` / `vlq` / `subchunkData` / `keto`·`rhubarb`·`tofu`·`chard`）→ 离线快慢双轨装入 `CompositeDoc/PerDocData` → 在线传统搜索与 AI Overviews / RAG 消费全链路，配 3 张全景 SVG 图与严格四级证据溯源。 |
| [Google站点主题体系_搜索工程师技术手册.html](./Google站点主题体系_搜索工程师技术手册.html) | 搜索工程师专题技术手册（含与内部双底座资产的融合设计）：五级出处标注，推导 7 组数学公式与第 5 章 AI 搜索六阶段挂载，附 `SiteTopicProfileV2` Schema。 |
| [Google站点主题权威与2.0方法详解.html](./Google站点主题权威与2.0方法详解.html) | 离线自包含图文讲解页（含 5 张定制 SVG 工程原理配图、纯 CSS 零乱码印刷级数学公式、以及可拖动滑块的四象限/离题度交互模拟器）。 |
| [站点主题特征_业界演进与落地方案汇报.pptx](./站点主题特征_业界演进与落地方案汇报.pptx) | **最新综合汇报版（11 页 PPTX）**：紧扣“业界传统搜三代演进与 AI 搜客观现状 → Google 五层解耦 / `siteChunk` 切块 / 球面几何 / 正交防伪深度解析 → 我方 10 万站 1.0 五大瓶颈与 2.0 升级方案 → **专页资源对账与可行性评估** → 三阶段实施路径”，附完整演讲备注。 |
| [站点主题特征_业界演进与落地方案汇报.html](./站点主题特征_业界演进与落地方案汇报.html) | **最新综合汇报版（11 页可交互 HTML）**：与上述 PPTX 逐页严格对齐的 `1280×720` 演示端（支持 `←/→/Space` 翻页、`G` 网格总览、`N` 口播备注抽屉、`F` 全屏、一键导出 11 页 PDF）。 |
| [站点主题权威度_华为风汇报_v1.html](./站点主题权威度_华为风汇报_v1.html) | 早期 13 页自包含可交互 HTML 演示版（侧重 NPV 痛点与一鱼四吃落地）。 |
| [站点主题权威度_华为风汇报_v1.pptx](./站点主题权威度_华为风汇报_v1.pptx) | 初版 13 页原生可编辑 PowerPoint 文件（以 `mdc` 词表编码为主底座）。 |
| [站点主题权威度_华为风汇报_v2.pptx](./站点主题权威度_华为风汇报_v2.pptx) | **推荐最新版**：升级为「正文 300 字多 Chunk 向量（头部位置加权 + 减全网均值中心化）+ `mdc` 可读标签与 YMYL 门控」双底座方案，零新增 GPU 一步到位落地原生 Google 路线（已通过 OOXML 全项校验）。 |

---

## 关联历史文档（项目内参考）

- [两类现网case的业界做法与mdc特征设想.md](../../claude/权威度调研/两类现网case的业界做法与mdc特征设想.md)（2026-11-10 早期 Case 抓取与 `mdc` 设想）
- [页面本身信号的业界做法调研.md](../../claude/权威度调研/页面本身信号的业界做法调研.md)（2026-09-14 无点击条件下页面级信号全景）
- [NPV静态权威度建模的业界调研与新一代架构方案_2026-11-30.md](../../gemini_research/NPV静态权威度建模的业界调研与新一代架构方案_2026-11-30.md)（2026-11-30 顶层融合架构与蒸馏调研）
- [gemini_report_review.md](../../claude/权威度调研/research_notes/页面级权威特征做法调研/gemini_report_review.md)（业界来源逐条核查记录）

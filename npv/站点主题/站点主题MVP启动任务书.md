# 站点主题画像与单页离题度 MVP 启动任务书（Scala Spark）

> **文档定位**：本任务书面向负责离线数据抽取与算法实验的工程师 / Codeagent，**完全独立、零历史项目依赖**，直接基于网页库中已有的公共基础字段，用 **Scala Spark** 实现并跑通全流程。  
> **本轮范围**：先抽取小规模代表性验证池（约 2,500 ~ 4,000 个站点，30 万 ~ 80 万页），**独立计算并验收站点主题画像与单页离题度**，暂不耦合或改动任何线上现有打分与排序公式。

---

## 0. 背景与核心概念速览（1 分钟对齐目标）

### 为什么要做“站点主题画像”？
在搜索引擎与 AI 搜索（RAG）选源场景中，一个站点并非在所有话题上都同样专业。全量网页库里普遍存在三类典型问题：
1. **垂直权威站跨界发非本行内容**：例如一个 95% 内容都是政务政策或财经公告的垂直站点（甚至带有很高的站点分 `sr` 或高优标记 `adc`），在边缘栏目转载了“养生偏方 / 健康科普”文章；
2. **大型聚合平台内部混杂**：同一主域名或资讯/社区平台上聚合了大量不同领域的作者或频道，整站看主题很杂、但单个频道或作者其实高度垂直；
3. **合法综合大站防误杀**：例如大型综合权威新闻媒体（新华网、澎湃新闻等）或大型百科站点，天然同时覆盖时政、财经、科技、体育、医疗等十几个领域，**绝不能因为“主题不单一”而将其当成低质站点惩罚**。

### 核心方法与 5 个产出信号
参考业界主流的站点主题几何建模思路（如 Google `siteChunk` + `TopicEmbeddings`），本轮直接复用网页库里**已有的正文 Chunk 切块向量**（零新增 GPU 推理成本），结合网页库公共字段（`sr`、`pc`、`mdc`、`ugcq`、`adc` 等），独立产出以下 5 个核心信号：

1. **`siteChunk`（主体分块）**：界定“谁算一个独立的主题评估主体”。首版以 **`host`（子域名）** 为主粒度，并同步对比 **`host + 一级目录`** 与 **`host + author_id`** 的切分收益。
2. **`page_vec`（单页主题向量）**：取单页正文靠前 $K=5$ 个 Chunk 向量按位置衰减加权合成单页向量，再减去全网均值做**去各向异性中心化**，得到单位球面向量 $\hat{v}_i$。
3. **`siteEmbedding`（站点主业质心）**：一个分块内所有干净正文页向量的加权平均再 L2 归一化，代表该主体的主营主题方向 $e_S$。
4. **`siteFocusScore`（站点聚焦度，$\in [0, 1]$）与 `siteRadius`（站点正常半径）**：
   - `siteFocusScore` 越高、半径越小 → **高度垂直窄站**（如专业医疗站、垂直政务站）；
   - `siteFocusScore` 越低、半径越大 → **多领域综合宽站**（如综合新闻媒体、大型百科、未切作者的聚合平台）。
5. **`off_topic_z`（单页相对离题倍数）与四象限门控**：
   - 不直接拿单页到质心的绝对距离判离题，而是看它**超出该站点自身正常半径多少倍离散度**；
   - **仅在“高垂直窄站 + 严重离题（Q2 象限）”时判定为跨界离题页**；对综合宽站（Q3 象限）与有效页数不足的小站（`LOW_N`）天然保护，避免误伤。

> **脱敏规范**：对外同步或归档实验结论时，仅保留统计指标与公开可访问示例（域名/标题），不得包含内网地址、表名路径或敏感凭据。

---

## 1. 启动前必做：4 项数据摸底（预计 15 分钟）

在编写抽样与计算作业前，请先对网页主表与正文 Chunk 向量表完成以下 4 项轻量探查，结果写入交付报告第 1 节：

1. **正文 Chunk 向量表形态核查**
   - 向量维度 $d$（如 256 / 512 / 768 / 1024）及存储类型（`Array[Float]` / `Array[Double]` / 二进制等）；
   - 向量是否已做 L2 归一化（随机抽 1,000 条统计 L2 范数的 P50 / P99）；
   - 单页 Chunk 数量分布（P50 / P90 / P99）以及 Chunk 顺序字段名（确认能否按正文从头到尾取前 5 个 Chunk）；
   - 网页主表与 Chunk 向量表的 Join 覆盖率。
2. **Top 50 站点与自媒体/UGC 账号字段摸底**
   - 按 `host` 统计网页数 Top 50 站点，估算其中自媒体 / UGC 聚合平台（如各类资讯号、财经号、专栏、技术博客、问答社区）的占比；
   - 核查网页表内是否存在 `author` / `author_id` / `channel_id` / `account_id` 等创作者或频道字段，统计全量及 Top UGC 平台上的非空覆盖率；并顺带核查 `ugcq` 字段的非 0 覆盖率及取值分布（`-1` 与 `1~4` 档）。
3. **公共基础字段可用性与 Join 核查**
   - 确认目标表中 `sr`（站点分）、`spr`、`ow`、`dr`、`adc`、库内页面静态权威分（`npv`）、`pc`（64 位页面类型位图）、`content_length` 的实际列名与非空率；
   - 确认 `mdc`（页面主题关键词）在本次抽样源表里能否直接 Join 到及非空率（**若当前作业拿不到 `mdc`，标记为缺失并置空即可，不阻塞启动**）。
4. **噪音 `pc` 位命中率摸底**
   - 按下方 §2.3 提供的 `pc` 位图掩码，统计全量样本中噪音页占比与核心正文页占比。

---

## 2. 三池抽样方案、标准 Schema 与 `pc` 过滤规则（Scala Spark 作业 1）

### 2.1 三池分层抽样口径（目标总规模：约 2,500 ~ 4,000 个 `host`，30 万 ~ 80 万页）

为避免纯随机抽样导致 80% 都是 1~3 页的小站，按 **`host`（子域名，小写去端口）** 为主粒度分三池抽样；同时每页记录保留 `domain`、`host`、`path_prefix_1`（一级目录）与 `author_id`，用**同一份 Parquet**即可直接跑完三种切块粒度的消融对比：

| 抽样池 | 规模建议 | 抽样规则 | 用途 |
| --- | --- | --- | --- |
| **池 A：定向种子站池** | **120 ~ 200 个 `host`**<br>每站上限 400 页 | 分为 4 个小组（请结合库内实际收录，每组挑 30~50 个典型公开 `host`）：<br>• **`seed_general`（综合权威大站防误伤组）**：新华网、人民网、央视网、澎湃新闻、财新、界面、南方周末、光明网、中国新闻网、百度百科、维基百科等；<br>• **`seed_gov`（垂直政务机构组）**：部委及省市级 `.gov.cn`、统计局、行业监管机构官网、各地党员教育/政务服务站；<br>• **`seed_vertical`（垂直专业权威组）**：三甲医院官网、卫健委/疾控、医学科普专业站、交易所/信息披露官网、重点高校官网；<br>• **`seed_ugc`（自媒体与 UGC 聚合组）**：大型财经号/资讯号、专栏社区、技术博客平台等。 | **人工巡检、跨界检出精准率验收、综合大站防误伤红线校验**。 |
| **池 B：全网 `sr` 分层主体池** | **2,000 ~ 3,000 个 `host`**<br>每站上限 250 页 | 先剔除池 A 已选站点，筛选**有效正文页数 $\ge 20$** 的 `host`（有效正文页定义见 §2.3）：<br>• 按站点分 `sr` 分 5 档（`[0,20)`、`[20,40)`、`[40,60)`、`[60,80)`、`[80,100]`），每档用 `xxhash64(host, seed)` 随机抽 **400 ~ 600 个 `host`**；<br>• 单站内按 `xxhash64(doc_id, seed)` 排序取 `row_number() <= 250`（严禁全拉大站，防止数据倾斜）。 | 摸清全网不同权威层级站点的 `siteFocusScore`、`siteRadius` 与 `off_topic_z` 真实分布，标定窄站门槛。 |
| **池 C：小站边界测试池** | **200 ~ 300 个 `host`**<br>拉取全部有效正文页 | 从有效正文页数在 **5 ~ 19 页** 的非种子 `host` 中按 `sr` 均匀抽 200~300 站。 | 专门标定线上**最小成块页数门槛（`min_pages`）**与小站回退策略。 |

### 2.2 样本表标准字段定义（输出 Parquet）

| 组别 | 建议列名 | Spark 类型 | 必填 | 口径说明 |
| --- | --- | --- | :---: | --- |
| **身份与切块** | `doc_id` | `String` | ✅ | 文档唯一 ID |
| | `url` | `String` | ✅ | 完整 URL |
| | `domain` | `String` | ✅ | 主域名（eTLD+1，需注意 `.com.cn` / `.gov.cn` / `.edu.cn` / `.org.cn` 等二级后缀） |
| | `host` | `String` | ✅ | 子域名（小写、去端口，首版主切块键） |
| | `path_prefix_1` | `String` | ✅ | URL 第一级路径（如 `/health/`、`/policy/`；若首段为纯数字或带文件扩展名则归为 `/`） |
| | `author_id` | `String` | 可空 | 账号/作者/频道 ID（无则 `null`） |
| | `sample_pool` | `String` | ✅ | `seed_general` / `seed_gov` / `seed_vertical` / `seed_ugc` / `stratified` / `small_host` |
| **向量与语义** | `page_vec` | `Array[Float]` | ✅ | 在抽取作业内直接由前 5 个正文 Chunk 合成的 L2 归一化单页向量（见 §3.1，比存全量 Chunk 省 5~10 倍体积） |
| | `chunk_count` | `Int` | ✅ | 该页原始正文 Chunk 总数 |
| | `title` | `String` | ✅ | 网页标题（人工巡检核心依据） |
| | `mdc` | `String` | 可空 | 页面主题关键词（通常 5~6 个词；能 Join 到则带上，拿不到置空） |
| **内容与过滤** | `content_length` | `Int` | ✅ | 正文字符数 |
| | `pc` | `Long` | ✅ | 64 位页面类型位图（按 `((pc >>> bit) & 1L) == 1L` 判定） |
| | `is_noise_pc` | `Boolean` | ✅ | 是否命中 §2.3 噪音 `pc` 掩码 |
| | `is_core_article` | `Boolean` | ✅ | 是否命中 §2.3 核心正文 `pc` 掩码 |
| | `ugcq` | `Int` | 可空 | UGC 页面权威档位（`0` 无分值，`1~4` 由低到高，`-1` 需在摸底中注明占比） |
| **网页库权威对照列** | `sr` | `Float` | ✅ | 站点分 siterank（用于池 B 分层抽样与对照分析） |
| | `spr` | `Float` | 可空 | 站点级第二分（对照参考） |
| | `ow` | `Float` | 可空 | 官网标识（对照参考） |
| | `dr` | `Float` | 可空 | 域名/后缀分（对照参考） |
| | `adc` | `Int` | ✅ | 高优/白名单标记（重点排查 `adc >= 2` 下的跨界离题页） |
| | `npv_score` | `Float` | 可空 | 网页库已有的页面静态权威分（1~1000，仅作照妖镜对照列，本轮不改动它） |

### 2.3 有效正文页定义与 `pc` 位图过滤掩码（直接复用，无需摸索）

`pc` 为 64 位整型位图，单页可同时命中多个 bit。在**聚算站点质心 `siteEmbedding` 与半径 `siteRadius` 时，必须剔除非正文噪音页**，避免列表页/首页/下载页把站点主题拉偏：

- **有效正文页定义**：`content_length >= 150` **且** `is_noise_pc == false` **且** 存在有效 `page_vec`。
- **噪音过滤位（`NOISE_PC_BITS`，共 16 个 bit，命中任意 1 位即 `is_noise_pc = true`）**：
  - **列表/索引/聚合类**：`bit 1` (`VIDEO_LIST_PAGE`)、`bit 2` (`MUSIC_LIST_PAGE`)、`bit 10` (`INDEX_PAGE`)、`bit 24` (`IMG_LIST_PAGE`)、`bit 37` (`SHOPPING_LIST_PAGE`)、`bit 43` (`SHADOW_INDEX_PAGE`)
  - **入口/用户主页类**：`bit 20` (`HOME_PAGE`)、`bit 21` (`HOME_CHANNEL_TYPE`)、`bit 26` (`VIDEO_UPER_PAGE`)、`bit 38` (`USER_PAGE`)
  - **下载/浅图/风控过滤类**：`bit 15` (`DOWNLOAD_PAGE`)、`bit 19` (`IMAGE_PAGE`)、`bit 36` (`APP_DOWNLOAD_PAGE`)、`bit 39` (`MODE_RATE_TYPE_PAGE`)、`bit 41` (`OTHER_FILTER_PAGE`)、`bit 42` (`QUIZ_NO_ANSWER_PAGE`)
  - 对应 64 位掩码：`NOISE_PC_MASK = NOISE_PC_BITS.map(b => 1L << b).reduce(_ | _)`
- **核心正文加权位（`CORE_ARTICLE_BITS`，命中任意 1 位即 `is_core_article = true`）**：
  - `bit 17` (`ARTICLE_PAGE` 文章页)、`bit 23` (`ENCYCLOPEDIA_PAGE` 百科页)、`bit 28` (`DOCUMENT_PAGE` 专业文档页)
  - 对应掩码：`CORE_ARTICLE_MASK = (1L << 17) | (1L << 23) | (1L << 28)`

---

## 3. 核心算法与计算规范（Scala Spark 作业 2）

所有数学步骤均可在 Scala Spark 中通过 `DataFrame` / `Dataset` + 广播向量 + 简单聚合实现，无需引入重型机器学习框架。

### Step 3.1 正文 Chunk 向量合成单页 `page_vec`（在抽样作业内完成）
正文开头最能反映页面核心主题，尾部常含页脚、免责声明与推荐噪音。因此按 `chunk_idx` 升序只取前 $K=5$ 个有效（有限值、非零范数）Chunk 向量，先逐个 L2 归一化，再按衰减权重聚合并二次 L2 归一化：
$$\tilde{v}_{\text{page}} = \sum_{k=1}^{\min(5, M)} w_k \cdot \frac{c_k}{\|c_k\|_2}, \quad w = [1.0,\; 0.7,\; 0.5,\; 0.35,\; 0.25], \quad v_{\text{page}} = \frac{\tilde{v}_{\text{page}}}{\|\tilde{v}_{\text{page}}\|_2}$$

> **Scala Spark 实现提示**：先按 `doc_id` 用窗口函数只留 `row_number <= 5` 的 Chunk，再 `groupBy("doc_id")` 聚合，大幅降低 Shuffle 量；合成后 50 万页 × 768 维 `Array[Float]` 仅约 1.5 GB。

### Step 3.2 向量各向异性体检与“等站点加权”全局减均值中心化（必做！）
很多语义/检索 Embedding 存在严重各向异性（随机两篇完全无关的网页余弦相似度高达 `0.65 ~ 0.85`）。若直接聚质心，全网 `siteFocusScore` 会集体虚高、离题度失去区分度。

1. **中心化前体检**：从样本池随机采样约 30,000 对不同 `host` 的页面对，计算余弦相似度分布（Mean / P10 / P50 / P90 / P99）；
2. **计算等站点加权全局均值 $\mu_{\text{global}}$**：
   - 使用池 B（`stratified`）的干净正文页，先按 `host` 求每个站点的向量均值 $\bar{v}_h$，再对所有 `host` **等权平均**得到 $\mu_{\text{global}} = \frac{1}{|H|}\sum_{h \in H}\bar{v}_h$（防止大站页数多拉偏全局中心）；
   - 将 $\mu_{\text{global}}$ 广播（`spark.sparkContext.broadcast`）到各 Executor；
3. **中心化与重归一化**：对全量样本每一页计算
   $$\hat{v}_i = \frac{v_i - \mu_{\text{global}}}{\|v_i - \mu_{\text{global}}\|_2}$$
4. **中心化后复检**：用同样方法再抽 30,000 对跨站页面对，验证余弦中位数（P50）是否回落至 **`0.00 ± 0.05`** 附近。

### Step 3.3 站点主题画像（`siteEmbedding` / `siteFocusScore` / `siteRadius`）
按分块键 $S$（默认 `host`）分组聚合，仅使用**干净正文页**（`content_length >= 150` 且 `not is_noise_pc`）计算质心，单页采用温和长度加权（核心正文 `is_core_article` 额外 $\times 1.15$）：
$$\alpha_i = \min\!\left(1.0,\; \frac{\ln(1 + \text{content\_length}_i)}{\ln(1501)}\right) \times \begin{cases} 1.15 & \text{if is\_core\_article} \\ 1.0 & \text{otherwise} \end{cases}$$

$$m_S = \frac{\sum_{i \in S} \alpha_i \hat{v}_i}{\sum_{i \in S} \alpha_i}, \qquad \text{siteFocusScore}(S) = \|m_S\|_2 \in [0, 1], \qquad e_S = \frac{m_S}{\|m_S\|_2}$$

随后对分块 $S$ 内的每篇网页计算到质心的余弦距离 $d_i = 1 - \text{clip}(\langle \hat{v}_i, e_S \rangle, -1, 1) \in [0, 2]$，并统计分块半径（半径只由干净正文页统计，防止垃圾页拉爆半径）：
- **经典均值半径**：$r_{\text{mean}}(S) = \text{mean}_{i \in S}(d_i)$；
- **鲁棒中位半径与绝对中位差（推荐主用，抗极端离题页干扰）**：
  $$r_{\text{med}}(S) = \text{median}_{i \in S}(d_i), \qquad \text{MAD}(S) = \text{median}_{i \in S}\!\left(|d_i - r_{\text{med}}(S)|\right)$$

> **Scala Spark 实现提示**：样本池每站上限仅 250~400 页，在 `groupByKey(groupKey)` 或两阶段聚合（先用 `Aggregator` 算分块质心 `e_S` Join 回页面表算 `d_i`，再在分块内精确算 `median` 与 `MAD`）都非常快、无 OOM 风险。后续扩全量时，对头部大站做加盐蓄水池抽样（每站最多留 2,000 页算质心与半径）即可根治数据倾斜。

### Step 3.4 单页相对离题倍数与四象限防误杀门控
为避免误伤合法综合大站，绝不直接使用绝对距离 $d_i$，而是计算相对站点自身正常宽度的离题程度：
$$\text{off\_topic\_ratio}_i = \frac{d_i}{\max(r_{\text{mean}}(S),\; 0.05)}, \qquad \text{off\_topic\_z}_i = \frac{d_i - r_{\text{med}}(S)}{\max(1.4826 \cdot \text{MAD}(S),\; 0.03)}$$

基于池 B（`stratified` 中满足 `valid_pages >= min_pages` 的站点）自动标定**窄站门槛**：
$$\tau_{\text{narrow}} = \max\!\left(0.45,\; \text{P55}(\text{siteFocusScore})\right)$$

按以下 5 个互斥状态给每篇网页打上象限标签（默认 `min_pages = 20`）：

| 象限标签 | 判定条件 | 业务含义 |
| --- | --- | --- |
| **`Q1_NARROW_IN_TOPIC`** | `valid_pages >= min_pages` 且 `siteFocusScore >= τ_narrow` 且未命中 Q2 | **窄站本行**：高置信垂直专业对口页 |
| **`Q2_NARROW_OFF_TOPIC`** | `valid_pages >= min_pages` 且 `siteFocusScore >= τ_narrow` 且 `off_topic_z >= 2.5` 且 `d_i >= 0.45` | **窄站严重离题**：核心跨界离题靶区 |
| **`Q3_BROAD_NORMAL`** | `valid_pages >= min_pages` 且 `siteFocusScore < τ_narrow` 且 `off_topic_z < 3.0` | **宽站正常**：综合大站保护区，绝不因宽而罚 |
| **`Q4_BROAD_EXTREME`** | `valid_pages >= min_pages` 且 `siteFocusScore < τ_narrow` 且 `off_topic_z >= 3.0` | **宽站极端异常**：仅标记观察，不强降权 |
| **`LOW_N`** | `valid_pages < min_pages` | **样本不足回退区**：不启用离题判定 |

### Step 3.5 两项必做消融实验
1. **三档切块粒度消融**：在同一份中心化后的样本上，分别将分块键设为：
   - 粒度 1：`host`
   - 粒度 2：`concat(host, path_prefix_1)`（仅对页数达标的一级目录生效）
   - 粒度 3：`if (author_id 非空) concat(host, "::", author_id) else host`
   
   对比三种粒度下的：**达标分块数、页面覆盖率、全网 `siteFocusScore` 中位数、`seed_ugc` 组的 `siteFocusScore` 中位数跃升幅度、以及 Q2 检出占比**（同时观察 `ugcq > 0` 页面在按 `author_id` 切块后的聚焦度分布）。
2. **小站样本量门槛扫描（`min_pages` 标定）**：
   - 从有效页数 $\ge 80$ 的站点中，把它们全量算出的 `(siteFocusScore, siteRadius_med)` 当作真值；
   - 对每个站点随机无放回子抽样 $n \in \{5, 10, 15, 20, 30, 50\}$ 页（每站重复 3 次），计算子样本估计值相对真值的平均绝对误差（MAE），绘制收敛表以确定最优 `min_pages`。

---

## 4. 必须产出的 5 张验收报表与通过标准

请将以下 5 张表导出为 CSV（UTF-8 带表头）并汇总核心指标写入 Markdown 报告：

| 报表编号与建议文件名 | 核心字段 / 内容 | 验收通过标准（MVP 立得住的标志） |
| --- | --- | --- |
| **`01_anisotropy_and_quantiles.csv`** | 中心化前/后随机跨站对余弦（Mean/P10/P50/P90/P99）；全网达标站 `siteFocusScore`、`siteRadius_med` 与全量 `off_topic_z` 的分位数 | 中心化后随机对 P50 落回 **`0.00 ± 0.05`**；`siteFocusScore` 拉开明显梯度（不再挤在 0.8+）。 |
| **`02_seed_site_profile.csv`** | 池 A 全部种子站的画像明细（`sample_pool, host, valid_pages, sr_median, npv_median, site_focus_score, site_radius_mean, site_radius_med, site_radius_mad, q2_offtopic_rate`） | **四组单调序清晰**：`seed_vertical` 与 `seed_gov` 的平均 `siteFocusScore` 显著高于 `seed_general` 和未切作者的 `seed_ugc`。 |
| **`03_top100_high_auth_offtopic.csv`** | **核心跨界“照妖镜”榜**：从命中 **`Q2_NARROW_OFF_TOPIC`** 且高权重（`npv_score >= 700` 或 `sr >= 70` 或 `adc >= 2`）的页面中，按 `off_topic_z` 降序取 Top 100（字段：`doc_id, sample_pool, host, path_prefix_1, url, title, mdc, sr, adc, npv_score, content_length, site_focus_score, site_radius_med, dist_to_center, off_topic_ratio, off_topic_z`） | 人工快速扫完前 50 条标题：**真跨界 / 杂栏目转载 / 主题跑偏页精准率 $\ge 60\%$**；尤其核查 `adc >= 2` 组抓出的跨界页质量。 |
| **`04_top50_generalist_check.csv`** | **综合大站防误伤红线榜**：`seed_general` 组中落入 Q2 或 `off_topic_z` 最高的 Top 50 页面（字段同上） | `seed_general` 落入 Q2 的页面占比 **`< 2%`**（理想为 `0%`）；`seed_vertical` / `seed_gov` 本行核心页误报率 **`< 3%`**。 |
| **`05_granularity_and_threshold_sweep.csv`** | 三档切块粒度消融对比表 + 小站样本量 $n \in \{5,10,15,20,30,50\}$ 相对真值 MAE 误差表 | 明确给出线上推荐的 `min_pages`（预期拐点在 15~30 页）以及目录/作者切块对 UGC 平台的聚焦度收益。 |

---

## 5. 交付报告结构要求

完成 Scala Spark 作业与前 50 条人工标题快检后，请整理一份简洁的 Markdown 实验报告，固定包含以下 6 个小节：

1. **数据摸底结论**：Chunk 向量维度/归一化现状、覆盖率、Top 50 站点 UGC 占比、`author_id` / `mdc` / `ugcq` 覆盖率、噪音 `pc` 位命中率；
2. **实际抽样规模**：三池实际抽出的 `host` 数、总页数、有效正文页占比及 Parquet 体积；
3. **中心化前后各向异性对比**：贴出 `01_anisotropy_and_quantiles.csv` 核心对比表；
4. **四类种子站画像对比**：`seed_general` / `seed_gov` / `seed_vertical` / `seed_ugc` 的 `siteFocusScore`、`siteRadius_med` 与 Q2 占比汇总表；
5. **人工抽检与防误伤结论**：
   - `03_top100_high_auth_offtopic.csv` 前 50 条的人工粗标精准率 + 10 条代表性脱敏跨界案例（域名、标题、`adc`、`npv_score`、`off_topic_z`、`mdc`、简评）；
   - `04_top50_generalist_check.csv` 综合大站误伤率与典型边界案例分析；
6. **工程结论与下一步建议**：`host` vs `host+目录` vs `host+作者` 切块收益结论、推荐 `min_pages` 阈值，以及后续扩全量离线化（如大站加盐抽样、站点向量 Int8 量化 KV 表）需要提前处理的工程问题。

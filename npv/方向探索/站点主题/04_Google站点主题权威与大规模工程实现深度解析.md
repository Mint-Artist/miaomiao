# Google 站点主题权威与大规模工程实现深度解析

> **整理日期**：2026-12-04  
> **文档定位**：PPT 第 5 页（Google 大规模工程链路）的深度技术展开稿，系统拆解 Google 围绕“站点主题权威（Topical Authority）+ 站点分块（Site Chunking）+ 主题向量几何（Topic Embeddings）”的完整设计思路、关键字段、数学原理与十亿级网页库工程实现，并逐环节对照我们现有双底座资产（300 字 Chunk Embeddings + `mdc`）给出可落地映射。
>
> **证据分级约定（严格区分事实与推演）**：
> - **`【官方】`**：Google Search Central 官方博客、搜索质量评估指南（QRG）及正式政策声明；
> - **`【庭审】`**：美国司法部（DOJ）反垄断诉讼（*U.S. v. Google*）公开庭审证据与高管/工程师证词；
> - **`【泄露文档】`**：2024 年 5 月公开的 Google Content Warehouse API 协议缓冲区（Proto）镜像文档（可证实模块、字段名、类型与原始注释存在，**不证实**线上是否全部激活及具体权重系数）；
> - **`【工程推演】`**：基于上述数据结构与十亿级搜索引擎离线/在线分布式数仓标准实践还原的可落地数学公式与架构实现。

---

## 一、Google 站点主题权威体系全景：四层拼图如何咬合

Google 并没有用某一条单一规则来算“站点主题权威”，而是把这个问题拆成了 **4 个互相咬合的层次**：

```mermaid
flowchart TD
    L1["层 1：官方政策与评估准则【官方】<br/>News Topic Authority (2023) · Site Reputation Abuse (2024) · QRG E-E-A-T / YMYL"]
    L2["层 2：站点分块与基础权威【泄露文档 + 庭审】<br/>QualityNsrNsrData: siteChunk / secondarySiteChunk / hostNsr / Q* / fallbackPatternKey"]
    L3["层 3：主题向量几何模块【泄露文档】<br/>QualityAuthorityTopicEmbeddingsVersionedItem: pageEmbedding / siteEmbedding / siteFocusScore / siteRadius / versionId"]
    L4["层 4：单页质量与相对偏离【泄露文档】<br/>QualityNsrPQData: contentEffort / page2vecLq / vlq / keto / rhubarb"]

    L1 -->|"定义业务目标与反作弊红线"| L2
    L2 -->|"确定评估主体边界(不再按主域一锅端)"| L3
    L3 -->|"输出站点聚焦度与单页离题偏离度"| L4
    L4 -->|"与站点权威(NSR/Q*)联合决策单页最终信任度"| OUT["下游消费：建库先验 / 寄生巡检 / 在线精排 / AI Overviews 选源"]
```

### 1.1 官方政策与公开信号层【官方】【庭审】

1. **News Topic Authority（2023-05 官宣）【官方】**  
   Google 在 Search Central 博客 *Understanding news topic authority* 中首次正式披露其识别“在特定主题或地域具备专业权威的来源”的三大核心信号：
   - **主题/地域显著度（Notability）**：某出版者是否在特定专业领域或特定地域拥有公认相关性（例如地方权威媒体报道本地突发事件）；
   - **原创与引用影响力（Influence & Original Reporting）**：谁最先发布一手原创报道、以及被同行权威机构引用的频次（对应“Highly Cited”机制）；
   - **来源声誉（Source Reputation）**：长期持续产出高质量内容的记录、行业专业机构认可等。
2. **站点声誉滥用政策（Site Reputation Abuse，2024-11 收紧）【官方】**  
   明确指出：第三方内容借助宿主站点已有排名信号获益即属违规；系统会判断站内某版块是否与主站主体内容明显独立，**独立版块按独立站点计量**，不再继承主站声誉。
3. **搜索质量评估指南（QRG）与 YMYL【官方】**  
   明确 E-E-A-T 中的专业性（Expertise）与权威性（Authoritativeness）是**绑定到具体主题**的；对医疗健康、金融理财、法律、政务公民等 YMYL（Your Money Your Life）主题，强依赖机构或执业资质，不接受泛站点背书。
4. **反垄断庭审披露（`Q*` 与 `Navboost`）【庭审】**  
   庭审证据证实 Google 内部存在站点级核心质量/可信度指标 `Q*` 与长期点击满意度系统 `Navboost`，并存在多个手工/回归组合层将站点先验与页面信号融合。

### 1.2 泄露数据结构核心字段字典【泄露文档】

2024 年公开的 Content Warehouse API 文档中，与“站点主题权威及防跨界外溢”直接相关的关键字段分布在三个核心模块里：

| 所属模块 | 字段名 | 类型 | 原始文档注释 / 核心语义 |
| --- | --- | --- | --- |
| `QualityAuthorityTopicEmbeddingsVersionedItem` | `pageEmbedding` | `String`（压缩向量） | 单篇网页的压缩语义主题向量 |
| `QualityAuthorityTopicEmbeddingsVersionedItem` | `siteEmbedding` | `String`（压缩向量） | 整个站点（或分块）聚合出的主题质心压缩向量 |
| `QualityAuthorityTopicEmbeddingsVersionedItem` | `siteFocusScore` | `Float` | *Number denoting how much a site is focused on one topic*（站点聚焦单一主题的程度） |
| `QualityAuthorityTopicEmbeddingsVersionedItem` | `siteRadius` | `Float` | *The measure of how far page_embeddings deviate from the site_embedding*（页面向量偏离站点质心的程度/半径） |
| `QualityAuthorityTopicEmbeddingsVersionedItem` | `versionId` | `Integer` | 主题向量模型版本号，用于分布式迭代与新旧向量隔离 |
| `QualityNsrNsrData` | `siteChunk` | `String` | 主站点分块标识（通常为规范化 `host`，特定平台可下沉到频道/账号） |
| `QualityNsrNsrData` | `secondarySiteChunk` | `String` | 次级更细粒度分块（子目录、内容簇或模板分区） |
| `QualityNsrNsrData` | `site2vecEmbeddingEncoded` | `String` | 站点级压缩语义嵌入向量（与 `siteEmbedding` 呼应） |
| `QualityNsrNsrData` | `nsrdataFromFallbackPatternKey` | `Boolean` | 当某分块数据不足时，是否回退使用了父级/同类模式块的平均 NSR 数据 |
| `QualityNsrNsrData` | `hostNsr` | `Float` | Host 级归一化站点权威分（NSR）基线 |
| `QualityNsrPQData` | `keto` / `rhubarb` | `Float` | 站点级与单个 URL 之间的差值型质量调整信号 |
| `QualityNsrPQData` | `contentEffort` / `page2vecLq` | `Float` | 基于 LLM 的单页人力投入估计 / 基于页面向量的低质分类器分 |

> **关键严谨提示**：泄露文档只能证实“Google 确实生产并存储了这些结构化字段”，但生产中 `siteFocusScore`、`siteRadius`、`siteChunk` 究竟以何种精确权重、何种非线性函数（Sigmoid / 分段门控 / 树模型交互）进入最终精排公式，并未公开。下文第三、四节中的具体公式与工程实现，均属于**标准大规模搜索工程推演**。

---

## 二、核心概念深挖：为什么必须先做 `siteChunk`（站点切块）？

在计算任何“站点主题”之前，Google 先解决了一个更前置的问题：**“到底什么算一个‘站’？”**

### 2.1 主域一刀切的致命缺陷
如果按主域名（eTLD+1，如 `eastmoney.com`、`sina.com.cn`、`xxx.gov.cn`）做 `GROUP BY` 聚合：
1. **优质主站被自媒体/论坛污染**：主站原本高度聚焦财经，但把 `caifuhao.eastmoney.com`（开放自媒体）或 `guba.eastmoney.com`（股吧水帖）混进来之后，整站聚焦度 `siteFocusScore` 被拖垮，质心被拉偏；
2. **第三方/边缘目录无条件蹭权**：大学官网下的招投标系统 `/zfcg/`、党建网下的生活养生专栏 `/shzn/`、新闻站出租给商业机构的推广目录，全部白嫖主域的顶级权威分。

### 2.2 Google 的两级切块与冷启动回退【泄露文档 + 工程推演】
1. **主块（Primary `siteChunk`）**：
   - 常规网站取规范化 **`host`（子域名）**（如 `www.bjcc.gov.cn` 与 `caifuhao.eastmoney.com` 天然隔离）；
   - 对已知超级托管/UGC 平台（视频站、博客平台、社区），通过 URL 模式或页面结构化标记下沉到**创作者/频道级**（例如按 `/people/{id}`、`/u/{id}`、`/@{handle}` 切块）。
2. **次级块（`secondarySiteChunk`）**：
   - 在 `host` 之下按 **高频一级/二级目录 + 页面 DOM 模板指纹** 做进一步细分；
   - **自动切块触发条件【工程推演】**：离线按 `(host, path_prefix)` 聚合，当同时满足：
     - 该子目录拥有足够统计样本（例如实质正文页数 $\ge 200 \sim 500$ 页）；
     - 该子目录的子质心与父级 `host` 主质心的余弦距离超过阈值（或页面模板/质量分布显著异质）；
     则将其拆分为独立的 `secondarySiteChunk`，单独计算主题画像与质量修正。
3. **冷启动回退机制（`nsrdataFromFallbackPatternKey`）**：
   - 新上线目录或长尾小块页数太少（例如只有 15 页），强算独立画像方差极大；
   - 系统配置父子回退键（`secondarySiteChunk` → `siteChunk (host)` → 同结构模式均值），同时打上布尔标记 `fromFallback = true`，提醒下游“此分块为继承估测，置信度较低”。

---

## 三、核心数学深挖：主题向量几何怎么算？（告别 DBSCAN 调参）

> 本节为【工程推演】，将 Google 泄露的 `pageEmbedding / siteEmbedding / siteFocusScore / siteRadius` 还原为**零硬阈值、数学性质干净、可直接用 Spark 实现**的计算公式。

### 3.1 第一步：构造高质量的 `pageEmbedding`（避开两大工程暗坑）

单页向量可以通过轻量正文双塔编码器（截取 Title + H1/H2 + 正文前 256~512 tokens）产出，也可以**直接复用搜索库里现成的 300 字多 Chunk 稠密检索向量**。无论哪种来源，都必须处理两个实战暗坑：

#### 暗坑 A：多 Chunk 网页的末尾页脚/广告噪声（必须头部位置衰减加权）
如果每页有多个 300 字 Chunk $\{c_0, c_1, \dots, c_{M-1}\}$，**切忌等权平均**：
- 末尾 Chunk 经常是全站统一的“版权声明、免责声明、相关推荐、底部导流软文”；
- 等权平均会让同站所有页面的向量里都掺入相同的“页脚分量”，制造**虚假高聚焦度**。

**标准做法（仅取头部前 2–3 块 + 位置衰减加权）**：
$$
e_{\text{raw}, i} = \text{norm}\!\left(\sum_{j=0}^{\min(2, M-1)} w_j \, c_{i,j}\right), \qquad (w_0, w_1, w_2) = (0.5,\ 0.3,\ 0.2)
$$
*(若页面仅有 1 个或 2 个 Chunk，则按对应权重重归一化即可。)*

#### 暗坑 B：检索向量的“各向异性（Anisotropy）”（必须全库减均值中心化）
稠密检索/RAG 用的向量模型存在著名的“锥形退化”现象：全网所有网页的向量挤在单位球面的一个狭小圆锥内，导致**两篇风马牛不相及的中文网页余弦相似度基线也在 `0.55~0.65`**，而不是 `0`。如果不处理，综合门户算出的聚焦度可能高达 `0.78`，垂直专家站是 `0.88`，数值挤在一起难以区分。

**一行数学根治（Mean-Centering 全库中心化）**：
1. 在全库随机抽取 10 万篇干净正文页，计算全局背景均值向量：
   $$
   \mu_{\text{global}} = \frac{1}{N_{\text{bg}}} \sum_{m=1}^{N_{\text{bg}}} e_{\text{raw}, m}
   $$
2. 对每篇页面做中心化并重新 L2 归一化，用于所有 **Doc-to-Doc 几何计算**：
   $$
   \tilde{e}_i = \frac{e_{\text{raw}, i} - \mu_{\text{global}}}{\left\|e_{\text{raw}, i} - \mu_{\text{global}}\right\|_2}
   $$
- **极其重要的工程分离提醒**：
  - 中心化向量 $\tilde{e}_i$ **专门用于离线 Doc-to-Doc 几何计算**（`siteFocusScore`、`siteRadius`、单页离题度 $z_i$）；
  - 如果后续在线精排要用 `cos(query_vec, site_cluster)` 与线上检索 `query_vec` 匹配，**KV 表中必须同时保留未减 $\mu_{\text{global}}$ 的原始空间质心 $C_k^{\text{raw}}$**，否则会破坏与在线 Query 编码器的向量空间对齐！

---

### 3.2 第二步：站点质心（`siteEmbedding`）与无超参聚焦度（`siteFocusScore`）

对每个 `siteChunk` $s$，先过滤非正文噪音页（列表/翻页/首页/死链/超短页），抽样上限 $N_{\max} = 1,000 \sim 5,000$ 篇干净正文页（可按页面非重复权重/基础质量加权 $w_i$）：

1. **未归一化加权平均向量与站点质心（`siteEmbedding`）**：
   $$
   \bar{v}_s = \frac{\sum_{i \in s} w_i \, \tilde{e}_i}{\sum_{i \in s} w_i}, \qquad e_{\text{site}}(s) = \frac{\bar{v}_s}{\|\bar{v}_s\|_2}
   $$

2. **零超参球面聚焦度（`siteFocusScore`）**：  
   在单位球面上（Directional Statistics / von Mises-Fisher 分布），未归一化平均向量的模长 $\bar{R}_s = \|\bar{v}_s\|_2$ 具有完美的数学等价性：
   $$
   \text{raw\_focus}(s) = \|\bar{v}_s\|_2 \equiv \frac{\sum_{i \in s} w_i \cos(\tilde{e}_i, e_{\text{site}}(s))}{\sum_{i \in s} w_i} \in [0, 1]
   $$
   - **为什么完胜 DBSCAN 离群点比例？**
     - DBSCAN 需要人为设定全局半径 `eps` 和 `min_samples`，在高维余弦空间受距离集中效应影响极大，微调 `0.03` 离群率就会剧烈跳变，且无法兼顾“高校官网（天然宽）”和“天气站（天然窄）”；
     - $\|\bar{v}_s\|_2$ **完全没有 `eps` 阈值超参**：所有页面指向同一主题时 $\|\bar{v}_s\|_2 \to 1$，方向五花八门相互抵消时 $\|\bar{v}_s\|_2 \to 0$，连续、单调、可微、纯线性时间 $O(n)$。

3. **小站贝叶斯平滑（防 3 页小站虚高）**：  
   只有 2~5 页的小站哪怕凑巧同主题，$\text{raw\_focus}$ 也会虚高接近 `1.0`。必须按有效页数 $n_s$ 向全网均值 $\mu_0$ 收缩：
   $$
   \text{siteFocusScore}(s) = \frac{n_s}{n_s + m} \cdot \text{raw\_focus}(s) + \frac{m}{n_s + m} \cdot \mu_0
   $$
   （经验平滑常数 $m \in [20, 50]$，$\mu_0$ 为全网站点聚焦度中位数。）

---

### 3.3 第三步：站点离散半径（`siteRadius`）与单页相对离题倍数（$z_i$）

1. **站点正常离散半径（`siteRadius`）**：  
   定义单页到站点质心的余弦距离 $d_i = 1 - \cos(\tilde{e}_i, e_{\text{site}}(s)) \in [0, 2]$，用该站所有抽样页的加权均方根距离（RMS）或 80% 分位数刻画该站的“正常主题宽度”：
   $$
   R_s = \sqrt{\frac{\sum_{i \in s} w_i \, d_i^2}{\sum_{i \in s} w_i}} \quad \text{或} \quad R_s = \text{Percentile}_{80}\big(\{d_i\}_{i \in s}\big)
   $$
   *(注：实际数据含少量脏页时，P80 分位数比 RMS 更抗极端噪声。)*

2. **单页相对离题倍数（$z_i$）**：
   $$
   z_i = \frac{d_i}{R_s + \epsilon} \qquad (\epsilon \approx 0.05\text{ 防除零})
   $$
   - **直观数值对照（为何必须用 $z_i$ 而非绝对距离 $d_i$）**：
     | 站点类型 | 聚焦度 `siteFocusScore` | 站点正常半径 $R_s$ | 单页示例 | 单页绝对距离 $d_i$ | 相对偏离倍数 $z_i$ | 判定结果 |
     | --- | --- | --- | --- | --- | --- | --- |
     | 垂直政务站（`bjcc.gov.cn`） | 高（如 `0.85`） | 很小（`0.15`） | 党建工作通知（本行） | `0.12` | `0.60` | 正常放行 |
     | 垂直政务站（`bjcc.gov.cn`） | 高（如 `0.85`） | 很小（`0.15`） | **枸杞泡茶护肝（跨界）** | `0.75` | **`3.75`** | **强离群拦截！** |
     | 综合新闻门户（新华/腾讯） | 低（如 `0.35`） | 很大（`0.55`） | 某条体育/财经新闻 | `0.52` | `0.87` | 正常放行（不误伤） |

---

### 3.4 第四步：进阶补丁 —— 带权多主题簇 $\{(C_k, \pi_k)\}$ 解决综合大站“单质心塌缩”

单一质心 $e_{\text{site}}$ 对垂直站极准，但对**双主业/多主业大站**（例如同时深耕“财经”与“汽车”的媒体，或综合新闻门户）存在几何缺陷：单个平均质心会落在财经和汽车之间的空白地带（“四不像”）。

**工程标准补丁（轻量自适应球面 K-Means）**：
- 对页面数充足（如 $n_s \ge 100$）且聚焦度偏低（如 `siteFocusScore < 0.70`）的站点，在抽样向量上跑极轻量球面 K-Means（$K \in \{2, 3, 4, 5\}$，按轮廓系数或簇内半径下降率自动选 $K$）；
- 记录每个簇的**质心 $C_k$、真实页面占比 $\pi_k$**（$\sum_k \pi_k = 1$），并**自动裁剪占比极低（如 $\pi_k < 5\%$）的边缘噪声小簇**（正好剪掉党建站里占 2%~3% 的“生活指南”边缘栏目！）；
- 单页到站点的多簇离题度取“到所有有效主簇的最小加权距离”，在线 Query 匹配则直接算带权最大匹配：
  $$
  \text{TopicalMatch}(q, s) = \max_{k \in 1..K} \Big(\pi_k^{\alpha} \cdot \cos(e_q,\ C_k^{\text{raw}})\Big), \qquad \alpha \in [0.3,\ 0.5]
  $$
  - **效果示例**：协和医院医疗簇占比 $\pi=0.95$（$0.95^{0.4} \approx 0.98$），综合门户医疗簇占比 $\pi=0.06$（$0.06^{0.4} \approx 0.32$）——即便语义相似度同为 `0.85`，专业度分差也会被稳稳拉开 **3 倍**。

---

## 四、十亿级网页库下的分布式工程架构（快慢双轨流水线）

在十亿~百亿页面、千万~亿级 `siteChunk` 的规模下，**不可能每新抓取一页就重算一次整站质心**。Google 风格的大规模工程核心在于**快慢双轨解耦 + Map 端防倾斜 + 向量压缩与版本隔离**：

```mermaid
flowchart LR
    subgraph SLOW["慢轨：周期全量离线作业（Spark / MR · T+7 或 T+30）"]
        direction TB
        S1["全量入库页面表<br/>(doc_id, url, host, pc, len, chunks_vec, mdc)"]
        S2["Map 端清洗 & 防倾斜抽样<br/>过滤列表/翻页/短页 + 两阶段加盐水塘抽样 ≤5k/chunk"]
        S3["头部加权 + 减全局均值中心化<br/>e_raw = norm(0.5c0+0.3c1+0.2c2)<br/>ẽ = norm(e_raw - μ_global)"]
        S4["按 siteChunk 聚合计算<br/>site_vec / focus / radius / KMeans {(C_k, π_k)} / Top-3 mdc"]
        S1 --> S2 --> S3 --> S4
    end

    KV[("统一站点主题画像 KV 表<br/>千万级 key · 压缩后 ~GB 级<br/>含 embed_version_id")]
    S4 -->|"定期原子覆盖/双版本切换"| KV

    subgraph FAST["快轨：每日增量建库 / 准实时静态打分流水线"]
        direction TB
        F1["新抓取 / 更新网页"]
        F2["映射 siteChunk<br/>(小目录触发 fallbackPatternKey)"]
        F3["Broadcast Join / KV Lookup<br/>取站点质心 + focus + radius"]
        F4["微秒级点积算单页 d_i, z_i<br/>写入页面正排特征表 (PerDocData)"]
        F1 --> F2 --> F3 --> F4
    end

    KV -->|"常驻内存 / Broadcast Join"| F3
```

### 4.1 大规模扫库的 4 个核心工程防雷设计

1. **彻底根治 Spark Shuffle 数据倾斜（防超大站 OOM）**
   - 千万级页面大站（如百度知道、腾讯网、知乎）若直接 `GROUP BY host`，单个 Reducer 会瞬间 OOM 或长尾卡死数小时。
   - **工业解法**：在 Map 阶段先按 `hash(url) % 100` 给热点 `host` 加盐（`Salting`），每个局部桶内先做**水塘抽样（Reservoir Sampling）**保留最多 $50$ 篇干净正文页（100 桶合并后总计 $\le 5,000$ 篇），再二次 `GROUP BY host` 做向量聚合与 K-Means。内存与耗时完全线性可控。
2. **存储体量精确估算（为什么 KV 表极轻）**
   - 设全网有效 `siteChunk` 为 **1,000 万个**，单条 256 维向量经 `int8` 标量量化仅占 **256 字节**（PQ 压缩可压至 64–128 字节）；
   - 单质心 + 3 个平均多簇中心 + 标量元数据 ≈ **1.2 KB / chunk**；
   - 1,000 万 × 1.2 KB ≈ **12 GB**（全量百万核心站仅 ~1.2 GB），在 Spark 集群或在线 Redis/RocksDB 中极易常驻内存。
3. **版本隔离（`versionId`）与平滑灰度**
   - 一旦底层 Embedding 模型升级，新旧向量不在同一几何空间，直接算点积结果完全错乱；
   - 因此每条 `pageEmbedding` 和 `site_topic_profile` 都强制携带 `versionId`；升级模型时先离线双跑产出 `versionId = v2` 的全量 KV 表，确认大盘监控无异常后，建库快轨与在线精排同步原子切换至 `v2`。
4. **全量质检门禁（每次慢轨扫库必跑）**
   - 覆盖率监控（有 `site_topic_profile` 的页面/PV 占比）；
   - `siteFocusScore` 与 `siteRadius` 的 P10 / P50 / P90 分位数漂移监控；
   - 高权威垂直站中 $z_i > 3$ 离群页的占比监控（防上游向量分布突变导致误杀大盘）。

---

## 五、下游四大消费出口与策略协同

Google 路线算出的几何指标**绝不是直接当成独立加分项**，而是在 4 个下游环节按不同逻辑消费：

1. **出口 1：静态质量与权威先验（对应我们的 NPV 层）**
   - **定位**：作为叠加在站点基础权威（`NSR` / `sr`）上的**调节门控**（例如在 $\text{GA}^2\text{M}$ 白盒公式里构造 `sr × siteFocusScore × z_i` 交互项）。
   - **四象限铁律**：
     - 高权威 × 高聚焦：本行页拿满权，跨界页（高 $z_i$）强抑权并剥离官方白名单特权；
     - 高权威 × 低聚焦（综合门户）：不因离题误伤；
     - 低权威 × 高聚焦（不知名垂直小站）：**绝不直接加高分**（严防垂直贷款/钓鱼/AI 内容农场），仅在单页高质量且非推广时给小幅封顶突围；
     - 低权威 × 低聚焦（泛主题采集站）：直接作为负向垃圾风险特征降权。
2. **出口 2：异常/寄生板块自动巡检（Site Reputation Abuse 治理）**
   - 定期拿每个 `secondarySiteChunk` 的子质心与主站 `siteEmbedding` 算余弦距离：一旦某高权威站点下出现主题严重漂移且带商业/推广特征的子目录（目录出租、外包软文、黑帽挂马），自动标为独立低权块隔离。
3. **出口 3：在线召回与精排（Query-Dependent）**
   - 使用未中心化的原始多簇质心 $C_k^{\text{raw}}$ 计算 `max_k(π_k^α · cos(e_q, C_k^raw))`；
   - 对医疗、金融、法律、政务等 **YMYL 高风险查询**，叠加“机构/站点主体资质 × 主题”硬约束（解决“党建站自建健康专栏”这种实然与应然冲突）。
4. **出口 4：AI 搜索 / AI Overviews / RAG 引用选源**
   - 在检索出高语义相关片段后，联合“来源权威 × 站点主题对口度 × 片段信息增益”重排，把零权威高仿 AI 站群挡在引用角标之外，压低问答幻觉率。

---

## 六、对照我们现有资产：逐环节落地映射表

凭借我们库里**已同时具备【300 字多 Chunk 正文向量】与【页面 `mdc` 关键词】双底座**，对照 Google 完整链路，我们实际需要补建的工程量极小：

| Google 链路环节 | Google 原生做法 | 我们现有资产复用情况 | 实际待补动作 |
| --- | --- | --- | --- |
| **1. 站点切块 (`siteChunk`)** | `host`/账号 + `secondarySiteChunk` + `fallbackPatternKey` | 已有 `host` 与 URL 路径、`pc` 页面类型位 | 整理高频异质目录（如 `/zfcg/`、`/zbgg/`、自媒体子域）切块与小目录回退规则 |
| **2. 页面编码 (`pageEmbedding`)** | 轻量正文编码器全库 GPU 推理 + 压缩 | **100% 现成复用 300 字多 Chunk 正文向量（零新增 GPU！）** | 仅需纯 CPU 做头部位置加权 `0.5c0+0.3c1+0.2c2` + 减全网均值 $\mu_{\text{global}}$ 中心化 |
| **3. 慢轨聚合 (`siteFocus/Radius`)** | 周期 Spark/MR 算质心、聚焦度、半径 | 已有 10 万站 1.0 抽样经验 + `mdc` 标签 | 弃用 DBSCAN，改写为加盐水塘抽样 + 球面聚焦度 + P80 半径 + 自适应 K-Means + `mdc` 高 IDF 簇标签 |
| **4. 快轨消费（建库 / 在线）** | 查 KV 表微秒点积写入 `PerDocData` | **Chunk 向量与在线 `query_vec` 天然同空间** | 建库侧加 Broadcast Join 算 $d_i, z_i$ 入 NPV；KV 表同步保留 $C_k^{\text{raw}}$ 供精排直接复用 |
| **5. 高危治理（YMYL / 软文）** | YMYL 资质 + `contentEffort` + 声誉滥用政策 | 已有 `mdc` 关键词、站点资质表（`ow`/`adc`） | 用 `mdc` 匹配 YMYL 词表限制跨界白名单特权；同领域软文另由正文/账号软文特征协同解决 |

---

## 七、主要参考来源

1. Google Search Central, *Understanding news topic authority*, 2023-05-23 (`developers.google.com/search/blog/2023/05/understanding-news-topic-authority`).【官方】
2. Google Search Central, *Updating our site reputation abuse policy*, 2024-11-19 (`developers.google.com/search/blog/2024/11/site-reputation-abuse`).【官方】
3. Google Search Quality Rater Guidelines (QRG), E-E-A-T & YMYL Sections.【官方】
4. *U.S. v. Google LLC* (DOJ Search Antitrust Trial Exhibits, `Q*` & `Navboost` disclosures, 2023–2024).【庭审】
5. Google Content Warehouse API 公开镜像 (`hexdocs.pm/google_api_content_warehouse/0.4.0/`):
   - `GoogleApi.ContentWarehouse.V1.Model.QualityAuthorityTopicEmbeddingsVersionedItem`【泄露文档】
   - `GoogleApi.ContentWarehouse.V1.Model.QualityNsrNsrData`【泄露文档】
   - `GoogleApi.ContentWarehouse.V1.Model.QualityNsrPQData`【泄露文档】

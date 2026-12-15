# 30GB 种子/Case 站点样本 Spark Scala 计算实施方案（内网 Codeagent 执行书）

> **目标**：基于 HDFS 上已抽取的约 **30 GB** JSON 网页样本（100+ 站点，含综合大站、重点 Case 站与小站），使用 **Spark Scala** 完成清洗、单页向量合成（`page_embedding`）、去各向异性中心化、站点画像聚合（`site_embedding` / `site_focus_score` / `site_radius`）、单页相对离题倍数（`off_topic_z`）计算，并产出可直接供人工与管理层审阅的 3 张巡检报表。  
> **为什么选 Spark Scala**：30 GB JSON 含长正文 `ctt` 与多段浮点向量，单机内存/IO 吃力；Spark Scala 原生读取 HDFS 并行解析、使用原生 `Array[Float]` / `Array[Double]` 避免装箱与跨语言序列化开销，常规集群配置下 **2～5 分钟**即可跑完全部计算与报表导出。

---

## 一、Step 0：动手写主逻辑前的 3 分钟 Schema 探测（必须先执行）

内网 Codeagent 在编写主作业前，需先读取 `<HDFS_INPUT_PATH>` 的前 100 条 JSON 记录，核实以下 5 项事实并将真实字段名固化到配置参数中（不要靠猜）：

1. **字段名确认**：
   - `url`、`site`、`title`、`ctt`（正文）、以及前 5 个 Chunk 向量字段的精确名称。
   - 检查是否额外包含 `pc`（页面类型位图）、`author_id`、`mdc`、`sr`、`adc`、`npv` 等字段；**若存在则自动透传到输出报表，若不存在则跳过不报错**。
2. **向量存储格式确认**：
   - 是嵌套数值数组 `Array[Array[Float]]` / `Array[Array[Double]]`，还是结构体数组（如 `chunks: [{text, vec}]`），或是 JSON/逗号分隔字符串？
   - 确认所有有效 Chunk 的维度 $D$ 是否全局一致，以及单个 Chunk 向量是否已经做过 L2 归一化（抽 100 条算模长 $\|c\|_2$）。
3. **`site` 粒度确认**：
   - 确认 `site` 字段是否已做标准化小写，是否包含协议头或端口，以及子域名是否独立（如 `caifuhao.eastmoney.com` 与 `www.eastmoney.com` 是否已分开）。
4. **单站体量分布摸底**：
   - 统计这 100+ 站点各自的原始文档数（Min / Median / P90 / Max），重点确认是否存在单个百万页级超大站（防止后续聚合 OOM）。

---

## 二、核心工程原则（防 OOM、防倾斜、防样本偏差）

Codeagent 实现时必须严格遵守以下 4 条工程约束：

1. **立刻剥离 `ctt` 正文原文**：30 GB 体积中绝大部分是 `ctt` 长文本。读取 JSON 后第一时间算出整数字段 `ctt_len` 并**立刻丢弃 `ctt` 列**，后续全链路不携带正文字符串，内存与中间落盘体积可骤降 70% 以上。
2. **禁止 `groupByKey` 攒全站向量列表**：聚合站点均值向量时，必须使用 RDD `aggregateByKey` 配合**原地累加的 `(Array[Double], Long)` 可变缓冲**（利用 Map 端 Combiner 局部预聚合），禁止把某大站几十万条向量拉到同一个 Executor 内存里。
3. **100+ 站用 Broadcast Join 彻底消灭大表 Shuffle**：站点画像表只有 100+ 行（不到 1 MB），必须 `collectAsMap` 后走 `sparkContext.broadcast` 回算全量单页离题度，严禁对 30 GB 网页表做普通 Shuffle Join。
4. **同时输出「未中心化（raw）」与「中心化后（centered）」双轨结果**：由于当前 100+ 站是精选样本（若某类站点如政务站占比较高，样本内背景均值可能略偏），作业内**一次跑完同步输出 raw 与 centered 两套指标**，方便直接对照判断中心化收益。

---

## 三、Spark Scala 六阶段详细计算逻辑

### Stage 1：数据清洗与 `page_embedding` 合成（纯 Map，零 Shuffle）

1. **基础清洗与过滤**：
   - `site`：去首尾空格、转小写、去除可能存在的 `http://` / `https://` 与尾部 `/`，为空则丢弃。
   - `ctt_len`：计算正文有效字符数（去空白），过滤 `ctt_len < 150` 的空页/极短导航页。
   - **明显首页/非正文过滤**：
     - 过滤 URL 路径为 `/`、空路径、`/index.html`、`/index.htm`、`/index.shtml`、`/default.aspx` 等站点首页；
     - 若输入数据存在 `pc` 页面类型位图，过滤已确认的非正文噪音位（列表页、图集/视频列表、下载页等）。
   - **向量有效性校验**：解析该页 Chunk 向量列表，仅保留长度等于全局维度 $D$、无 `NaN` / `Infinity`、且 L2 模长 `> 1e-6` 的有效 Chunk；若有效 Chunk 数为 0，则丢弃该页。

2. **合成单页原始向量 `page_vec_raw`（`Array[Float]`）**：
   - 取每页前 $K = \min(\text{validChunks.length}, 5)$ 个有效 Chunk；
   - 对每个 Chunk 先做 L2 归一化（避免不同长度 Chunk 幅值不一致）：
     $$\tilde{c}_j = \frac{c_j}{\|c_j\|_2}$$
   - 使用头部位置衰减权重 `val posWeights = Array(1.0, 0.7, 0.5, 0.35, 0.25)` 做 `Double` 精度加权累加：
     $$u_i = \sum_{j=0}^{K-1} w_j \cdot \tilde{c}_j$$
   - 对 $u_i$ 再做一次 L2 归一化并转为 `Array[Float]`，得到 `page_vec_raw`（若 $\|u_i\|_2 \le 10^{-6}$ 则丢弃）。

3. **审计计数与缓存**：
   - 使用 Spark Accumulator 统计并打印漏斗：原始总行数、正文过短剔除数、首页/噪音页剔除数、无效向量剔除数、最终有效总页数、有效站点数。
   - 将瘦身后的干净 Dataset（仅含 `url, site, title, ctt_len, valid_chunk_cnt, page_vec_raw` 及可选透传标量字段）写入临时 Parquet 或 `persist(StorageLevel.MEMORY_AND_DISK_SER)` 复用。

---

### Stage 2：防倾斜单站封顶采样 & 全网背景均值 $\mu_{\text{global}}$ 标定

1. **零 Shuffle 确定性单站封顶采样（用于站点聚合与 $\mu_{\text{global}}$）**：
   - 统计每站有效页数 `siteCounts: Map[String, Long]`，广播到 Executor。
   - 设定单站聚合封顶上限 `MAX_PAGES_PER_SITE = 3000`：
     - 若某站 `site_n <= 3000`：全量参与聚合；
     - 若某站 `site_n > 3000`：对每条记录用 `url` 的确定性哈希值计算 `u = (abs(murmur3_32(url)) % 1000000) / 1000000.0`，仅保留 `u < 3000.0 / site_n` 的页面（**纯 Map 完成，零 Shuffle、零倾斜、100% 可复现**）。
   - 记该封顶采样集为 `sampledDF`（全量保留 `cleanDF` 供 Stage 4 回算所有页面）。

2. **计算站点级等权背景均值 `mu_global`（防超大站绑架）**：
   - 在 `sampledDF` 上按 `site` 使用 `aggregateByKey`（原地累加 `Array[Double]` 和计数 `Long`）计算每个站的原始平均向量 `site_raw_mean`。
   - 将这 100+ 个站的 `(site, n_sampled, site_raw_mean)` 收集到 Driver（体积 < 1 MB）：
     - 仅取有效页数 `site_n >= 20` 的站点（过滤极小站波动）；
     - 先对每个合格站的 `site_raw_mean` 除以该站 `n_sampled` 得到站内均值向量，再对所有合格站做**等权宏平均（Macro-Average）**，得到 `mu_global: Array[Double]`。
   - 将 `mu_global` 广播到所有 Executor（`bcMuGlobal`）。

3. **各向异性诊断自检（写入汇总报告）**：
   - 随机抽取 1,000 条来自不同站点的页面（或每站抽 5~10 条拼到 Driver），随机配对 500 对**跨站网页对**；
   - 分别计算中心化前（`page_vec_raw`）与中心化后（`page_vec_centered`）的跨站余弦相似度分位数：`P10 / P25 / Median / P75 / P90`；
   - 理想状态：中心化后跨站余弦中位数落在 **`0.00 ± 0.05`** 区间。

---

### Stage 3：中心化 & 计算双轨 `site_embedding` 与站点几何特征

对 `raw`（使用 `page_vec_raw`）和 `centered`（使用 `page_vec_centered`）**完全一致地各算一套站点指标**：

1. **单页中心化变换（纯 Map）**：
   $$\hat{v}_i = \frac{v_{\text{raw},i} - \mu_{\text{global}}}{\|v_{\text{raw},i} - \mu_{\text{global}}\|_2}$$
   （若分母 `< 1e-6`，则回退为 `v_raw` 并记入异常计数）。

2. **站点中心与聚焦度（在 `sampledDF` 上用 `aggregateByKey` 计算）**：
   - 站内未归一化平均向量：$m_s = \frac{1}{N_s} \sum_{i \in s} v_i$（其中 $N_s$ 为该站参与聚合的采样页数）。
   - **站点中心向量 `site_embedding`**：
     $$e_s = \frac{m_s}{\|m_s\|_2}$$
   - **原始站点聚焦度 `site_focus_raw`**：
     $$f_{\text{raw}}(s) = \|m_s\|_2 \in [0, 1]$$
   - **小站贝叶斯平滑聚焦度 `site_focus_smooth`（在 Driver 计算）**：
     - 取所有有效页数 `site_n >= 20` 站点的 $f_{\text{raw}}$ 中位数作为全网先验 $\bar{f}$；
     - 设定平滑强度 $m = 10.0$（同时在报告里输出 $m = 0$ 即不平滑的对比值）：
       $$f_{\text{smooth}}(s) = \frac{N_s \cdot f_{\text{raw}}(s) + m \cdot \bar{f}}{N_s + m}$$

3. **站点鲁棒半径 `radius_med` 与鲁棒离散度 `MAD`**：
   - 将 100+ 站的 `e_s`（raw 与 centered 两套）广播到 Executor；
   - 在 `sampledDF` 上纯 Map 计算每页到本站中心的余弦距离：
     $$d_i = 1.0 - \langle v_i, e_s \rangle$$
   - 因为 `sampledDF` 每站最多 3,000 个标量 `Double`（总数据量仅几 MB！），按 `site` 聚合收集每站的 `d_i` 数组并在站内**精确排序**计算（不要用近似分位数，直接精确算）：
     - `radius_med` = 站内 $d_i$ 的精确中位数；
     - `radius_p90` = 站内 $d_i$ 的精确 90 分位；
     - `mad` = $1.4826 \times \text{median}_i(|d_i - \text{radius\_med}|)$。

4. **拼装完整的 `SiteProfile` 广播表**（每站包含：`site`、`total_valid_pages`、`sampled_pages`、raw/centered 两套 `site_embedding`、`site_focus_raw`、`site_focus_smooth`、`radius_med`、`radius_p90`、`mad`）。

---

### Stage 4：全量有效页回算离题倍数 `off_topic_z` 与四象限标签（纯 Map，Broadcast Join）

> **注意**：这一步一定要在**全量干净页 `cleanDF`**（而非封顶采样集 `sampledDF`）上执行，确保哪怕大站里有几十万页，每一个重点 Case 页都能被准确打分、不漏掉！

对 `cleanDF` 中每一页，通过广播的 `SiteProfile` Map 计算：
1. **单页到站心距离**：
   - `dist_raw = 1.0 - dot(page_vec_raw, site_vec_raw)`
   - `dist_centered = 1.0 - dot(page_vec_centered, site_vec_centered)`
2. **单页相对离题倍数 `off_topic_z`**（防极窄站 `MAD → 0` 除零爆炸，下限钳位 `0.05`）：
   $$z_i = \frac{d_i - \text{radius\_med}}{\max(\text{mad},\ 0.05)}$$
   （同时产出 `off_topic_z_raw` 与 `off_topic_z_centered`。）
3. **四象限门控标签 `quadrant_tag`**（基于 `centered` 轨道，阈值做成可配置启动参数）：
   - 默认初始参数：`MIN_PAGES_TH = 15`，`FOCUS_NARROW_TH = 0.55`（后续按实际产出分布微调），`Z_OFFTOPIC_TH = 2.5`，`Z_BROAD_EXTREME_TH = 3.5`：
     - `total_valid_pages < MIN_PAGES_TH` → `SMALL_SITE_FALLBACK`
     - `site_focus_smooth >= FOCUS_NARROW_TH && off_topic_z >= Z_OFFTOPIC_TH` → `NARROW_SITE_OFF_TOPIC`
     - `site_focus_smooth >= FOCUS_NARROW_TH` → `NARROW_SITE_ON_TOPIC`
     - `off_topic_z >= Z_BROAD_EXTREME_TH` → `BROAD_SITE_EXTREME_OUTLIER`
     - 其他 → `BROAD_SITE_PROTECTED`

---

### Stage 5（可选消融）：自媒体/聚合站切块对照

如果这 100+ 站中包含已知自媒体/UGC 聚合站（如 `caifuhao.eastmoney.com`、`www.sohu.com`、`baijiahao.baidu.com`、`mp.weixin.qq.com` 等），且数据里可提取 `author_id` 或有意义的 URL 一级目录（如 `/a/`、`/dy/`、`/developer/`）：
- 额外加跑一个轻量分支：将这类站点的分组键改为 `site + "#" + sub_key`（只保留有效页数 `>= 10` 的子块），复用 Stage 3 逻辑，输出子块聚焦度与未切块整站聚焦度的对照表。

---

### Stage 6：输出产物规范（落盘 HDFS + 3 张巡检报表）

所有输出统一写入 `<HDFS_OUTPUT_DIR>`：

| 序号 | 输出路径 | 格式 | 核心字段与用途 |
| :---: | --- | --- | --- |
| **1** | `site_profile_parquet/` | Parquet | 100+ 站完整画像表（含 `site_vec_raw`、`site_vec_centered` 与全部标量指标，供后续复算/复用） |
| **2** | `site_profile_table.tsv` | 单文件 TSV（`coalesce(1)`） | **巡检表 1（100+ 站聚焦度总榜）**：不含向量列，按 `site_focus_smooth_centered` 降序。列：`site, total_valid_pages, sampled_pages, focus_raw_uncentered, focus_smooth_uncentered, radius_med_uncentered, focus_raw_centered, focus_smooth_centered, radius_med_centered, radius_p90_centered, mad_centered, off_topic_cnt_z25, off_topic_ratio_z25` |
| **3** | `page_scored_parquet/` | Parquet | 全量有效页打分明细：`url, site, title, ctt_len, valid_chunk_cnt, dist_raw, off_topic_z_raw, dist_centered, off_topic_z_centered, site_focus_smooth_centered, quadrant_tag`（加上可选透传的 `sr / adc / npv`）。**默认不把 `page_vec` 写入此表**（通过开关 `savePageVectors=false` 控制），避免额外落盘几十 GB |
| **4** | `case_off_topic_inspection.tsv` | 单文件 TSV | **巡检表 2（单站离题 Top 30 vs 正常对照榜）**：对每个站点分别取 `off_topic_z_centered` 降序 **Top 30** 最离题页面 + 随机抽 **10** 条 `off_topic_z_centered < 1.0` 的正常页（标明 `sample_type = TOP_OFF_TOPIC / NORMAL_CTRL`）。列：`site, site_focus_smooth_centered, sample_type, rank_in_site, url, title, ctt_len, dist_centered, off_topic_z_centered, off_topic_z_raw, quadrant_tag` |
| **5** | `broad_site_protection_check.tsv` | 单文件 TSV | **巡检表 3（综合大站防误伤检查表）**：取 `site_focus_smooth_centered` 最低的 20 个大站（`total_valid_pages >= 200`），汇总每站 `z >= 2.5` 与 `z >= 3.5` 的页面占比，并各附 10 条高 `z` 样例标题，核查是否误伤正常新闻 |
| **6** | `diagnostics_summary.md` | 单文件 Markdown | 自动生成的运行诊断摘要：包含（1）数据清洗漏斗；（2）向量维度与原始归一化检查结果；（3）中心化前后 500 对跨站余弦分位数；（4）`site_focus_smooth` 分位分布与不同阈值（`0.45 / 0.50 / 0.55 / 0.60`）下窄站/宽站划分数量；（5）异常计数（如中心化零向量数） |

---

## 四、Spark 提交与调优参数建议（30 GB JSON 参考基线）

```bash
spark-submit \
  --class <your.package.SiteTopicMvpJob> \
  --master yarn \
  --deploy-mode cluster \
  --num-executors 24 \
  --executor-cores 4 \
  --executor-memory 12g \
  --driver-memory 8g \
  --conf spark.serializer=org.apache.spark.serializer.KryoSerializer \
  --conf spark.sql.shuffle.partitions=200 \
  --conf spark.sql.files.maxPartitionBytes=134217728 \
  --conf spark.memory.fraction=0.6 \
  --conf spark.dynamicAllocation.enabled=false \
  <your-jar-path>.jar \
  --input <HDFS_INPUT_PATH> \
  --output <HDFS_OUTPUT_DIR> \
  --maxPagesPerSite 3000 \
  --minCttLen 150 \
  --minPagesForGlobalMean 20 \
  --smoothPriorM 10.0 \
  --focusNarrowTh 0.55 \
  --zOffTopicTh 2.5 \
  --savePageVectors false
```

### 避坑细节提醒（供 Codeagent 自查）
- **JSON 大字段读取**：不要对整个 30 GB JSON 做全量 `inferSchema` 扫描两遍——可以先取 1,000 行推断 Schema 或直接声明显式 `StructType`，读取速度可快 1 倍。
- **浮点数精度**：单页权重求和、站点向量累加、$\mu_{\text{global}}$ 累加全部用 `Double` 做中间态，避免几千个 `Float` 累加产生精度漂移；存储单页向量时用 `Array[Float]` 省一半内存。
- **无 `NaN` 传播**：任何向量点积、除法、归一化前都必须判空与判 `norm > 1e-6`，杜绝单个坏向量把整个站点的 `site_embedding` 污染成全 `NaN`！
- **确定性复现**：所有抽样统一基于 `murmur3(url)` 或固定 `seed = 42`，保证重跑结果一致。

---

## 五、Codeagent 交付前验收清单（Definition of Done）

作业跑完后，Codeagent 必须先对照以下 7 项完成自检再回传结果：

1. [ ] 30 GB 全量跑通无 OOM、无 Task 重试失败，端到端耗时合理（分钟级）；
2. [ ] `diagnostics_summary.md` 中原始行数、各步过滤行数与最终有效行数逻辑闭环；
3. [ ] `site_profile_table.tsv` 中 **0 个 `NaN` / `Infinity`**，所有站 `site_focus_raw` 与 `site_focus_smooth` 严格落在 `[0, 1]`；
4. [ ] 跨站随机对余弦相似度中位数：已明确给出中心化前 vs 中心化后对比值（观察中心化后是否回落至 `0.00 ± 0.05` 附近）；
5. [ ] 在 `site_profile_table.tsv` 中，垂直政务/专业垂类站聚焦度整体显著高于综合新闻大站与泛 UGC 站；
6. [ ] 在 `case_off_topic_inspection.tsv` 中，重点 Case 站（如党教网跨界养生页等已知案例）全部成功出现并给出 `off_topic_z_centered` 与 `off_topic_z_raw` 排名；
7. [ ] 已将 `site_profile_table.tsv`、`case_off_topic_inspection.tsv`、`broad_site_protection_check.tsv` 与 `diagnostics_summary.md` 4 份小文件导出到本地/指定共享目录，便于人工直接打开审阅。

# 站点主题特征 Spark Scala 精简执行指南（内网 Codeagent 用）

> **适用前提**：输入为 HDFS 上的 JSON 样本（100+ 站点，**每站已封顶 ≤ 1,000 条**，共约 30 GB）。用户会提供一份样例 JSON，Codeagent 先按样例确认真实字段名与向量格式后直接实现。

---

## 一、计算流程（4 步搞定）

### 第 1 步：读数瘦身 + 算 `page_embedding`
- 读取 JSON 后，先算出正文字符数 `ctt_len` 并**立刻丢弃 `ctt` 正文列**（省去 70%+ 内存开销）。
- 过滤无效页：`site` 为空、`ctt_len < 150`、或无有效 Chunk 向量的页面直接丢弃。
- 取每页前 $K \le 5$ 个有效 Chunk 向量（逐个先 L2 归一化），按头部位置权重 **`[1.0, 0.7, 0.5, 0.35, 0.25]`** 加权平均，再做一次 L2 归一化，得到单页原始向量 `v_raw`（`Array[Float]`）。

### 第 2 步：减背景均值中心化（防向量挤在一团）
- 先按 `site` 算出每站的平均向量，再对所有有效页数 `>= 20` 的站点做**站点级等权平均**，得到背景均值 $\mu$ 并广播。
- 每页减均值再 L2 归一化，得到中心化后的单页向量：
  $$\hat{v}_i = \frac{v_{\text{raw},i} - \mu}{\|v_{\text{raw},i} - \mu\|_2}$$
  *(顺手在日志里打印一下：随机抽 500 对跨站页，中心化前 vs 中心化后的余弦相似度中位数，确认中心化后接近 `0` 即可。)*

### 第 3 步：按 `site` 聚合站点特征
按 `site` 分组（每站最多 1,000 条，无需额外抽样）：
1. 站内平均向量（未归一化）：$m_s = \frac{1}{N_s} \sum_{i \in s} \hat{v}_i$
2. **站点中心向量 `site_embedding`**：$e_s = m_s / \|m_s\|_2$
3. **站点聚焦度 `site_focus_score`**：$\|m_s\|_2 \in [0, 1]$（越接近 1 越垂直专一，越接近 0 越综合宽泛；小站可顺手算平滑版 `(N_s * focus + 10 * median_focus) / (N_s + 10)` 防虚高）
4. **站点主题半径 `site_radius`**：算站内每页到站心的余弦距离 $d_i = 1 - \hat{v}_i \cdot e_s$，取中位数 `site_radius = median(d_i)` 及离散度 `mad = 1.4826 * median(|d_i - site_radius|)`。

### 第 4 步：广播回算单页离题度
将 100+ 站的站点表广播，直接算出每页偏离本站主业的程度：
- **单页到站心距离**：`dist = 1.0 - dot(page_embedding, site_embedding)`
- **相对离题倍数**：`off_topic_z = (dist - site_radius) / max(mad, 0.05)`（越大越跑偏，窄站中 `>= 2.5` 通常就是跨界离题页）

---

## 二、只需要输出这两张核心表（极简字段）

### 输出 1：站点画像表（每个 `site` 一行）
- **Parquet**（含向量，供下游用）+ **单文件 TSV**（不含向量，按 `site_focus_score` 降序，直接人工看榜）：

| 字段名 | 类型 | 含义 |
| --- | --- | --- |
| `site` | String | 站点域名 |
| `page_cnt` | Long | 清洗后有效页数 |
| `site_embedding` | `Array[Float]` | 站点中心向量（TSV 巡检表省略此列） |
| `site_focus_score` | Double | 站点聚焦度（`[0, 1]`，越大越专一） |
| `site_radius` | Double | 站点主题半径（站内距离中位数，越大越散） |

### 输出 2：页面离题表（每条有效页一行，顺手导出每站 Top 20 离题页 TSV 给人工看）
- **Parquet**（全量有效页）+ **单文件 TSV**（每站按 `off_topic_z` 降序取 Top 20 最离题页）：

| 字段名 | 类型 | 含义 |
| --- | --- | --- |
| `url` | String | 页面 URL |
| `site` | String | 所属站点 |
| `title` | String | 页面标题 |
| `page_embedding` | `Array[Float]` | 单页中心化向量（TSV 省略；Parquet 如省空间可关闭） |
| `dist` | Double | 该页到本站中心的余弦距离 |
| `off_topic_z` | Double | 相对离题倍数（越大越偏离本站主业） |

---

## 三、开发注意（3 条即可）
1. **读完即丢 `ctt`**：只保留 `ctt_len`，绝不带正文字符串做 Shuffle。
2. **用 `Double` 做向量累加**：防止精度漂移；任何除法/归一化前判空且判模长 `> 1e-6`，保证输出结果 **0 `NaN`**。
3. **Spark 参考配置**：100+ 站 × ≤1,000 页本身数据行数不多（约 10 万行量级），主要耗时在扫 30 GB JSON——建议 `num-executors=16~24`、`executor-cores=4`、`executor-memory=8g~12g`、开启 `KryoSerializer`，几分钟即可跑完。

# 站点主题 MVP 验真用种子站清单（180 站）

> **用途**：对应站点主题 MVP 抽样中的「A 池：定向种子站池」，用于内网直接过滤抽取种子站全量（或上限采样）网页，验证「综合大站防误伤、垂直政务/机构跨界离题揪出、垂直专业权威聚集、自媒体/UGC 切块防外溢」四大核心行为。  
> **数量**：共 **180 个** 标准化小写 `host`（严格去重，无协议头、无路径、无尾部斜杠）。  
> **分组**：A1 综合权威大站（40） + A2 垂直政务与机构（40） + A3 垂直专业权威（60） + A4 自媒体与 UGC 聚合平台（40）。

---

## 使用与入库口径说明

1. **`host` 匹配规则**：表中均为标准小写 `host`。内网表如存在部分站点不带 `www.`（如 `bjcc.gov.cn` 与 `www.bjcc.gov.cn` 并存）或存在同站移动端域（如 `m.`），抽样时建议优先按精确 `host` 匹配；若某 `host` 命中页数极少（如 `< 30` 页），再视情况补充去掉 `www.` 的裸域或用同子组其他已收录站点等量替换。
2. **两类现网已知标杆 Case 已内置**：
   - `www.bjcc.gov.cn`（A2 组）：北京党员教育网，已知现网高分跨界转载养生页案例（线上 991 分）；同时在 A2 组放入 `www.12371.cn`（共产党员网）作为同领域对照，在 A3-1 组放入 `www.familydoctor.com.cn`（家庭医生在线，原转载来源站）作为医疗垂类对照。
   - `caifuhao.eastmoney.com`（A4 组）：东方财富·财富号，已知现网软文外溢案例（线上 707 分）；同时在 A3-2 组放入 `www.eastmoney.com`（主站）、在 A4 组放入 `guba.eastmoney.com`（股吧），形成同主域三子域切块对照。
3. **同主域对照设计**：除东方财富外，还刻意成对放入了 `news.163.com` vs `www.163.com` / `dy.163.com`、`news.sina.com.cn` vs `k.sina.com.cn` / `blog.sina.com.cn`、`www.autohome.com.cn` vs `club.autohome.com.cn`，专门用于验真 `siteChunk` 按子域/目录/作者切块前后的指标变化。

---

## 一、A1 · 综合权威大站防误伤组（`seed_general`，40 个）

> **验真目标**：高权威综合站内容天然横跨时政、经济、社会、体育、文化、科技等多个领域。期望算出的 `siteFocusScore` 偏低、`siteRadius` 偏大，稳稳落入「综合大站保护区」，**绝不因“不聚焦”或“半径大”被误判离题或惩罚**。

| 序号 | host | 站点名称 | 细分类型 | 预期聚焦度 | 重点验真用途 |
| --- | --- | --- | --- | --- | --- |
| 1 | `www.xinhuanet.com` | 新华网 | 央媒综合 | 低（宽泛） | 头部央媒防误伤基线 |
| 2 | `www.news.cn` | 新华网（新主域） | 央媒综合 | 低（宽泛） | 新华网新域防误伤对照 |
| 3 | `www.people.com.cn` | 人民网 | 央媒综合 | 低（宽泛） | 头部央媒多频道防误伤 |
| 4 | `news.cctv.com` | 央视网新闻 | 央媒综合 | 低（宽泛） | 央媒新闻子域防误伤 |
| 5 | `www.cctv.com` | 央视网 | 央媒综合 | 低（宽泛） | 综合广电门户防误伤 |
| 6 | `www.gmw.cn` | 光明网 | 央媒综合 | 低（宽泛） | 科教文卫综合央媒防误伤 |
| 7 | `www.chinanews.com.cn` | 中国新闻网 | 央媒综合 | 低（宽泛） | 全品类快讯综合媒体防误伤 |
| 8 | `www.chinadaily.com.cn` | 中国日报网 | 央媒综合 | 低（宽泛） | 双语综合央媒防误伤 |
| 9 | `www.ce.cn` | 中国经济网 | 央媒财经综合 | 中低 | 偏财经的综合央媒边界观察 |
| 10 | `www.cnr.cn` | 央广网 | 央媒综合 | 低（宽泛） | 央媒综合防误伤 |
| 11 | `www.youth.cn` | 中国青年网 | 央媒综合 | 低（宽泛） | 综合青年媒体防误伤 |
| 12 | `www.cyol.com` | 中青在线 | 央媒综合 | 低（宽泛） | 综合新闻站防误伤 |
| 13 | `www.huanqiu.com` | 环球网 | 综合新闻 | 低（宽泛） | 国际与综合资讯防误伤 |
| 14 | `www.cankaoxiaoxi.com` | 参考消息 | 综合新闻 | 中低 | 国际时政/科技综合站观察 |
| 15 | `www.thepaper.cn` | 澎湃新闻 | 市场化深度综合 | 低（宽泛） | 高质量综合深度媒体防误伤 |
| 16 | `www.caixin.com` | 财新网 | 深度财经综合 | 中低 | 财经主导+时政社会深度媒体边界 |
| 17 | `www.jiemian.com` | 界面新闻 | 商业综合 | 中低 | 商业+泛资讯综合媒体防误伤 |
| 18 | `www.infzm.com` | 南方周末 | 深度综合媒体 | 低（宽泛） | 深度特稿类综合媒体防误伤 |
| 19 | `www.southcn.com` | 南方网 | 地方重点综合 | 低（宽泛） | 省级重点新闻门户防误伤 |
| 20 | `www.bjnews.com.cn` | 新京报 | 都市综合媒体 | 低（宽泛） | 全品类都市权威媒体防误伤 |
| 21 | `www.guancha.cn` | 观察者网 | 时政财经综合 | 中低 | 时政评论综合站分布观察 |
| 22 | `www.lifeweek.com.cn` | 三联生活周刊 | 文化生活综合 | 低（宽泛） | 人文/生活/社会深度长文防误伤 |
| 23 | `www.inewsweek.cn` | 中国新闻周刊 | 时政社会综合 | 低（宽泛） | 周刊类综合媒体防误伤 |
| 24 | `www.stdaily.com` | 中国科技网 | 科技日报综合 | 中 | 偏科技综合央媒与纯垂类对比 |
| 25 | `www.bjd.com.cn` | 京报网 | 地方重点综合 | 低（宽泛） | 北京日报集团综合门户防误伤 |
| 26 | `www.jfdaily.com` | 上观新闻 | 地方重点综合 | 低（宽泛） | 上海解放日报综合门户防误伤 |
| 27 | `www.ycwb.com` | 金羊网 | 地方重点综合 | 低（宽泛） | 广东羊城晚报综合门户防误伤 |
| 28 | `www.rednet.cn` | 红网 | 地方重点综合 | 低（宽泛） | 湖南综合新闻门户防误伤 |
| 29 | `www.dzwww.com` | 大众网 | 地方重点综合 | 低（宽泛） | 山东综合新闻门户防误伤 |
| 30 | `www.zjol.com.cn` | 浙江在线 | 地方重点综合 | 低（宽泛） | 浙江综合新闻门户防误伤 |
| 31 | `www.jschina.com.cn` | 中国江苏网 | 地方重点综合 | 低（宽泛） | 江苏综合新闻门户防误伤 |
| 32 | `www.scol.com.cn` | 四川在线 | 地方重点综合 | 低（宽泛） | 四川综合新闻门户防误伤 |
| 33 | `news.sina.com.cn` | 新浪新闻 | 商业门户新闻 | 低（宽泛） | 商业新闻子域防误伤（与 A4 新浪看点对照） |
| 34 | `news.qq.com` | 腾讯新闻 | 商业门户新闻 | 低（宽泛） | 商业新闻门户防误伤 |
| 35 | `news.163.com` | 网易新闻 | 商业门户新闻 | 低（宽泛） | 网易新闻子域防误伤（与 A4 网易号对照） |
| 36 | `news.ifeng.com` | 凤凰网资讯 | 商业门户新闻 | 低（宽泛） | 综合资讯子域防误伤 |
| 37 | `www.ifeng.com` | 凤凰网 | 商业综合门户 | 低（宽泛） | 商业综合门户防误伤 |
| 38 | `baike.baidu.com` | 百度百科 | 综合百科 | 极低（全覆盖） | 百科全品类零聚焦度极端基准 |
| 39 | `zh.wikipedia.org` | 中文维基百科 | 综合百科 | 极低（全覆盖） | 高权威全品类百科防误伤基准 |
| 40 | `www.baike.com` | 抖音百科 | 综合百科 | 极低（全覆盖） | 百科类站点聚焦度一致性对照 |

---

## 二、A2 · 垂直政务与机构权威组（`seed_gov`，40 个）

> **验真目标**：检验国家部委、司法、统计、地方政府及垂直政务站的聚焦度与半径表现；重点验证**「政务站本业政策公告聚集在主重心内，而夹杂转载的养生生活帖、跨行业资讯或边缘栏目页在离题倍数 Top 榜中能否被精准揪出」**。

| 序号 | host | 站点名称 | 细分类型 | 预期聚焦度 | 重点验真用途 |
| --- | --- | --- | --- | --- | --- |
| 1 | `www.gov.cn` | 中国政府网 | 综合政务门户 | 中 | 国家级综合政务站（对比垂直部委聚焦度） |
| 2 | `www.npc.gov.cn` | 中国人大网 | 立法机构 | 中高 | 立法与人大新闻垂直聚焦验证 |
| 3 | `www.cppcc.gov.cn` | 中国政协网 | 机构门户 | 中高 | 政协机构主题聚焦验证 |
| 4 | `www.court.gov.cn` | 最高人民法院 | 司法机构 | 高 | 司法解释/判例/法院公告高聚焦验证 |
| 5 | `www.spp.gov.cn` | 最高人民检察院 | 司法机构 | 高 | 检察业务垂直聚焦验证 |
| 6 | `www.ndrc.gov.cn` | 国家发展改革委 | 国家部委 | 中高 | 宏观经济/产业政策聚焦与非主业检测 |
| 7 | `www.moe.gov.cn` | 教育部 | 国家部委 | 高 | 教育政策/招生考试高聚焦验证 |
| 8 | `www.most.gov.cn` | 科学技术部 | 国家部委 | 高 | 科研项目/科技政策垂直聚焦验证 |
| 9 | `www.miit.gov.cn` | 工业和信息化部 | 国家部委 | 高 | 工信/通信/制造业垂直聚焦验证 |
| 10 | `www.mps.gov.cn` | 公安部 | 国家部委 | 高 | 公安交管/治安普法垂直聚焦验证 |
| 11 | `www.mca.gov.cn` | 民政部 | 国家部委 | 高 | 民政/社会组织/区划垂直聚焦验证 |
| 12 | `www.moj.gov.cn` | 司法部 | 国家部委 | 高 | 司法行政/法考/普法高聚焦验证 |
| 13 | `www.mof.gov.cn` | 财政部 | 国家部委 | 高 | 财税预算/会计准则高聚焦验证 |
| 14 | `www.mohrss.gov.cn` | 人力资源和社会保障部 | 国家部委 | 高 | 社保/就业/职称高聚焦验证 |
| 15 | `www.mnr.gov.cn` | 自然资源部 | 国家部委 | 高 | 国土测绘/矿产海洋垂直聚焦验证 |
| 16 | `www.mee.gov.cn` | 生态环境部 | 国家部委 | 高 | 环保标准/环评督察高聚焦验证 |
| 17 | `www.mohurd.gov.cn` | 住房和城乡建设部 | 国家部委 | 高 | 住建标准/房地产监管高聚焦验证 |
| 18 | `www.mot.gov.cn` | 交通运输部 | 国家部委 | 高 | 交通公路/航运物流高聚焦验证 |
| 19 | `www.mwr.gov.cn` | 水利部 | 国家部委 | 高 | 水利防汛/水资源高聚焦验证 |
| 20 | `www.moa.gov.cn` | 农业农村部 | 国家部委 | 高 | 三农政策/农技动植物疫病聚焦验证 |
| 21 | `www.mofcom.gov.cn` | 商务部 | 国家部委 | 高 | 外贸/消费/商贸监管聚焦验证 |
| 22 | `www.mct.gov.cn` | 文化和旅游部 | 国家部委 | 高 | 文旅/非遗/演出监管聚焦验证 |
| 23 | `www.mem.gov.cn` | 应急管理部 | 国家部委 | 高 | 安全生产/防灾减灾高聚焦验证 |
| 24 | `www.samr.gov.cn` | 国家市场监督管理总局 | 监管总局 | 高 | 市场监管/食安/反垄断高聚焦验证 |
| 25 | `www.stats.gov.cn` | 国家统计局 | 统计机构 | 极高 | 宏观统计公报/数据发布极高聚焦基准 |
| 26 | `www.chinatax.gov.cn` | 国家税务总局 | 税务机构 | 极高 | 税法/纳税申报极高聚焦基准 |
| 27 | `www.customs.gov.cn` | 海关总署 | 海关机构 | 极高 | 进出口监管/关税政策极高聚焦基准 |
| 28 | `www.cma.gov.cn` | 中国气象局 | 气象机构 | 极高 | 气象预报/灾害预警极高聚焦基准 |
| 29 | `www.cnipa.gov.cn` | 国家知识产权局 | 知识产权机构 | 极高 | 专利/商标审查极高聚焦基准 |
| 30 | `www.cac.gov.cn` | 中央网信办 | 网信监管机构 | 高 | 网络安全/数据合规高聚焦验证 |
| 31 | `www.beijing.gov.cn` | 北京市人民政府 | 省级政务门户 | 中 | 观察综合政务门户中政策页 vs 民生转载页差异 |
| 32 | `www.shanghai.gov.cn` | 上海市人民政府 | 省级政务门户 | 中 | 观察地方政府门户多栏目分布与边界 |
| 33 | `www.gd.gov.cn` | 广东省人民政府 | 省级政务门户 | 中 | 地方政府门户政策 vs 资讯离题分布 |
| 34 | `www.zj.gov.cn` | 浙江省人民政府 | 省级政务门户 | 中 | 地方政府门户跨栏目聚焦度对照 |
| 35 | `www.jiangsu.gov.cn` | 江苏省人民政府 | 省级政务门户 | 中 | 地方政府门户跨栏目聚焦度对照 |
| 36 | `www.sc.gov.cn` | 四川省人民政府 | 省级政务门户 | 中 | 地方政府门户跨栏目聚焦度对照 |
| 37 | `www.sz.gov.cn` | 深圳市人民政府 | 重点市政务门户 | 中 | 重点城市政务与招投标/公告分布观察 |
| 38 | `www.hangzhou.gov.cn` | 杭州市人民政府 | 重点市政务门户 | 中 | 重点城市政务与民生栏目分布观察 |
| 39 | `www.bjcc.gov.cn` | **北京党员教育网** | **垂直党建政务** | **高（含离题噪声）** | **核心现网 Case：验证党建主业聚集，且「生活指南/健康养生」转载页在离题 Top 榜被精准抓出** |
| 40 | `www.12371.cn` | 共产党员网 | 垂直党建政务 | 高 | 与 `www.bjcc.gov.cn` 同主题对比纯党建站点重心 |

---

## 三、A3 · 垂直专业权威组（`seed_vertical`，60 个）

> **验真目标**：覆盖医疗（YMYL）、金融披露（YMYL）、学术/标准/法律/文档、以及科技/汽车/消费评测四大垂直专业领域。期望绝大部分站点呈现**高 `siteFocusScore`、小 `siteRadius`**，且专业重心向量的语义与该站真实行业高度一致；其中若某垂直站发了非本行推广页或杂项水文，应显著暴露为高离题倍数。

### A3-1 医疗健康、三甲医院与医学专业（15 个）

| 序号 | host | 站点名称 | 细分类型 | 预期聚焦度 | 重点验真用途 |
| --- | --- | --- | --- | --- | --- |
| 1 | `www.nhc.gov.cn` | 国家卫生健康委员会 | 医疗监管机构 | 极高 | YMYL 医疗政策/诊疗规范最高权威基准 |
| 2 | `www.chinacdc.cn` | 中国疾病预防控制中心 | 疾控专业机构 | 极高 | 传染病/疫苗/公卫科普极高聚焦基准 |
| 3 | `www.nmpa.gov.cn` | 国家药品监督管理局 | 药监权威机构 | 极高 | 药品/器械审批监管极高聚焦基准 |
| 4 | `www.nhsa.gov.cn` | 国家医疗保障局 | 医保权威机构 | 极高 | 医保目录/报销政策垂直聚焦基准 |
| 5 | `www.pumch.cn` | 北京协和医院 | 顶级三甲医院 | 高 | 观察三甲医院官网（医疗科普 vs 院务党建/招聘页）站内区分度 |
| 6 | `www.wchscu.cn` | 四川大学华西医院 | 顶级三甲医院 | 高 | 顶级医院官网主题聚焦与站内非医疗页检测 |
| 7 | `www.zs-hospital.sh.cn` | 复旦大学附属中山医院 | 顶级三甲医院 | 高 | 三甲医院垂直聚焦验证 |
| 8 | `www.rjh.com.cn` | 上海瑞金医院 | 顶级三甲医院 | 高 | 三甲医院垂直聚焦验证 |
| 9 | `www.puh3.net.cn` | 北京大学第三医院 | 顶级三甲医院 | 高 | 三甲医院垂直聚焦验证 |
| 10 | `www.cma.org.cn` | 中华医学会 | 专业医学学会 | 极高 | 临床指南/医学学术组织权威基准 |
| 11 | `www.msdmanuals.cn` | 默沙东诊疗手册中文版 | 医学工具书 | 极高 | 纯医学诊疗知识库极高聚焦度天花板参照 |
| 12 | `www.dxy.cn` | 丁香园 | 专业医学平台 | 高 | 专业医护/医学垂类站点聚焦度基准 |
| 13 | `www.medsci.cn` | 梅斯医学 | 临床医学资讯 | 高 | 临床研究/医学资讯垂直聚焦验证 |
| 14 | `www.youlai.cn` | 有来医生 | 医疗科普平台 | 高 | 大众医疗健康科普垂类聚焦验证 |
| 15 | `www.familydoctor.com.cn` | 家庭医生在线 | 医疗健康门户 | 高 | 健康科普垂直站基准（且是 `bjcc.gov.cn` 991 分 Case 的原转载来源站） |

### A3-2 金融交易所、监管与垂直财经（15 个）

| 序号 | host | 站点名称 | 细分类型 | 预期聚焦度 | 重点验真用途 |
| --- | --- | --- | --- | --- | --- |
| 1 | `www.sse.com.cn` | 上海证券交易所 | 证券交易所 | 极高 | 上市公告/招股书/交易规则顶级权威基准 |
| 2 | `www.szse.cn` | 深圳证券交易所 | 证券交易所 | 极高 | 深交所公告/信息披露极高聚焦基准 |
| 3 | `www.bse.cn` | 北京证券交易所 | 证券交易所 | 极高 | 北交所披露与规则高聚焦基准 |
| 4 | `www.cninfo.com.cn` | 巨潮资讯网 | 官方信披平台 | 极高 | 上市公司财报/公告集中披露极高聚焦基准 |
| 5 | `www.csrc.gov.cn` | 中国证监会 | 金融监管机构 | 极高 | 资本市场监管法规高聚焦基准 |
| 6 | `www.pbc.gov.cn` | 中国人民银行 | 中央银行 | 极高 | 货币政策/利率/金融统计高聚焦基准 |
| 7 | `www.nfra.gov.cn` | 国家金融监督管理总局 | 金融监管机构 | 极高 | 银行保险监管政策高聚焦基准 |
| 8 | `www.safe.gov.cn` | 国家外汇管理局 | 外汇监管机构 | 极高 | 外汇管理/国际收支极高聚焦基准 |
| 9 | `www.eastmoney.com` | **东方财富网主站** | 垂直财经门户 | 高 | **同主域对照基准**：对比 A4 `caifuhao.eastmoney.com` 与 `guba.eastmoney.com` |
| 10 | `www.cls.cn` | 财联社 | 垂直财经快讯 | 高 | 资本市场实时电报垂直聚焦验证 |
| 11 | `www.yicai.com` | 第一财经 | 垂直财经媒体 | 高 | 专业财经报道垂直聚焦验证 |
| 12 | `www.stcn.com` | 证券时报网 | 法定信披媒体 | 高 | 证券市场权威垂直媒体聚焦验证 |
| 13 | `www.cs.com.cn` | 中证网 | 法定信披媒体 | 高 | 证券与宏观金融垂直聚焦验证 |
| 14 | `www.cnstock.com` | 中国证券网 | 法定信披媒体 | 高 | 上证报垂直财经聚焦验证 |
| 15 | `www.10jqka.com.cn` | 同花顺财经 | 垂直财经平台 | 高 | 证券行情与个股资讯垂直聚焦验证 |

### A3-3 高校、科研、标准、法律与开发文档（15 个）

| 序号 | host | 站点名称 | 细分类型 | 预期聚焦度 | 重点验真用途 |
| --- | --- | --- | --- | --- | --- |
| 1 | `www.tsinghua.edu.cn` | 清华大学 | 顶尖高校 | 中高 | 观察高校官网（科研论文/招生 vs 校务活动页）分布 |
| 2 | `www.pku.edu.cn` | 北京大学 | 顶尖高校 | 中高 | 综合型高校官网聚焦度观察 |
| 3 | `www.fudan.edu.cn` | 复旦大学 | 顶尖高校 | 中高 | 综合型高校官网聚焦度观察 |
| 4 | `www.sjtu.edu.cn` | 上海交通大学 | 顶尖高校 | 中高 | 理工为主高校官网聚焦度观察 |
| 5 | `www.zju.edu.cn` | 浙江大学 | 顶尖高校 | 中高 | 综合型高校官网聚焦度观察 |
| 6 | `www.ustc.edu.cn` | 中国科学技术大学 | 顶尖高校 | 高 | 偏纯科研理工高校聚焦度对照 |
| 7 | `www.cas.cn` | 中国科学院 | 国家级科研院所 | 高 | 自然科学前沿科研报道高聚焦基准 |
| 8 | `www.cnki.net` | 中国知网 | 学术论文库 | 中低（跨学科） | **特殊对照**：学术形态统一但学科极宽，观察是否落在多簇或中低聚焦区 |
| 9 | `www.wanfangdata.com.cn` | 万方数据 | 学术论文库 | 中低（跨学科） | 与知网共同验证跨学科学术库在向量空间的表现 |
| 10 | `flk.npc.gov.cn` | 国家法律法规数据库 | 法律法规库 | 极高 | 法律条文权威来源高聚焦验证 |
| 11 | `openstd.samr.gov.cn` | 全国标准信息公共服务平台 | 国家标准平台 | 高 | 国家标准发布权威来源聚焦验证 |
| 12 | `www.pkulaw.com` | 北大法宝 | 专业法律检索 | 极高 | 法律法规与裁判文书垂直聚焦基准 |
| 13 | `developer.mozilla.org` | MDN Web Docs | 官方技术文档 | 极高 | 前端/Web 技术文档极高聚焦天花板基准 |
| 14 | `docs.python.org` | Python 官方文档 | 官方技术文档 | 极高 | 编程语言官方文档极高聚焦基准 |
| 15 | `learn.microsoft.com` | Microsoft Learn | 官方技术文档 | 极高 | 云与开发官方文档垂直聚焦验证 |

### A3-4 垂直科技、汽车、数码与生活专业站（15 个）

| 序号 | host | 站点名称 | 细分类型 | 预期聚焦度 | 重点验真用途 |
| --- | --- | --- | --- | --- | --- |
| 1 | `www.ithome.com` | IT之家 | 科技数码垂类 | 高 | 数码/软硬件垂直资讯聚焦验证 |
| 2 | `www.jiqizhixin.com` | 机器之心 | AI 垂直专业媒体 | 极高 | 人工智能单一垂直领域极高聚焦对照 |
| 3 | `www.36kr.com` | 36氪 | 创投科技商业 | 高 | 创投/科技商业垂直聚焦与软文离题观察 |
| 4 | `www.huxiu.com` | 虎嗅网 | 商业科技深度 | 中高 | 商业科技深度评论聚焦度观察 |
| 5 | `www.tmtpost.com` | 钛媒体 | 科技财经垂类 | 中高 | 科技商业垂直聚焦验证 |
| 6 | `www.ifanr.com` | 爱范儿 | 消费科技评测 | 高 | 智能硬件与消费电子垂直聚焦验证 |
| 7 | `www.infoq.cn` | InfoQ 中文站 | 软件工程架构 | 极高 | 软件研发/架构垂直高聚焦验证 |
| 8 | `www.oschina.net` | 开源中国 | 开源技术社区 | 高 | 开源与编程垂直聚焦验证 |
| 9 | `www.autohome.com.cn` | **汽车之家主站** | 汽车垂直权威 | 极高 | **同主域对照基准**：对比 A4 `club.autohome.com.cn` 论坛噪声 |
| 10 | `www.dongchedi.com` | 懂车帝 | 汽车垂直评测 | 极高 | 汽车参数/实测垂类高聚焦基准 |
| 11 | `www.yiche.com` | 易车网 | 汽车垂直平台 | 极高 | 汽车垂直聚焦一致性对照 |
| 12 | `www.zol.com.cn` | 中关村在线 | 数码硬件评测 | 高 | 数码硬件评测与报价垂直聚焦验证 |
| 13 | `www.smzdm.com` | 什么值得买 | 消费导购评测 | 中高 | 消费评测垂类聚焦与广告软文边界观察 |
| 14 | `www.xiachufang.com` | 下厨房 | 美食菜谱垂类 | 极高 | 垂直生活垂类极高聚焦度标杆 |
| 15 | `www.rtings.com` | RTINGS | 硬件实测小站 | 极高 | 垂直深度实测站（高聚焦+相对小站）经典参照 |

---

## 四、A4 · 自媒体、UGC 与聚合平台组（`seed_ugc`，40 个）

> **验真目标**：覆盖自媒体平台、门户自媒体寄生频道、问答、论坛、技术博客、股吧与内容搬运站。重点用于**三档切块消融实验**（粗粒度 `host` vs 路径前缀 `host + path_prefix` vs `host + author_id`），验证：
> 1. 不切块时，全站表现为极低聚焦度 / 大半径；
> 2. 切块后，垂直深耕的优质作者/频道能单独浮现高聚焦度，而发软文、跨界蹭热点的低质自媒体或寄生频道被彻底剥离，不再蹭主站权威光环。

| 序号 | host | 站点名称 | 细分类型 | 预期聚焦度（未切块） | 重点验真用途 |
| --- | --- | --- | --- | --- | --- |
| 1 | `caifuhao.eastmoney.com` | **东方财富·财富号** | **财经自媒体** | **中低（混杂跨行业软文）** | **核心现网 Case：验证 707 分 S2B2B 软文页剥离与按作者/子域隔离效果** |
| 2 | `guba.eastmoney.com` | 东方财富股吧 | 财经 UGC 论坛 | 中（强口水噪声） | 与 `www.eastmoney.com` 形成同主域质量/聚焦对照 |
| 3 | `baijiahao.baidu.com` | 百度百家号 | 泛品类自媒体 | 极低（全品类） | 必测 `host + author_id` 切块的核心自媒体平台 |
| 4 | `zhidao.baidu.com` | 百度知道 | 泛品类问答 | 极低（全品类） | 泛问答 UGC 平台基线 |
| 5 | `tieba.baidu.com` | 百度贴吧 | 泛品类论坛 | 极低（按吧分化） | 验证子频道/贴吧级切块的天然对照样本 |
| 6 | `jingyan.baidu.com` | 百度经验 | 泛品类攻略 UGC | 极低（全品类） | 生活/软件杂项攻略 UGC 基线 |
| 7 | `wenku.baidu.com` | 百度文库 | 文档聚合 UGC | 极低（全品类） | 文档分享聚合站泛主题分布观察 |
| 8 | `mp.weixin.qq.com` | 微信公众号 | 泛品类自媒体 | 极低（按号分化） | 最典型 `host + author_id` 切块验真平台（头部专业号 vs 营销号） |
| 9 | `www.zhihu.com` | 知乎主站 | 泛品类问答社区 | 极低（全品类） | 大型综合问答社区聚焦度与话题切块验证 |
| 10 | `zhuanlan.zhihu.com` | 知乎专栏 | 自媒体/专栏 | 极低（按专栏分化） | 专业专栏 vs 营销引流专栏切块区分验证 |
| 11 | `www.sohu.com` | 搜狐网（含搜狐号 `/a/`） | 门户+自媒体混杂 | 极低（高度混杂） | 经典主站混杂第三方自媒体 `/a/` 寄生频道验证 |
| 12 | `mp.sohu.com` | 搜狐号 | 泛品类自媒体 | 极低（全品类） | 独立自媒体子域隔离验证 |
| 13 | `www.163.com` | 网易主站（含 `/dy/` 网易号） | 门户+自媒体混杂 | 极低（高度混杂） | 与 A1 `news.163.com` 对比，验证 `/dy/article/` 路径切块 |
| 14 | `dy.163.com` | 网易号独立域 | 泛品类自媒体 | 极低（全品类） | 自媒体子域对照 |
| 15 | `k.sina.com.cn` | 新浪看点 | 门户自媒体子域 | 极低（全品类） | 与 A1 `news.sina.com.cn` 对比子域切块隔离 |
| 16 | `cj.sina.com.cn` | 新浪财经头条/自媒体 | 财经聚合子域 | 中低 | 财经自媒体聚合子域与专业媒体对比 |
| 17 | `blog.sina.com.cn` | 新浪博客 | 泛品类博客 | 极低（按博主分化） | 传统博客 UGC 泛主题与噪声验证 |
| 18 | `weibo.com` | 新浪微博 | 社交媒体 UGC | 极低（全品类） | 短文本社交 UGC 切块与中心化分布观察 |
| 19 | `www.toutiao.com` | 今日头条 | 泛品类自媒体 | 极低（全品类） | 大体量自媒体平台防全网均值被吞噬验证 |
| 20 | `www.bilibili.com` | 哔哩哔哩 | 综合视频/专栏 UGC | 极低（全品类） | 超大规模多品类站防吞噬全局均值 + UP 主切块验证 |
| 21 | `www.xiaohongshu.com` | 小红书 | 生活种草 UGC | 极低（偏消费生活） | 种草软文/生活分享 UGC 聚焦度观察 |
| 22 | `www.douyin.com` | 抖音网页版 | 短视频 UGC | 极低（全品类） | 短视频元信息页泛主题基线 |
| 23 | `www.douban.com` | 豆瓣 | 影音书/小组 UGC | 低（按板块分化） | 影评/书评专业区 vs 闲聊小组路径切块验证 |
| 24 | `blog.csdn.net` | CSDN 博客 | 技术博客 UGC | 高（纯技术但良莠不齐） | **关键防伪对照**：站内高度聚焦技术，验证「聚焦度 ≠ 内容质量」正交原则 |
| 25 | `www.cnblogs.com` | 博客园 | 技术博客 UGC | 高（纯技术） | 技术博客社区与官方文档（MDN/Python）对比 |
| 26 | `juejin.cn` | 稀土掘金 | 开发者社区 UGC | 高（纯技术） | 开发者 UGC 按作者/专栏切块验证 |
| 27 | `www.jianshu.com` | 简书 | 泛品类创作社区 | 极低（混杂营销） | 早期创作社区叠加软文/引流页特征观察 |
| 28 | `segmentfault.com` | 思否 | 技术问答社区 | 高（纯技术） | 技术问答 UGC 聚焦度对照 |
| 29 | `cloud.tencent.com` | 腾讯云（含开发者社区） | 官方文档+UGC 混杂 | 中高（路径分化） | **黄金路径切块样本**：`/document/` 官方文档 vs `/developer/article/` 第三方投稿 |
| 30 | `developer.aliyun.com` | 阿里云开发者社区 | 官方+第三方技术投稿 | 高（偏云技术） | 大厂域名下第三方技术投稿/营销文隔离验证 |
| 31 | `blog.51cto.com` | 51CTO 博客 | IT 技术博客 UGC | 高（纯 IT） | IT 博客 UGC 聚焦度与原创性正交对照 |
| 32 | `bbs.nga.cn` | NGA 玩家社区 | 游戏/综合论坛 | 低（游戏为主+水区） | 垂直兴趣论坛混杂水区表现观察 |
| 33 | `bbs.hupu.com` | 虎扑社区 | 体育/步行街论坛 | 低（体育+闲聊） | 体育主区 vs 步行街闲聊区路径/主题分化 |
| 34 | `www.v2ex.com` | V2EX | 程序员综合社区 | 中低（技术+生活） | 技术人群泛话题论坛聚焦度观察 |
| 35 | `xueqiu.com` | 雪球 | 投资理财 UGC | 高（垂直财经） | 垂直财经 UGC（专业分析 vs 情绪水帖）按作者切块验证 |
| 36 | `club.autohome.com.cn` | **汽车之家论坛** | 汽车垂直 UGC 论坛 | 中高（用车+提车+水帖） | **同主域对照**：与 A3-4 `www.autohome.com.cn` 主站评测对比 |
| 37 | `www.360doc.com` | 360doc 个人图书馆 | 全品类转载聚合 | 极低（全网搬运） | 经典转载合集站：验证全品类低聚焦 + 高重复特征 |
| 38 | `www.docin.com` | 豆丁网 | 文档分享 UGC | 极低（全品类） | 文档分享聚合站对照 |
| 39 | `www.mafengwo.cn` | 马蜂窝 | 旅游游记 UGC | 高（垂直旅游） | 垂直旅游 UGC 与官方攻略站对比 |
| 40 | `www.dianping.com` | 大众点评 | 本地生活评价 UGC | 中高（吃喝玩乐） | 本地生活商户评价 UGC 聚焦度观察 |

---

## 五、直接可用导入表（TSV 格式，180 行）

可直接整块复制到内网，保存为纯文本维度表供离线任务 `JOIN` 或 `host IN (...)` 过滤使用（字段：`host`、`sample_pool`、`sub_group`、`site_name`）：

```tsv
host	sample_pool	sub_group	site_name
www.xinhuanet.com	seed_general	A1_央媒综合	新华网
www.news.cn	seed_general	A1_央媒综合	新华网新主域
www.people.com.cn	seed_general	A1_央媒综合	人民网
news.cctv.com	seed_general	A1_央媒综合	央视网新闻
www.cctv.com	seed_general	A1_央媒综合	央视网
www.gmw.cn	seed_general	A1_央媒综合	光明网
www.chinanews.com.cn	seed_general	A1_央媒综合	中国新闻网
www.chinadaily.com.cn	seed_general	A1_央媒综合	中国日报网
www.ce.cn	seed_general	A1_央媒综合	中国经济网
www.cnr.cn	seed_general	A1_央媒综合	央广网
www.youth.cn	seed_general	A1_央媒综合	中国青年网
www.cyol.com	seed_general	A1_央媒综合	中青在线
www.huanqiu.com	seed_general	A1_综合新闻	环球网
www.cankaoxiaoxi.com	seed_general	A1_综合新闻	参考消息
www.thepaper.cn	seed_general	A1_深度综合	澎湃新闻
www.caixin.com	seed_general	A1_深度综合	财新网
www.jiemian.com	seed_general	A1_深度综合	界面新闻
www.infzm.com	seed_general	A1_深度综合	南方周末
www.southcn.com	seed_general	A1_地方综合	南方网
www.bjnews.com.cn	seed_general	A1_深度综合	新京报
www.guancha.cn	seed_general	A1_综合新闻	观察者网
www.lifeweek.com.cn	seed_general	A1_深度综合	三联生活周刊
www.inewsweek.cn	seed_general	A1_深度综合	中国新闻周刊
www.stdaily.com	seed_general	A1_央媒综合	中国科技网
www.bjd.com.cn	seed_general	A1_地方综合	京报网
www.jfdaily.com	seed_general	A1_地方综合	上观新闻
www.ycwb.com	seed_general	A1_地方综合	金羊网
www.rednet.cn	seed_general	A1_地方综合	红网
www.dzwww.com	seed_general	A1_地方综合	大众网
www.zjol.com.cn	seed_general	A1_地方综合	浙江在线
www.jschina.com.cn	seed_general	A1_地方综合	中国江苏网
www.scol.com.cn	seed_general	A1_地方综合	四川在线
news.sina.com.cn	seed_general	A1_门户新闻	新浪新闻
news.qq.com	seed_general	A1_门户新闻	腾讯新闻
news.163.com	seed_general	A1_门户新闻	网易新闻
news.ifeng.com	seed_general	A1_门户新闻	凤凰网资讯
www.ifeng.com	seed_general	A1_门户新闻	凤凰网
baike.baidu.com	seed_general	A1_综合百科	百度百科
zh.wikipedia.org	seed_general	A1_综合百科	中文维基百科
www.baike.com	seed_general	A1_综合百科	抖音百科
www.gov.cn	seed_gov	A2_综合政务	中国政府网
www.npc.gov.cn	seed_gov	A2_立法司法	中国人大网
www.cppcc.gov.cn	seed_gov	A2_机构门户	中国政协网
www.court.gov.cn	seed_gov	A2_立法司法	最高人民法院
www.spp.gov.cn	seed_gov	A2_立法司法	最高人民检察院
www.ndrc.gov.cn	seed_gov	A2_国家部委	国家发展改革委
www.moe.gov.cn	seed_gov	A2_国家部委	教育部
www.most.gov.cn	seed_gov	A2_国家部委	科学技术部
www.miit.gov.cn	seed_gov	A2_国家部委	工业和信息化部
www.mps.gov.cn	seed_gov	A2_国家部委	公安部
www.mca.gov.cn	seed_gov	A2_国家部委	民政部
www.moj.gov.cn	seed_gov	A2_国家部委	司法部
www.mof.gov.cn	seed_gov	A2_国家部委	财政部
www.mohrss.gov.cn	seed_gov	A2_国家部委	人力资源和社会保障部
www.mnr.gov.cn	seed_gov	A2_国家部委	自然资源部
www.mee.gov.cn	seed_gov	A2_国家部委	生态环境部
www.mohurd.gov.cn	seed_gov	A2_国家部委	住房和城乡建设部
www.mot.gov.cn	seed_gov	A2_国家部委	交通运输部
www.mwr.gov.cn	seed_gov	A2_国家部委	水利部
www.moa.gov.cn	seed_gov	A2_国家部委	农业农村部
www.mofcom.gov.cn	seed_gov	A2_国家部委	商务部
www.mct.gov.cn	seed_gov	A2_国家部委	文化和旅游部
www.mem.gov.cn	seed_gov	A2_国家部委	应急管理部
www.samr.gov.cn	seed_gov	A2_监管统计	国家市场监督管理总局
www.stats.gov.cn	seed_gov	A2_监管统计	国家统计局
www.chinatax.gov.cn	seed_gov	A2_监管统计	国家税务总局
www.customs.gov.cn	seed_gov	A2_监管统计	海关总署
www.cma.gov.cn	seed_gov	A2_监管统计	中国气象局
www.cnipa.gov.cn	seed_gov	A2_监管统计	国家知识产权局
www.cac.gov.cn	seed_gov	A2_监管统计	中央网信办
www.beijing.gov.cn	seed_gov	A2_地方政务	北京市人民政府
www.shanghai.gov.cn	seed_gov	A2_地方政务	上海市人民政府
www.gd.gov.cn	seed_gov	A2_地方政务	广东省人民政府
www.zj.gov.cn	seed_gov	A2_地方政务	浙江省人民政府
www.jiangsu.gov.cn	seed_gov	A2_地方政务	江苏省人民政府
www.sc.gov.cn	seed_gov	A2_地方政务	四川省人民政府
www.sz.gov.cn	seed_gov	A2_地方政务	深圳市人民政府
www.hangzhou.gov.cn	seed_gov	A2_地方政务	杭州市人民政府
www.bjcc.gov.cn	seed_gov	A2_垂直党建_现网Case	北京党员教育网
www.12371.cn	seed_gov	A2_垂直党建	共产党员网
www.nhc.gov.cn	seed_vertical	A3_1_医疗健康	国家卫生健康委员会
www.chinacdc.cn	seed_vertical	A3_1_医疗健康	中国疾病预防控制中心
www.nmpa.gov.cn	seed_vertical	A3_1_医疗健康	国家药品监督管理局
www.nhsa.gov.cn	seed_vertical	A3_1_医疗健康	国家医疗保障局
www.pumch.cn	seed_vertical	A3_1_医疗健康	北京协和医院
www.wchscu.cn	seed_vertical	A3_1_医疗健康	四川大学华西医院
www.zs-hospital.sh.cn	seed_vertical	A3_1_医疗健康	复旦大学附属中山医院
www.rjh.com.cn	seed_vertical	A3_1_医疗健康	上海瑞金医院
www.puh3.net.cn	seed_vertical	A3_1_医疗健康	北京大学第三医院
www.cma.org.cn	seed_vertical	A3_1_医疗健康	中华医学会
www.msdmanuals.cn	seed_vertical	A3_1_医疗健康	默沙东诊疗手册中文版
www.dxy.cn	seed_vertical	A3_1_医疗健康	丁香园
www.medsci.cn	seed_vertical	A3_1_医疗健康	梅斯医学
www.youlai.cn	seed_vertical	A3_1_医疗健康	有来医生
www.familydoctor.com.cn	seed_vertical	A3_1_医疗健康	家庭医生在线
www.sse.com.cn	seed_vertical	A3_2_金融财经	上海证券交易所
www.szse.cn	seed_vertical	A3_2_金融财经	深圳证券交易所
www.bse.cn	seed_vertical	A3_2_金融财经	北京证券交易所
www.cninfo.com.cn	seed_vertical	A3_2_金融财经	巨潮资讯网
www.csrc.gov.cn	seed_vertical	A3_2_金融财经	中国证监会
www.pbc.gov.cn	seed_vertical	A3_2_金融财经	中国人民银行
www.nfra.gov.cn	seed_vertical	A3_2_金融财经	国家金融监督管理总局
www.safe.gov.cn	seed_vertical	A3_2_金融财经	国家外汇管理局
www.eastmoney.com	seed_vertical	A3_2_金融财经	东方财富网主站
www.cls.cn	seed_vertical	A3_2_金融财经	财联社
www.yicai.com	seed_vertical	A3_2_金融财经	第一财经
www.stcn.com	seed_vertical	A3_2_金融财经	证券时报网
www.cs.com.cn	seed_vertical	A3_2_金融财经	中证网
www.cnstock.com	seed_vertical	A3_2_金融财经	中国证券网
www.10jqka.com.cn	seed_vertical	A3_2_金融财经	同花顺财经
www.tsinghua.edu.cn	seed_vertical	A3_3_高校学术法律	清华大学
www.pku.edu.cn	seed_vertical	A3_3_高校学术法律	北京大学
www.fudan.edu.cn	seed_vertical	A3_3_高校学术法律	复旦大学
www.sjtu.edu.cn	seed_vertical	A3_3_高校学术法律	上海交通大学
www.zju.edu.cn	seed_vertical	A3_3_高校学术法律	浙江大学
www.ustc.edu.cn	seed_vertical	A3_3_高校学术法律	中国科学技术大学
www.cas.cn	seed_vertical	A3_3_高校学术法律	中国科学院
www.cnki.net	seed_vertical	A3_3_高校学术法律	中国知网
www.wanfangdata.com.cn	seed_vertical	A3_3_高校学术法律	万方数据
flk.npc.gov.cn	seed_vertical	A3_3_高校学术法律	国家法律法规数据库
openstd.samr.gov.cn	seed_vertical	A3_3_高校学术法律	全国标准信息公共服务平台
www.pkulaw.com	seed_vertical	A3_3_高校学术法律	北大法宝
developer.mozilla.org	seed_vertical	A3_3_高校学术法律	MDN Web Docs
docs.python.org	seed_vertical	A3_3_高校学术法律	Python官方文档
learn.microsoft.com	seed_vertical	A3_3_高校学术法律	Microsoft Learn
www.ithome.com	seed_vertical	A3_4_科技汽车消费	IT之家
www.jiqizhixin.com	seed_vertical	A3_4_科技汽车消费	机器之心
www.36kr.com	seed_vertical	A3_4_科技汽车消费	36氪
www.huxiu.com	seed_vertical	A3_4_科技汽车消费	虎嗅网
www.tmtpost.com	seed_vertical	A3_4_科技汽车消费	钛媒体
www.ifanr.com	seed_vertical	A3_4_科技汽车消费	爱范儿
www.infoq.cn	seed_vertical	A3_4_科技汽车消费	InfoQ中文站
www.oschina.net	seed_vertical	A3_4_科技汽车消费	开源中国
www.autohome.com.cn	seed_vertical	A3_4_科技汽车消费	汽车之家主站
www.dongchedi.com	seed_vertical	A3_4_科技汽车消费	懂车帝
www.yiche.com	seed_vertical	A3_4_科技汽车消费	易车网
www.zol.com.cn	seed_vertical	A3_4_科技汽车消费	中关村在线
www.smzdm.com	seed_vertical	A3_4_科技汽车消费	什么值得买
www.xiachufang.com	seed_vertical	A3_4_科技汽车消费	下厨房
www.rtings.com	seed_vertical	A3_4_科技汽车消费	RTINGS
caifuhao.eastmoney.com	seed_ugc	A4_自媒体_现网Case	东方财富财富号
guba.eastmoney.com	seed_ugc	A4_财经UGC	东方财富股吧
baijiahao.baidu.com	seed_ugc	A4_泛自媒体	百度百家号
zhidao.baidu.com	seed_ugc	A4_泛问答UGC	百度知道
tieba.baidu.com	seed_ugc	A4_泛论坛UGC	百度贴吧
jingyan.baidu.com	seed_ugc	A4_泛攻略UGC	百度经验
wenku.baidu.com	seed_ugc	A4_文档聚合UGC	百度文库
mp.weixin.qq.com	seed_ugc	A4_泛自媒体	微信公众号
www.zhihu.com	seed_ugc	A4_泛问答UGC	知乎主站
zhuanlan.zhihu.com	seed_ugc	A4_泛自媒体	知乎专栏
www.sohu.com	seed_ugc	A4_门户混杂自媒体	搜狐网含搜狐号
mp.sohu.com	seed_ugc	A4_泛自媒体	搜狐号
www.163.com	seed_ugc	A4_门户混杂自媒体	网易主站含网易号
dy.163.com	seed_ugc	A4_泛自媒体	网易号
k.sina.com.cn	seed_ugc	A4_门户自媒体子域	新浪看点
cj.sina.com.cn	seed_ugc	A4_财经聚合子域	新浪财经头条
blog.sina.com.cn	seed_ugc	A4_泛博客UGC	新浪博客
weibo.com	seed_ugc	A4_社交UGC	新浪微博
www.toutiao.com	seed_ugc	A4_泛自媒体	今日头条
www.bilibili.com	seed_ugc	A4_综合视频UGC	哔哩哔哩
www.xiaohongshu.com	seed_ugc	A4_生活种草UGC	小红书
www.douyin.com	seed_ugc	A4_短视频UGC	抖音网页版
www.douban.com	seed_ugc	A4_兴趣社区UGC	豆瓣
blog.csdn.net	seed_ugc	A4_技术博客UGC	CSDN博客
www.cnblogs.com	seed_ugc	A4_技术博客UGC	博客园
juejin.cn	seed_ugc	A4_技术博客UGC	稀土掘金
www.jianshu.com	seed_ugc	A4_泛创作UGC	简书
segmentfault.com	seed_ugc	A4_技术问答UGC	思否
cloud.tencent.com	seed_ugc	A4_官文与UGC混杂	腾讯云含开发者社区
developer.aliyun.com	seed_ugc	A4_官文与UGC混杂	阿里云开发者社区
blog.51cto.com	seed_ugc	A4_技术博客UGC	51CTO博客
bbs.nga.cn	seed_ugc	A4_兴趣论坛UGC	NGA玩家社区
bbs.hupu.com	seed_ugc	A4_兴趣论坛UGC	虎扑社区
www.v2ex.com	seed_ugc	A4_技术综合论坛	V2EX
xueqiu.com	seed_ugc	A4_财经UGC	雪球
club.autohome.com.cn	seed_ugc	A4_汽车论坛UGC	汽车之家论坛
www.360doc.com	seed_ugc	A4_搬运聚合站	360doc个人图书馆
www.docin.com	seed_ugc	A4_文档聚合UGC	豆丁网
www.mafengwo.cn	seed_ugc	A4_旅游攻略UGC	马蜂窝
www.dianping.com	seed_ugc	A4_本地生活UGC	大众点评
```

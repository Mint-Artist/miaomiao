#!/usr/bin/env python3
"""Carbon-06 核心拟合引擎：修复版单调折线 GAM/GA²M、联合单页档位校准与现网原公式重拟（legacy_refit）。

关键数学修复：
1. 彻底移除二值/有界列除以标准差 sd 的缺陷（所有 {0,1} 列与 [0,1] 折线基 scale 恒取 1.0），
   根治稀疏列（如 ugcq、极短页、.edu/.gov）因正则惩罚被稀释 1/sd² 倍而产生的异常巨额权重。
2. 训练页有效支撑数门禁（默认 min_col_support=50）：正例或反例不足 50 页的列自动剔除并记录。
3. 连续特征采用一阶单调分段线性基（ramp ∈ [0,1]）替代零阶阶梯（step），既保持 100% 凸优化与白盒查表，
   又消除断点跳变与大面积同分扎堆（ties）。
4. 原生支持「两两比较五档有序似然 + 单页 0~4 档有序似然」样本量归一化联合拟合（Stage 2）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr


# ================================================================ 1. 五档两两比较 & 五档单页有序似然


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _log_diff_sigmoid(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """稳定计算 log(σ(u) - σ(v)) 及其对 (u, v) 的偏导，要求 u > v。"""
    gap = np.maximum(u - v, 1e-12)
    log_p = np.log(-np.expm1(-gap)) - _softplus(-u) - _softplus(v)
    inv_expm1 = 1.0 / np.expm1(gap)
    du = inv_expm1 + _sigmoid(-u)
    dv = -inv_expm1 - _sigmoid(v)
    return log_p, du, dv


def ordinal_pairwise_nll_and_grad(
    d: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    a1: float,
    a2: float,
) -> Tuple[float, np.ndarray, float, float]:
    """五档有序对比加权负对数似然及精确解析梯度（y ∈ {-2,-1,0,1,2}）。"""
    delta1 = math.exp(a1)
    gap12 = math.exp(a2)
    delta2 = delta1 + gap12

    ll = np.zeros_like(d, dtype=float)
    gd = np.zeros_like(d, dtype=float)
    g_d1 = 0.0
    g_d2 = 0.0

    m_p2 = y == 2
    if np.any(m_p2):
        dm = d[m_p2]
        ll[m_p2] = -_softplus(delta2 - dm)
        p_miss = _sigmoid(delta2 - dm)
        gd[m_p2] = p_miss
        g_d2 += float(-np.dot(w[m_p2], p_miss))

    m_p1 = y == 1
    if np.any(m_p1):
        dm = d[m_p1]
        lp, du, dv = _log_diff_sigmoid(dm - delta1, dm - delta2)
        ll[m_p1] = lp
        gd[m_p1] = du + dv
        wm = w[m_p1]
        g_d1 += float(-np.dot(wm, du))
        g_d2 += float(-np.dot(wm, dv))

    m_0 = y == 0
    if np.any(m_0):
        dm = d[m_0]
        lp, du, dv = _log_diff_sigmoid(dm + delta1, dm - delta1)
        ll[m_0] = lp
        gd[m_0] = du + dv
        wm = w[m_0]
        g_d1 += float(np.dot(wm, du - dv))

    m_m1 = y == -1
    if np.any(m_m1):
        dm = d[m_m1]
        lp, du, dv = _log_diff_sigmoid(dm + delta2, dm + delta1)
        ll[m_m1] = lp
        gd[m_m1] = du + dv
        wm = w[m_m1]
        g_d2 += float(np.dot(wm, du))
        g_d1 += float(np.dot(wm, dv))

    m_m2 = y == -2
    if np.any(m_m2):
        dm = d[m_m2]
        ll[m_m2] = -_softplus(dm + delta2)
        s4 = _sigmoid(dm + delta2)
        gd[m_m2] = -s4
        g_d2 += float(-np.dot(w[m_m2], s4))

    nll = float(-np.dot(w, ll))
    grad_d = -(w * gd)
    grad_a1 = -(g_d1 + g_d2) * delta1
    grad_a2 = -g_d2 * gap12
    return nll, grad_d, grad_a1, grad_a2


def ordinal_tier_nll_and_grad(
    s: np.ndarray,
    tier: np.ndarray,
    w: np.ndarray,
    b_kt: float,
    b_cuts: np.ndarray,
) -> Tuple[float, np.ndarray, float, np.ndarray]:
    """单页五档（tier ∈ {0,1,2,3,4}）累积有序逻辑回归加权负对数似然及精确解析梯度。

    参数化：
      κ_t = exp(b_kt) > 0,  z_i = κ_t * s_i
      c_1 = b_cuts[0], c_2 = c_1 + exp(b_cuts[1]), c_3 = c_2 + exp(b_cuts[2]), c_4 = c_3 + exp(b_cuts[3])
      P(tier >= k | s_i) = σ(z_i - c_k), k ∈ {1,2,3,4}
    """
    kt = math.exp(float(b_kt))
    g12 = math.exp(float(b_cuts[1]))
    g23 = math.exp(float(b_cuts[2]))
    g34 = math.exp(float(b_cuts[3]))
    c1 = float(b_cuts[0])
    c2 = c1 + g12
    c3 = c2 + g23
    c4 = c3 + g34
    cuts = (c1, c2, c3, c4)

    z = kt * s
    ll = np.zeros_like(z, dtype=float)
    gz_ll = np.zeros_like(z, dtype=float)
    gc_ll = np.zeros(4, dtype=float)  # ∂(sum w*ll) / ∂c_k

    m4 = tier == 4
    if np.any(m4):
        zm = z[m4]
        ll[m4] = -_softplus(c4 - zm)
        pm = _sigmoid(c4 - zm)
        gz_ll[m4] = pm
        gc_ll[3] += float(-np.dot(w[m4], pm))

    for k in (1, 2, 3):
        mk = tier == k
        if np.any(mk):
            zm = z[mk]
            lp, du, dv = _log_diff_sigmoid(zm - cuts[k - 1], zm - cuts[k])
            ll[mk] = lp
            gz_ll[mk] = du + dv
            wm = w[mk]
            gc_ll[k - 1] += float(-np.dot(wm, du))
            gc_ll[k] += float(-np.dot(wm, dv))

    m0 = tier == 0
    if np.any(m0):
        zm = z[m0]
        ll[m0] = -_softplus(zm - c1)
        p0_miss = _sigmoid(zm - c1)
        gz_ll[m0] = -p0_miss
        gc_ll[0] += float(np.dot(w[m0], p0_miss))

    nll = float(-np.dot(w, ll))
    grad_z = -(w * gz_ll)
    grad_s = kt * grad_z
    grad_b_kt = float(np.dot(grad_z, z))

    gc = -gc_ll  # ∂nll / ∂c_k
    grad_b_cuts = np.array([
        gc[0] + gc[1] + gc[2] + gc[3],
        (gc[1] + gc[2] + gc[3]) * g12,
        (gc[2] + gc[3]) * g23,
        gc[3] * g34,
    ], dtype=float)
    return nll, grad_s, grad_b_kt, grad_b_cuts


def ordinal_logloss(d: np.ndarray, y: np.ndarray, delta1: float, delta2: float, w: Optional[np.ndarray] = None) -> float:
    w_arr = np.ones(len(y), dtype=float) if w is None else np.asarray(w, dtype=float)
    a1 = math.log(max(delta1, 1e-6))
    a2 = math.log(max(delta2 - delta1, 1e-6))
    nll, _, _, _ = ordinal_pairwise_nll_and_grad(d, y, w_arr, a1, a2)
    return nll / max(float(w_arr.sum()), 1e-12)


def fit_scalar_ordinal_scale(
    scores: np.ndarray, ia: np.ndarray, ib: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None
) -> Tuple[float, float, float, float]:
    """为任意外部打分（如现网 npv 或 legacy_refit）校准最优 (κ, δ1, δ2) 以公平计算五档 LogLoss。"""
    w_arr = np.ones(len(y), dtype=float) if w is None else np.asarray(w, dtype=float)
    diff = scores[ia] - scores[ib]
    sd = float(np.std(diff)) or 1.0
    dn = diff / sd

    def obj(p: np.ndarray) -> Tuple[float, np.ndarray]:
        k, a1, a2 = float(p[0]), float(p[1]), float(p[2])
        nll, gd, ga1, ga2 = ordinal_pairwise_nll_and_grad(k * dn, y, w_arr, a1, a2)
        return nll, np.array([float(np.dot(gd, dn)), ga1, ga2], dtype=float)

    res = minimize(
        obj,
        x0=np.array([1.0, math.log(0.5), math.log(1.0)]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None), (-5.0, 3.0), (-5.0, 3.0)],
    )
    k = float(res.x[0]) / sd
    d1 = math.exp(float(res.x[1]))
    d2 = d1 + math.exp(float(res.x[2]))
    return k, d1, d2, float(res.fun) / max(float(w_arr.sum()), 1e-12)


# ================================================================ 2. 一阶单调折线（Ramp）与二维白盒特征规格


@dataclass
class ColSpec:
    term: str
    layer: str              # "站点" | "页面" | "交互"
    kind: str               # "linear" | "ramp" | "missing" | "inter2d_ramp"
    lo: Optional[float] = None
    hi: Optional[float] = None
    x_lo: Optional[float] = None
    x_hi: Optional[float] = None
    inter_x: Optional[str] = None
    inter_y: Optional[str] = None
    group_id: str = ""

    def label(self) -> str:
        if self.kind == "ramp":
            return f"{self.term}:ramp[{self.x_lo:g},{self.x_hi:g}]"
        if self.kind == "inter2d_ramp":
            return f"{self.term}:{self.inter_x}[{self.x_lo:g},{self.x_hi:g}]*{self.inter_y}"
        if self.kind == "missing":
            return f"{self.term}:missing"
        return self.term


def compute_head_pair_weights(
    T: Dict[str, np.ndarray],
    ia: np.ndarray,
    ib: np.ndarray,
    w_both_head: float = 5.0,
    w_one_head: float = 2.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """纯基于线上输入特征（不依赖 online_npv 或任何标签，零泄漏）计算头部强强对训练权重。

    - 双边高权威强强对（min(sr_a, sr_b) >= 75，或双边 sr>=65 且均命中 ow/adc>=2）：权重 w_both_head（默认 5.0）
    - 单边顶级权威涉头对（max(sr_a, sr_b) >= 85，或任一侧 adc>=2）：权重 w_one_head（默认 2.5）
    - 其余中低端对：权重 1.0
    """
    sr_a = np.nan_to_num(T["sr"][ia], nan=0.0)
    sr_b = np.nan_to_num(T["sr"][ib], nan=0.0)
    ow_a = np.nan_to_num(T["ow"][ia], nan=0.0) > 0.5
    ow_b = np.nan_to_num(T["ow"][ib], nan=0.0) > 0.5
    adc_a = np.nan_to_num(T["adc_ge2"][ia], nan=0.0) > 0.5
    adc_b = np.nan_to_num(T["adc_ge2"][ib], nan=0.0) > 0.5

    both_head = (np.minimum(sr_a, sr_b) >= 75.0) | (
        (np.minimum(sr_a, sr_b) >= 65.0) & (ow_a | adc_a) & (ow_b | adc_b)
    )
    one_head = (~both_head) & ((np.maximum(sr_a, sr_b) >= 85.0) | adc_a | adc_b)

    w = np.ones(len(ia), dtype=float)
    w[one_head] = float(w_one_head)
    w[both_head] = float(w_both_head)
    # 归一化到均值=1.0，保持 L2 正则尺度与等权模型完全可比
    w_norm = w / max(float(np.mean(w)), 1e-12)
    stats = {
        "n_pairs": int(len(ia)),
        "both_head_count": int(both_head.sum()),
        "both_head_weight_share": round(float(w[both_head].sum() / max(float(w.sum()), 1e-12)), 4),
        "one_head_count": int(one_head.sum()),
        "one_head_weight_share": round(float(w[one_head].sum() / max(float(w.sum()), 1e-12)), 4),
        "mid_low_weight_share": round(float(w[~(both_head | one_head)].sum() / max(float(w.sum()), 1e-12)), 4),
    }
    return w_norm, stats


def build_clean_head_spec(
    T: Dict[str, np.ndarray],
    mode: str = "ga2m_clean",
    active_pc_bits: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Carbon-07 头部回正减法特征规格（100% 线上 Spark 可得字段，零 title/mdc，根治招投标冲顶）：
      1. 彻底移除 url_path_depth_norm（杜绝斜杠越深分越高）；
      2. 彻底移除独立 url_is_gov / url_is_edu 加分（站点底盘完全回归 sr/spr/dr/ow/adc，细化 sr 顶级尾部 85→92→97→100）；
      3. 正文长度严格封顶（只罚短页，log_text_len 封顶在 ~600 字，page_delta_log_len 封顶在 0.0，长文零额外加分）；
      4. 彻底移除易被招投标 PDF 蹭分的正向文档/披露交互项，仅保留高 sr 及高 ow/adc 下的负向水页回收交互。
    """
    sr_knots = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0, 92.0, 97.0, 100.0]
    spr_knots = [0.0, 0.10, 0.25, 0.45, 0.70, 1.0]
    hlen_knots = [4.0, 5.2, 6.2]       # 封顶在 exp(6.2)≈490 字：只罚极短垃圾站，不奖长文招投标站
    tlen_knots = [4.0, 5.2, 6.4]       # 封顶在 exp(6.4)≈600 字：实质正文以上长短同权
    dlen_knots = [-2.0, -1.0, -0.3, 0.0]  # 封顶在 0.0：只罚低于本站均值的短页，长文绝不加分

    # 仅使用线上 ow / adc>=2 构成的官方站点指示（不依赖独立 .gov/.edu 后缀）
    if "is_ow_or_adc" not in T:
        T["is_ow_or_adc"] = np.maximum(
            np.where(np.isfinite(T["ow"]) & (T["ow"] > 0.5), 1.0, 0.0),
            np.where(np.isfinite(T["adc_ge2"]) & (T["adc_ge2"] > 0.5), 1.0, 0.0),
        )

    terms: List[Dict[str, Any]] = [
        # 站点层（纯粹回归现网核心站点权威 + 负向低质站修正）
        {"name": "sr", "layer": "站点", "kind": "ramps", "knots": sr_knots, "mono": 1},
        {"name": "spr_norm", "layer": "站点", "kind": "ramps", "knots": spr_knots, "mono": 1},
        {"name": "dr", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "ow", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "adc_ge2", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "adc_eq3", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "url_is_ugc_sub", "layer": "站点", "kind": "linear", "mono": -1},
        {"name": "host_mean_log_len", "layer": "站点", "kind": "ramps", "knots": hlen_knots, "mono": 1},
        {"name": "host_list_ratio", "layer": "站点", "kind": "linear", "mono": -1},
        # 页面层（长度封顶只罚短 + 纯负向/中性形态信号，不含 url_path_depth 与正向文档加分）
        {"name": "log_text_len", "layer": "页面", "kind": "ramps", "knots": tlen_knots, "mono": 1},
        {"name": "page_delta_log_len", "layer": "页面", "kind": "ramps", "knots": dlen_knots, "mono": 1},
        {"name": "is_short_lt150", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "is_short_lt300", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_root", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_has_query", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_user_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_list_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_news_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_transact_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_routine_path", "layer": "页面", "kind": "linear", "mono": -1},
        # pc 负面/中性形态家族（严格封顶 <=0：页面层只罚低质、不凭空乱加分，等价于“对数乘法”护住头部）
        {"name": "pc_grp_list_index", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_low_util", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_risk_filter", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_ugc_comm", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_entertainment", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_home", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "ugcq_is_neg1", "layer": "页面", "kind": "linear", "mono": -1},
    ]

    bits = active_pc_bits if active_pc_bits is not None else [
        int(k.split("_")[-1]) for k in T if k.startswith("pc_bit_")
    ]
    for b in sorted(bits):
        k = f"pc_bit_{b}"
        if k in T:
            # 仅文章页(17)/百科页(23)放开方向，其余独立 pc 位严格限制 <=0（防止 bit28/bit40 等把非权威页抬进 900+）
            mono_b = 0 if b in (17, 23) else -1
            terms.append({"name": k, "layer": "页面", "kind": "linear", "mono": mono_b})

    if mode == "ga2m_clean":
        # 仅保留纯粹的负向“高权威站低质/水页回收”二维交互
        for risk_feat in (
            "pc_grp_list_index",
            "pc_grp_low_util",
            "url_is_list_path",
            "url_is_ugc_sub",
            "is_short_lt300",
            "url_is_transact_path",
            "url_is_routine_path",
        ):
            if risk_feat in T:
                terms.append({
                    "name": f"sr_x_{risk_feat}",
                    "layer": "交互",
                    "kind": "inter2d_ramps",
                    "x": "sr",
                    "y": risk_feat,
                    "x_knots": [40.0, 70.0, 95.0],
                    "mono": -1,
                })
        for off_risk in (
            "pc_grp_list_index",
            "url_is_list_path",
            "is_short_lt300",
            "url_is_transact_path",
            "url_is_routine_path",
        ):
            if off_risk in T:
                terms.append({
                    "name": f"official_x_{off_risk}",
                    "layer": "交互",
                    "kind": "inter2d_ramps",
                    "x": "is_ow_or_adc",
                    "y": off_risk,
                    "x_knots": [0.0, 1.0],
                    "mono": -1,
                })

    return terms


def build_fast_spec(
    T: Dict[str, np.ndarray],
    mode: str = "ga2m_strict",
    active_pc_bits: Optional[List[int]] = None,
    semantic_cols: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """构建各候选模型的特征项规格：
      - 'gam_strict' : 100% 线上必有字段 + 纯 URL 信号，纯一维加性单调折线表
      - 'ga2m_strict': 主力快速上线版（一维表 + 高 sr/政务负向回收 + 权威主体正式文档正向激励）
      - 'ga2m_doc'   : 在 ga2m_strict 上叠加依赖 title/mdc 的文件类型规则列（验证标题增益/条件上线）
      - 'oracle_d1'  : 叠加判官 5 维语义副产物标签（仅供量化 V2 文本小模型理论上限，严禁上线）
    """
    sr_knots = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 88.0, 100.0]
    spr_knots = [0.0, 0.10, 0.25, 0.45, 0.70, 1.0]
    hlen_knots = [4.5, 5.5, 6.5, 7.5, 8.5]
    dlen_knots = [-2.0, -1.0, -0.3, 0.3, 1.0, 2.0]

    terms: List[Dict[str, Any]] = [
        # 站点层
        {"name": "sr", "layer": "站点", "kind": "ramps", "knots": sr_knots, "mono": 1},
        {"name": "spr_norm", "layer": "站点", "kind": "ramps", "knots": spr_knots, "mono": 1},
        {"name": "dr", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "ow", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "adc_ge2", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "adc_eq3", "layer": "站点", "kind": "linear", "mono": 0},
        {"name": "url_is_gov", "layer": "站点", "kind": "linear", "mono": 0},
        {"name": "url_is_edu", "layer": "站点", "kind": "linear", "mono": 0},
        {"name": "url_is_ugc_sub", "layer": "站点", "kind": "linear", "mono": -1},
        {"name": "host_mean_log_len", "layer": "站点", "kind": "ramps", "knots": hlen_knots, "mono": 0},
        {"name": "host_list_ratio", "layer": "站点", "kind": "linear", "mono": -1},
        # 页面层（长度与纯 URL 形态）
        {"name": "page_delta_log_len", "layer": "页面", "kind": "ramps", "knots": dlen_knots, "mono": 1},
        {"name": "is_short_lt150", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "is_short_lt300", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_root", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "url_path_depth_norm", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "url_has_query", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_user_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_list_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_news_path", "layer": "页面", "kind": "linear", "mono": 0},
        # 纯 URL 即可提取的披露/文档 vs 招投标/日常路径特征（100% 线上安全）
        {"name": "url_is_pdf_or_doc", "layer": "页面", "kind": "linear", "mono": 1},
        {"name": "url_is_disclosure_path", "layer": "页面", "kind": "linear", "mono": 1},
        {"name": "url_is_transact_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_routine_path", "layer": "页面", "kind": "linear", "mono": -1},
        # pc 家族
        {"name": "pc_grp_positive", "layer": "页面", "kind": "linear", "mono": 1},
        {"name": "pc_grp_list_index", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_low_util", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_risk_filter", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_ugc_comm", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "pc_grp_entertainment", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_home", "layer": "页面", "kind": "linear", "mono": 0},
        # ugcq（稀疏时将由 min_col_support 自动剔除）
        {"name": "ugcq_is_neg1", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "ugcq_has_score", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "ugcq_level_norm", "layer": "页面", "kind": "linear", "mono": 1},
    ]

    bits = active_pc_bits if active_pc_bits is not None else [
        int(k.split("_")[-1]) for k in T if k.startswith("pc_bit_")
    ]
    for b in sorted(bits):
        k = f"pc_bit_{b}"
        if k in T:
            terms.append({"name": k, "layer": "页面", "kind": "linear", "mono": 0})

    if mode in ("ga2m_strict", "ga2m_doc", "oracle_d1"):
        # 1. 高 sr 站 × 低质/列表/UGC/短页/招投标 负向折线扣分（专治宿主权威外溢）
        for risk_feat in (
            "pc_grp_list_index",
            "pc_grp_low_util",
            "url_is_list_path",
            "url_is_ugc_sub",
            "is_short_lt300",
            "url_is_transact_path",
        ):
            if risk_feat in T:
                terms.append({
                    "name": f"sr_x_{risk_feat}",
                    "layer": "交互",
                    "kind": "inter2d_ramps",
                    "x": "sr",
                    "y": risk_feat,
                    "x_knots": [40.0, 70.0, 95.0],
                    "mono": -1,
                })

        # 2. 政务/高校后缀 × 列表/短页/首页/招投标/日常党建 负向扣回（防止政务水帖霸占 800+/900+）
        for gov_risk in (
            "pc_grp_list_index",
            "url_is_list_path",
            "is_short_lt300",
            "url_is_root",
            "url_is_transact_path",
            "url_is_routine_path",
        ):
            if gov_risk in T:
                terms.append({
                    "name": f"gov_x_{gov_risk}",
                    "layer": "交互",
                    "kind": "inter2d_ramps",
                    "x": "url_is_gov_or_edu",
                    "y": gov_risk,
                    "x_knots": [0.0, 1.0],
                    "mono": -1,
                })

        # 3. 高权威主体（高 sr / ow=1 / gov）× 文档百科/披露文件 正向激励（托举上市财报、交易所公告、标准指南进 900+）
        if "pc_grp_doc_encyc" in T:
            terms.append({
                "name": "sr_x_pc_grp_doc_encyc",
                "layer": "交互",
                "kind": "inter2d_ramps",
                "x": "sr",
                "y": "pc_grp_doc_encyc",
                "x_knots": [55.0, 85.0, 98.0],
                "mono": 1,
            })
        for pos_url in ("url_is_pdf_or_doc", "url_is_disclosure_path"):
            if pos_url in T:
                terms.append({
                    "name": f"auth_x_{pos_url}",
                    "layer": "交互",
                    "kind": "inter2d_ramps",
                    "x": "is_auth_site",
                    "y": pos_url,
                    "x_knots": [0.0, 1.0],
                    "mono": 1,
                })

    if mode == "ga2m_doc":
        terms.extend([
            {"name": "rule_formal", "layer": "页面", "kind": "linear", "mono": 1},
            {"name": "rule_transact", "layer": "页面", "kind": "linear", "mono": -1},
            {"name": "rule_routine", "layer": "页面", "kind": "linear", "mono": -1},
            {
                "name": "gov_x_rule_transact", "layer": "交互", "kind": "inter2d_ramps",
                "x": "url_is_gov_or_edu", "y": "rule_transact", "x_knots": [0.0, 1.0], "mono": -1,
            },
            {
                "name": "gov_x_rule_routine", "layer": "交互", "kind": "inter2d_ramps",
                "x": "url_is_gov_or_edu", "y": "rule_routine", "x_knots": [0.0, 1.0], "mono": -1,
            },
            {
                "name": "auth_x_rule_formal", "layer": "交互", "kind": "inter2d_ramps",
                "x": "is_auth_site", "y": "rule_formal", "x_knots": [0.0, 1.0], "mono": 1,
            },
        ])

    if mode == "oracle_d1" and semantic_cols:
        for sc_name in semantic_cols:
            if sc_name in T:
                terms.append({"name": sc_name, "layer": "页面", "kind": "linear", "mono": 0})

    return terms


def _eval_single_col(T: Dict[str, np.ndarray], c: ColSpec) -> np.ndarray:
    if c.kind == "linear":
        x = T[c.term]
        return np.where(np.isfinite(x), x, 0.0)
    if c.kind == "ramp":
        x = T[c.term]
        span = max(float(c.x_hi - c.x_lo), 1e-9)
        return np.where(np.isfinite(x), np.clip((x - float(c.x_lo)) / span, 0.0, 1.0), 0.0)
    if c.kind == "missing":
        return (~np.isfinite(T[c.term])).astype(float)
    if c.kind == "inter2d_ramp":
        xv = T[c.inter_x]
        yv = T[c.inter_y]
        ok = np.isfinite(xv) & np.isfinite(yv)
        span = max(float(c.x_hi - c.x_lo), 1e-9)
        xr = np.where(ok, np.clip((xv - float(c.x_lo)) / span, 0.0, 1.0), 0.0)
        yr = np.where(ok, np.clip(yv, 0.0, 1.0), 0.0)
        return xr * yr
    raise ValueError(f"Unknown ColSpec kind: {c.kind}")


def expand_and_filter_columns(
    terms: List[Dict[str, Any]],
    T: Dict[str, np.ndarray],
    train_idx: np.ndarray,
    min_col_support: int = 50,
) -> Tuple[List[ColSpec], List[Dict[str, Any]]]:
    """展开设计矩阵列，并在 train_idx 上过滤有效非零或非满分样本不足 min_col_support 的稀疏列。"""
    raw_cols: List[ColSpec] = []
    for t in terms:
        name = t["name"]
        if name in T and t["kind"] in ("linear", "ramps") and np.all(np.isnan(T[name][train_idx])):
            continue
        layer = t["layer"]
        kind = t["kind"]
        mono = int(t.get("mono", 0))
        lo = 0.0 if mono > 0 else None
        hi = 0.0 if mono < 0 else None

        if kind == "linear":
            raw_cols.append(ColSpec(term=name, layer=layer, kind="linear", lo=lo, hi=hi))
            if np.isnan(T[name][train_idx]).any():
                raw_cols.append(ColSpec(term=name, layer=layer, kind="missing"))
        elif kind == "ramps":
            knots = t["knots"]
            for i in range(len(knots) - 1):
                raw_cols.append(ColSpec(
                    term=name, layer=layer, kind="ramp", lo=lo, hi=hi,
                    x_lo=float(knots[i]), x_hi=float(knots[i + 1]), group_id=name,
                ))
            if np.isnan(T[name][train_idx]).any():
                raw_cols.append(ColSpec(term=name, layer=layer, kind="missing"))
        elif kind == "inter2d_ramps":
            xk = t["x_knots"]
            for i in range(len(xk) - 1):
                raw_cols.append(ColSpec(
                    term=name, layer=layer, kind="inter2d_ramp", lo=lo, hi=hi,
                    inter_x=t["x"], inter_y=t["y"],
                    x_lo=float(xk[i]), x_hi=float(xk[i + 1]), group_id=name,
                ))

    kept: List[ColSpec] = []
    dropped: List[Dict[str, Any]] = []
    n_tr = len(train_idx)
    eff_min = min(min_col_support, max(2, n_tr // 10)) if n_tr < min_col_support * 2 else min_col_support

    for c in raw_cols:
        arr = _eval_single_col(T, c)[train_idx]
        nnz = int(np.sum(np.abs(arr) > 1e-6))
        n_not_full = int(np.sum(arr < 1.0 - 1e-6))
        std_v = float(np.std(arr))
        if nnz < eff_min or n_not_full < eff_min or std_v < 1e-9:
            dropped.append({
                "col": c.label(),
                "layer": c.layer,
                "train_nonzero": nnz,
                "train_not_one": n_not_full,
            })
            continue
        kept.append(c)
    return kept, dropped


def build_design_matrix(T: Dict[str, np.ndarray], cols: List[ColSpec]) -> np.ndarray:
    n = len(next(iter(T.values())))
    Z = np.zeros((n, len(cols)), dtype=float)
    for j, c in enumerate(cols):
        Z[:, j] = _eval_single_col(T, c)
    return Z


# ================================================================ 3. 修复版 GAM/GA²M 训练与超参优选（支持单页档位联合损失）


@dataclass
class OrdinalFastGAM:
    cols: List[ColSpec]
    theta: np.ndarray
    col_scales: np.ndarray
    delta1: float
    delta2: float
    tau_site: float
    tau_page: float
    tau_inter: float
    tau_u: Optional[float]
    lam_tier: float = 0.0
    tier_kappa: Optional[float] = None
    tier_cuts: Optional[List[float]] = None
    u_host: Dict[str, float] = field(default_factory=dict)
    converged: bool = True
    n_iters: int = 0

    def score(self, T: Dict[str, np.ndarray]) -> np.ndarray:
        return build_design_matrix(T, self.cols) @ self.theta

    def score_matrix(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.theta


def compute_safe_column_scales(Z_used: np.ndarray) -> np.ndarray:
    """所有位于 [0, 1]（或 [-1, 1]）的二值、比例、单调折线列一律固定 scale = 1.0，绝不除以 sd！"""
    m = Z_used.shape[1]
    scales = np.ones(m, dtype=float)
    for j in range(m):
        col = Z_used[:, j]
        cmin, cmax = float(np.min(col)), float(np.max(col))
        if cmin >= -1.0 - 1e-6 and cmax <= 1.0 + 1e-6:
            scales[j] = 1.0
        else:
            sd = float(np.std(col))
            scales[j] = sd if sd > 1.0 else 1.0
    return scales


def fit_fast_gam(
    Z: np.ndarray,
    cols: List[ColSpec],
    ia: np.ndarray,
    ib: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
    hosts: Optional[np.ndarray] = None,
    tau_site: float = 1.5,
    tau_page: float = 1.0,
    tau_inter: float = 0.7,
    tau_u: Optional[float] = None,
    tier_idx: Optional[np.ndarray] = None,
    tier_y: Optional[np.ndarray] = None,
    lam_tier: float = 0.0,
) -> OrdinalFastGAM:
    """精确解析梯度 + L-BFGS-B 求解五档两两比较（可选联合单页五档标签）。"""
    w_arr = np.ones(len(y), dtype=float) if w is None else np.asarray(w, dtype=float)
    has_tier = (
        tier_idx is not None
        and tier_y is not None
        and len(tier_idx) > 0
        and lam_tier > 0.0
    )
    used_parts = [ia, ib] + ([tier_idx] if has_tier and tier_idx is not None else [])
    used = np.unique(np.concatenate(used_parts))
    scales = compute_safe_column_scales(Z[used])

    Zs = Z / scales
    D = Zs[ia] - Zs[ib]
    m = Zs.shape[1]

    inv_var = np.zeros(m, dtype=float)
    for j, c in enumerate(cols):
        tau = tau_site if c.layer == "站点" else (tau_inter if c.layer == "交互" else tau_page)
        inv_var[j] = 1.0 / (max(tau, 1e-4) ** 2)

    # 平滑正则：同一 ramp 家族内相邻斜率差轻轻拉齐，防止锯齿抖动
    smooth_pairs: List[Tuple[int, int]] = []
    by_grp: Dict[str, List[int]] = {}
    for j, c in enumerate(cols):
        if c.kind == "ramp" and c.group_id:
            by_grp.setdefault(c.group_id, []).append(j)
    for idxs in by_grp.values():
        for k in range(len(idxs) - 1):
            smooth_pairs.append((idxs[k], idxs[k + 1]))

    n_host = 0
    ha = hb = host_ids = None
    if hosts is not None and tau_u is not None and tau_u > 0:
        host_ids, inv = np.unique(np.concatenate([hosts[ia], hosts[ib]]), return_inverse=True)
        ha, hb = inv[: len(ia)], inv[len(ia) :]
        n_host = len(host_ids)
        inv_var_u = 1.0 / (tau_u ** 2)
    else:
        inv_var_u = 0.0

    if has_tier:
        assert tier_idx is not None and tier_y is not None
        Z_ti = Zs[tier_idx]
        w_ti = np.ones(len(tier_y), dtype=float)
        # 样本量归一化权重：使 lam_tier=1 表示“单页档位平均损失”与“两两比较平均损失”等权
        tier_weight_scale = float(lam_tier) * (float(w_arr.sum()) / max(float(w_ti.sum()), 1.0))
        n_extra = 2 + 5  # (a1, a2) + (b_kt, b_c0, b_c1, b_c2, b_c3)
    else:
        Z_ti = None
        w_ti = None
        tier_weight_scale = 0.0
        n_extra = 2

    bounds: List[Tuple[Optional[float], Optional[float]]] = [(c.lo, c.hi) for c in cols]
    bounds += [(None, None)] * n_host
    bounds += [(-5.0, 3.0), (-5.0, 3.0)]
    if has_tier:
        bounds += [(-4.0, 4.0), (-30.0, 30.0), (-5.0, 4.0), (-5.0, 4.0), (-5.0, 4.0)]

    x0 = np.zeros(m + n_host + n_extra, dtype=float)
    idx_pair = m + n_host
    x0[idx_pair] = math.log(0.45)
    x0[idx_pair + 1] = math.log(0.90)
    if has_tier:
        x0[idx_pair + 2] = 0.0   # b_kt
        x0[idx_pair + 3] = -1.0  # c1
        x0[idx_pair + 4] = 0.0   # log(c2 - c1)
        x0[idx_pair + 5] = 0.0   # log(c3 - c2)
        x0[idx_pair + 6] = 0.0   # log(c4 - c3)

    smooth_alpha = 0.15

    def obj(p: np.ndarray) -> Tuple[float, np.ndarray]:
        th = p[:m]
        a1, a2 = float(p[idx_pair]), float(p[idx_pair + 1])
        d = D @ th
        if n_host:
            u = p[m:idx_pair]
            d = d + u[ha] - u[hb]

        nll, gd, ga1, ga2 = ordinal_pairwise_nll_and_grad(d, y, w_arr, a1, a2)
        reg = 0.5 * float(np.dot(inv_var, th * th))
        g_th = D.T @ gd + inv_var * th

        for j1, j2 in smooth_pairs:
            df = th[j1] - th[j2]
            reg += 0.5 * smooth_alpha * (df * df)
            g_th[j1] += smooth_alpha * df
            g_th[j2] -= smooth_alpha * df

        parts = [g_th]
        if n_host:
            u = p[m:idx_pair]
            reg += 0.5 * inv_var_u * float(np.dot(u, u))
            g_u = (np.bincount(ha, weights=gd, minlength=n_host) - np.bincount(hb, weights=gd, minlength=n_host)) + inv_var_u * u
            parts.append(g_u)

        parts.append(np.array([ga1, ga2], dtype=float))

        total_loss = nll + reg
        if has_tier and Z_ti is not None and w_ti is not None and tier_y is not None:
            b_kt = float(p[idx_pair + 2])
            b_cuts = p[idx_pair + 3 : idx_pair + 7]
            s_ti = Z_ti @ th
            t_nll, gs_ti, gb_kt, gb_cuts = ordinal_tier_nll_and_grad(s_ti, tier_y, w_ti, b_kt, b_cuts)
            total_loss += tier_weight_scale * t_nll
            parts[0] = parts[0] + tier_weight_scale * (Z_ti.T @ gs_ti)
            parts.append(tier_weight_scale * np.concatenate([[gb_kt], gb_cuts]))

        return total_loss, np.concatenate(parts)

    res = minimize(
        obj,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 4000, "maxfun": 40000, "ftol": 1e-11},
    )
    th_orig = res.x[:m] / scales
    d1 = math.exp(float(res.x[idx_pair]))
    d2 = d1 + math.exp(float(res.x[idx_pair + 1]))
    u_dict = (
        {str(host_ids[i]): float(res.x[m + i]) for i in range(n_host)}
        if n_host and host_ids is not None
        else {}
    )
    t_kappa = None
    t_cuts = None
    if has_tier:
        t_kappa = math.exp(float(res.x[idx_pair + 2]))
        c1 = float(res.x[idx_pair + 3])
        c2 = c1 + math.exp(float(res.x[idx_pair + 4]))
        c3 = c2 + math.exp(float(res.x[idx_pair + 5]))
        c4 = c3 + math.exp(float(res.x[idx_pair + 6]))
        t_cuts = [round(c1, 6), round(c2, 6), round(c3, 6), round(c4, 6)]

    return OrdinalFastGAM(
        cols=cols,
        theta=th_orig,
        col_scales=scales,
        delta1=d1,
        delta2=d2,
        tau_site=tau_site,
        tau_page=tau_page,
        tau_inter=tau_inter,
        tau_u=tau_u,
        lam_tier=lam_tier,
        tier_kappa=t_kappa,
        tier_cuts=t_cuts,
        u_host=u_dict,
        converged=bool(res.success),
        n_iters=int(res.nit),
    )


def tune_fast_gam(
    Z: np.ndarray,
    cols: List[ColSpec],
    ia_tr: np.ndarray,
    ib_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    ia_dev: np.ndarray,
    ib_dev: np.ndarray,
    y_dev: np.ndarray,
    w_dev: np.ndarray,
    hosts: np.ndarray,
    grid: Optional[List[Tuple[float, float, float, Optional[float]]]] = None,
    tier_idx: Optional[np.ndarray] = None,
    tier_y: Optional[np.ndarray] = None,
    lam_tier: float = 0.0,
) -> Tuple[OrdinalFastGAM, List[Dict[str, Any]]]:
    """在 Dev 集上优选 (tau_site, tau_page, tau_inter, tau_u)，显式包含 tau_u=None 与小 tau_u 对照。"""
    if grid is None:
        grid = [
            (2.0, 1.2, 0.8, None),
            (3.0, 1.5, 1.0, None),
            (2.0, 1.2, 0.8, 0.35),
            (3.0, 1.5, 1.0, 0.50),
            (1.2, 0.8, 0.5, None),
        ]
    best_model: Optional[OrdinalFastGAM] = None
    best_ll = float("inf")
    history: List[Dict[str, Any]] = []

    for ts, tp, ti, tu in grid:
        m = fit_fast_gam(
            Z, cols, ia_tr, ib_tr, y_tr, w_tr, hosts,
            ts, tp, ti, tu, tier_idx=tier_idx, tier_y=tier_y, lam_tier=lam_tier,
        )
        d_dev = (Z[ia_dev] - Z[ib_dev]) @ m.theta
        ll = ordinal_logloss(d_dev, y_dev, m.delta1, m.delta2, w_dev)
        keep = y_dev != 0
        dir_acc = float(np.mean(np.where(d_dev[keep] == 0, 0.5, (d_dev[keep] > 0) == (y_dev[keep] > 0)))) if np.any(keep) else 0.0
        history.append({
            "tau_site": ts, "tau_page": tp, "tau_inter": ti, "tau_u": tu,
            "lam_tier": lam_tier,
            "converged": m.converged, "n_iters": m.n_iters,
            "dev_logloss": round(ll, 5), "dev_dir_acc": round(dir_acc, 4),
            "delta1": round(m.delta1, 4), "delta2": round(m.delta2, 4),
            "max_abs_theta": round(float(np.max(np.abs(m.theta))) if len(m.theta) else 0.0, 4),
        })
        if ll < best_ll:
            best_ll = ll
            best_model = m
    assert best_model is not None
    return best_model, history


# ================================================================ 4. 现网原公式只改常数拟合器（legacy_refit，零手工转表）


LEGACY_CHAIN: List[Tuple[int, float]] = [
    (10, 0.7), (19, 0.8), (13, 0.6), (18, 0.9), (16, 0.8), (33, 0.7), (24, 0.6),
    (38, 0.6), (22, 0.7), (11, 0.9), (26, 0.6), (29, 0.9), (32, 0.8),
]
LEGACY_NAMES: List[str] = (
    ["w_dr", "w_ow", "floor_pc20"]
    + [f"pc_factor_{b}" for b, _ in LEGACY_CHAIN]
    + ["len_lt300", "len_300_500", "adc_eq2_add", "adc_eq3_add"]
)
LEGACY_ONLINE = np.array(
    [12.0, 4.0, 60.0] + [f for _, f in LEGACY_CHAIN] + [0.8, 0.9, 10.0, 15.0],
    dtype=float,
)
LEGACY_LOWER = np.array([0.0, 0.0, 0.0] + [0.1] * 13 + [0.1, 0.1, 0.0, 0.0], dtype=float)
LEGACY_UPPER = np.array([60.0, 60.0, 90.0] + [1.5] * 13 + [1.5, 1.5, 60.0, 60.0], dtype=float)


def prepare_legacy_arrays(T: Dict[str, np.ndarray], urls: Sequence[str], use_double_div_spr: bool = True) -> Dict[str, np.ndarray]:
    pc = T["__raw_pc__"].astype(np.int64)
    n = pc.size
    news = np.array(["news" in u.lower() for u in urls], dtype=bool)
    user = np.array([("/u/" in u) or ("/user/" in u) for u in urls], dtype=bool)
    cat = np.full(n, -1, dtype=int)
    for k in range(len(LEGACY_CHAIN) - 1, -1, -1):
        b = LEGACY_CHAIN[k][0]
        hit = ((pc >> b) & 1) == 1
        if b == 11:
            hit = hit | news
        elif b == 26:
            hit = hit | user
        cat[hit] = k
    spr_sr = T["spr_sr"] if use_double_div_spr else T["__spr_sr_single__"]
    return {
        "spr_sr": np.nan_to_num(spr_sr, nan=0.25),
        "dr": np.nan_to_num(T["dr"], nan=1.0 / 3.0),
        "ow": np.nan_to_num(T["ow"], nan=0.0),
        "adc": np.nan_to_num(T["adc_raw"], nan=0.0),
        "is20": ((pc >> 20) & 1) == 1,
        "cat": cat,
        "text_len": np.nan_to_num(T["pure_text_len"], nan=0.0),
    }


def score_legacy_formula(F: Dict[str, np.ndarray], v: np.ndarray) -> np.ndarray:
    fac = v[3:16]
    s = 60.0 * F["spr_sr"] + v[0] * F["dr"] + v[1] * F["ow"]
    page = np.where(F["cat"] >= 0, fac[np.maximum(F["cat"], 0)], 1.0)
    adj = np.where(F["is20"], np.maximum(s, v[2]), s * page)
    s = np.where(F["adc"] < 2, adj, s)
    s = s * np.where(F["text_len"] < 300, v[16], np.where(F["text_len"] < 500, v[17], 1.0))
    return s + np.where(F["adc"] == 2, v[18], 0.0) + np.where(F["adc"] == 3, v[19], 0.0)


def fit_legacy_refit(
    T: Dict[str, np.ndarray],
    urls: Sequence[str],
    ia_tr: np.ndarray,
    ib_tr: np.ndarray,
    y_tr: np.ndarray,
    ia_dev: np.ndarray,
    ib_dev: np.ndarray,
    y_dev: np.ndarray,
    min_cat_pages: int = 30,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """自动核对线上公式算分口径，并在 Dev 上优选 (tau, link) 重拟现网 20 个常数。"""
    F_dbl = prepare_legacy_arrays(T, urls, use_double_div_spr=True)
    F_sgl = prepare_legacy_arrays(T, urls, use_double_div_spr=False)

    npv_ori = T["__npv_ori__"]
    ok_ori = np.isfinite(npv_ori)
    use_dbl = True
    align_info: Dict[str, Any] = {"has_npv_ori": bool(np.any(ok_ori))}
    if np.sum(ok_ori) >= 20:
        s_dbl = score_legacy_formula(F_dbl, LEGACY_ONLINE)[ok_ori]
        s_sgl = score_legacy_formula(F_sgl, LEGACY_ONLINE)[ok_ori]
        ref = npv_ori[ok_ori]
        r_dbl = float(spearmanr(s_dbl, ref).statistic or 0.0)
        r_sgl = float(spearmanr(s_sgl, ref).statistic or 0.0)
        close_dbl = float(np.mean(np.abs(s_dbl - ref) < 0.05))
        close_sgl = float(np.mean(np.abs(s_sgl - ref) < 0.05))
        use_dbl = (close_dbl >= close_sgl) and (r_dbl >= r_sgl - 1e-4)
        align_info.update({
            "use_double_div_spr": use_dbl,
            "spearman_double_div": round(r_dbl, 5),
            "spearman_single_div": round(r_sgl, 5),
            "exact_005_rate_double_div": round(close_dbl, 4),
            "exact_005_rate_single_div": round(close_sgl, 4),
        })

    F = F_dbl if use_dbl else F_sgl
    used = np.unique(np.concatenate([ia_tr, ib_tr]))
    keep_idx: List[int] = []
    frozen_names: List[str] = []
    for j in range(len(LEGACY_ONLINE)):
        if 3 <= j < 16 and int(np.sum(F["cat"][used] == (j - 3))) < min_cat_pages:
            frozen_names.append(LEGACY_NAMES[j])
            continue
        if j == 2 and int(np.sum(F["is20"][used])) < min_cat_pages:
            frozen_names.append(LEGACY_NAMES[j])
            continue
        if j in (18, 19) and int(np.sum(F["adc"][used] == (j - 16))) < min_cat_pages:
            frozen_names.append(LEGACY_NAMES[j])
            continue
        keep_idx.append(j)
    free = np.array(keep_idx, dtype=int)

    # y_tr in {-2,-1,0,1,2} -> shift to {0,1,2,3,4}
    y_tr_04 = (y_tr + 2).astype(int)
    idx_ar = np.arange(len(y_tr_04))

    def fit_one(tau: float, link: str) -> Tuple[np.ndarray, bool, int]:
        x0 = np.concatenate([LEGACY_ONLINE[free], [0.0, -0.8, -0.4]])
        bnds = list(zip(LEGACY_LOWER[free], LEGACY_UPPER[free])) + [(-5.0, 5.0), (-5.0, 4.0), (-5.0, 4.0)]

        def loss_fn(x: np.ndarray) -> float:
            v = LEGACY_ONLINE.copy()
            v[free] = x[: free.size]
            kappa = math.exp(float(x[free.size]))
            d1 = math.exp(float(x[free.size + 1]))
            d2 = d1 + math.exp(float(x[free.size + 2]))
            sc = score_legacy_formula(F, v)
            z = np.log(np.maximum(sc, 1e-4)) if link == "log" else (sc / 15.0)
            dz = kappa * (z[ia_tr] - z[ib_tr])
            cuts = np.array([-d2, -d1, d1, d2])
            cum = expit(dz[:, None] - cuts[None, :])
            cum = np.column_stack([np.ones(dz.size), cum, np.zeros(dz.size)])
            p = cum[idx_ar, y_tr_04] - cum[idx_ar, y_tr_04 + 1]
            out = float(-np.mean(np.log(np.clip(p, 1e-12, None))))
            if math.isfinite(tau):
                out += 0.01 * float(np.mean(((v[free] - LEGACY_ONLINE[free]) / (tau * LEGACY_ONLINE[free])) ** 2))
            return out

        res = minimize(loss_fn, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 500})
        v_fit = LEGACY_ONLINE.copy()
        v_fit[free] = res.x[: free.size]
        return v_fit, bool(res.success), int(res.nit)

    grid_results: List[Dict[str, Any]] = []
    best_v = LEGACY_ONLINE.copy()
    best_dev_acc = -1.0
    best_cfg: Dict[str, Any] = {}
    keep_dev = y_dev != 0

    for link in ("log", "raw"):
        for tau in (0.5, 1.5, float("inf")):
            v_cand, ok, nit = fit_one(tau, link)
            s_cand = score_legacy_formula(F, v_cand)
            d_tr = s_cand[ia_tr] - s_cand[ib_tr]
            m_tr = y_tr != 0
            tr_acc = float(np.mean(np.where(d_tr[m_tr] == 0, 0.5, (d_tr[m_tr] > 0) == (y_tr[m_tr] > 0))))
            d_dv = s_cand[ia_dev] - s_cand[ib_dev]
            dv_acc = float(np.mean(np.where(d_dv[keep_dev] == 0, 0.5, (d_dv[keep_dev] > 0) == (y_dev[keep_dev] > 0))))
            row = {
                "link": link,
                "tau": "inf" if not math.isfinite(tau) else tau,
                "converged": ok,
                "iters": nit,
                "train_dir_acc": round(tr_acc, 4),
                "dev_dir_acc": round(dv_acc, 4),
            }
            grid_results.append(row)
            if dv_acc > best_dev_acc:
                best_dev_acc = dv_acc
                best_v = v_cand
                best_cfg = row

    consts_table = [
        {
            "name": LEGACY_NAMES[j],
            "online": round(float(LEGACY_ONLINE[j]), 4),
            "fitted": round(float(best_v[j]), 4),
            "frozen": LEGACY_NAMES[j] in frozen_names,
        }
        for j in range(len(LEGACY_ONLINE))
    ]
    return score_legacy_formula(F, best_v), {
        "online_score_alignment": align_info,
        "selected": best_cfg,
        "grid_history": grid_results,
        "frozen_constants": frozen_names,
        "constants_table": consts_table,
        "fitted_vector": [float(x) for x in best_v],
        "use_double_div_spr": use_dbl,
    }


# ================================================================ 5. 受控现网乘法升级版（legacy_refit_v2：护高端边界 + 头部提权 + 3项纯降权 + 支持五档联合）

LEGACY_V2_NAMES: List[str] = (
    ["w_dr", "w_ow", "floor_pc20"]
    + [f"pc_factor_{b}" for b, _ in LEGACY_CHAIN]
    + [
        "len_lt300", "len_300_500", "adc_eq2_add", "adc_eq3_extra",
        "extra_pc_neg_factor", "ugc_or_list_url_factor", "transact_url_factor",
    ]
)
LEGACY_V2_ONLINE = np.array(
    [12.0, 4.0, 60.0] + [f for _, f in LEGACY_CHAIN] + [0.8, 0.9, 10.0, 5.0, 1.0, 1.0, 1.0],
    dtype=float,
)
# 严格护高端边界：w_ow <= 12、adc 合理有界、所有页面与字数系数严格 <= 1.0（只降权不倒加分）
LEGACY_V2_LOWER = np.array(
    [0.0, 2.0, 25.0] + [0.30] * 13 + [0.45, 0.65, 4.0, 0.0, 0.30, 0.30, 0.30],
    dtype=float,
)
LEGACY_V2_UPPER = np.array(
    [18.0, 12.0, 65.0] + [1.00] * 13 + [1.00, 1.00, 15.0, 10.0, 1.00, 1.00, 1.00],
    dtype=float,
)


def prepare_legacy_v2_arrays(
    T: Dict[str, np.ndarray],
    urls: Sequence[str],
    use_double_div_spr: bool = True,
) -> Dict[str, np.ndarray]:
    F = prepare_legacy_arrays(T, urls, use_double_div_spr=use_double_div_spr)
    pc = T["__raw_pc__"].astype(np.int64)
    # 现网已有但老公式闲置的高价值负面 pc 位：bit43 影子索引 / bit37 商品列表 / bit39,41 风控过滤
    extra_pc_neg = (
        (((pc >> 43) & 1) == 1)
        | (((pc >> 37) & 1) == 1)
        | (((pc >> 39) & 1) == 1)
        | (((pc >> 41) & 1) == 1)
    )
    # 明显列表/索引页（即使 adc>=2 也不再绝对豁免）
    severe_list = (((pc >> 10) & 1) == 1) | (((pc >> 24) & 1) == 1) | extra_pc_neg
    ugc_or_list_url = (T["url_is_ugc_sub"] > 0.5) | (T["url_is_list_path"] > 0.5)
    transact_url = T["url_is_transact_path"] > 0.5
    F.update({
        "extra_pc_neg": extra_pc_neg,
        "severe_list": severe_list,
        "ugc_or_list_url": ugc_or_list_url,
        "transact_url": transact_url,
    })
    return F


def score_legacy_v2_formula(F: Dict[str, np.ndarray], v: np.ndarray) -> np.ndarray:
    fac = v[3:16]
    s = 60.0 * F["spr_sr"] + v[0] * F["dr"] + v[1] * F["ow"]
    page = np.where(F["cat"] >= 0, fac[np.maximum(F["cat"], 0)], 1.0)
    adj = np.where(F["is20"], np.maximum(s, v[2]), s * page)
    # adc<2 走完整老 pc 链；adc>=2 仅放开对明显列表/索引页的降权（破除水页免死金牌）
    s = np.where(F["adc"] < 2, adj, np.where(F["severe_list"], s * np.minimum(page, v[20]), s))
    # 3 项纯降权乘法补丁（<= 1.0，对正常权威正文页恒乘 1.0 零伤害）
    s = s * np.where(F["extra_pc_neg"] & (F["adc"] < 2), v[20], 1.0)
    s = s * np.where(F["ugc_or_list_url"], v[21], 1.0)
    s = s * np.where(F["transact_url"], v[22], 1.0)
    # 字数降权
    s = s * np.where(F["text_len"] < 300, v[16], np.where(F["text_len"] < 500, v[17], 1.0))
    # adc 加分（adc=3 = adc_eq2 + extra，保证严格单调）
    adc2 = v[18]
    adc3 = v[18] + v[19]
    return s + np.where(F["adc"] == 2, adc2, 0.0) + np.where(F["adc"] == 3, adc3, 0.0)


def fit_legacy_refit_v2(
    T: Dict[str, np.ndarray],
    urls: Sequence[str],
    ia_tr: np.ndarray,
    ib_tr: np.ndarray,
    y_tr: np.ndarray,
    ia_dev: np.ndarray,
    ib_dev: np.ndarray,
    y_dev: np.ndarray,
    w_tr: Optional[np.ndarray] = None,
    tier_idx: Optional[np.ndarray] = None,
    tier_y: Optional[np.ndarray] = None,
    lam_tier: float = 0.0,
    use_double_div_spr: bool = True,
    min_cat_pages: int = 30,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """受控现网乘法升级版拟合器（支持头部提权 w_tr 与 Stage 2 五档联合微调）。"""
    F = prepare_legacy_v2_arrays(T, urls, use_double_div_spr=use_double_div_spr)
    w_arr = np.ones(len(y_tr), dtype=float) if w_tr is None else np.asarray(w_tr, dtype=float)
    w_arr = w_arr / max(float(np.mean(w_arr)), 1e-12)
    has_tier = tier_idx is not None and tier_y is not None and len(tier_idx) > 0 and lam_tier > 0.0

    used_parts = [ia_tr, ib_tr] + ([tier_idx] if has_tier and tier_idx is not None else [])
    used = np.unique(np.concatenate(used_parts))
    keep_idx: List[int] = []
    frozen_names: List[str] = []
    for j in range(len(LEGACY_V2_ONLINE)):
        if 3 <= j < 16 and int(np.sum(F["cat"][used] == (j - 3))) < min_cat_pages:
            frozen_names.append(LEGACY_V2_NAMES[j])
            continue
        if j == 2 and int(np.sum(F["is20"][used])) < min_cat_pages:
            frozen_names.append(LEGACY_V2_NAMES[j])
            continue
        if j == 18 and int(np.sum(F["adc"][used] >= 2)) < min_cat_pages:
            frozen_names.append(LEGACY_V2_NAMES[j])
            continue
        if j == 19 and int(np.sum(F["adc"][used] == 3)) < min_cat_pages:
            frozen_names.append(LEGACY_V2_NAMES[j])
            continue
        if j == 20 and int(np.sum(F["extra_pc_neg"][used])) < min_cat_pages:
            frozen_names.append(LEGACY_V2_NAMES[j])
            continue
        if j == 21 and int(np.sum(F["ugc_or_list_url"][used])) < min_cat_pages:
            frozen_names.append(LEGACY_V2_NAMES[j])
            continue
        if j == 22 and int(np.sum(F["transact_url"][used])) < min_cat_pages:
            frozen_names.append(LEGACY_V2_NAMES[j])
            continue
        keep_idx.append(j)
    free = np.array(keep_idx, dtype=int)

    y_tr_04 = (y_tr + 2).astype(int)
    idx_ar = np.arange(len(y_tr_04))

    def fit_one(tau: float, link: str) -> Tuple[np.ndarray, bool, int]:
        n_extra = 3 + (5 if has_tier else 0)
        x0_tail = [0.0, -0.8, -0.4] + ([0.0, 2.0, 0.0, 0.0, 0.0] if has_tier else [])
        x0 = np.concatenate([LEGACY_V2_ONLINE[free], x0_tail])
        bnds = list(zip(LEGACY_V2_LOWER[free], LEGACY_V2_UPPER[free])) + [(-5.0, 5.0), (-5.0, 4.0), (-5.0, 4.0)]
        if has_tier:
            bnds += [(-4.0, 4.0), (-30.0, 30.0), (-5.0, 4.0), (-5.0, 4.0), (-5.0, 4.0)]

        def loss_fn(x: np.ndarray) -> float:
            v = LEGACY_V2_ONLINE.copy()
            v[free] = x[: free.size]
            kappa = math.exp(float(x[free.size]))
            d1 = math.exp(float(x[free.size + 1]))
            d2 = d1 + math.exp(float(x[free.size + 2]))
            sc = score_legacy_v2_formula(F, v)
            z = np.log(np.maximum(sc, 1e-4)) if link == "log" else (sc / 15.0)
            dz = kappa * (z[ia_tr] - z[ib_tr])
            cuts = np.array([-d2, -d1, d1, d2])
            cum = expit(dz[:, None] - cuts[None, :])
            cum = np.column_stack([np.ones(dz.size), cum, np.zeros(dz.size)])
            p = cum[idx_ar, y_tr_04] - cum[idx_ar, y_tr_04 + 1]
            out = float(-np.average(np.log(np.clip(p, 1e-12, None)), weights=w_arr))
            if has_tier and tier_idx is not None and tier_y is not None:
                kt = math.exp(float(x[free.size + 3]))
                c1 = float(x[free.size + 4])
                c2 = c1 + math.exp(float(x[free.size + 5]))
                c3 = c2 + math.exp(float(x[free.size + 6]))
                c4 = c3 + math.exp(float(x[free.size + 7]))
                tcuts = np.array([c1, c2, c3, c4])
                tcum = expit(kt * z[tier_idx, None] - tcuts[None, :])
                tcum = np.column_stack([np.ones(len(tier_idx)), tcum, np.zeros(len(tier_idx))])
                tp = tcum[np.arange(len(tier_idx)), tier_y] - tcum[np.arange(len(tier_idx)), tier_y + 1]
                out += float(lam_tier) * float(-np.mean(np.log(np.clip(tp, 1e-12, None))))
            if math.isfinite(tau):
                scale_ref = np.maximum(LEGACY_V2_ONLINE[free], 1.0)
                out += 0.05 * float(np.mean(((v[free] - LEGACY_V2_ONLINE[free]) / (tau * scale_ref)) ** 2))
            return out

        res = minimize(loss_fn, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 600})
        v_fit = LEGACY_V2_ONLINE.copy()
        v_fit[free] = res.x[: free.size]
        return v_fit, bool(res.success), int(res.nit)

    grid_results: List[Dict[str, Any]] = []
    best_v = LEGACY_V2_ONLINE.copy()
    best_dev_acc = -1.0
    best_cfg: Dict[str, Any] = {}
    keep_dev = y_dev != 0

    for link in ("log", "raw"):
        for tau in (0.5, 1.0, 2.0):
            v_cand, ok, nit = fit_one(tau, link)
            s_cand = score_legacy_v2_formula(F, v_cand)
            d_dv = s_cand[ia_dev] - s_cand[ib_dev]
            dv_acc = float(np.mean(np.where(d_dv[keep_dev] == 0, 0.5, (d_dv[keep_dev] > 0) == (y_dev[keep_dev] > 0))))
            row = {
                "link": link, "tau": tau, "converged": ok, "iters": nit,
                "dev_dir_acc": round(dv_acc, 4),
            }
            grid_results.append(row)
            if dv_acc > best_dev_acc:
                best_dev_acc = dv_acc
                best_v = v_cand
                best_cfg = row

    consts_table = [
        {
            "name": LEGACY_V2_NAMES[j],
            "online": round(float(LEGACY_V2_ONLINE[j]), 4),
            "fitted": round(float(best_v[j]), 4),
            "bounds": [float(LEGACY_V2_LOWER[j]), float(LEGACY_V2_UPPER[j])],
            "frozen": LEGACY_V2_NAMES[j] in frozen_names,
        }
        for j in range(len(LEGACY_V2_ONLINE))
    ]
    return score_legacy_v2_formula(F, best_v), {
        "selected": best_cfg,
        "grid_history": grid_results,
        "frozen_constants": frozen_names,
        "constants_table": consts_table,
        "fitted_vector": [float(x) for x in best_v],
        "use_double_div_spr": use_double_div_spr,
    }

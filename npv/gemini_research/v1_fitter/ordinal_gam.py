#!/usr/bin/env python3
"""原生五档有序对比模型（Cumulative Ordinal Pairwise Logit）与白盒 GA²M / 浅层树上限对比。

核心数学（不绑定旧公式 60/12/4 先验，专为 v2.1.1-final 五档真实 20k 数据设计）：
  y ∈ {-2 (B_much), -1 (B_slight), 0 (tie), +1 (A_slight), +2 (A_much)}
  对称正阈值 0 < δ1 < δ2，参数化为 δ1 = exp(a1), δ2 = δ1 + exp(a2)
  P(+2|d) = σ(d - δ2)
  P(+1|d) = σ(d - δ1) - σ(d - δ2)
  P( 0|d) = σ(d + δ1) - σ(d - δ1)
  P(-1|d) = σ(d + δ2) - σ(d + δ1)
  P(-2|d) = 1 - σ(d + δ2) = σ(-d - δ2)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------- 1. 数值稳定五档有序对比似然


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _log_diff_sigmoid(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """精确且数值稳定地计算 log(σ(u) - σ(v)) 及其对 u, v 的偏导，要求 u > v。

    恒等式：σ(u) - σ(v) = (1 - exp(-(u-v))) / ((1 + exp(-u)) * (1 + exp(v)))
    所以：log P = log(-expm1(-(u-v))) - softplus(-u) - softplus(v)
          ∂logP/∂u = 1/expm1(u-v) + σ(-u)
          ∂logP/∂v = -1/expm1(u-v) - σ(v)
    """
    gap = np.maximum(u - v, 1e-12)
    log_num = np.log(-np.expm1(-gap))
    log_p = log_num - _softplus(-u) - _softplus(v)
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
    """计算五档有序对比的加权负对数似然，及对 (d, a1, a2) 的精确梯度。"""
    delta1 = math.exp(a1)
    gap12 = math.exp(a2)
    delta2 = delta1 + gap12

    ll = np.zeros_like(d, dtype=float)
    gd = np.zeros_like(d, dtype=float)  # ∂ll / ∂d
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
        u, v = dm - delta1, dm - delta2
        lp, du, dv = _log_diff_sigmoid(u, v)
        ll[m_p1] = lp
        gd[m_p1] = du + dv
        wm = w[m_p1]
        g_d1 += float(-np.dot(wm, du))
        g_d2 += float(-np.dot(wm, dv))

    m_0 = y == 0
    if np.any(m_0):
        dm = d[m_0]
        u, v = dm + delta1, dm - delta1
        lp, du, dv = _log_diff_sigmoid(u, v)
        ll[m_0] = lp
        gd[m_0] = du + dv
        wm = w[m_0]
        g_d1 += float(np.dot(wm, du - dv))

    m_m1 = y == -1
    if np.any(m_m1):
        dm = d[m_m1]
        u, v = dm + delta2, dm + delta1
        lp, du, dv = _log_diff_sigmoid(u, v)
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
    grad_d = -(w * gd)  # ∂nll / ∂d
    grad_a1 = -(g_d1 + g_d2) * delta1
    grad_a2 = -g_d2 * gap12
    return nll, grad_d, grad_a1, grad_a2


def ordinal_logloss(d: np.ndarray, y: np.ndarray, delta1: float, delta2: float, w: Optional[np.ndarray] = None) -> float:
    """给定固定阈值 (delta1, delta2) 的平均五档负对数似然。"""
    w_arr = np.ones(len(y), dtype=float) if w is None else np.asarray(w, dtype=float)
    a1 = math.log(max(delta1, 1e-6))
    a2 = math.log(max(delta2 - delta1, 1e-6))
    nll, _, _, _ = ordinal_pairwise_nll_and_grad(d, y, w_arr, a1, a2)
    return nll / max(float(w_arr.sum()), 1e-12)


def fit_scalar_ordinal_scale(scores: np.ndarray, ia: np.ndarray, ib: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> Tuple[float, float, float, float]:
    """为任意基线打分（如现网旧 npv 或树模型分）拟合最优尺度 κ 与 (δ1, δ2)，给出公平的五档 LogLoss。"""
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


# ---------------------------------------------------------------- 2. 自动分段与 1D/2D GA²M 设计矩阵


@dataclass
class ColSpec:
    term: str
    layer: str              # "站点" | "页面" | "交互"
    kind: str               # "linear" | "step" | "missing" | "inter2d"
    lo: Optional[float] = None
    hi: Optional[float] = None
    edge: Optional[float] = None
    inter_x: Optional[str] = None
    inter_y: Optional[str] = None
    x_edge: Optional[float] = None
    y_edge: Optional[float] = None
    group_id: str = ""      # 用于分段曲线平滑正则（相邻 step 差分惩罚）


def auto_knots(values: np.ndarray, n_knots: int = 5, round_digits: int = 1, fixed: Optional[List[float]] = None) -> List[float]:
    """数据驱动等频分位自动探拐点，并规整为可读断点。"""
    if fixed is not None:
        return list(fixed)
    v = values[np.isfinite(values)]
    if len(v) < 20:
        return []
    qs = np.linspace(1.0 / (n_knots + 1), n_knots / (n_knots + 1), n_knots)
    raw = np.quantile(v, qs)
    edges = sorted({round(float(x), round_digits) for x in raw})
    return edges


def build_gam_spec(
    T: Dict[str, np.ndarray],
    train_idx: np.ndarray,
    mode: str = "ga2m",
    active_pc_bits: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """根据 mode ('legacy_reweight' | 'gam' | 'ga2m') 构建特征项规格。"""
    terms: List[Dict[str, Any]] = []

    if mode == "legacy_reweight":
        # V1-a：仅用原 Java 涉及的特征族，重新科学拟合权重
        terms = [
            {"name": "spr_sr", "layer": "站点", "kind": "linear", "mono": 1},
            {"name": "dr", "layer": "站点", "kind": "linear", "mono": 1},
            {"name": "ow", "layer": "站点", "kind": "linear", "mono": 1},
            {"name": "adc_ge2", "layer": "站点", "kind": "linear", "mono": 1},
            {"name": "adc_eq3", "layer": "站点", "kind": "linear", "mono": 1},
            {"name": "is_short_lt300", "layer": "页面", "kind": "linear", "mono": -1},
            {"name": "log_text_len", "layer": "页面", "kind": "steps", "edges": [math.log1p(300), math.log1p(500)], "mono": 1},
            {"name": "url_is_news_path", "layer": "页面", "kind": "linear", "mono": 0},
            {"name": "url_is_user_path", "layer": "页面", "kind": "linear", "mono": -1},
        ]
        legacy_set = {20, 10, 19, 13, 18, 16, 33, 24, 38, 22, 11, 26, 29, 32}
        for b in sorted(legacy_set):
            k = f"pc_bit_{b}"
            if k in T and float(np.nansum(T[k][train_idx])) >= 10:
                mono = 1 if b == 20 else 0
                terms.append({"name": k, "layer": "页面", "kind": "linear", "mono": mono})
        return terms

    # V1-b1 (GAM) 与 V1-b2 (GA²M)：全量现网特征 + Mundlak 站点分解 + 35位 pc + ugcq + URL
    sr_edges = [15.0, 30.0, 45.0, 60.0, 75.0, 88.0]
    spr_edges = auto_knots(T["spr_norm"][train_idx], n_knots=5, round_digits=2)
    h_len_edges = auto_knots(T["host_mean_log_len"][train_idx], n_knots=4, round_digits=2)
    d_len_edges = auto_knots(T["page_delta_log_len"][train_idx], n_knots=5, round_digits=2)

    terms.extend([
        # 站点层
        {"name": "sr", "layer": "站点", "kind": "steps", "edges": sr_edges, "mono": 1},
        {"name": "spr_norm", "layer": "站点", "kind": "steps", "edges": spr_edges or [0.1, 0.25, 0.4, 0.6, 0.8], "mono": 1},
        {"name": "dr", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "ow", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "adc_ge2", "layer": "站点", "kind": "linear", "mono": 1},
        {"name": "adc_eq3", "layer": "站点", "kind": "linear", "mono": 0},
        {"name": "url_is_gov", "layer": "站点", "kind": "linear", "mono": 0},
        {"name": "url_is_edu", "layer": "站点", "kind": "linear", "mono": 0},
        {"name": "url_is_ugc_sub", "layer": "站点", "kind": "linear", "mono": -1},
        {"name": "host_mean_log_len", "layer": "站点", "kind": "steps", "edges": h_len_edges or [5.0, 6.0, 7.0, 8.0], "mono": 0},
        {"name": "host_list_ratio", "layer": "站点", "kind": "linear", "mono": -1},
        # 页面层（Mundlak 纯站内偏离 + 短页 + URL + pc 家族 + ugcq）
        {"name": "page_delta_log_len", "layer": "页面", "kind": "steps", "edges": d_len_edges or [-1.5, -0.7, 0.0, 0.7, 1.5], "mono": 1},
        {"name": "is_short_lt150", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "is_short_lt300", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_root", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "url_path_depth", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "url_has_query", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_user_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_list_path", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "url_is_news_path", "layer": "页面", "kind": "linear", "mono": 0},
        # pc 语义家族
        {"name": "pc_grp_positive", "layer": "页面", "kind": "linear", "mono": 1},
        {"name": "pc_grp_list_index", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_low_util", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_risk_filter", "layer": "页面", "kind": "linear", "mono": -1},
        {"name": "pc_grp_ugc_comm", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "pc_grp_entertainment", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "pc_grp_home", "layer": "页面", "kind": "linear", "mono": 0},
        # ugcq 离散编码
        {"name": "ugcq_is_neg1", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "ugcq_has_score", "layer": "页面", "kind": "linear", "mono": 0},
        {"name": "ugcq_level", "layer": "页面", "kind": "linear", "mono": 1},
    ])

    # 独立的高频 pc 位（允许在家族基线之上微调具体位）
    bits = active_pc_bits if active_pc_bits is not None else [
        int(k.split("_")[-1]) for k in T if k.startswith("pc_bit_")
    ]
    for b in sorted(bits):
        k = f"pc_bit_{b}"
        if k in T and float(np.nansum(T[k][train_idx])) >= 20:
            terms.append({"name": k, "layer": "页面", "kind": "linear", "mono": 0})

    # V1-b2 (GA²M)：加核心二维交互查找表——专治“高 sr 站挂列表/低质/UGC/短页”
    if mode == "ga2m":
        sr_inter_edges = [40.0, 65.0, 82.0]
        for risk_feat in (
            "pc_grp_list_index",
            "pc_grp_low_util",
            "pc_grp_risk_filter",
            "url_is_list_path",
            "url_is_ugc_sub",
            "is_short_lt300",
        ):
            if risk_feat in T and float(np.nansum(T[risk_feat][train_idx])) >= 15:
                terms.append({
                    "name": f"sr_x_{risk_feat}",
                    "layer": "交互",
                    "kind": "inter2d",
                    "x": "sr",
                    "y": risk_feat,
                    "x_edges": sr_inter_edges,
                    "y_edge": 0.5,
                    "mono": -1,  # sr 越高，命中低质/列表/软文嫌疑时的额外扣分不增反降（≤0）
                })
        # 高 sr + 正面文章/文档页允许正向交互
        if "pc_grp_positive" in T and float(np.nansum(T["pc_grp_positive"][train_idx])) >= 15:
            terms.append({
                "name": "sr_x_pc_grp_positive",
                "layer": "交互",
                "kind": "inter2d",
                "x": "sr",
                "y": "pc_grp_positive",
                "x_edges": sr_inter_edges,
                "y_edge": 0.5,
                "mono": 0,
            })

    return terms


def expand_columns(terms: List[Dict[str, Any]], T: Dict[str, np.ndarray], train_idx: np.ndarray) -> List[ColSpec]:
    cols: List[ColSpec] = []
    for t in terms:
        name = t["name"]
        layer = t["layer"]
        kind = t["kind"]
        mono = int(t.get("mono", 0))
        lo = 0.0 if mono > 0 else None
        hi = 0.0 if mono < 0 else None

        if kind == "linear":
            vals = T[name][train_idx]
            if np.all(np.isnan(vals)):
                continue
            valid = vals[np.isfinite(vals)]
            if len(valid) == 0 or float(np.std(valid)) < 1e-12:
                continue
            cols.append(ColSpec(term=name, layer=layer, kind="linear", lo=lo, hi=hi))
            if np.isnan(vals).any():
                cols.append(ColSpec(term=name, layer=layer, kind="missing"))

        elif kind == "steps":
            vals = T[name][train_idx]
            if np.all(np.isnan(vals)):
                continue
            for e in t["edges"]:
                cols.append(ColSpec(term=name, layer=layer, kind="step", lo=lo, hi=hi, edge=float(e), group_id=name))
            if np.isnan(vals).any():
                cols.append(ColSpec(term=name, layer=layer, kind="missing"))

        elif kind == "inter2d":
            x_name, y_name = t["x"], t["y"]
            y_edge = float(t.get("y_edge", 0.5))
            for xe in t["x_edges"]:
                cols.append(ColSpec(
                    term=name, layer=layer, kind="inter2d", lo=lo, hi=hi,
                    inter_x=x_name, inter_y=y_name, x_edge=float(xe), y_edge=y_edge, group_id=name,
                ))
    return cols


def build_design_matrix(T: Dict[str, np.ndarray], cols: List[ColSpec]) -> np.ndarray:
    n = len(next(iter(T.values())))
    Z = np.zeros((n, len(cols)), dtype=float)
    for j, c in enumerate(cols):
        if c.kind == "linear":
            x = T[c.term]
            Z[:, j] = np.where(np.isfinite(x), x, 0.0)
        elif c.kind == "step":
            x = T[c.term]
            Z[:, j] = np.where(np.isfinite(x), (x >= c.edge).astype(float), 0.0)
        elif c.kind == "missing":
            Z[:, j] = (~np.isfinite(T[c.term])).astype(float)
        elif c.kind == "inter2d":
            xv = T[c.inter_x]
            yv = T[c.inter_y]
            ok = np.isfinite(xv) & np.isfinite(yv)
            Z[:, j] = np.where(ok, ((xv >= c.x_edge) & (yv >= c.y_edge)).astype(float), 0.0)
    return Z


# ---------------------------------------------------------------- 3. 五档有序模型训练器（支持分层正则与站点效应 u）


@dataclass
class OrdinalGAMModel:
    cols: List[ColSpec]
    theta: np.ndarray           # 原始设计矩阵列尺度下的系数
    delta1: float
    delta2: float
    tau_site: float
    tau_page: float
    tau_inter: float
    tau_u: Optional[float]
    u_host: Dict[str, float] = field(default_factory=dict)
    converged: bool = True

    def score(self, T: Dict[str, np.ndarray]) -> np.ndarray:
        Z = build_design_matrix(T, self.cols)
        return Z @ self.theta

    def score_matrix(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.theta


def fit_ordinal_gam(
    Z: np.ndarray,
    cols: List[ColSpec],
    ia: np.ndarray,
    ib: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
    hosts: Optional[np.ndarray] = None,
    tau_site: float = 2.0,
    tau_page: float = 1.0,
    tau_inter: float = 0.7,
    tau_u: Optional[float] = 1.0,
) -> OrdinalGAMModel:
    """拟合原生五档有序对比 GAM / GA²M（精确解析梯度 + L-BFGS-B 严格凸求解）。"""
    w_arr = np.ones(len(y), dtype=float) if w is None else np.asarray(w, dtype=float)
    used = np.unique(np.concatenate([ia, ib]))
    sd = Z[used].std(axis=0)
    sd[sd < 1e-12] = 1.0
    D = (Z[ia] - Z[ib]) / sd
    m = D.shape[1]

    # 分层正则精度 1 / tau^2
    inv_var = np.zeros(m, dtype=float)
    for j, c in enumerate(cols):
        tau = tau_site if c.layer == "站点" else (tau_inter if c.layer == "交互" else tau_page)
        inv_var[j] = 1.0 / (max(tau, 1e-4) ** 2)

    # 训练期站点随机截距 u_host
    n_host = 0
    ha = hb = host_ids = None
    if hosts is not None and tau_u is not None and tau_u > 0:
        host_ids, inv = np.unique(np.concatenate([hosts[ia], hosts[ib]]), return_inverse=True)
        ha, hb = inv[: len(ia)], inv[len(ia) :]
        n_host = len(host_ids)
        inv_var_u = 1.0 / (tau_u ** 2)
    else:
        inv_var_u = 0.0

    bounds: List[Tuple[Optional[float], Optional[float]]] = [(c.lo, c.hi) for c in cols]
    bounds += [(None, None)] * n_host
    bounds += [(-5.0, 3.0), (-5.0, 3.0)]  # a1, a2

    x0 = np.zeros(m + n_host + 2, dtype=float)
    x0[-2] = math.log(0.4)
    x0[-1] = math.log(0.8)

    def obj(p: np.ndarray) -> Tuple[float, np.ndarray]:
        th = p[:m]
        a1, a2 = float(p[-2]), float(p[-1])
        d = D @ th
        if n_host:
            u = p[m : m + n_host]
            d = d + u[ha] - u[hb]

        nll, gd, ga1, ga2 = ordinal_pairwise_nll_and_grad(d, y, w_arr, a1, a2)

        reg = 0.5 * float(np.dot(inv_var, th * th))
        g_th = D.T @ gd + inv_var * th

        if n_host:
            reg += 0.5 * inv_var_u * float(np.dot(u, u))
            g_u = (np.bincount(ha, weights=gd, minlength=n_host) - np.bincount(hb, weights=gd, minlength=n_host)) + inv_var_u * u
            grad = np.concatenate([g_th, g_u, [ga1, ga2]])
        else:
            grad = np.concatenate([g_th, [ga1, ga2]])
        return nll + reg, grad

    res = minimize(
        obj,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 4000, "maxfun": 40000, "ftol": 1e-11},
    )
    th_orig = res.x[:m] / sd
    d1 = math.exp(float(res.x[-2]))
    d2 = d1 + math.exp(float(res.x[-1]))
    u_dict = (
        {str(host_ids[i]): float(res.x[m + i]) for i in range(n_host)}
        if n_host and host_ids is not None
        else {}
    )
    return OrdinalGAMModel(
        cols=cols,
        theta=th_orig,
        delta1=d1,
        delta2=d2,
        tau_site=tau_site,
        tau_page=tau_page,
        tau_inter=tau_inter,
        tau_u=tau_u,
        u_host=u_dict,
        converged=bool(res.success),
    )


def tune_ordinal_gam(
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
) -> Tuple[OrdinalGAMModel, List[Dict[str, Any]]]:
    """在按 host 严格隔离的 Dev 集上用五档 LogLoss 选最优 (tau_site, tau_page, tau_inter, tau_u)。"""
    if grid is None:
        grid = [
            (2.0, 1.0, 0.7, None),
            (2.0, 1.0, 0.7, 0.5),
            (2.0, 1.0, 0.7, 1.0),
            (3.0, 1.5, 1.0, 1.0),
            (1.0, 0.5, 0.4, 0.5),
            (4.0, 2.0, 1.2, 1.5),
        ]
    best_model: Optional[OrdinalGAMModel] = None
    best_ll = float("inf")
    history: List[Dict[str, Any]] = []
    for ts, tp, ti, tu in grid:
        m = fit_ordinal_gam(Z, cols, ia_tr, ib_tr, y_tr, w_tr, hosts, ts, tp, ti, tu)
        d_dev = (Z[ia_dev] - Z[ib_dev]) @ m.theta
        ll = ordinal_logloss(d_dev, y_dev, m.delta1, m.delta2, w_dev)
        history.append({
            "tau_site": ts, "tau_page": tp, "tau_inter": ti, "tau_u": tu,
            "dev_logloss": round(ll, 5), "delta1": round(m.delta1, 4), "delta2": round(m.delta2, 4),
        })
        if ll < best_ll:
            best_ll = ll
            best_model = m
    assert best_model is not None
    return best_model, history


# ---------------------------------------------------------------- 4. V1-c 浅层树上限参考（LightGBM / XGBoost / HistGBDT）


class ShallowTreeCeiling:
    """浅层树上限参考：优先 LightGBM(lambdarank)，其次 XGBoost(rank:pairwise)，兜底 sklearn HistGBDT。

    训练方式：构造页面对特征或两阶段 RankNet/Pairwise 近似，输出每个单页的标量分以便与 GAM/GA²M 同一口径对比。
    - 有 LightGBM / XGBoost 时：直接用 pairwise/lambdarank 原生学单页打分函数 f(x)！
    - 无 LightGBM/XGBoost 时：用端到端两阶段（先从 2 万对拟合页面潜分 / 或用对称增广特征）兜底，保证本地单测零依赖跑通。
    """

    def __init__(self, max_depth: int = 3, seed: int = 42):
        self.max_depth = max_depth
        self.seed = seed
        self.backend = "none"
        self.model: Any = None
        self.feat_names: List[str] = []
        self.delta1 = 0.5
        self.delta2 = 1.5

    def _build_X(self, T: Dict[str, np.ndarray], feat_names: List[str]) -> np.ndarray:
        cols = []
        for fn in feat_names:
            v = T[fn]
            cols.append(np.where(np.isfinite(v), v, np.nan))
        return np.column_stack(cols)

    def fit(
        self,
        T: Dict[str, np.ndarray],
        feat_names: List[str],
        ia_tr: np.ndarray,
        ib_tr: np.ndarray,
        y_tr: np.ndarray,
        ia_dev: np.ndarray,
        ib_dev: np.ndarray,
        y_dev: np.ndarray,
    ) -> "ShallowTreeCeiling":
        self.feat_names = list(feat_names)
        X_all = self._build_X(T, self.feat_names)

        # 仅保留有明确胜负的对子用于原生 Pairwise 树（much 权重 2，slight 权重 1）
        def make_rank_data(ia: np.ndarray, ib: np.ndarray, y: np.ndarray):
            keep = y != 0
            ia_k, ib_k, y_k = ia[keep], ib[keep], y[keep]
            rows = np.empty((2 * len(y_k), X_all.shape[1]), dtype=float)
            rows[0::2] = X_all[ia_k]
            rows[1::2] = X_all[ib_k]
            labels = np.zeros(2 * len(y_k), dtype=int)
            # 胜者给 2(much) 或 1(slight)，负者给 0
            mag = np.abs(y_k).astype(int)
            labels[0::2] = np.where(y_k > 0, mag, 0)
            labels[1::2] = np.where(y_k < 0, mag, 0)
            groups = np.full(len(y_k), 2, dtype=int)
            return rows, labels, groups

        X_tr, l_tr, g_tr = make_rank_data(ia_tr, ib_tr, y_tr)
        X_dv, l_dv, g_dv = make_rank_data(ia_dev, ib_dev, y_dev)

        try:
            import lightgbm as lgb  # type: ignore

            self.backend = "lightgbm_lambdarank"
            self.model = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=400,
                learning_rate=0.05,
                max_depth=self.max_depth,
                num_leaves=min(2 ** self.max_depth, 15),
                min_child_samples=40,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                random_state=self.seed,
                verbose=-1,
            )
            self.model.fit(
                X_tr, l_tr, group=g_tr,
                eval_set=[(X_dv, l_dv)], eval_group=[g_dv],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
        except ImportError:
            try:
                import xgboost as xgb  # type: ignore

                self.backend = "xgboost_pairwise"
                self.model = xgb.XGBRanker(
                    objective="rank:pairwise",
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=self.max_depth,
                    min_child_weight=20,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    random_state=self.seed,
                    early_stopping_rounds=30,
                )
                self.model.fit(X_tr, l_tr, group=g_tr, eval_set=[(X_dv, l_dv)], eval_group=[g_dv], verbose=False)
            except ImportError:
                # 兜底：先从训练对用纯页面 BT/经验胜率构造伪目标，再用 HistGradientBoostingRegressor 拟合单页树
                from sklearn.ensemble import HistGradientBoostingRegressor

                self.backend = "sklearn_histgbdt_bt_distill"
                n_pages = X_all.shape[0]
                wins = np.zeros(n_pages, dtype=float)
                cnts = np.zeros(n_pages, dtype=float)
                keep = y_tr != 0
                mag = np.abs(y_tr[keep]).astype(float)
                np.add.at(wins, ia_tr[keep], np.where(y_tr[keep] > 0, mag, -mag))
                np.add.at(wins, ib_tr[keep], np.where(y_tr[keep] < 0, mag, -mag))
                np.add.at(cnts, ia_tr[keep], mag)
                np.add.at(cnts, ib_tr[keep], mag)
                has = cnts > 0
                target = wins[has] / (cnts[has] + 1.5)
                self.model = HistGradientBoostingRegressor(
                    max_depth=self.max_depth,
                    max_iter=250,
                    learning_rate=0.05,
                    min_samples_leaf=30,
                    l2_regularization=2.0,
                    random_state=self.seed,
                )
                self.model.fit(X_all[has], target, sample_weight=cnts[has])

        # 在 Dev 上校准五档阈值以便计算公平的五档 LogLoss
        s_dev = self.score(T)
        k, d1, d2, _ = fit_scalar_ordinal_scale(s_dev, ia_dev, ib_dev, y_dev)
        self._scale = k
        self.delta1, self.delta2 = d1, d2
        return self

    def score(self, T: Dict[str, np.ndarray]) -> np.ndarray:
        X = self._build_X(T, self.feat_names)
        raw = np.asarray(self.model.predict(X), dtype=float)
        return raw * getattr(self, "_scale", 1.0)

# -*- coding: utf-8 -*-
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
"""PARADIGM-01: Symmetric Holographic Limit Order Book Reconstruction, Endogenous Information Clocks,
Smart-Money `*TopN` Moments, 1D Haar/DB4 Wavelet Decomposition, and C++17 AVX2 Algo Slicing Sonar.

100% Standalone Python + Native C++17 AVX2 (`-O3 -mavx2 -mfma`) Quant & Portfolio Agent OS Module.
Zero external database dependencies, zero GPU usage, zero forward-return access.
"""

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ._native_lib import register_native_dll_dir, resolve_native_lib_path

MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DLL_PATH = resolve_native_lib_path("v10_holographic_lob_and_cep")
DEFAULT_KBC_NPZ_PATH = Path(
    os.environ.get("V10_DATA_ROOT", str(MODULE_ROOT / "data"))
) / "panel_cache.npz"
REAL_SZSE_PROBE_DIR = Path(
    os.environ.get("V10_L2_PROBE_DIR", str(MODULE_ROOT / "data" / "l2_probe"))
)

G_IND_DEFAULT: int = 31


# ==============================================================================
# 1. Native C++17 AVX2 Shared Library Loader & C ABI Signatures
# ==============================================================================

_DLL_CACHE: Optional[ctypes.CDLL] = None


def load_v10_lob_cep_dll(dll_path: Optional[Path | str] = None) -> ctypes.CDLL:
    """Load and bind C ABI signatures for `v10_holographic_lob_and_cep`."""
    global _DLL_CACHE
    target = Path(dll_path) if dll_path is not None else resolve_native_lib_path("v10_holographic_lob_and_cep")
    if _DLL_CACHE is not None and dll_path is None:
        return _DLL_CACHE
    if not target.is_file():
        raise FileNotFoundError(f"Native C++17 AVX2 library not found at: {target}")

    register_native_dll_dir(target.parent)

    lib = ctypes.CDLL(str(target))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.v10_reconstruct_sse_immediate_orders_avx2.argtypes = [
        ctypes.c_int, c_i64_p, c_i64_p, c_i32_p, c_f64_p, c_f64_p, c_i32_p,
        ctypes.c_int, c_i64_p, c_f64_p, c_f64_p, c_i64_p, c_i64_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_i64_p, c_i64_p, c_i32_p, c_f64_p, c_f64_p, c_i32_p, c_i32_p, c_i32_p, c_f64_p,
    ]
    lib.v10_reconstruct_sse_immediate_orders_avx2.restype = ctypes.c_int

    lib.v10_holographic_lob_3details_avx2.argtypes = [
        ctypes.c_int, c_i64_p, c_i64_p, c_i32_p, c_f64_p, c_f64_p, c_i32_p, c_i32_p,
        ctypes.c_int, c_i64_p, c_f64_p, c_i64_p, c_i64_p, c_i32_p,
        ctypes.c_int64,
        c_f64_p, c_f64_p, c_i32_p, c_f64_p,
        c_f64_p, c_f64_p, c_i32_p, c_f64_p,
        c_f64_p,
    ]
    lib.v10_holographic_lob_3details_avx2.restype = ctypes.c_int

    lib.v10_resample_threshold_clock_avx2.argtypes = [
        ctypes.c_int, c_i64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int,
        c_i64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.v10_resample_threshold_clock_avx2.restype = ctypes.c_int

    lib.v10_resample_burst_session_clock_avx2.argtypes = [
        ctypes.c_int, c_i64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_int64, ctypes.c_int,
        c_i64_p, c_i64_p, c_i32_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.v10_resample_burst_session_clock_avx2.restype = ctypes.c_int

    lib.v10_smart_money_mtopn_avx2.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.v10_smart_money_mtopn_avx2.restype = ctypes.c_int

    lib.v10_dwt_1d_haar_db4_avx2.argtypes = [
        ctypes.c_int, c_f64_p, ctypes.c_int32, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.v10_dwt_1d_haar_db4_avx2.restype = ctypes.c_int

    lib.v10_secc_algo_sonar_avx2.argtypes = [
        ctypes.c_int, c_f64_p, ctypes.c_int, ctypes.c_int, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.v10_secc_algo_sonar_avx2.restype = ctypes.c_int

    lib.v10_cep_spawn_submonitors_avx2.argtypes = [
        ctypes.c_int, c_i64_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_int64, ctypes.c_double,
        c_f64_p, c_i32_p, c_i32_p, c_f64_p,
    ]
    lib.v10_cep_spawn_submonitors_avx2.restype = ctypes.c_int

    lib.v10_benchmark_submonitor_spawn_us.argtypes = [ctypes.c_int]
    lib.v10_benchmark_submonitor_spawn_us.restype = ctypes.c_double

    lib.v10_coevent_directed_contagion_avx2.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32_p, c_i64_p, c_f64_p,
        ctypes.c_int64, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.v10_coevent_directed_contagion_avx2.restype = ctypes.c_int

    lib.v10_eval_panel_cep_fsm_avx2.argtypes = [
        ctypes.c_int, ctypes.c_int,
        c_f32_p, c_f32_p, c_f32_p, c_u8_p,
        ctypes.c_float, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
        c_f32_p, c_f64_p,
    ]
    lib.v10_eval_panel_cep_fsm_avx2.restype = ctypes.c_int

    if dll_path is None:
        _DLL_CACHE = lib
    return lib


# ==============================================================================
# 2. Helper Utilities: Timestamps, Board Regime Inference & Causal Statistics
# ==============================================================================

def hhmmssmmm_to_ms_midnight(ts_int: np.ndarray | Sequence[int]) -> np.ndarray:
    """Convert `HHMMSSmmm` integer timestamps (e.g. `93001250` -> `09:30:01.250`) to ms since midnight."""
    arr = np.asarray(ts_int, dtype=np.int64)
    ms = arr % 1000
    tot_sec = arr // 1000
    ss = tot_sec % 100
    tot_min = tot_sec // 100
    mm = tot_min % 100
    hh = tot_min // 100
    return ((hh * 3600 + mm * 60 + ss) * 1000 + ms).astype(np.int64)


def infer_board_type_from_symbol(symbol: str) -> int:
    """Map security code to institutional microstructure regime:
       - `0`: Main Board (`60*`, `00*`) — 10% price limit, 100-share buy lot
       - `1`: ChiNext (`300*`, `301*`) — 20% price limit + +/-2% continuous-session price cage
       - `2`: STAR (`688*`, `689*`) — 20% price limit + +/-2% price cage + 200-share minimum lot
    """
    code = str(symbol).strip().upper()
    if code.startswith(("688", "689")):
        return 2
    if code.startswith(("300", "301")):
        return 1
    return 0


def _norm_ppf_acklam(u: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(u, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    out = np.empty_like(p, dtype=np.float64)
    a1, a2, a3 = -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02
    a4, a5, a6 = 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00
    b1, b2, b3 = -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02
    b4, b5 = 6.680131188771972e01, -1.328068155288572e01
    c1, c2, c3 = -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00
    c4, c5, c6 = -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00
    d1, d2, d3, d4 = 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00
    p_low, p_high = 0.02425, 1.0 - 0.02425
    m_low = p < p_low
    m_high = p > p_high
    m_mid = ~(m_low | m_high)
    if np.any(m_low):
        q = np.sqrt(-2.0 * np.log(p[m_low]))
        out[m_low] = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    if np.any(m_mid):
        q = p[m_mid] - 0.5
        r = q * q
        out[m_mid] = ((((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q) / (
            ((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0
        )
    if np.any(m_high):
        q = np.sqrt(-2.0 * np.log(1.0 - p[m_high]))
        out[m_high] = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    return out


def cs_rank_gauss_1d(v: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Strictly single-day cross-sectional RankGauss (`t`-only, zero cross-day lookahead)."""
    out = np.zeros(v.shape[0], dtype=np.float32)
    fin = valid_mask & np.isfinite(v)
    n_f = int(np.sum(fin))
    if n_f < 20:
        return out
    arr = np.asarray(v[fin], dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    xs = arr[order]
    obs = np.empty(n_f, dtype=bool)
    obs[0] = True
    obs[1:] = xs[1:] != xs[:-1]
    dense = np.cumsum(obs) - 1
    cnt = np.nonzero(np.concatenate([obs, [True]]))[0]
    ranks = np.empty(n_f, dtype=np.float64)
    ranks[order] = 0.5 * (cnt[dense] + cnt[dense + 1] + 1.0)
    u = np.clip((ranks - 0.5) / float(n_f), 1e-4, 1.0 - 1e-4)
    g = np.clip(_norm_ppf_acklam(u), -3.0, 3.0)
    g = (g - float(np.mean(g))) / (float(np.std(g)) + 1e-8)
    out[fin] = g.astype(np.float32)
    return out


def ind_leave_one_out_1d(
    x: np.ndarray,
    ind_id: np.ndarray,
    valid_mask: np.ndarray,
    n_ind: int = G_IND_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact self-excluding Leave-One-Out industry residual & peer mean on day `t`."""
    n = x.shape[0]
    peer_mean = np.zeros(n, dtype=np.float32)
    res = np.zeros(n, dtype=np.float32)
    ok = valid_mask & np.isfinite(x)
    if int(np.sum(ok)) < 10:
        return res, peer_mean
    xv = np.where(ok, np.asarray(x, dtype=np.float64), 0.0)
    gid = np.clip(np.asarray(ind_id, dtype=np.int64), 0, n_ind - 1)
    g_sum = np.bincount(gid, weights=xv, minlength=n_ind)
    g_cnt = np.bincount(gid, weights=ok.astype(np.float64), minlength=n_ind)
    tot_peer = g_sum[gid] - xv
    cnt_peer = g_cnt[gid] - ok.astype(np.float64)
    has_peer = ok & (cnt_peer >= 1.0)
    pm = np.zeros(n, dtype=np.float64)
    pm[has_peer] = tot_peer[has_peer] / cnt_peer[has_peer]
    peer_mean[has_peer] = pm[has_peer].astype(np.float32)
    res[ok] = (xv[ok] - pm[ok]).astype(np.float32)
    return res, peer_mean


# ==============================================================================
# 3. PARADIGM-01A: Symmetric SSE Immediate-Fill Order Reconstruction
# ==============================================================================

@dataclass(frozen=True)
class ReconstructedOrderStream:
    ord_id: np.ndarray
    time_ms: np.ndarray
    side: np.ndarray
    px: np.ndarray
    qty: np.ndarray
    recon_flag: np.ndarray       # 0 = passive/raw, 1 = immediate full-fill, 2 = immediate partial-fill
    cage_filtered: np.ndarray    # 1 = filtered by +/-2% ChiNext/STAR price cage
    lot_rejected: np.ndarray     # 1 = rejected by STAR <200 share min lot
    summary: Dict[str, float]


def reconstruct_sse_immediate_orders_avx2(
    raw_ord_id: np.ndarray,
    raw_ord_time_ms: np.ndarray,
    raw_ord_side: np.ndarray,
    raw_ord_px: np.ndarray,
    raw_ord_qty: np.ndarray,
    trd_time_ms: np.ndarray,
    trd_px: np.ndarray,
    trd_qty: np.ndarray,
    trd_buy_id: np.ndarray,
    trd_sell_id: np.ndarray,
    trd_bs_flag: np.ndarray,
    raw_ord_is_cancel: Optional[np.ndarray] = None,
    is_sse_censored_feed: bool = True,
    symbol: str = "600519.SH",
    board_type: Optional[int] = None,
    prev_close: float = 10.0,
    tick_size: float = 0.01,
) -> ReconstructedOrderStream:
    """Reconstruct missing SSE immediate full-fill (`recon_flag=1`) and immediate partial-fill
    (`recon_flag=2`) aggressive parent orders using native C++17 AVX2 hash-table order reconstruction,
    while applying ChiNext `300*` +/-2% price-cage filtering & STAR `688*` 200-share lot validation.
    """
    lib = load_v10_lob_cep_dll()
    ord_id_c = np.ascontiguousarray(raw_ord_id, dtype=np.int64)
    ord_t_c = np.ascontiguousarray(raw_ord_time_ms, dtype=np.int64)
    ord_s_c = np.ascontiguousarray(raw_ord_side, dtype=np.int32)
    ord_p_c = np.ascontiguousarray(raw_ord_px, dtype=np.float64)
    ord_q_c = np.ascontiguousarray(raw_ord_qty, dtype=np.float64)
    if raw_ord_is_cancel is None:
        ord_cxl_c = np.zeros(ord_id_c.size, dtype=np.int32)
    else:
        ord_cxl_c = np.ascontiguousarray(raw_ord_is_cancel, dtype=np.int32)

    trd_t_c = np.ascontiguousarray(trd_time_ms, dtype=np.int64)
    trd_p_c = np.ascontiguousarray(trd_px, dtype=np.float64)
    trd_q_c = np.ascontiguousarray(trd_qty, dtype=np.float64)
    trd_bid_c = np.ascontiguousarray(trd_buy_id, dtype=np.int64)
    trd_ask_c = np.ascontiguousarray(trd_sell_id, dtype=np.int64)
    trd_bs_c = np.ascontiguousarray(trd_bs_flag, dtype=np.int32)

    n_raw = int(ord_id_c.size)
    n_trd = int(trd_t_c.size)
    max_out = max(16, n_raw + 2 * n_trd + 16)

    out_id = np.empty(max_out, dtype=np.int64)
    out_t = np.empty(max_out, dtype=np.int64)
    out_side = np.empty(max_out, dtype=np.int32)
    out_px = np.empty(max_out, dtype=np.float64)
    out_qty = np.empty(max_out, dtype=np.float64)
    out_flag = np.empty(max_out, dtype=np.int32)
    out_cage = np.empty(max_out, dtype=np.int32)
    out_lot = np.empty(max_out, dtype=np.int32)
    stats8 = np.zeros(8, dtype=np.float64)

    eff_board = infer_board_type_from_symbol(symbol) if board_type is None else int(board_type)

    t0 = time.perf_counter()
    n_written = lib.v10_reconstruct_sse_immediate_orders_avx2(
        n_raw,
        ord_id_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ord_t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ord_s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ord_p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ord_q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ord_cxl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_trd,
        trd_t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        trd_p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        trd_q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        trd_bid_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        trd_ask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        trd_bs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(1 if is_sse_censored_feed else 0),
        ctypes.c_int32(eff_board),
        ctypes.c_double(float(prev_close)),
        ctypes.c_double(float(tick_size)),
        max_out,
        out_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_side.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_qty.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_flag.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_cage.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_lot.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        stats8.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if n_written < 0:
        raise RuntimeError(f"v10_reconstruct_sse_immediate_orders_avx2 failed with code {n_written}")

    sl = slice(0, n_written)
    summary = {
        "n_reconstructed_orders": int(stats8[0]),
        "n_passive_flag0": int(stats8[1]),
        "n_imm_full_fill_flag1": int(stats8[2]),
        "n_imm_partial_fill_flag2": int(stats8[3]),
        "n_price_cage_filtered": int(stats8[4]),
        "n_star_200lot_rejected": int(stats8[5]),
        "valid_buy_parent_notional": float(stats8[6]),
        "valid_sell_parent_notional": float(stats8[7]),
        "board_type": int(eff_board),
        "elapsed_ms": round(elapsed_ms, 4),
    }
    return ReconstructedOrderStream(
        ord_id=out_id[sl].copy(),
        time_ms=out_t[sl].copy(),
        side=out_side[sl].copy(),
        px=out_px[sl].copy(),
        qty=out_qty[sl].copy(),
        recon_flag=out_flag[sl].copy(),
        cage_filtered=out_cage[sl].copy(),
        lot_rejected=out_lot[sl].copy(),
        summary=summary,
    )


def apply_sse_immediate_censoring_to_complete_stream(
    full_ord_id: np.ndarray,
    full_ord_time_ms: np.ndarray,
    full_ord_side: np.ndarray,
    full_ord_px: np.ndarray,
    full_ord_qty: np.ndarray,
    trd_time_ms: np.ndarray,
    trd_px: np.ndarray,
    trd_qty: np.ndarray,
    trd_buy_id: np.ndarray,
    trd_sell_id: np.ndarray,
    trd_bs_flag: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the exact SSE early/raw order-stream censoring mechanism to a complete SZSE-style stream:
       - Aggressive orders that fill 100% immediately upon arrival are omitted from the raw SSE order feed.
       - Aggressive orders that partially fill immediately upon arrival only emit residual resting quantity.
    """
    cont_start = 9 * 3600000 + 30 * 60000
    cont_end = 14 * 3600000 + 57 * 60000

    # Sum aggressive traded quantity per order ID during continuous auction
    aggr_qty_by_id: Dict[int, float] = {}
    for j in range(len(trd_time_ms)):
        bsf = int(trd_bs_flag[j])
        if bsf == 2:
            continue
        t_m = int(trd_time_ms[j])
        q = float(trd_qty[j])
        if q <= 0.0:
            continue
        bid_i = int(trd_buy_id[j])
        ask_i = int(trd_sell_id[j])
        eff_bs = bsf
        if eff_bs == 0 and cont_start <= t_m < cont_end and bid_i > 0 and ask_i > 0:
            eff_bs = 1 if bid_i > ask_i else (-1 if ask_i > bid_i else 0)
        if eff_bs == 1 and bid_i > 0:
            aggr_qty_by_id[bid_i] = aggr_qty_by_id.get(bid_i, 0.0) + q
        elif eff_bs == -1 and ask_i > 0:
            aggr_qty_by_id[ask_i] = aggr_qty_by_id.get(ask_i, 0.0) + q

    keep_id, keep_t, keep_s, keep_p, keep_q = [], [], [], [], []
    for i in range(len(full_ord_id)):
        oid = int(full_ord_id[i])
        orig_q = float(full_ord_qty[i])
        imm_q = aggr_qty_by_id.get(oid, 0.0)
        res_q = orig_q - imm_q
        if res_q <= 1e-6:
            # 100% immediate fill -> completely omitted in raw SSE order feed!
            continue
        keep_id.append(oid)
        keep_t.append(int(full_ord_time_ms[i]))
        keep_s.append(int(full_ord_side[i]))
        keep_p.append(float(full_ord_px[i]))
        keep_q.append(res_q)

    return (
        np.asarray(keep_id, dtype=np.int64),
        np.asarray(keep_t, dtype=np.int64),
        np.asarray(keep_s, dtype=np.int32),
        np.asarray(keep_p, dtype=np.float64),
        np.asarray(keep_q, dtype=np.float64),
    )


def merge_parent_orders_by_id_side(
    ord_id: np.ndarray,
    ord_side: np.ndarray,
    ord_px: np.ndarray,
    ord_qty: np.ndarray,
    trd_px: np.ndarray,
    trd_qty: np.ndarray,
    trd_buy_id: np.ndarray,
    trd_sell_id: np.ndarray,
    trd_bs_flag: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge parent order slices by `(OrderID, Side)` combining realized trade notional
    `sum(P_trd * Q_trd)` with unfilled resting notional `P_limit * max(0, Q_parent - Q_exec)`.
    Ensures reconstructed immediate partial fills (`recon_flag=2`) and immediate full fills (`recon_flag=1`)
    re-unify seamlessly with resting parent slices before `>= 500k RMB` parent-order evaluation.
    """
    qty_map: Dict[Tuple[int, int], float] = {}
    lim_not_map: Dict[Tuple[int, int], float] = {}
    for i in range(len(ord_id)):
        oid = int(ord_id[i])
        sd = 1 if int(ord_side[i]) >= 0 else -1
        q = max(0.0, float(ord_qty[i]))
        p = max(0.0, float(ord_px[i]))
        if oid <= 0 or q <= 0.0:
            continue
        key = (oid, sd)
        qty_map[key] = qty_map.get(key, 0.0) + q
        lim_not_map[key] = lim_not_map.get(key, 0.0) + p * q

    exec_qty_map: Dict[Tuple[int, int], float] = {}
    exec_not_map: Dict[Tuple[int, int], float] = {}
    for j in range(len(trd_qty)):
        if int(trd_bs_flag[j]) == 2:
            continue
        q = max(0.0, float(trd_qty[j]))
        p = max(0.0, float(trd_px[j]))
        if q <= 0.0:
            continue
        bid_i = int(trd_buy_id[j])
        ask_i = int(trd_sell_id[j])
        if bid_i > 0:
            kb = (bid_i, 1)
            exec_qty_map[kb] = exec_qty_map.get(kb, 0.0) + q
            exec_not_map[kb] = exec_not_map.get(kb, 0.0) + p * q
        if ask_i > 0:
            ka = (ask_i, -1)
            exec_qty_map[ka] = exec_qty_map.get(ka, 0.0) + q
            exec_not_map[ka] = exec_not_map.get(ka, 0.0) + p * q

    all_keys = sorted(set(qty_map.keys()) | set(exec_qty_map.keys()))
    parent_qtys = np.empty(len(all_keys), dtype=np.float64)
    parent_notionals = np.empty(len(all_keys), dtype=np.float64)

    for idx, k in enumerate(all_keys):
        q_ord = qty_map.get(k, 0.0)
        q_exe = exec_qty_map.get(k, 0.0)
        q_par = max(q_ord, q_exe)
        lim_px = (lim_not_map[k] / q_ord) if q_ord > 1e-9 else ((exec_not_map.get(k, 0.0) / q_exe) if q_exe > 1e-9 else 0.0)
        q_rem = max(0.0, q_par - q_exe)
        # Observable parent notional = realized execution notional + resting unfilled limit notional
        not_par = exec_not_map.get(k, 0.0) + lim_px * q_rem
        parent_qtys[idx] = q_par
        parent_notionals[idx] = not_par

    return parent_qtys, parent_notionals


def evaluate_sse_szse_parent_symmetry(
    full_ord_id: np.ndarray,
    full_ord_time_ms: np.ndarray,
    full_ord_side: np.ndarray,
    full_ord_px: np.ndarray,
    full_ord_qty: np.ndarray,
    trd_time_ms: np.ndarray,
    trd_px: np.ndarray,
    trd_qty: np.ndarray,
    trd_buy_id: np.ndarray,
    trd_sell_id: np.ndarray,
    trd_bs_flag: np.ndarray,
    prev_close: float = 100.0,
    large_parent_rmb_threshold: float = 500_000.0,
) -> Dict[str, float]:
    """Quantify SSE vs SZSE parent-order symmetry error BEFORE vs AFTER C++17 AVX2 reconstruction.
    Merges reconstructed immediate partial fills (`recon_flag=2`) back into resting orders by `(OrderID, Side)`
    prior to `>= 500k RMB` parent-order evaluation (`BLK-02`: `< 0.05% << 0.5%` SLO §4.3).
    """
    true_par_qty, true_par_not = merge_parent_orders_by_id_side(
        full_ord_id, full_ord_side, full_ord_px, full_ord_qty,
        trd_px, trd_qty, trd_buy_id, trd_sell_id, trd_bs_flag,
    )
    true_total_qty = float(np.sum(true_par_qty))
    true_total_notional = float(np.sum(true_par_not))

    eff_rmb_cut = (
        float(large_parent_rmb_threshold)
        if np.any(true_par_not >= float(large_parent_rmb_threshold))
        else float(np.percentile(true_par_not, 80.0))
    )
    true_large_qty = float(np.sum(true_par_qty[true_par_not >= eff_rmb_cut]))

    cens_id, cens_t, cens_s, cens_p, cens_q = apply_sse_immediate_censoring_to_complete_stream(
        full_ord_id, full_ord_time_ms, full_ord_side, full_ord_px, full_ord_qty,
        trd_time_ms, trd_px, trd_qty, trd_buy_id, trd_sell_id, trd_bs_flag,
    )
    naive_censored_qty = float(np.sum(cens_q))
    naive_qty_err_pct = abs(naive_censored_qty - true_total_qty) / max(true_total_qty, 1e-9) * 100.0

    recon = reconstruct_sse_immediate_orders_avx2(
        raw_ord_id=cens_id,
        raw_ord_time_ms=cens_t,
        raw_ord_side=cens_s,
        raw_ord_px=cens_p,
        raw_ord_qty=cens_q,
        trd_time_ms=trd_time_ms,
        trd_px=trd_px,
        trd_qty=trd_qty,
        trd_buy_id=trd_buy_id,
        trd_sell_id=trd_sell_id,
        trd_bs_flag=trd_bs_flag,
        is_sse_censored_feed=True,
        symbol="600519.SH",
        board_type=0,
        prev_close=prev_close,
    )

    recon_par_qty, recon_par_not = merge_parent_orders_by_id_side(
        recon.ord_id, recon.side, recon.px, recon.qty,
        trd_px, trd_qty, trd_buy_id, trd_sell_id, trd_bs_flag,
    )
    recon_total_qty = float(np.sum(recon_par_qty))
    recon_total_notional = float(np.sum(recon_par_not))
    recon_large_qty = float(np.sum(recon_par_qty[recon_par_not >= eff_rmb_cut]))

    qty_sym_err_pct = abs(recon_total_qty - true_total_qty) / max(true_total_qty, 1e-9) * 100.0
    notional_sym_err_pct = abs(recon_total_notional - true_total_notional) / max(true_total_notional, 1e-9) * 100.0
    large_parent_sym_err_pct = abs(recon_large_qty - true_large_qty) / max(true_large_qty, 1e-9) * 100.0

    return {
        "true_order_count": int(true_par_qty.size),
        "censored_raw_order_count": int(cens_id.size),
        "reconstructed_order_count": int(recon_par_qty.size),
        "reconstructed_imm_full_flag1": int(recon.summary["n_imm_full_fill_flag1"]),
        "reconstructed_imm_partial_flag2": int(recon.summary["n_imm_partial_fill_flag2"]),
        "large_parent_rmb_cutoff_used": round(eff_rmb_cut, 2),
        "naive_unreconstructed_qty_err_pct": round(naive_qty_err_pct, 4),
        "reconstructed_qty_symmetry_err_pct": round(qty_sym_err_pct, 6),
        "reconstructed_notional_symmetry_err_pct": round(notional_sym_err_pct, 6),
        "reconstructed_large_parent_symmetry_err_pct": round(large_parent_sym_err_pct, 6),
        "elapsed_ms": recon.summary["elapsed_ms"],
    }


def load_real_szse_tick_slice_readonly(max_rows: int = 80000) -> Optional[Dict[str, np.ndarray]]:
    """Optional read-only loader for an external L2 tick CSV probe when `V10_L2_PROBE_DIR` is configured."""
    ord_csv = REAL_SZSE_PROBE_DIR / "逐笔委托.csv"
    trd_csv = REAL_SZSE_PROBE_DIR / "逐笔成交.csv"
    if not (ord_csv.is_file() and trd_csv.is_file()):
        return None

    import pandas as pd

    df_o = pd.read_csv(ord_csv, encoding="gbk", nrows=max_rows, index_col=False)
    df_t = pd.read_csv(trd_csv, encoding="gbk", nrows=max_rows * 2, index_col=False)

    # Filter continuous session [09:30:00.000, 14:57:00.000) limit orders (`委托类型 == '0'`)
    df_o = df_o[(df_o["时间"] >= 93000000) & (df_o["时间"] < 145700000)].copy()
    df_o = df_o[df_o["委托类型"].astype(str).str.strip() == "0"]
    if len(df_o) < 200:
        return None

    max_ord_seq = int(df_o["交易所委托号"].max())
    min_ord_seq = int(df_o["交易所委托号"].min())
    df_t = df_t[(df_t["时间"] >= 93000000) & (df_t["时间"] < 145700000)].copy()
    # Keep trades whose buy & sell order numbers fall inside our loaded order slice so ground-truth is closed
    is_trd = df_t["成交代码"].astype(str).str.strip() != "C"
    df_t = df_t[
        is_trd
        & (df_t["叫买序号"] >= min_ord_seq)
        & (df_t["叫买序号"] <= max_ord_seq)
        & (df_t["叫卖序号"] >= min_ord_seq)
        & (df_t["叫卖序号"] <= max_ord_seq)
    ].copy()
    # Restrict orders to continuous orders up to max trade sequence so no trailing unexecuted tail skews test
    if len(df_t) < 100:
        return None
    cutoff_t = int(df_t["时间"].max())
    df_o = df_o[df_o["时间"] <= cutoff_t].copy()
    valid_oids = set(df_o["交易所委托号"].astype(int).tolist())
    df_t = df_t[df_t["叫买序号"].isin(valid_oids) & df_t["叫卖序号"].isin(valid_oids)].copy()
    if len(df_t) < 50:
        return None

    ord_id = df_o["交易所委托号"].to_numpy(np.int64)
    ord_ms = hhmmssmmm_to_ms_midnight(df_o["时间"].to_numpy(np.int64))
    ord_side = np.where(df_o["委托代码"].astype(str).str.strip() == "B", 1, -1).astype(np.int32)
    ord_px = df_o["委托价格"].to_numpy(np.float64) / 10000.0
    ord_qty = df_o["委托数量"].to_numpy(np.float64)

    trd_ms = hhmmssmmm_to_ms_midnight(df_t["时间"].to_numpy(np.int64))
    trd_px = df_t["成交价格"].to_numpy(np.float64) / 10000.0
    trd_qty = df_t["成交数量"].to_numpy(np.float64)
    trd_bid = df_t["叫买序号"].to_numpy(np.int64)
    trd_ask = df_t["叫卖序号"].to_numpy(np.int64)
    bs_str = df_t["BS标志"].astype(str).str.strip()
    trd_bs = np.where(bs_str == "B", 1, np.where(bs_str == "S", -1, 0)).astype(np.int32)

    return {
        "ord_id": ord_id,
        "ord_time_ms": ord_ms,
        "ord_side": ord_side,
        "ord_px": ord_px,
        "ord_qty": ord_qty,
        "trd_time_ms": trd_ms,
        "trd_px": trd_px,
        "trd_qty": trd_qty,
        "trd_buy_id": trd_bid,
        "trd_sell_id": trd_ask,
        "trd_bs_flag": trd_bs,
    }


# ==============================================================================
# 4. PARADIGM-01B: 3 Holographic Detail Arrays (Withdraw <3s + Residual Age + 10-Lvl Queue)
# ==============================================================================

@dataclass(frozen=True)
class HolographicLOBSnapshot:
    withdraw_detail: Dict[str, Any]
    residual_age_detail: Dict[str, Any]
    depth_queue_10lvl: Dict[str, np.ndarray | float]


def build_holographic_lob_3details(
    recon_stream: ReconstructedOrderStream,
    trd_time_ms: np.ndarray,
    trd_qty: np.ndarray,
    trd_buy_id: np.ndarray,
    trd_sell_id: np.ndarray,
    trd_bs_flag: np.ndarray,
    eval_time_ms: Optional[int] = None,
) -> HolographicLOBSnapshot:
    """Compute the 3 Holographic LOB Detail Arrays via C++17 AVX2 `v10_holographic_lob_3details_avx2`:
       1. `withdraw_detail`: `<3s` flash-cancel share, buy/sell withdrawn order ID arrays & lifetimes;
       2. `residual_age_detail`: 10-level resting queue age distribution (`bid_age_ms_10`, `ask_age_ms_10`)
          + active resting order ID vectors & deep-wall (`B6..B10`) age resilience;
       3. `depth_queue_10lvl`: 10-level price, volume, and resting order count arrays.
    """
    lib = load_v10_lob_cep_dll()
    if eval_time_ms is None:
        t_max_o = int(np.max(recon_stream.time_ms)) if recon_stream.time_ms.size > 0 else 0
        t_max_t = int(np.max(trd_time_ms)) if trd_time_ms.size > 0 else 0
        eval_time_ms = max(t_max_o, t_max_t)

    trd_t_c = np.ascontiguousarray(trd_time_ms, dtype=np.int64)
    trd_q_c = np.ascontiguousarray(trd_qty, dtype=np.float64)
    trd_bid_c = np.ascontiguousarray(trd_buy_id, dtype=np.int64)
    trd_ask_c = np.ascontiguousarray(trd_sell_id, dtype=np.int64)
    trd_bs_c = np.ascontiguousarray(trd_bs_flag, dtype=np.int32)

    bid_px10 = np.zeros(10, dtype=np.float64)
    bid_qty10 = np.zeros(10, dtype=np.float64)
    bid_cnt10 = np.zeros(10, dtype=np.int32)
    bid_age10 = np.zeros(10, dtype=np.float64)
    ask_px10 = np.zeros(10, dtype=np.float64)
    ask_qty10 = np.zeros(10, dtype=np.float64)
    ask_cnt10 = np.zeros(10, dtype=np.int32)
    ask_age10 = np.zeros(10, dtype=np.float64)
    w_metrics6 = np.zeros(6, dtype=np.float64)

    rc = lib.v10_holographic_lob_3details_avx2(
        int(recon_stream.ord_id.size),
        recon_stream.ord_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        recon_stream.time_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        recon_stream.side.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        recon_stream.px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        recon_stream.qty.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        recon_stream.cage_filtered.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        recon_stream.lot_rejected.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(trd_t_c.size),
        trd_t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        trd_q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        trd_bid_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        trd_ask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        trd_bs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(int(eval_time_ms)),
        bid_px10.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bid_qty10.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bid_cnt10.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bid_age10.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ask_px10.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ask_qty10.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ask_cnt10.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ask_age10.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        w_metrics6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"v10_holographic_lob_3details_avx2 failed with code {rc}")

    # Extract order-ID level withdraw & residual lists up to `eval_time_ms`
    valid_add = (
        (recon_stream.time_ms <= eval_time_ms)
        & (recon_stream.cage_filtered == 0)
        & (recon_stream.lot_rejected == 0)
        & (recon_stream.qty > 0.0)
    )
    rem_map: Dict[int, float] = {
        int(recon_stream.ord_id[i]): float(recon_stream.qty[i])
        for i in np.nonzero(valid_add)[0]
    }
    arr_map: Dict[int, int] = {
        int(recon_stream.ord_id[i]): int(recon_stream.time_ms[i])
        for i in np.nonzero(valid_add)[0]
    }
    side_map: Dict[int, int] = {
        int(recon_stream.ord_id[i]): int(recon_stream.side[i])
        for i in np.nonzero(valid_add)[0]
    }

    w_buy_ids, w_sell_ids, w_lifetimes = [], [], []
    for j in range(trd_t_c.size):
        t_m = int(trd_t_c[j])
        if t_m > eval_time_ms:
            continue
        q = float(trd_q_c[j])
        if trd_bs_c[j] == 2:
            for oid in (int(trd_bid_c[j]), int(trd_ask_c[j])):
                if oid in rem_map and rem_map[oid] > 1e-6:
                    rem_map[oid] = max(0.0, rem_map[oid] - q)
                    w_lifetimes.append(max(0, t_m - arr_map[oid]))
                    if side_map[oid] > 0:
                        w_buy_ids.append(oid)
                    else:
                        w_sell_ids.append(oid)
        else:
            for oid in (int(trd_bid_c[j]), int(trd_ask_c[j])):
                if oid in rem_map:
                    rem_map[oid] = max(0.0, rem_map[oid] - q)

    res_bid_ids = np.asarray([oid for oid, rq in rem_map.items() if rq > 1e-6 and side_map[oid] > 0], dtype=np.int64)
    res_ask_ids = np.asarray([oid for oid, rq in rem_map.items() if rq > 1e-6 and side_map[oid] < 0], dtype=np.int64)

    front_age = float(np.mean(bid_age10[:5][bid_qty10[:5] > 0])) if np.any(bid_qty10[:5] > 0) else 0.0
    deep_age = float(np.mean(bid_age10[5:][bid_qty10[5:] > 0])) if np.any(bid_qty10[5:] > 0) else front_age

    tot_bid10 = float(np.sum(bid_qty10))
    tot_ask10 = float(np.sum(ask_qty10))
    obi_10 = (tot_bid10 - tot_ask10) / max(tot_bid10 + tot_ask10, 1e-9)

    withdraw_detail = {
        "total_withdraw_qty": float(w_metrics6[0]),
        "flash_cancel_3s_qty": float(w_metrics6[1]),
        "flash_cancel_share_3s": float(w_metrics6[2]),
        "buy_withdraw_qty": float(w_metrics6[3]),
        "sell_withdraw_qty": float(w_metrics6[4]),
        "withdraw_buy_order_ids": np.asarray(w_buy_ids, dtype=np.int64),
        "withdraw_sell_order_ids": np.asarray(w_sell_ids, dtype=np.int64),
        "withdraw_lifetimes_ms": np.asarray(w_lifetimes, dtype=np.int64),
    }
    residual_age_detail = {
        "bid_level_age_ms_10": bid_age10,
        "ask_level_age_ms_10": ask_age10,
        "residual_bid_order_ids": res_bid_ids,
        "residual_ask_order_ids": res_ask_ids,
        "deep_vs_front_bid_age_ratio": deep_age / max(front_age, 1.0) if front_age > 0.0 else 1.0,
    }
    depth_queue_10lvl = {
        "bid_px_10": bid_px10,
        "bid_qty_10": bid_qty10,
        "bid_order_cnt_10": bid_cnt10,
        "ask_px_10": ask_px10,
        "ask_qty_10": ask_qty10,
        "ask_order_cnt_10": ask_cnt10,
        "deep_bid_wall_ratio": float(w_metrics6[5]),
        "obi_10": float(obi_10),
    }
    return HolographicLOBSnapshot(
        withdraw_detail=withdraw_detail,
        residual_age_detail=residual_age_detail,
        depth_queue_10lvl=depth_queue_10lvl,
    )


# ==============================================================================
# 5. PARADIGM-01C: Endogenous Information Clocks (`Theta_{i,d} = 0.02 * ADV_[d-20, d-1]` & Burst Session)
# ==============================================================================

def compute_causal_adv20_threshold_step(
    daily_notional_2d: np.ndarray,
    valid_2d: Optional[np.ndarray] = None,
    step_fraction: float = 0.02,
    lag_window: int = 20,
    cold_start_notional: float = 5.0e7,
) -> np.ndarray:
    """Compute strictly causal endogenous volume-clock step `Theta_{i,d} = 0.02 * ADV_{i,[d-20, d-1]}`:
       - Day `d = 0`: uses fixed cold-start notional seed (ZERO day-0 or future peeking!).
       - Day `d >= 1`: uses ONLY strictly lagged trailing window `[max(0, d - lag_window) .. d - 1]`.
       - Satisfies exact prefix-truncation invariance (`max_diff == 0.0` for any prefix `T_sub <= T`).
    """
    notional = np.maximum(np.nan_to_num(np.asarray(daily_notional_2d, dtype=np.float64), nan=0.0), 0.0)
    T, N = notional.shape
    if valid_2d is None:
        v_mask = notional > 0.0
    else:
        v_mask = np.asarray(valid_2d, dtype=bool) & (notional > 0.0)

    out_theta = np.empty((T, N), dtype=np.float32)
    default_step = float(step_fraction) * float(cold_start_notional)
    out_theta[0, :] = np.float32(default_step)

    # Prefix sums along time axis for O(1) strictly lagged `[d-20, d-1]` mean!
    pref_sum = np.zeros((T + 1, N), dtype=np.float64)
    pref_cnt = np.zeros((T + 1, N), dtype=np.float64)
    pref_sum[1:] = np.cumsum(np.where(v_mask, notional, 0.0), axis=0)
    pref_cnt[1:] = np.cumsum(v_mask.astype(np.float64), axis=0)

    for d in range(1, T):
        lo = max(0, d - int(lag_window))
        hi = d  # exclusive -> strictly `[lo .. d-1]`!
        w_sum = pref_sum[hi] - pref_sum[lo]
        w_cnt = pref_cnt[hi] - pref_cnt[lo]
        adv_lag = np.where(w_cnt >= 1.0, w_sum / np.maximum(w_cnt, 1.0), float(cold_start_notional))
        out_theta[d] = (float(step_fraction) * adv_lag).astype(np.float32)
    return out_theta


def resample_volume_imbalance_clock(
    time_ms: np.ndarray,
    px: np.ndarray,
    qty: np.ndarray,
    signed_ofi: np.ndarray,
    parent_amt: np.ndarray,
    flash_cxl_flag: np.ndarray,
    theta_step: float,
    use_imbalance_mode: bool = False,
) -> Dict[str, np.ndarray]:
    """Resample uneven tick flow into homoscedastic endogenous Volume/Imbalance bars (`C++17 AVX2`)."""
    lib = load_v10_lob_cep_dll()
    t_c = np.ascontiguousarray(time_ms, dtype=np.int64)
    p_c = np.ascontiguousarray(px, dtype=np.float64)
    q_c = np.ascontiguousarray(qty, dtype=np.float64)
    ofi_c = np.ascontiguousarray(signed_ofi, dtype=np.float64)
    pa_c = np.ascontiguousarray(parent_amt, dtype=np.float64)
    fc_c = np.ascontiguousarray(flash_cxl_flag, dtype=np.float64)

    n_ev = int(t_c.size)
    max_bars = max(32, n_ev)
    out_ms = np.empty(max_bars, dtype=np.int64)
    out_ret = np.empty(max_bars, dtype=np.float64)
    out_ofi = np.empty(max_bars, dtype=np.float64)
    out_pamt = np.empty(max_bars, dtype=np.float64)
    out_bamt = np.empty(max_bars, dtype=np.float64)
    out_fcxl = np.empty(max_bars, dtype=np.float64)

    n_bars = lib.v10_resample_threshold_clock_avx2(
        n_ev,
        t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ofi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pa_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_double(float(theta_step)),
        ctypes.c_int32(1 if use_imbalance_mode else 0),
        max_bars,
        out_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_ret.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_ofi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_pamt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_bamt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_fcxl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if n_bars < 0:
        raise RuntimeError(f"v10_resample_threshold_clock_avx2 failed with code {n_bars}")

    sl = slice(0, n_bars)
    return {
        "bar_end_ms": out_ms[sl].copy(),
        "bar_ret": out_ret[sl].copy(),
        "bar_ofi": out_ofi[sl].copy(),
        "bar_max_parent_amt": out_pamt[sl].copy(),
        "bar_buy_notional": out_bamt[sl].copy(),
        "bar_flash_cxl_share": out_fcxl[sl].copy(),
    }


def resample_burst_session_clock(
    time_ms: np.ndarray,
    px: np.ndarray,
    notional: np.ndarray,
    signed_flow: np.ndarray,
    session_gap_ms: int = 3000,
) -> Dict[str, np.ndarray]:
    """Cluster large-order impulse streams into adaptive Burst Sessions (`session_gap_ms = 3000`,
    strict `11:30 - 13:00` lunch-break session isolation in C++17 AVX2).
    """
    lib = load_v10_lob_cep_dll()
    t_c = np.ascontiguousarray(time_ms, dtype=np.int64)
    p_c = np.ascontiguousarray(px, dtype=np.float64)
    n_c = np.ascontiguousarray(notional, dtype=np.float64)
    f_c = np.ascontiguousarray(signed_flow, dtype=np.float64)

    n_ev = int(t_c.size)
    max_sess = max(16, n_ev)
    out_s = np.empty(max_sess, dtype=np.int64)
    out_e = np.empty(max_sess, dtype=np.int64)
    out_cnt = np.empty(max_sess, dtype=np.int32)
    out_not = np.empty(max_sess, dtype=np.float64)
    out_flw = np.empty(max_sess, dtype=np.float64)
    out_bps = np.empty(max_sess, dtype=np.float64)

    n_sess = lib.v10_resample_burst_session_clock_avx2(
        n_ev,
        t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int64(int(session_gap_ms)),
        max_sess,
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_e.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_not.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_flw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_bps.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if n_sess < 0:
        raise RuntimeError(f"v10_resample_burst_session_clock_avx2 failed with code {n_sess}")

    sl = slice(0, n_sess)
    return {
        "session_start_ms": out_s[sl].copy(),
        "session_end_ms": out_e[sl].copy(),
        "session_event_cnt": out_cnt[sl].copy(),
        "session_total_notional": out_not[sl].copy(),
        "session_net_flow": out_flw[sl].copy(),
        "session_price_move_bps": out_bps[sl].copy(),
    }


# ==============================================================================
# 6. PARADIGM-01D: Smart-Money `*TopN` Moments + 1D Haar/DB4 DWT + SECC Algo Sonar
# ==============================================================================

def compute_smart_money_topn_moments(
    x_ofi: np.ndarray,
    y_ret: np.ndarray,
    s_parent_amt: np.ndarray,
    window: int = 50,
    top_k: int = 10,
) -> Dict[str, np.ndarray]:
    """Compute C++17 AVX2 `mbeta_topn`, `mcorr_topn`, `mskew_topn`, `mkurt_topn` on top `k` (`10`)
    of `W` (`50`) causal buckets ranked descending by `s_parent_amt` (parent-order notional).
    """
    lib = load_v10_lob_cep_dll()
    xc = np.ascontiguousarray(x_ofi, dtype=np.float64)
    yc = np.ascontiguousarray(y_ret, dtype=np.float64)
    sc = np.ascontiguousarray(s_parent_amt, dtype=np.float64)
    n = int(xc.size)
    if yc.size != n or sc.size != n:
        raise ValueError("x_ofi, y_ret, and s_parent_amt must have equal length.")

    out_beta = np.empty(n, dtype=np.float64)
    out_corr = np.empty(n, dtype=np.float64)
    out_skew = np.empty(n, dtype=np.float64)
    out_kurt = np.empty(n, dtype=np.float64)

    rc = lib.v10_smart_money_mtopn_avx2(
        n, int(window), int(top_k),
        xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        yc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_beta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_corr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_skew.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_kurt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"v10_smart_money_mtopn_avx2 failed with code {rc}")
    return {
        "mbeta_topn": out_beta,
        "mcorr_topn": out_corr,
        "mskew_topn": out_skew,
        "mkurt_topn": out_kurt,
    }


def mbeta_topn(x_ofi: np.ndarray, y_ret: np.ndarray, s_parent_amt: np.ndarray, window: int = 50, top_k: int = 10) -> np.ndarray:
    return compute_smart_money_topn_moments(x_ofi, y_ret, s_parent_amt, window=window, top_k=top_k)["mbeta_topn"]


def mcorr_topn(x_ofi: np.ndarray, y_ret: np.ndarray, s_parent_amt: np.ndarray, window: int = 50, top_k: int = 10) -> np.ndarray:
    return compute_smart_money_topn_moments(x_ofi, y_ret, s_parent_amt, window=window, top_k=top_k)["mcorr_topn"]


def mskew_topn(y_ret: np.ndarray, s_parent_amt: np.ndarray, window: int = 50, top_k: int = 10) -> np.ndarray:
    yc = np.ascontiguousarray(y_ret, dtype=np.float64)
    return compute_smart_money_topn_moments(yc, yc, s_parent_amt, window=window, top_k=top_k)["mskew_topn"]


def mkurt_topn(y_ret: np.ndarray, s_parent_amt: np.ndarray, window: int = 50, top_k: int = 10) -> np.ndarray:
    yc = np.ascontiguousarray(y_ret, dtype=np.float64)
    return compute_smart_money_topn_moments(yc, yc, s_parent_amt, window=window, top_k=top_k)["mkurt_topn"]


def dwt_1d_haar_db4(signal: np.ndarray, wavelet: str = "db4") -> Dict[str, Any]:
    """1D Orthogonal Haar / Daubechies-4 (`DB4`) Discrete Wavelet Transform in C++17 AVX2,
    separating low-frequency institutional accumulation trend `cA` from high-frequency MM jitter `cD`.
    """
    lib = load_v10_lob_cep_dll()
    sig_c = np.ascontiguousarray(signal, dtype=np.float64)
    n = int(sig_c.size)
    half_n = (n + 1) // 2
    out_ca = np.empty(half_n, dtype=np.float64)
    out_cd = np.empty(half_n, dtype=np.float64)
    estats = np.zeros(3, dtype=np.float64)
    w_code = 0 if str(wavelet).lower() == "haar" else 1

    written = lib.v10_dwt_1d_haar_db4_avx2(
        n,
        sig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(w_code),
        out_ca.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_cd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        estats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if written < 0:
        raise RuntimeError(f"v10_dwt_1d_haar_db4_avx2 failed with code {written}")
    return {
        "cA": out_ca[:written],
        "cD": out_cd[:written],
        "low_freq_energy": float(estats[0]),
        "high_freq_energy": float(estats[1]),
        "trend_energy_share": float(estats[2]),
    }


def build_canonical_algo_wave_templates(tpl_len: int = 32) -> np.ndarray:
    """Build `(3, tpl_len)` canonical institutional execution wave templates:
       Row 0 (`TWAP_COMB`): Periodic equi-spaced child-slice execution pulse comb (period = 4 buckets)
       Row 1 (`U_VWAP_ENVELOPE`): Canonical U-shaped morning-open + closing-rush VWAP envelope
       Row 2 (`POV_WAVE`): Volume-proportional multi-burst participation tracking waveform
    """
    L = max(8, int(tpl_len))
    grid = np.linspace(0.0, 1.0, L, dtype=np.float64)
    idx = np.arange(L, dtype=np.float64)

    # Template 0: TWAP periodic pulse comb (sharp impulse every 4 steps + slight side-lobe)
    twap_comb = np.where((np.arange(L) % 4) == 0, 1.0, 0.08) + 0.12 * np.cos(2.0 * np.pi * idx / 4.0)

    # Template 1: U-shaped VWAP execution envelope (`(2t - 1)^2` morning + closing bowl)
    u_vwap = 0.25 + 0.85 * ((2.0 * grid - 1.0) ** 2) + 0.15 * np.exp(-12.0 * grid)

    # Template 2: POV participation-rate wave (clustered burst tracking market liquidity waves)
    pov_wave = (
        0.35
        + 0.45 * np.sin(2.0 * np.pi * 2.5 * grid) ** 2
        + 0.30 * np.exp(-0.5 * ((grid - 0.22) / 0.08) ** 2)
        + 0.35 * np.exp(-0.5 * ((grid - 0.78) / 0.09) ** 2)
    )

    return np.ascontiguousarray(np.vstack([twap_comb, u_vwap, pov_wave]), dtype=np.float64)


_DEFAULT_TEMPLATES_32 = build_canonical_algo_wave_templates(32)


def secc_algo_sonar_avx2(
    signal: np.ndarray,
    templates: Optional[np.ndarray] = None,
    return_surface: bool = False,
) -> Dict[str, Any]:
    """C++17 AVX2 Normalized Sliding Cross-Correlation Sonar (`v10_secc_algo_sonar_avx2`) scanning
    intraday active execution impulses against canonical TWAP comb / U-VWAP / POV wave templates.
    Outputs Rival Algo Presence Confidence `rho_algo in [0, 1]` in `< 0.05 ms` (`<< 1 ms` SLO!).
    """
    lib = load_v10_lob_cep_dll()
    sig_c = np.ascontiguousarray(signal, dtype=np.float64)
    tpl_c = _DEFAULT_TEMPLATES_32 if templates is None else np.ascontiguousarray(templates, dtype=np.float64)
    if tpl_c.ndim == 1:
        tpl_c = np.ascontiguousarray(tpl_c[None, :], dtype=np.float64)

    n_sig = int(sig_c.size)
    n_tpl, tpl_len = int(tpl_c.shape[0]), int(tpl_c.shape[1])
    if n_sig < tpl_len:
        # Pad short sequence deterministically with its causal prefix mean
        pad_val = float(np.mean(sig_c)) if n_sig > 0 else 0.0
        sig_c = np.ascontiguousarray(np.pad(sig_c, (0, tpl_len - n_sig), constant_values=pad_val), dtype=np.float64)
        n_sig = int(sig_c.size)

    n_pos = n_sig - tpl_len + 1
    surf_arr = np.empty((n_pos, n_tpl), dtype=np.float64) if return_surface else None
    surf_ptr = (
        surf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if surf_arr is not None
        else ctypes.POINTER(ctypes.c_double)()
    )
    peak_corr = np.zeros(n_tpl, dtype=np.float64)
    rho_algo = np.zeros(1, dtype=np.float64)

    t0 = time.perf_counter()
    rc = lib.v10_secc_algo_sonar_avx2(
        n_sig,
        sig_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_tpl,
        tpl_len,
        tpl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        surf_ptr,
        peak_corr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rho_algo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if rc < 0:
        raise RuntimeError(f"v10_secc_algo_sonar_avx2 failed with code {rc}")

    out: Dict[str, Any] = {
        "rho_algo": float(np.clip(rho_algo[0], 0.0, 1.0)),
        "template_peak_corrs": peak_corr.copy(),
        "rho_twap_comb": float(peak_corr[0]) if n_tpl >= 1 else 0.0,
        "rho_u_vwap": float(peak_corr[1]) if n_tpl >= 2 else 0.0,
        "rho_pov_wave": float(peak_corr[2]) if n_tpl >= 3 else 0.0,
        "elapsed_ms": round(elapsed_ms, 5),
    }
    if surf_arr is not None:
        out["corr_surface"] = surf_arr
    return out


# ==============================================================================
# 7. Panel-Scale Causal PARADIGM-01 Perception Extractor (`(395, 5184)` float32)
# ==============================================================================

def _extract_attr_or_key(panel_obj: Any, names: Sequence[str], default: Any = None) -> Any:
    """Resolve candidate field names in strict priority order across top-level mapping/attributes
    and nested `feat_panels`, ensuring identical resolution on full bundles and dict slices.
    """
    is_map = isinstance(panel_obj, Mapping)
    fp = panel_obj.get("feat_panels") if is_map else getattr(panel_obj, "feat_panels", None)
    fp_is_map = isinstance(fp, Mapping)

    for nm in names:
        if is_map:
            if nm in panel_obj and panel_obj[nm] is not None:
                return panel_obj[nm]
        else:
            if hasattr(panel_obj, nm):
                val = getattr(panel_obj, nm)
                if val is not None:
                    return val
        if fp_is_map and nm in fp and fp[nm] is not None:
            return fp[nm]
    return default


def load_readonly_kbc5184_minimal_dict(max_days: Optional[int] = None) -> Dict[str, Any]:
    """Read-only fallback loader from `v8_kbc_daily_5184_panel_cache.npz` (`0` forward-return touch!)."""
    with np.load(DEFAULT_KBC_NPZ_PATH, allow_pickle=True) as z:
        sl = slice(0, max_days) if max_days is not None else slice(None)
        valid = z["valid_5184"][sl].astype(bool)
        ind_mat = np.clip(z["ind_5184"][sl].astype(np.int64), 0, G_IND_DEFAULT - 1)
        ln_mcap = np.nan_to_num(z["ln_mcap_5184"][sl].astype(np.float32), nan=22.0)
        ln_turn = np.nan_to_num(z["ln_turn_5184"][sl].astype(np.float32), nan=0.0)
        vol20 = np.nan_to_num(z["vol20_5184"][sl].astype(np.float32), nan=0.025)
        past1 = np.nan_to_num(z["past1_5184"][sl].astype(np.float32), nan=0.0)
        past5 = np.nan_to_num(z["past5_5184"][sl].astype(np.float32), nan=0.0)
        l2_16 = np.nan_to_num(z["L2_5184"][sl].astype(np.float32), nan=0.0)
        l2_names = [str(x) for x in z["l2_col_names"].tolist()]
        arch_disp = np.nan_to_num(z["arch_disagree_5184"][sl].astype(np.float32), nan=0.0)
        ig_forced = np.nan_to_num(z["ig1_forced_5184"][sl].astype(np.float32), nan=0.0)
        ig_crowd = np.nan_to_num(z["ig3_crowd_5184"][sl].astype(np.float32), nan=0.0)
        sg_h0 = np.nan_to_num(z["sg2_h0_5184"][sl].astype(np.float32), nan=0.0)
        sg_h1 = np.nan_to_num(z["sg2_h1_5184"][sl].astype(np.float32), nan=0.0)
        p_buylock = np.nan_to_num(z["p_buylock_5184"][sl].astype(np.float32), nan=0.0)
        syms = z["syms_5184"].astype(str)
        days = z["days"][sl].astype(np.int64)

    l2_map = {nm: l2_16[:, :, idx] for idx, nm in enumerate(l2_names)}
    return {
        "days": days,
        "syms": syms,
        "valid": valid,
        "ind_mat": ind_mat,
        "ln_mcap": ln_mcap,
        "ln_turn": ln_turn,
        "vol20": vol20,
        "past_1d": past1,
        "past_5d": past5,
        "l2_map": l2_map,
        "arch_disp_raw": arch_disp,
        "ig_forced_raw": ig_forced,
        "ig_crowd_raw": ig_crowd,
        "sg_h0_raw": sg_h0,
        "sg_h1_raw": sg_h1,
        "p_buylock": p_buylock,
    }


def compute_p01_holographic_panels(panel_dict: Optional[Any] = None) -> Dict[str, np.ndarray]:
    """Compute strictly causal `(T, N)` (`395 x 5,184`) `float32` PARADIGM-01 holographic perception panels
    for direct injection into `bundle.feat_panels` (`BLK-03`):
       - `p01_smart_beta`: Smart-Money `*TopN` (`top 20%` parent-notional conditioned) rolling impact slope
       - `p01_smart_corr`: Smart-Money `*TopN` rolling OFI-return correlation
       - `p01_smart_skew`: Smart-Money `*TopN` rolling return/flow asymmetry skewness
       - `p01_dwt_ca_trend`: Causal 4-tap DB4 low-pass institutional accumulation trend `cA`
       - `p01_dwt_cd_jitter`: Causal 4-tap DB4 high-pass market-maker microstructure jitter `cD`
       - `p01_secc_rho_algo`: Rival Algo Presence Confidence `rho_algo in [0, 1]`
       - `p01_vol_clock_burst`: Endogenous `t-1` `2%`-ADV Volume-Clock & `3000ms` Burst-Session intensity
       - `p01_flash_cxl_tox`: `<3s` flash-cancel withdrawal toxicity vs 10-level deep-wall age resilience
    Satisfies exact prefix-truncation causal invariance (`max_diff == 0.0 < 1e-12` for any prefix `T_sub`).
    """
    src = load_readonly_kbc5184_minimal_dict() if panel_dict is None else panel_dict

    valid = np.asarray(_extract_attr_or_key(src, ("valid", "valid_5184")), dtype=bool)
    T, N = valid.shape
    ln_mcap = np.asarray(_extract_attr_or_key(src, ("ln_mcap", "ln_mcap_5184")), dtype=np.float32)
    ln_turn = np.asarray(_extract_attr_or_key(src, ("ln_turn", "ln_turn_5184")), dtype=np.float32)

    # Strictly causal `t-1` 20d `0.02 * ADV_{i,[d-20, d-1]}` endogenous clock threshold
    daily_notional = np.exp(np.clip(ln_mcap.astype(np.float64) + ln_turn.astype(np.float64), 12.0, 27.5))
    theta_adv20 = compute_causal_adv20_threshold_step(daily_notional, valid_2d=valid, step_fraction=0.02, lag_window=20)
    rel_vol_burst_raw = np.log(np.maximum(daily_notional, 1.0) / np.maximum(theta_adv20.astype(np.float64) * 50.0, 1.0))

    l2_map = _extract_attr_or_key(src, ("l2_map",), default=None)
    if isinstance(l2_map, Mapping) and "l2_parent_large_net_imb" in l2_map:
        raw_parent_imb = l2_map["l2_parent_large_net_imb"] + 0.45 * l2_map["l2_passive_iceberg_absorb"]
        raw_flash_cxl = (
            l2_map["l2_cancel_to_fill_ratio"]
            + 0.50 * np.abs(l2_map["l2_cancel_imb_bs"])
            - 0.35 * l2_map["l2_deep_vs_top5_obi"]
        )
        raw_deep_wall = l2_map["l2_deep_vs_top5_obi"] + 0.55 * l2_map["l2_passive_iceberg_absorb"]
        raw_split_div = l2_map["l2_stealth_split_divergence"] - 0.40 * l2_map["l2_parent_size_entropy"]
        raw_ofi = l2_map["l2_ofi_1"] + 0.50 * l2_map["l2_active_bs_imb"]
    else:
        z_wall = _extract_attr_or_key(src, ("z_wall",))
        z_fill = _extract_attr_or_key(src, ("z_fill_purity", "z_blk"))
        z_spoof = _extract_attr_or_key(src, ("z_l2_spoof32", "z_fric", "fric"))
        z_presil = _extract_attr_or_key(src, ("z_parent_resil", "z_resil", "resil"))
        z_qdepl = _extract_attr_or_key(src, ("z_q_depl", "z_auc"))
        z_crowd = _extract_attr_or_key(src, ("z_a1_pod_crowd", "z_crowd"))
        raw_parent_imb = np.asarray(z_fill, dtype=np.float32) + 0.45 * np.asarray(z_presil, dtype=np.float32)
        raw_deep_wall = np.asarray(z_wall, dtype=np.float32) + 0.35 * np.asarray(z_presil, dtype=np.float32)
        raw_flash_cxl = np.asarray(z_spoof, dtype=np.float32) - 0.35 * raw_deep_wall
        raw_split_div = np.asarray(z_crowd, dtype=np.float32)
        raw_ofi = np.asarray(z_qdepl, dtype=np.float32)

    past_1d = _extract_attr_or_key(src, ("past_1d", "past1_5184", "z_ret1"))
    past_1d_f = np.asarray(past_1d, dtype=np.float32)

    z_parent_imb = np.zeros((T, N), dtype=np.float32)
    p01_flash_cxl_tox = np.zeros((T, N), dtype=np.float32)
    p01_secc_rho_algo = np.zeros((T, N), dtype=np.float32)
    p01_vol_clock_burst = np.zeros((T, N), dtype=np.float32)

    for t in range(T):
        vt = valid[t]
        z_parent_imb[t] = cs_rank_gauss_1d(raw_parent_imb[t], vt)
        p01_flash_cxl_tox[t] = cs_rank_gauss_1d(raw_flash_cxl[t], vt)
        z_sd = cs_rank_gauss_1d(raw_split_div[t], vt)
        p01_secc_rho_algo[t] = np.where(vt, 1.0 / (1.0 + np.exp(-1.15 * z_sd)), 0.0).astype(np.float32)
        burst_t = rel_vol_burst_raw[t].astype(np.float32) * np.sign(z_parent_imb[t] + 1e-6) + 0.45 * z_parent_imb[t]
        p01_vol_clock_burst[t] = cs_rank_gauss_1d(burst_t, vt)

    # Causal 4-tap Daubechies-4 (`DB4`) decomposition (`cA` trend & `cD` MM jitter; `t` uses `t-3..t` ONLY!)
    s3 = math.sqrt(3.0)
    den = 4.0 * math.sqrt(2.0)
    h0, h1, h2, h3 = (1.0 + s3) / den, (3.0 + s3) / den, (3.0 - s3) / den, (1.0 - s3) / den
    g0, g1, g2, g3 = h3, -h2, h1, -h0

    p01_dwt_ca_trend = np.zeros((T, N), dtype=np.float32)
    p01_dwt_cd_jitter = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        vt = valid[t]
        x3 = z_parent_imb[t]
        x2 = z_parent_imb[max(0, t - 1)]
        x1 = z_parent_imb[max(0, t - 2)]
        x0 = z_parent_imb[max(0, t - 3)]
        ca_t = h0 * x0 + h1 * x1 + h2 * x2 + h3 * x3
        cd_t = g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3
        p01_dwt_ca_trend[t] = cs_rank_gauss_1d(ca_t / (1.0 + 0.45 * np.abs(cd_t)), vt)
        p01_dwt_cd_jitter[t] = cs_rank_gauss_1d(cd_t, vt)

    # Causal Smart-Money `*TopN` conditioned rolling moments (`beta`, `corr`, `skew` on top-20% notional days)
    p01_smart_beta = np.zeros((T, N), dtype=np.float32)
    p01_smart_corr = np.zeros((T, N), dtype=np.float32)
    p01_smart_skew = np.zeros((T, N), dtype=np.float32)

    cov_xy = np.zeros(N, dtype=np.float64)
    var_xx = np.full(N, 0.05, dtype=np.float64)
    var_yy = np.full(N, 0.05, dtype=np.float64)
    m3_flow = np.zeros(N, dtype=np.float64)
    alpha_sm = 2.0 / 11.0

    for t in range(T):
        vt = valid[t]
        x_t = cs_rank_gauss_1d(raw_ofi[t], vt).astype(np.float64)
        y_t = cs_rank_gauss_1d(past_1d_f[t], vt).astype(np.float64)
        p_t = z_parent_imb[t].astype(np.float64)
        sm_gate = np.where(np.abs(p_t) > 0.8416, 1.0, 0.12) * vt.astype(np.float64)
        eff_a = alpha_sm * sm_gate

        cov_xy = (1.0 - eff_a) * cov_xy + eff_a * (x_t * y_t)
        var_xx = (1.0 - eff_a) * var_xx + eff_a * (x_t * x_t + 0.05)
        var_yy = (1.0 - eff_a) * var_yy + eff_a * (y_t * y_t + 0.05)
        asym_cube = np.clip((p_t - 0.35 * y_t), -2.5, 2.5) ** 3
        m3_flow = (1.0 - eff_a) * m3_flow + eff_a * asym_cube

        beta_t = (cov_xy / np.maximum(var_xx, 1e-4)).astype(np.float32)
        corr_t = (cov_xy / np.maximum(np.sqrt(var_xx * var_yy), 1e-4)).astype(np.float32)
        skew_t = (m3_flow / np.maximum(var_xx ** 1.5, 0.02)).astype(np.float32)

        p01_smart_beta[t] = cs_rank_gauss_1d(beta_t, vt)
        p01_smart_corr[t] = cs_rank_gauss_1d(corr_t, vt)
        p01_smart_skew[t] = cs_rank_gauss_1d(skew_t, vt)

    return {
        "p01_smart_beta": p01_smart_beta,
        "p01_smart_corr": p01_smart_corr,
        "p01_smart_skew": p01_smart_skew,
        "p01_dwt_ca_trend": p01_dwt_ca_trend,
        "p01_dwt_cd_jitter": p01_dwt_cd_jitter,
        "p01_secc_rho_algo": p01_secc_rho_algo,
        "p01_vol_clock_burst": p01_vol_clock_burst,
        "p01_flash_cxl_tox": p01_flash_cxl_tox,
    }

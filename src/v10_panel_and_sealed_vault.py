import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# -*- coding: utf-8 -*-
"""V10 Native Quant & Portfolio Agent OS — Unified `395d x 5,184` Panel, 48-Control Orthogonalization
Basis, V9.1 Self-Contained AST Trunk Parity, Semantic Data Gateway, & Single-Shot `SealedOOSVault`.

Strict Architectural Guarantees:
  1. 100% standalone native Python + C++17 AVX2 architecture (`0` external commercial database dependencies).
  2. Hardware & Upstream Isolation: `CUDA_VISIBLE_DEVICES="-1"`, Peak Working Set `<= 2.40 GB`,
     and strictly READ-ONLY access to upstream parquet/npz caches (`0` bytes modified).
  3. 4-Zone Temporal Firewall on `395d x 5,184` A-Shares (`4,587` Main/ChiNext + `597` STAR-688 `688/689`,
     `2025-02-05 ~ 2026-08-28`):
       - `Train_2025 [0..184]` (`185` days)
       - `Embargo_5d [185..189]` (`5` days, `0` return access)
       - `Val_2025 [190..236]` (`47` days)
       - Purged 3-Fold `Dev_2025` Walk-Forward (`[75..124]`, `[130..179]`, `[190..236]`, each preceded by 5d embargo)
       - Single-Shot Cryptographic `SealedOOSVault` (`[237..394]`, `158` days, `760,662` valid stock-days;
         raises `RuntimeError` if unlocked more than once or without a 64-hex SHA-256 frozen spec!).
  4. Full 48 Prior Orthogonalization Controls:
       `31 SWS L1 Industries + 10 PIT Barra CNE6 Styles + V4_D3 + V7_Sheaf + V7_MFG + V7_SAE + V8_B03 + V9_GT4_04 + V9_GT3_05`.
"""

import ctypes
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

if sys.platform.startswith("win"):
    from ctypes import wintypes
else:
    import resource

import numpy as np

# ==============================================================================
# 1. Canonical Constants, Temporal Firewall & Purged 3-Fold Dev_2025 Splits
# ==============================================================================

G_IND: int = 31
T_TRAIN_END: int = 185       # Train_2025: [0 .. 184] (185 trading days)
T_EMBARGO_START: int = 185   # Embargo_5d: [185 .. 189] (5 trading days, 0 return access!)
T_VAL_START: int = 190       # Val_2025:   [190 .. 236] (47 trading days)
T_DEV_END: int = 237         # Sealed OOS: [237 .. 394] (158 trading days, 2026 blind vault)
T_TOTAL_EXPECTED: int = 395
N_BASE_EXPECTED: int = 4587
N_STAR_EXPECTED: int = 597
N_TOTAL_EXPECTED: int = 5184

# Purged 3-Fold Walk-Forward inside Dev_2025 ([0..236], 0 touch of 2026 [237..394]!)
T_PRE_FOLD0_END: int = 70
T_FOLD0_START: int = 75
T_FOLD0_END: int = 125       # [75 .. 124] (50 days, after 5d embargo [70..74])
T_PRE_FOLDA_END: int = 125
T_FOLDA_START: int = 130
T_FOLDA_END: int = 180       # [130 .. 179] (50 days, after 5d embargo [125..129])

PURGED_DEV_FOLDS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "fold_0": {"pretrain": (0, T_PRE_FOLD0_END), "embargo": (T_PRE_FOLD0_END, T_FOLD0_START), "eval": (T_FOLD0_START, T_FOLD0_END)},
    "fold_a": {"pretrain": (0, T_PRE_FOLDA_END), "embargo": (T_PRE_FOLDA_END, T_FOLDA_START), "eval": (T_FOLDA_START, T_FOLDA_END)},
    "fold_b_val": {"pretrain": (0, T_TRAIN_END), "embargo": (T_TRAIN_END, T_VAL_START), "eval": (T_VAL_START, T_DEV_END)},
}

CNE6_STYLE_NAMES: Tuple[str, ...] = (
    "CNE6_Size",
    "CNE6_Beta",
    "CNE6_Momentum",
    "CNE6_ResidualVol",
    "CNE6_NonLinearSize",
    "CNE6_BookToPrice",
    "CNE6_Liquidity",
    "CNE6_EarningsYield",
    "CNE6_Growth",
    "CNE6_Leverage",
)

PRIOR_7_ALPHA_NAMES: Tuple[str, ...] = (
    "V4_D3",
    "V7_Sheaf",
    "V7_MFG",
    "V7_SAE",
    "V8_B03",
    "V9_GT4_04",
    "V9_GT3_05",
)

PRIOR_48_CONTROL_NAMES: Tuple[str, ...] = (
    tuple(f"SWS_Ind_{k:02d}" for k in range(G_IND))
    + CNE6_STYLE_NAMES
    + PRIOR_7_ALPHA_NAMES
)
assert len(PRIOR_48_CONTROL_NAMES) == 48

# Optional external upstream paths configured via environment variables (defaults point to local ./data)
SUITE_ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("V10_DATA_ROOT", str(SUITE_ROOT_DIR / "data")))
SUPPLY_CHAIN_ROOT = Path(os.environ.get("V10_SUPPLY_CHAIN_ROOT", str(DATA_ROOT / "supply_chain")))
PHASE2_ROOT = Path(os.environ.get("V10_PHASE2_ROOT", str(DATA_ROOT / "phase2")))
PHASE3_ROOT = Path(os.environ.get("V10_PHASE3_ROOT", str(DATA_ROOT / "phase3")))


def resolve_v9_upstream_root() -> Path:
    env_root = os.environ.get("V10_UPSTREAM_V9_ROOT", "").strip()
    if env_root:
        p = Path(env_root)
        if p.is_dir():
            return p
    local_cand = DATA_ROOT / "v9_upstream"
    if local_cand.is_dir():
        return local_cand
    raise FileNotFoundError(
        "V9.1 upstream native suite root not configured (set V10_UPSTREAM_V9_ROOT or V10_DATA_ROOT)"
    )


V8_OOS_NPZ_PATH = PHASE2_ROOT / "pillar6_project_v8_real_ashare_oos_campaign" / "artifacts" / "v8_oos_2026_signals.npz"
PHASE3_REP_JSON_PATH = PHASE3_ROOT / "cap1_polyhedral_isl_optimizer" / "artifacts" / "report.json"
V7_OOS_PARQUET_PATH = DATA_ROOT / "v7_radical" / "v7_daily_radical_signals_oos_2026.parquet"
V5_BASE_PARQUET_PATH = DATA_ROOT / "v5_propshop" / "v5_daily_base_panel_2025_2026.parquet"
V5_KKT_META_JSON_PATH = DATA_ROOT / "v5_propshop" / "v5_daily_kkt_meta.json"
QUARTERLY_PIT_PARQUET_PATH = DATA_ROOT / "quarterly_pit" / "quarterly_fundamentals_pit.parquet"
SC_EDGES_PARQUET_PATH = SUPPLY_CHAIN_ROOT / "runtime" / "external_data" / "annual_supply_chain_pit_edges.parquet"
KBC5184_NPZ_PATH = DATA_ROOT / "v8_knowledge_boundary_cartography" / "_tmp" / "v8_kbc_daily_5184_panel_cache.npz"
KBC1_ZONE_PQ_PATH = DATA_ROOT / "v8_knowledge_boundary_cartography" / "v8_kbc1_daily_5184_zone_cartography_2025_2026.parquet"


# ==============================================================================
# 2. Win32 Working Set RAM Guardian, SHA-256 Upstream Proof & SealedOOSVault
# ==============================================================================

if sys.platform.startswith("win"):
    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]


def get_win32_rss_gb() -> Tuple[float, float]:
    if sys.platform.startswith("win"):
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return float(pmc.WorkingSetSize) / (1024.0 ** 3), float(pmc.PeakWorkingSetSize) / (1024.0 ** 3)

    ru = resource.getrusage(resource.RUSAGE_SELF)
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    divisor = (1024.0 ** 3) if sys.platform == "darwin" else (1024.0 ** 2)
    peak_gb = float(ru.ru_maxrss) / divisor
    cur_gb = peak_gb
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    cur_gb = float(parts[1]) / (1024.0 ** 2)
                break
    return cur_gb, peak_gb


def trim_win32_working_set() -> None:
    gc.collect()
    if not sys.platform.startswith("win"):
        return
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        ws_fn = getattr(k32, "K32EmptyWorkingSet", None) or ctypes.WinDLL("psapi").EmptyWorkingSet
        ws_fn.argtypes = [wintypes.HANDLE]
        ws_fn(k32.GetCurrentProcess())
    except Exception:
        pass


class PeakRAMGuardian:
    def __init__(self, ceiling_gb: float = 2.40) -> None:
        self.ceiling_gb = float(ceiling_gb)
        self.max_peak_gb: float = 0.0
        self.checkpoints: Dict[str, Dict[str, float]] = {}
        self.sample("startup")

    def sample(self, label: str) -> Tuple[float, float]:
        cur_gb, peak_gb = get_win32_rss_gb()
        eff_peak = max(cur_gb, peak_gb)
        if eff_peak > self.max_peak_gb:
            self.max_peak_gb = eff_peak
        self.checkpoints[label] = {
            "current_working_set_gb": round(cur_gb, 4),
            "peak_working_set_gb": round(eff_peak, 4),
        }
        if eff_peak > self.ceiling_gb:
            raise MemoryError(
                f"[V10 RAM CAP VIOLATION] '{label}' Peak Working Set {eff_peak:.4f} GB > {self.ceiling_gb:.2f} GB!"
            )
        return cur_gb, eff_peak

    @property
    def overall_peak_gb(self) -> float:
        _, peak_gb = get_win32_rss_gb()
        if peak_gb > self.max_peak_gb:
            self.max_peak_gb = peak_gb
        return round(self.max_peak_gb, 4)


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_upstream_readonly_sha256() -> Dict[str, str]:
    """Snapshot SHA-256 digests across optional read-only upstream data roots when mounted."""
    try:
        v9_root = resolve_v9_upstream_root()
    except FileNotFoundError:
        v9_root = DATA_ROOT / "v9_upstream"
    labeled_paths: List[Tuple[str, Path]] = [
        ("upstream_alpha_artifacts/v5_daily_base_panel_2025_2026.parquet", V5_BASE_PARQUET_PATH),
        ("upstream_alpha_artifacts/v7_daily_radical_signals_oos_2026.parquet", V7_OOS_PARQUET_PATH),
        ("upstream_alpha_artifacts/quarterly_fundamentals_pit.parquet", QUARTERLY_PIT_PARQUET_PATH),
        ("upstream_alpha_artifacts/v8_kbc_daily_5184_panel_cache.npz", KBC5184_NPZ_PATH),
        ("upstream_alpha_artifacts/v8_kbc1_daily_5184_zone_cartography_2025_2026.parquet", KBC1_ZONE_PQ_PATH),
        ("upstream_alpha_artifacts/g1_daily_signals.parquet", DATA_ROOT / "v6_gpu_dl" / "g1_daily_signals.parquet"),
        ("upstream_supply_chain/annual_supply_chain_pit_edges.parquet", SC_EDGES_PARQUET_PATH),
        ("upstream_phase2/v8_oos_2026_signals.npz", V8_OOS_NPZ_PATH),
        ("upstream_phase3/cap1_polyhedral_report.json", PHASE3_REP_JSON_PATH),
        ("upstream_v9_native_suite/v9_fusion_grand_audit.json", v9_root / "artifacts" / "v9_fusion_grand_audit.json"),
        ("upstream_v9_native_suite/v9_new_factors_oos_2026.parquet", v9_root / "artifacts" / "v9_new_factors_oos_2026.parquet"),
    ]
    return {label: sha256_file(p) for label, p in labeled_paths if p.is_file()}


class SealedOOSVault:
    """Single-Shot Cryptographic Vault protecting `2026` blind OOS excess returns (`[237..394]`, `158` days)."""

    def __init__(self, r1_ex_oos: np.ndarray, oos_days: np.ndarray, valid_oos: np.ndarray) -> None:
        assert r1_ex_oos.shape == (158, N_TOTAL_EXPECTED), f"Expected (158, 5184), got {r1_ex_oos.shape}"
        self._r1_ex_oos_private = r1_ex_oos.astype(np.float32, copy=True)
        self.oos_days = oos_days.copy()
        self.valid_oos_stock_days = int(np.sum(valid_oos))
        self._unlock_count: int = 0
        self.unlock_audit_trail: List[Dict[str, Any]] = []

    @property
    def unlock_count(self) -> int:
        return self._unlock_count

    def unlock_once_with_frozen_sha256(self, frozen_spec_sha256: str) -> np.ndarray:
        if (
            not isinstance(frozen_spec_sha256, str)
            or len(frozen_spec_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in frozen_spec_sha256.lower())
        ):
            raise RuntimeError("SealedOOSVault requires a valid 64-hex SHA-256 digest of FrozenV10DiscoverySpec!")
        if self._unlock_count >= 1:
            raise RuntimeError("SealedOOSVault ONE-SHOT LOCK VIOLATION: 2026 OOS vault was already unlocked once!")
        self._unlock_count += 1
        self.unlock_audit_trail.append({
            "unlock_seq": self._unlock_count,
            "frozen_v10_spec_sha256": frozen_spec_sha256,
            "unlocked_at_unix": round(time.time(), 3),
            "oos_shape": list(self._r1_ex_oos_private.shape),
            "valid_stock_days": self.valid_oos_stock_days,
        })
        return self._r1_ex_oos_private.copy()


# ==============================================================================
# 3. Vectorized Cross-Sectional, Causal Time-Series & 48-Control FWL Math
# ==============================================================================

def norm_ppf_acklam(u: np.ndarray) -> np.ndarray:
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


def rankdata_average_1d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    xs = arr[order]
    obs = np.empty(n, dtype=bool)
    obs[0] = True
    obs[1:] = xs[1:] != xs[:-1]
    dense = np.cumsum(obs) - 1
    count = np.nonzero(np.concatenate([obs, [True]]))[0]
    avg_ranks = 0.5 * (count[dense] + count[dense + 1] + 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = avg_ranks
    return out


def spearman_ic_1d(x: np.ndarray, y: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 5 or xa.size != ya.size:
        return 0.0
    rx = rankdata_average_1d(xa)
    ry = rankdata_average_1d(ya)
    rx -= np.mean(rx)
    ry -= np.mean(ry)
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def cs_rank_gauss_1d(v: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = np.zeros(len(v), dtype=np.float32)
    fin = valid_mask & np.isfinite(v)
    n_f = int(np.sum(fin))
    if n_f < 20:
        return out
    rk = rankdata_average_1d(v[fin])
    u = np.clip((rk - 0.5) / float(n_f), 1e-4, 1.0 - 1e-4)
    g = np.clip(norm_ppf_acklam(u), -3.0, 3.0)
    g = (g - np.mean(g)) / (np.std(g) + 1e-8)
    out[fin] = g.astype(np.float32)
    return out


def cs_rank_gauss_2d(raw_mat: np.ndarray, valid_mat: np.ndarray, sign: int = 1) -> np.ndarray:
    T, N = raw_mat.shape
    out = np.zeros((T, N), dtype=np.float32)
    sf = np.float32(sign)
    for t in range(T):
        out[t] = cs_rank_gauss_1d(raw_mat[t] * sf, valid_mat[t])
    return out


def cs_zscore_1d(v: np.ndarray, valid_mask: np.ndarray, clip_val: float = 3.5) -> np.ndarray:
    out = np.zeros(len(v), dtype=np.float32)
    fin = valid_mask & np.isfinite(v)
    if int(np.sum(fin)) < 20:
        return out
    x = np.asarray(v[fin], dtype=np.float64)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    sd = max(mad, float(np.std(x)), 1e-8)
    z = np.clip((x - med) / sd, -clip_val, clip_val)
    z = (z - float(np.mean(z))) / (float(np.std(z)) + 1e-8)
    out[fin] = z.astype(np.float32)
    return out


def ind_leave_one_out_demean_1d(
    x: np.ndarray,
    ind_id: np.ndarray,
    valid_mask: np.ndarray,
    n_ind: int = G_IND,
) -> Tuple[np.ndarray, np.ndarray]:
    n = x.shape[0]
    peer_mean = np.zeros(n, dtype=np.float64)
    res = np.zeros(n, dtype=np.float64)
    ok = valid_mask & np.isfinite(x)
    if int(np.sum(ok)) < 10:
        return res.astype(np.float32), peer_mean.astype(np.float32)
    xv = np.where(ok, np.asarray(x, dtype=np.float64), 0.0)
    gid = np.clip(np.asarray(ind_id, dtype=np.int64), 0, n_ind - 1)
    g_sum = np.bincount(gid, weights=xv, minlength=n_ind)
    g_cnt = np.bincount(gid, weights=ok.astype(np.float64), minlength=n_ind)
    tot_for_i = g_sum[gid] - xv
    cnt_for_i = g_cnt[gid] - ok.astype(np.float64)
    has_peer = ok & (cnt_for_i >= 1.0)
    peer_mean[has_peer] = tot_for_i[has_peer] / cnt_for_i[has_peer]
    res[ok] = xv[ok] - peer_mean[ok]
    return res.astype(np.float32), peer_mean.astype(np.float32)


def causal_ema_2d(mat: np.ndarray, halflife_days: float) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(mat, dtype=np.float64), nan=0.0)
    if halflife_days <= 1e-6:
        return arr.astype(np.float32)
    alpha = 1.0 - math.exp(-math.log(2.0) / float(halflife_days))
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float32)
    state = arr[0].copy()
    out[0] = state.astype(np.float32)
    one_m_a = 1.0 - alpha
    for t in range(1, T):
        state = alpha * arr[t] + one_m_a * state
        out[t] = state.astype(np.float32)
    return out


def causal_ema_span_2d(mat: np.ndarray, span: int) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(mat, dtype=np.float64), nan=0.0)
    sp = max(1, int(span))
    if sp <= 1:
        return arr.copy()
    alpha = 2.0 / float(sp + 1.0)
    T, N = arr.shape
    out = np.empty((T, N), dtype=np.float64)
    state = arr[0].copy()
    out[0] = state
    one_m_a = 1.0 - alpha
    for t in range(1, T):
        state = alpha * arr[t] + one_m_a * state
        out[t] = state
    return out


def newey_west_tstat(x: Sequence[float] | np.ndarray, max_lags: int = 5) -> Tuple[float, float]:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 5:
        return (float(np.mean(arr)) if n else 0.0), 0.0
    mu = float(np.mean(arr))
    u = arr - mu
    var_nw = float(np.dot(u, u)) / float(n)
    l_max = min(int(max_lags), n - 1)
    for lag in range(1, l_max + 1):
        w = 1.0 - float(lag) / float(l_max + 1)
        var_nw += 2.0 * w * (float(np.dot(u[lag:], u[:-lag])) / float(n))
    se = math.sqrt(max(var_nw, 1e-18) / float(n))
    return mu, (mu / se if se > 1e-12 else 0.0)


def fwl_orthogonal_ic_1d(
    z_sig: np.ndarray,
    r_target: np.ndarray,
    valid_mask: np.ndarray,
    ind_id: np.ndarray,
    X_controls: np.ndarray,
    n_ind: int = G_IND,
) -> Tuple[float, float, np.ndarray]:
    """Frisch-Waugh-Lovell cross-sectional orthogonalization wrt `31 SWS Industries + X_controls`
    (when `X_controls` has 17 columns: `10 CNE6 + 7 Prior Alphas`, total = `48` exact controls!).
    """
    n_tot = z_sig.shape[0]
    res_full = np.zeros(n_tot, dtype=np.float32)
    vt = valid_mask & np.isfinite(z_sig) & np.isfinite(r_target)
    if X_controls.ndim == 2 and X_controls.shape[0] == n_tot:
        vt = vt & np.all(np.isfinite(X_controls), axis=1)
    n_v = int(np.sum(vt))
    if n_v < 120:
        return float("nan"), float("nan"), res_full

    zh = z_sig[vt].astype(np.float64)
    ry = r_target[vt].astype(np.float64)
    if np.std(zh) <= 1e-8 or np.std(ry) <= 1e-10:
        return float("nan"), float("nan"), res_full

    ind_v = np.clip(ind_id[vt].astype(np.int64), 0, n_ind - 1)
    cnt_i = np.maximum(np.bincount(ind_v, minlength=n_ind), 1).astype(np.float64)

    def _demean_ind(vec: np.ndarray) -> np.ndarray:
        return vec - (np.bincount(ind_v, weights=vec, minlength=n_ind) / cnt_i)[ind_v]

    zh_ind = _demean_ind(zh)
    ry_ind = _demean_ind(ry)

    if X_controls.size > 0:
        Xc = X_controls[vt].astype(np.float64)
        if Xc.ndim == 1:
            Xc = Xc[:, None]
        c_mu = np.mean(Xc, axis=0, keepdims=True)
        c_sd = np.std(Xc, axis=0, keepdims=True) + 1e-6
        Xc_std = (Xc - c_mu) / c_sd
        Xc_ind = np.column_stack([_demean_ind(Xc_std[:, k]) for k in range(Xc_std.shape[1])])
        k_c = Xc_ind.shape[1]
        gram = Xc_ind.T @ Xc_ind + 1e-4 * float(n_v) * np.eye(k_c, dtype=np.float64)
        zh_res = zh_ind - Xc_ind @ np.linalg.solve(gram, Xc_ind.T @ zh_ind)
        ry_res = ry_ind - Xc_ind @ np.linalg.solve(gram, Xc_ind.T @ ry_ind)
    else:
        zh_res = zh_ind
        ry_res = ry_ind

    sd_z = float(np.std(zh_res))
    sd_r = float(np.std(ry_res))
    if sd_z <= 1e-8 or sd_r <= 1e-10:
        return float("nan"), float("nan"), res_full

    zh_norm = (zh_res - float(np.mean(zh_res))) / sd_z
    ry_norm = (ry_res - float(np.mean(ry_res))) / sd_r
    lin_ic = float(np.mean(zh_norm * ry_norm))
    rk_ic = spearman_ic_1d(zh_res, ry_res)
    res_full[vt] = zh_norm.astype(np.float32)
    return lin_ic, rk_ic, res_full


def summarize_return_series(
    net_ret: np.ndarray,
    gross_ret: Optional[np.ndarray] = None,
    turn_1way: Optional[np.ndarray] = None,
    periods_per_yr: float = 242.0,
) -> Dict[str, float]:
    nr = np.asarray(net_ret, dtype=np.float64)
    gr = np.asarray(gross_ret, dtype=np.float64) if gross_ret is not None else nr
    if nr.size < 5:
        return {
            "periods": int(nr.size),
            "ann_net_pct": 0.0,
            "ann_gross_pct": 0.0,
            "ann_vol_pct": 0.0,
            "net_sharpe_or_ir": 0.0,
            "gross_sharpe_or_ir": 0.0,
            "net_bps_per_period": 0.0,
            "max_dd_pct": 0.0,
            "win_rate_pct": 0.0,
            "mean_1way_turn_pct": 0.0,
        }
    ann_sqrt = math.sqrt(periods_per_yr)
    mu_n, sd_n = float(np.mean(nr)), float(np.std(nr, ddof=1) + 1e-12)
    mu_g, sd_g = float(np.mean(gr)), float(np.std(gr, ddof=1) + 1e-12)
    nav = np.cumprod(1.0 + np.clip(nr, -0.95, None))
    peaks = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
    mdd = float(np.min(nav / np.maximum(peaks, 1e-12) - 1.0) * 100.0)
    return {
        "periods": int(nr.size),
        "ann_net_pct": round(mu_n * periods_per_yr * 100.0, 2),
        "ann_gross_pct": round(mu_g * periods_per_yr * 100.0, 2),
        "ann_vol_pct": round(sd_n * ann_sqrt * 100.0, 2),
        "net_sharpe_or_ir": round(mu_n / sd_n * ann_sqrt, 3),
        "gross_sharpe_or_ir": round(mu_g / sd_g * ann_sqrt, 3),
        "net_bps_per_period": round(mu_n * 1e4, 2),
        "max_dd_pct": round(mdd, 2),
        "win_rate_pct": round(float(np.mean(nr > 0.0) * 100.0), 1),
        "mean_1way_turn_pct": round(float(np.mean(turn_1way) * 100.0), 2) if turn_1way is not None else 0.0,
    }


def solve_kkt_step_numpy(
    q: np.ndarray,
    d: np.ndarray,
    tau: np.ndarray,
    w_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    group_id: np.ndarray,
    group_sum: np.ndarray,
) -> np.ndarray:
    g_cnt = int(group_sum.shape[0])
    valid_b = ub > (lb + 1e-11)
    wp = np.clip(w_prev, lb, ub)
    big = 1e9
    q_hi = np.where(valid_b, q + tau - d * lb, -big)
    q_lo = np.where(valid_b, q - tau - d * ub, big)
    nu_hi = np.full(g_cnt, -big, dtype=np.float64)
    nu_lo = np.full(g_cnt, big, dtype=np.float64)
    np.maximum.at(nu_hi, group_id, q_hi)
    np.minimum.at(nu_lo, group_id, q_lo)
    nu_hi = nu_hi + 1e-2
    nu_lo = nu_lo - 1e-2
    nu = 0.5 * (nu_lo + nu_hi)
    inv_d = 1.0 / np.maximum(d, 1e-12)
    for _ in range(34):
        nu_i = nu[group_id]
        u_plus = (q - tau - nu_i) * inv_d
        u_minus = (q + tau - nu_i) * inv_d
        w = np.clip(np.minimum(np.maximum(wp, u_plus), u_minus), lb, ub)
        res = np.bincount(group_id, weights=w, minlength=g_cnt) - group_sum
        if float(np.max(np.abs(res))) <= 1e-12:
            break
        nu_lo = np.where(res > 0.0, np.maximum(nu_lo, nu), nu_lo)
        nu_hi = np.where(res < 0.0, np.minimum(nu_hi, nu), nu_hi)
        in_box = (w > lb) & (w < ub) & valid_b
        trading = in_box & ((u_plus > wp) | (u_minus < wp))
        s = np.where(trading, inv_d, 0.0)
        s_group = np.bincount(group_id, weights=s, minlength=g_cnt)
        newton = nu + res / np.maximum(s_group, 1e-14)
        mid = 0.5 * (nu_lo + nu_hi)
        use_newton = (s_group > 1e-11) & (newton > nu_lo) & (newton < nu_hi)
        nu = np.where(use_newton, newton, mid)
    nu_i = nu[group_id]
    return np.clip(np.minimum(np.maximum(wp, (q - tau - nu_i) * inv_d), (q + tau - nu_i) * inv_d), lb, ub)


def simulate_daily_kkt_portfolio(
    z_mat: np.ndarray,
    valid_mat: np.ndarray,
    r1_ex_mat: np.ndarray,
    ind_mat: np.ndarray,
    c_plan_mat: np.ndarray,
    c_realized_mat: np.ndarray,
    kkt_params: Tuple[float, float, float, float],
    reset_at_oos: bool = True,
    oos_reset_idx: int = T_DEV_END,
    gross_scale_vec: Optional[np.ndarray] = None,
    X_cne6_mat: Optional[np.ndarray] = None,
    sigma_pen_mat: Optional[np.ndarray] = None,
    kappa_mult_mat: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Daily 31-Industry + 10-CNE6 Neutral KKT Simulator with optional `P-06` Tri-Tree
    diagonal risk curvature `sigma_pen_mat` (`Sigma^eff_{t,ii}`) & execution urgency `kappa_mult_mat`.
    """
    T_cur, N = z_mat.shape
    gamma, eta, kappa, c_pen = kkt_params
    ls_gross = np.zeros(T_cur, dtype=np.float64)
    ls_net = np.zeros(T_cur, dtype=np.float64)
    ls_turn = np.zeros(T_cur, dtype=np.float64)
    lo_gross = np.zeros(T_cur, dtype=np.float64)
    lo_net = np.zeros(T_cur, dtype=np.float64)
    lo_turn = np.zeros(T_cur, dtype=np.float64)

    w_ls = np.zeros(N, dtype=np.float64)
    w_lo = np.zeros(N, dtype=np.float64)
    zero_gid = np.zeros(N, dtype=np.int64)
    one_sum = np.ones(1, dtype=np.float64)
    zero_ind_sum = np.zeros(G_IND, dtype=np.float64)

    for t in range(T_cur):
        is_reset = (t == 0) or (reset_at_oos and t == oos_reset_idx)
        if is_reset:
            w_ls = np.zeros(N, dtype=np.float64)
            w_lo = np.zeros(N, dtype=np.float64)
            vt0 = valid_mat[t]
            if int(np.sum(vt0)) > 0:
                w_lo[vt0] = 1.0 / float(np.sum(vt0))

        vt = valid_mat[t]
        zt = np.array(z_mat[t], dtype=np.float64, copy=True)
        if X_cne6_mat is not None:
            fin_v = vt & np.isfinite(zt)
            nv = int(np.sum(fin_v))
            zt[~fin_v] = 0.0
            if nv >= 64:
                zv = zt[fin_v]
                sd_orig = float(np.std(zv))
                X_sty = np.nan_to_num(X_cne6_mat[t, fin_v, :].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                gid_v = np.clip(ind_mat[t, fin_v].astype(np.int64), 0, G_IND - 1)
                cnt_g = np.maximum(np.bincount(gid_v, minlength=G_IND), 1).astype(np.float64)
                zv_dm = zv - (np.bincount(gid_v, weights=zv, minlength=G_IND) / cnt_g)[gid_v]
                Xc_dm = np.column_stack([
                    X_sty[:, k] - (np.bincount(gid_v, weights=X_sty[:, k], minlength=G_IND) / cnt_g)[gid_v]
                    for k in range(X_sty.shape[1])
                ])
                gram_c = Xc_dm.T @ Xc_dm
                eig_w, eig_v = np.linalg.eigh(gram_c)
                keep = eig_w > (1e-10 * max(float(np.max(eig_w)), 1.0))
                if np.any(keep):
                    coef_c = (eig_v[:, keep] / eig_w[keep]) @ (eig_v[:, keep].T @ (Xc_dm.T @ zv_dm))
                    zv_orth = zv_dm - Xc_dm @ coef_c
                else:
                    zv_orth = zv_dm
                sd_orth = float(np.std(zv_orth))
                if sd_orth > 1e-5 * max(sd_orig, 1.0):
                    scale_f = min(sd_orig / sd_orth, 1.25) if sd_orig > 1e-8 else 1.0
                    zt[fin_v] = zv_orth * scale_f
                else:
                    zt[fin_v] = 0.0

        cp_t = c_plan_mat[t].astype(np.float64)
        cr_t = c_realized_mat[t].astype(np.float64)
        cr_dec = 0.5 * cr_t * 1e-4
        g_mult = float(gross_scale_vec[t]) if gross_scale_vec is not None else 1.0
        sig_pen_t = np.maximum(sigma_pen_mat[t].astype(np.float64), 0.0) if sigma_pen_mat is not None else 0.0
        kap_m_t = np.clip(kappa_mult_mat[t].astype(np.float64), 0.50, 2.00) if kappa_mult_mat is not None else 1.0

        w_max_ls = 0.0025 * g_mult
        sc_ls = 1.0 / max(w_max_ls, 1e-6)
        gamma_eff = gamma * (1.0 + sig_pen_t)
        d_ls = (gamma_eff + eta) * sc_ls * np.ones(N, dtype=np.float64)
        z_adj = zt / (1.0 + 0.35 * c_pen * (cp_t / 10.0))
        q_ls = z_adj + (eta * sc_ls) * w_ls
        tau_ls = (kappa * kap_m_t) * (cp_t / 10.0)
        lb_ls = np.where(vt, -w_max_ls, 0.0)
        ub_ls = np.where(vt, w_max_ls, 0.0)
        wn_ls = solve_kkt_step_numpy(q_ls, d_ls, tau_ls, w_ls, lb_ls, ub_ls, ind_mat[t], zero_ind_sum)
        norm_denom = max(float(0.5 * np.sum(np.abs(wn_ls))) / max(g_mult, 1e-6), 1e-6)
        if is_reset:
            turn_ls_t, cost_ls_t = 0.0, 0.0
        else:
            dw_ls = np.abs(wn_ls - w_ls)
            turn_ls_t = float(0.5 * np.sum(dw_ls)) / norm_denom
            cost_ls_t = float(np.sum(cr_dec * dw_ls)) / norm_denom
        g_ls_t = float(np.sum(wn_ls * r1_ex_mat[t])) / norm_denom
        ls_gross[t] = g_ls_t
        ls_net[t] = g_ls_t - cost_ls_t
        ls_turn[t] = turn_ls_t
        w_ls = wn_ls

        w_max_lo = 0.004
        sc_lo = 1.0 / w_max_lo
        d_lo = (gamma_eff + eta) * sc_lo * np.ones(N, dtype=np.float64)
        q_lo = zt - c_pen * (cp_t / 10.0) + (eta * sc_lo) * w_lo
        tau_lo = (kappa * kap_m_t) * (cp_t / 10.0)
        lb_lo = np.where(vt, 0.0, w_lo)
        ub_lo = np.where(vt, w_max_lo, w_lo)
        wn_lo = solve_kkt_step_numpy(q_lo, d_lo, tau_lo, w_lo, lb_lo, ub_lo, zero_gid, one_sum)
        if is_reset:
            turn_lo_t, cost_lo_t = 0.0, 0.0
        else:
            dw_lo = np.abs(wn_lo - w_lo)
            turn_lo_t = float(0.5 * np.sum(dw_lo))
            cost_lo_t = float(np.sum(cr_dec * dw_lo))
        g_lo_t = float(np.sum(wn_lo * r1_ex_mat[t])) * g_mult
        lo_gross[t] = g_lo_t
        lo_net[t] = g_lo_t - cost_lo_t * g_mult
        lo_turn[t] = turn_lo_t * g_mult
        w_lo = wn_lo

    return {
        "ls_gross": ls_gross,
        "ls_net": ls_net,
        "ls_turn": ls_turn,
        "lo_gross": lo_gross,
        "lo_net": lo_net,
        "lo_turn": lo_turn,
    }


# ==============================================================================
# 4. Incremental Cholesky k-DPP & ONS / ADDIS / e-BH Anytime-Valid Martingales
# ==============================================================================

@dataclass
class KDPPSelectionResult:
    selected_indices: List[int]
    marginal_log_gains: List[float]
    total_log_det: float
    wall_clock_ms: float


class FastGreedyCholeskyKDPP:
    def __init__(self, quality_exponent: float = 1.10, diag_jitter: float = 1e-3, min_det_gain: float = 1e-12) -> None:
        self.quality_exponent = float(quality_exponent)
        self.diag_jitter = float(diag_jitter)
        self.min_det_gain = float(min_det_gain)

    def select(self, qualities: np.ndarray, unit_features: np.ndarray, k: int) -> KDPPSelectionResult:
        t0 = time.perf_counter()
        q_raw = np.maximum(np.asarray(qualities, dtype=np.float64).reshape(-1), 1e-6) ** self.quality_exponent
        Phi = np.asarray(unit_features, dtype=np.float64)
        norms = np.maximum(np.linalg.norm(Phi, axis=1, keepdims=True), 1e-12)
        Phi_u = Phi / norms
        M, _ = Phi_u.shape
        k_eff = min(int(k), M)
        if k_eff <= 0:
            return KDPPSelectionResult([], [], 0.0, 0.0)

        d2 = (q_raw * q_raw) * (1.0 + self.diag_jitter)
        c_mat = np.zeros((k_eff, M), dtype=np.float64)
        selected: List[int] = []
        chosen_mask = np.zeros(M, dtype=bool)
        log_gains: List[float] = []

        for step in range(k_eff):
            avail_d2 = np.where(chosen_mask, -1.0, d2)
            j_star = int(np.argmax(avail_d2))
            best_d2 = float(avail_d2[j_star])
            if best_d2 <= self.min_det_gain:
                break
            selected.append(j_star)
            chosen_mask[j_star] = True
            dj = math.sqrt(best_d2)
            log_gains.append(math.log(best_d2))
            if step + 1 >= k_eff:
                break
            sim = Phi_u @ Phi_u[j_star]
            l_row = (q_raw[j_star] * q_raw) * sim
            l_row[j_star] = (q_raw[j_star] ** 2) * (1.0 + self.diag_jitter)
            e_vec = (l_row - (c_mat[:step, j_star] @ c_mat[:step, :])) / dj if step > 0 else (l_row / dj)
            c_mat[step, :] = e_vec
            d2 = np.maximum(0.0, d2 - e_vec * e_vec)

        ms = (time.perf_counter() - t0) * 1000.0
        return KDPPSelectionResult(selected, log_gains, float(sum(log_gains)), round(ms, 4))


ONS_EXP_CONCAVITY_CONST: float = 2.0 / (2.0 - math.log(3.0))


class OnsBettingProcess:
    def __init__(
        self,
        delta_margin: float = 0.0,
        lower: float = 1.0,
        upper: float = 1.0,
        lambda_max: float = 0.78,
        lambda_init: float = 0.20,
        safety_cap: float = 0.82,
    ) -> None:
        self.delta_margin = float(delta_margin)
        self.lower = float(lower)
        self.upper = float(upper)
        self.neg_span = self.lower + self.delta_margin
        self.pos_span = self.upper - self.delta_margin
        self.norm_span = max(self.neg_span, self.pos_span)
        self.lambda_max_eff = min(float(lambda_max), float(safety_cap) / self.neg_span)
        self.lambda_init = min(max(0.0, float(lambda_init)), self.lambda_max_eff)
        self._tilde_max = self.lambda_max_eff * self.norm_span
        self.reset()

    def reset(self) -> None:
        self.t: int = 0
        self.log_wealth: float = 0.0
        self.wealth: float = 1.0
        self.max_wealth: float = 1.0
        self.max_post_wealth: float = 0.0
        self.current_lambda: float = self.lambda_init
        self._tilde_lambda: float = self.lambda_init * self.norm_span
        self._ons_hessian: float = 1.0
        self.wealth_history: List[float] = []

    def step(self, d_val: float) -> float:
        clipped_d = min(self.upper, max(-self.lower, float(d_val)))
        lam_t = self.current_lambda
        excess = clipped_d - self.delta_margin
        mult = 1.0 + lam_t * excess
        if mult <= 0.0:
            raise RuntimeError(f"Martingale positivity violated: {mult}")
        self.t += 1
        self.log_wealth += math.log(mult)
        self.wealth = math.exp(min(self.log_wealth, 700.0))
        self.max_wealth = max(self.max_wealth, self.wealth)
        self.max_post_wealth = self.wealth if self.t == 1 else max(self.max_post_wealth, self.wealth)
        self.wealth_history.append(self.wealth)
        g_t = excess / self.norm_span
        z_t = g_t / (1.0 + self._tilde_lambda * g_t)
        self._ons_hessian += z_t * z_t
        raw_next = self._tilde_lambda + ONS_EXP_CONCAVITY_CONST * (z_t / self._ons_hessian)
        self._tilde_lambda = min(self._tilde_max, max(0.0, raw_next))
        self.current_lambda = self._tilde_lambda / self.norm_span
        return self.wealth

    def anytime_p_value(self, use_running_max: bool = True) -> float:
        if self.t == 0:
            return 1.0
        ref = self.max_post_wealth if use_running_max else self.wealth
        return 1.0 if ref <= 1.0 else max(0.0, min(1.0, 1.0 / ref))


class AddisOnlineFDR:
    def __init__(
        self,
        alpha: float = 0.05,
        tau: float = 0.80,
        lam: float = 0.08,
        w0: float = 0.046,
        q: float = 1.6,
        candidate_masking: bool = True,
        max_horizon: int = 512,
    ) -> None:
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.lam = float(lam)
        self.w0 = float(w0)
        self.q = float(q)
        self.candidate_masking = bool(candidate_masking)
        h_cap = max(1, int(max_horizon))
        c_norm = sum(1.0 / (j ** self.q) for j in range(1, h_cap + 1))
        self._gamma_cache = [(1.0 / (j ** self.q)) / c_norm for j in range(1, h_cap + 1)]
        self.step_idx: int = 0
        self.t_selected: int = 0
        self.k_non_cand: int = 0
        self.discovery_counters: List[int] = []
        self.discarded_nulls: int = 0
        self.history: List[Dict[str, Any]] = []

    def _gamma(self, m: int) -> float:
        idx = max(1, int(m))
        if idx <= len(self._gamma_cache):
            return self._gamma_cache[idx - 1]
        return self._gamma_cache[-1] * ((len(self._gamma_cache) / float(idx)) ** self.q)

    def peek_next_alpha(self) -> float:
        base_c = self.k_non_cand if self.candidate_masking else self.t_selected
        m_pros = base_c + 1
        wealth_rate = self.w0 * self._gamma(m_pros)
        for idx_d, tau_k_star in enumerate(self.discovery_counters):
            lag = max(1, m_pros - tau_k_star)
            reward = (self.alpha - self.w0) if (idx_d == 0 or not self.candidate_masking) else self.alpha
            wealth_rate += reward * self._gamma(lag)
        return min(self.lam, (self.tau - self.lam) * wealth_rate)

    def test_p_value(self, p_val: float, cand_id: str = "") -> Tuple[bool, float]:
        self.step_idx += 1
        p = max(0.0, min(1.0, float(p_val)))
        alpha_j = self.peek_next_alpha()
        selected_s = p <= self.tau
        candidate_c = p <= self.lam
        rejected = p <= alpha_j
        if not selected_s:
            self.discarded_nulls += 1
        else:
            self.t_selected += 1
            if self.candidate_masking:
                if rejected:
                    self.discovery_counters.append(self.k_non_cand)
                if not candidate_c:
                    self.k_non_cand += 1
            else:
                if rejected:
                    self.discovery_counters.append(self.t_selected)
        self.history.append({
            "step": self.step_idx,
            "cand_id": cand_id,
            "p_val": round(p, 6),
            "discarded_zero_cost": (not selected_s),
            "alpha_t": round(alpha_j, 6),
            "rejected": rejected,
        })
        return rejected, alpha_j


def ebh_discoveries(e_values: Sequence[float] | np.ndarray, alpha: float = 0.05) -> List[int]:
    arr = np.asarray(e_values, dtype=np.float64)
    k_tot = int(arr.size)
    if k_tot == 0:
        return []
    order = np.argsort(-arr, kind="mergesort")
    sorted_e = arr[order]
    ranks = np.arange(1, k_tot + 1, dtype=np.float64)
    qual = np.flatnonzero((ranks * sorted_e) >= (float(k_tot) / float(alpha)))
    if qual.size == 0:
        return []
    k_star = int(qual[-1] + 1)
    return sorted(order[:k_star].tolist())


# ==============================================================================
# 5. V10 Native Semantic Data Gateway & Barra CNE6 PIT Attribution Engine
# ==============================================================================

@dataclass(frozen=True)
class SemanticViewSpec:
    semantic_id: str
    backing_uri: str
    partition_scheme: str
    sort_columns: Tuple[str, ...]
    allowed_roles: Tuple[str, ...]
    pit_guard_expr: str
    excludes_quarantine: bool
    columns: Tuple[str, ...]


class V10SemanticDataGateway:
    """Native `<domain>.<type>.<freq>` ACL Gateway + `O5` Two-Tier Quarantine Firewall."""

    def __init__(self) -> None:
        self._sources: Dict[str, SemanticViewSpec] = {}
        self._backing_views: Dict[str, Any] = {}
        self.audit_log: List[Dict[str, Any]] = []
        self._register_standard_views()

    def _register_standard_views(self) -> None:
        specs = [
            SemanticViewSpec(
                semantic_id="stock.holographic_lob.day",
                backing_uri="v10_mmap://hf_alpha_l1_atomic/holographic_lob_day",
                partition_scheme="VALUE(2020.01..2026.12) + HASH(SecurityID, 16)",
                sort_columns=("SecurityID", "TradeDate"),
                allowed_roles=("research_agent", "autonomous_solver", "risk_committee", "readonly_dashboard"),
                pit_guard_expr="ArrivalClockHHMM <= 1500 && CanEnterSignal == true",
                excludes_quarantine=True,
                columns=("TradeDate", "SecurityID", "SwsIndL1", "z_wall", "z_resil", "z_fric", "z_maker", "z_parent_resil", "z_fill_purity", "z_q_depl"),
            ),
            SemanticViewSpec(
                semantic_id="stock.pit_fundamental.event",
                backing_uri="v10_mmap://pit_fundamental/quarterly_and_consensus_pit",
                partition_scheme="VALUE(2015.01..2026.12) + HASH(SecurityID, 8)",
                sort_columns=("SecurityID", "DiscloseDate", "OccurDate"),
                allowed_roles=("research_agent", "autonomous_solver", "risk_committee"),
                pit_guard_expr="DiscloseDate < TradeDate && CanEnterSignal == true && IsQuarantined == false",
                excludes_quarantine=True,
                columns=("SecurityID", "OccurDate", "DiscloseDate", "CanEnterSignal", "BookEquity", "TotalAssets", "TotalLiab", "NetProfitTTM", "OperCashFlowTTM"),
            ),
            SemanticViewSpec(
                semantic_id="stock.universe.pit_member",
                backing_uri="v10_mmap://pit_universe/index_constituents_pit",
                partition_scheme="VALUE(2015.01..2026.12)",
                sort_columns=("IndexCode", "SecurityID", "TradeDate"),
                allowed_roles=("research_agent", "autonomous_solver", "portfolio_kkt", "risk_committee"),
                pit_guard_expr="EffectiveFrom < TradeDate && (EffectiveTo IS NULL || EffectiveTo >= TradeDate)",
                excludes_quarantine=True,
                columns=("TradeDate", "IndexCode", "SecurityID", "BenchWeight", "BoardRegime", "MinLotShares"),
            ),
            SemanticViewSpec(
                semantic_id="stock.cne6_style.day",
                backing_uri="v10_mmap://risk_cne6/cne6_pit_exposures",
                partition_scheme="VALUE(2020.01..2026.12) + HASH(SecurityID, 8)",
                sort_columns=("SecurityID", "TradeDate"),
                allowed_roles=("research_agent", "autonomous_solver", "portfolio_kkt", "risk_committee"),
                pit_guard_expr="PriorDate < TradeDate",
                excludes_quarantine=True,
                columns=("TradeDate", "SecurityID", "PriorDate") + CNE6_STYLE_NAMES,
            ),
            SemanticViewSpec(
                semantic_id="stock.manifold_twins.vec48d",
                backing_uri="v10_mmap://manifold_atlas/twins_48d_index",
                partition_scheme="VALUE(2020.01..2026.12) + BOARD_SHARD",
                sort_columns=("BoardRegime", "SecurityID", "TradeDate"),
                allowed_roles=("research_agent", "intraday_mppc", "risk_committee"),
                pit_guard_expr="TwinDate < TradeDate",
                excludes_quarantine=True,
                columns=("TradeDate", "SecurityID", "AtlasChartID", "ManifoldCoord48d", "EmpFillProb"),
            ),
            SemanticViewSpec(
                semantic_id="convbond.market.day",
                backing_uri="v10_mmap://multi_asset/convbond_t0_day",
                partition_scheme="VALUE(2020.01..2026.12)",
                sort_columns=("BondID", "TradeDate"),
                allowed_roles=("research_agent", "portfolio_kkt"),
                pit_guard_expr="UnderlyingStockID != '' && SettlementT == 0",
                excludes_quarantine=True,
                columns=("TradeDate", "BondID", "UnderlyingStockID", "ConversionPremium", "LimitPct", "LotSize"),
            ),
            SemanticViewSpec(
                semantic_id="stock.quarantine_narrative.day",
                backing_uri="v10_mmap://quarantine_zone/unverified_media_frenzy",
                partition_scheme="VALUE(2020.01..2026.12)",
                sort_columns=("SecurityID", "TradeDate"),
                allowed_roles=("risk_committee", "research_agent"),
                pit_guard_expr="ArrivalClockHHMM <= 1500 && UnsignedRiskCorridorOnly == true",
                excludes_quarantine=False,
                columns=("TradeDate", "SecurityID", "UnsignedFrenzyWidthZ"),
            ),
        ]
        for sp in specs:
            self._sources[sp.semantic_id] = sp

    def bind_backing_view(self, semantic_id: str, view_obj: Any) -> None:
        if semantic_id not in self._sources:
            raise KeyError(f"Unregistered V10 semantic view: {semantic_id}")
        self._backing_views[semantic_id] = view_obj

    def query_datasource(
        self,
        semantic_id: str,
        caller_role: str = "research_agent",
        include_quarantine_attempt: bool = False,
        target_layer: str = "L4_ALPHA",
    ) -> Dict[str, Any]:
        if "://" in semantic_id or "/" in semantic_id or "\\" in semantic_id:
            self.audit_log.append({"target": semantic_id, "role": caller_role, "status": "BLOCKED_RAW_PATH_SCAN"})
            raise PermissionError(f"[V10 ACL VIOLATION] Direct bare path scan '{semantic_id}' is forbidden!")
        if semantic_id not in self._sources:
            self.audit_log.append({"target": semantic_id, "role": caller_role, "status": "BLOCKED_UNKNOWN_VIEW"})
            raise PermissionError(f"[V10 ACL VIOLATION] Unknown semantic view '{semantic_id}'.")
        spec = self._sources[semantic_id]
        if caller_role not in spec.allowed_roles:
            self.audit_log.append({"target": semantic_id, "role": caller_role, "status": "BLOCKED_ROLE_UNAUTHORIZED"})
            raise PermissionError(f"[V10 ACL VIOLATION] Role '{caller_role}' unauthorized for '{semantic_id}'.")
        is_quarantine = include_quarantine_attempt or (not spec.excludes_quarantine)
        if is_quarantine:
            if target_layer != "L5_RISK_CORRIDOR":
                self.audit_log.append({"target": semantic_id, "role": caller_role, "status": "BLOCKED_QUARANTINE_L4"})
                raise PermissionError(f"[V10 O5 FIREWALL] Quarantined source '{semantic_id}' blocked from '{target_layer}'!")
            self.audit_log.append({"target": semantic_id, "role": caller_role, "status": "GRANTED_O5_UNSIGNED_CORRIDOR"})
            return {
                "spec": asdict(spec),
                "backend_mode": "v10_native_parquet_mmap_gateway",
                "has_bound_tensor": semantic_id in self._backing_views,
                "o5_unsigned_risk_corridor_only": True,
                "alpha_direction_allowed": False,
            }
        self.audit_log.append({"target": semantic_id, "role": caller_role, "status": "GRANTED"})
        return {
            "spec": asdict(spec),
            "backend_mode": "v10_native_parquet_mmap_gateway",
            "has_bound_tensor": semantic_id in self._backing_views,
            "o5_unsigned_risk_corridor_only": False,
            "alpha_direction_allowed": True,
        }


def build_strict_pit_cne6_10styles_tensor(
    days: np.ndarray,
    syms: np.ndarray,
    valid: np.ndarray,
    ln_mcap: np.ndarray,
    beta20: np.ndarray,
    past_1d: np.ndarray,
    past_20d: np.ndarray,
    vol20: np.ndarray,
    ln_turn: np.ndarray,
    fric: np.ndarray,
    quarterly_pit_path: Path = QUARTERLY_PIT_PARQUET_PATH,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    import pandas as pd

    T, N = ln_mcap.shape
    X_cne6 = np.zeros((T, N, 10), dtype=np.float32)

    q_cols = [
        "symbol", "available_date", "total_assets", "total_liab",
        "total_hldr_eqy_exc_min_int", "n_income_attr_p_ttm",
        "n_cashflow_act_ttm", "revenue_ttm_yoy", "profit_ttm_yoy",
    ]
    df_q = pd.read_parquet(quarterly_pit_path, columns=q_cols)
    df_q = df_q[df_q["symbol"].isin(set(syms.tolist())) & df_q["available_date"].notna()].copy()
    df_q["avail_int"] = pd.to_datetime(df_q["available_date"]).dt.strftime("%Y%m%d").astype(np.int64)
    df_q.sort_values(["symbol", "avail_int"], kind="mergesort", inplace=True)

    sym_to_n = {str(s): i for i, s in enumerate(syms.tolist())}
    pit_book = np.full((T, N), np.nan, dtype=np.float32)
    pit_earn_cf = np.full((T, N), np.nan, dtype=np.float32)
    pit_growth = np.full((T, N), np.nan, dtype=np.float32)
    pit_lev = np.full((T, N), np.nan, dtype=np.float32)

    days_i64 = days.astype(np.int64)
    max_pit_leak_days = 0

    for sym_str, grp in df_q.groupby("symbol", sort=False):
        ni = sym_to_n.get(str(sym_str))
        if ni is None:
            continue
        av = grp["avail_int"].to_numpy(np.int64)
        pos = np.searchsorted(av, days_i64, side="left") - 1
        has = pos >= 0
        if not np.any(has):
            continue
        p_valid = pos[has]
        if np.any(av[p_valid] >= days_i64[has]):
            max_pit_leak_days += 1

        eq_arr = grp["total_hldr_eqy_exc_min_int"].to_numpy(np.float64)
        ta_arr = grp["total_assets"].to_numpy(np.float64)
        tl_arr = grp["total_liab"].to_numpy(np.float64)
        ni_arr = np.nan_to_num(grp["n_income_attr_p_ttm"].to_numpy(np.float64), nan=0.0)
        cf_arr = np.nan_to_num(grp["n_cashflow_act_ttm"].to_numpy(np.float64), nan=0.0)
        ry_arr = np.clip(np.nan_to_num(grp["revenue_ttm_yoy"].to_numpy(np.float64), nan=0.0), -2.0, 5.0)
        py_arr = np.clip(np.nan_to_num(grp["profit_ttm_yoy"].to_numpy(np.float64), nan=0.0), -3.0, 6.0)

        pit_book[has, ni] = eq_arr[p_valid].astype(np.float32)
        pit_earn_cf[has, ni] = (0.5 * ni_arr[p_valid] + 0.5 * cf_arr[p_valid]).astype(np.float32)
        pit_growth[has, ni] = (0.5 * ry_arr[p_valid] + 0.5 * py_arr[p_valid]).astype(np.float32)
        lev_v = np.where(ta_arr[p_valid] > 1e5, tl_arr[p_valid] / np.maximum(ta_arr[p_valid], 1.0), np.nan)
        pit_lev[has, ni] = lev_v.astype(np.float32)

    del df_q
    gc.collect()

    for t in range(T):
        tp = max(0, t - 1)
        vt = valid[t]
        if int(np.sum(vt)) < 50:
            continue

        mcap_rmb_prev = np.exp(np.clip(ln_mcap[tp].astype(np.float64), 16.0, 29.0))
        sqrt_cap_w = np.where(vt, np.sqrt(mcap_rmb_prev), 0.0)
        w_norm = sqrt_cap_w / max(float(np.sum(sqrt_cap_w)), 1e-12)

        def _cap_std(raw_1d: np.ndarray) -> np.ndarray:
            out = np.zeros(N, dtype=np.float64)
            ok = vt & np.isfinite(raw_1d)
            if int(np.sum(ok)) < 30:
                return out
            med = float(np.median(raw_1d[ok]))
            mad = max(float(np.median(np.abs(raw_1d[ok] - med))) * 1.4826, float(np.std(raw_1d[ok])), 1e-8)
            clipped = np.clip(np.where(ok, raw_1d, med), med - 3.5 * mad, med + 3.5 * mad)
            mu_w = float(np.sum(w_norm * clipped))
            sd_v = float(np.std(clipped[vt])) + 1e-8
            out[vt] = (clipped[vt] - mu_w) / sd_v
            return out

        z_sz = _cap_std(ln_mcap[tp].astype(np.float64))
        z_bt = _cap_std(beta20[tp].astype(np.float64))
        z_mm = _cap_std((past_20d[tp] - past_1d[tp]).astype(np.float64))

        raw_vol = _cap_std(vol20[tp].astype(np.float64))
        B_sb = np.column_stack([np.ones(int(np.sum(vt))), z_sz[vt], z_bt[vt]])
        coef_v, _, _, _ = np.linalg.lstsq(B_sb, raw_vol[vt], rcond=None)
        res_vol = np.zeros(N, dtype=np.float64)
        res_vol[vt] = raw_vol[vt] - B_sb @ coef_v
        z_rv = _cap_std(res_vol)

        sz_cubed = -(z_sz ** 3)
        B_s = np.column_stack([np.ones(int(np.sum(vt))), z_sz[vt]])
        coef_nl, _, _, _ = np.linalg.lstsq(B_s, sz_cubed[vt], rcond=None)
        nl_sz = np.zeros(N, dtype=np.float64)
        nl_sz[vt] = sz_cubed[vt] - B_s @ coef_nl
        z_nl = _cap_std(nl_sz)

        btop_raw = pit_book[t].astype(np.float64) / mcap_rmb_prev
        ey_raw = pit_earn_cf[t].astype(np.float64) / mcap_rmb_prev
        liq_raw = 0.70 * ln_turn[tp].astype(np.float64) + 0.30 * fric[tp].astype(np.float64)

        X_cne6[t, :, 0] = z_sz.astype(np.float32)
        X_cne6[t, :, 1] = z_bt.astype(np.float32)
        X_cne6[t, :, 2] = z_mm.astype(np.float32)
        X_cne6[t, :, 3] = z_rv.astype(np.float32)
        X_cne6[t, :, 4] = z_nl.astype(np.float32)
        X_cne6[t, :, 5] = _cap_std(btop_raw).astype(np.float32)
        X_cne6[t, :, 6] = _cap_std(liq_raw).astype(np.float32)
        X_cne6[t, :, 7] = _cap_std(ey_raw).astype(np.float32)
        X_cne6[t, :, 8] = _cap_std(pit_growth[t].astype(np.float64)).astype(np.float32)
        X_cne6[t, :, 9] = _cap_std(pit_lev[t].astype(np.float64)).astype(np.float32)

    del pit_book, pit_earn_cf, pit_growth, pit_lev
    trim_win32_working_set()

    cne6_meta = {
        "style_count": len(CNE6_STYLE_NAMES),
        "style_names": list(CNE6_STYLE_NAMES),
        "pit_violations_detected": int(max_pit_leak_days),
        "strict_t_minus_1_market_lag": True,
        "strict_disclose_before_trade_date": True,
    }
    return X_cne6, cne6_meta


class BarraCNE6XSigmaRhoAttributor:
    """Native Barra CNE6 (`CNLT`) WLS Cross-Sectional Factor Model & `X-Sigma-Rho` Attribution."""

    def __init__(self, X_cne6: np.ndarray, ind_mat: np.ndarray, valid: np.ndarray, ln_mcap: np.ndarray) -> None:
        self.X_cne6 = X_cne6
        self.ind_mat = ind_mat
        self.valid = valid
        self.ln_mcap = ln_mcap

    def attribute_signal_or_weights(
        self,
        z_or_active_w: np.ndarray,
        r1_ex: np.ndarray,
        t_slice: slice,
        is_active_weight: bool = False,
    ) -> Dict[str, Any]:
        idxs = range(*t_slice.indices(self.X_cne6.shape[0]))
        tot_rets: List[float] = []
        ind_rets: List[float] = []
        style_rets: List[float] = []
        spec_rets: List[float] = []
        style_contrib_accum = np.zeros(10, dtype=np.float64)
        daily_r2: List[float] = []

        for t in idxs:
            if T_TRAIN_END <= t < T_VAL_START:
                continue
            vt = self.valid[t] & np.isfinite(r1_ex[t]) & np.isfinite(z_or_active_w[t])
            nv = int(np.sum(vt))
            if nv < 120:
                continue

            if is_active_weight:
                w_act = np.where(vt, z_or_active_w[t].astype(np.float64), 0.0)
            else:
                zt = z_or_active_w[t, vt].astype(np.float64)
                gid_v = np.clip(self.ind_mat[t, vt], 0, G_IND - 1)
                cnt_g = np.maximum(np.bincount(gid_v, minlength=G_IND), 1.0)
                zt_ind = zt - (np.bincount(gid_v, weights=zt, minlength=G_IND) / cnt_g)[gid_v]
                denom = max(float(0.5 * np.sum(np.abs(zt_ind))), 1e-8)
                w_act = np.zeros(self.valid.shape[1], dtype=np.float64)
                w_act[vt] = zt_ind / denom

            tp = max(0, t - 1)
            sqrt_cap = np.sqrt(np.exp(np.clip(self.ln_mcap[tp, vt].astype(np.float64), 16.0, 29.0)))
            sw = sqrt_cap / max(float(np.mean(sqrt_cap)), 1e-8)

            gid_v = np.clip(self.ind_mat[t, vt], 0, G_IND - 1)
            X_ind = np.zeros((nv, G_IND), dtype=np.float64)
            X_ind[np.arange(nv), gid_v] = 1.0
            X_sty = self.X_cne6[t, vt, :].astype(np.float64)
            X_full = np.hstack([X_ind, X_sty])

            y = r1_ex[t, vt].astype(np.float64)
            Xw = X_full * sw[:, None]
            yw = y * sw
            gram = Xw.T @ Xw + 1e-5 * np.eye(G_IND + 10, dtype=np.float64)
            f_ret = np.linalg.solve(gram, Xw.T @ yw)
            u_spec = y - X_full @ f_ret

            ss_tot = float(np.sum((yw - np.mean(yw)) ** 2))
            ss_res = float(np.sum((u_spec * sw) ** 2))
            if ss_tot > 1e-16:
                daily_r2.append(max(0.0, 1.0 - ss_res / ss_tot))

            wv = w_act[vt]
            exp_ind = X_ind.T @ wv
            exp_sty = X_sty.T @ wv
            r_ind_t = float(exp_ind @ f_ret[:G_IND])
            r_sty_vec = exp_sty * f_ret[G_IND:]
            r_sty_t = float(np.sum(r_sty_vec))
            r_spc_t = float(wv @ u_spec)
            r_tot_t = float(wv @ y)

            tot_rets.append(r_tot_t)
            ind_rets.append(r_ind_t)
            style_rets.append(r_sty_t)
            spec_rets.append(r_spc_t)
            style_contrib_accum += r_sty_vec

        n_d = max(len(tot_rets), 1)
        tot_arr = np.asarray(tot_rets, dtype=np.float64)
        ind_arr = np.asarray(ind_rets, dtype=np.float64)
        sty_arr = np.asarray(style_rets, dtype=np.float64)
        spc_arr = np.asarray(spec_rets, dtype=np.float64)

        ann = 242.0
        sq_ann = math.sqrt(ann)
        tot_ir = float(np.mean(tot_arr) / (np.std(tot_arr, ddof=1) + 1e-12) * sq_ann) if len(tot_arr) > 5 else 0.0
        spc_ir = float(np.mean(spc_arr) / (np.std(spc_arr, ddof=1) + 1e-12) * sq_ann) if len(spc_arr) > 5 else 0.0
        _, spc_nwt = newey_west_tstat(spc_arr, 5)

        var_ind = float(np.var(ind_arr, ddof=1)) if len(ind_arr) > 5 else 0.0
        var_sty = float(np.var(sty_arr, ddof=1)) if len(sty_arr) > 5 else 0.0
        var_spc = float(np.var(spc_arr, ddof=1)) if len(spc_arr) > 5 else 0.0
        var_sum = max(var_ind + var_sty + var_spc, 1e-18)

        tot_abs_ret = abs(float(np.mean(ind_arr))) + abs(float(np.mean(sty_arr))) + abs(float(np.mean(spc_arr))) + 1e-18
        per_style_ann_bps = {
            CNE6_STYLE_NAMES[k]: round(float(style_contrib_accum[k] / float(n_d)) * ann * 1e4, 2)
            for k in range(10)
        }
        return {
            "days_attributed": len(tot_rets),
            "mean_cne6_cross_sectional_r2": round(float(np.mean(daily_r2)) if daily_r2 else 0.0, 4),
            "ann_total_active_ret_pct": round(float(np.mean(tot_arr)) * ann * 100.0, 2),
            "ann_pure_specific_ret_pct": round(float(np.mean(spc_arr)) * ann * 100.0, 2),
            "ann_pure_style_ret_pct": round(float(np.mean(sty_arr)) * ann * 100.0, 2),
            "ann_pure_industry_ret_pct": round(float(np.mean(ind_arr)) * ann * 100.0, 2),
            "total_active_ir": round(tot_ir, 3),
            "pure_specific_ir": round(spc_ir, 3),
            "pure_specific_nw_t": round(spc_nwt, 3),
            "specific_return_abs_share_pct": round(abs(float(np.mean(spc_arr))) / tot_abs_ret * 100.0, 2),
            "x_sigma_rho_specific_risk_share_pct": round(var_spc / var_sum * 100.0, 2),
            "x_sigma_rho_style_risk_share_pct": round(var_sty / var_sum * 100.0, 2),
            "x_sigma_rho_industry_risk_share_pct": round(var_ind / var_sum * 100.0, 2),
            "per_cne6_style_ann_contrib_bps": per_style_ann_bps,
        }


class CrossAssetGaugeUnifier:
    """Cross-Board & Multi-Asset Gauge Adapter (`Main / ChiNext / STAR_688 / ConvBond_T0 / ETF_PCF`)."""

    @staticmethod
    def apply_gauge_and_lot_rules(
        syms: np.ndarray,
        raw_signal_1d: np.ndarray,
        target_rmb_notional: np.ndarray,
        close_px_1d: np.ndarray,
        asset_class: str = "ASHARE_EQUITY",
    ) -> Dict[str, Any]:
        n = syms.shape[0]
        is_star_688 = np.array([str(s).startswith(("688", "689")) for s in syms], dtype=bool)
        is_chinext = np.array([str(s).startswith(("300", "301")) for s in syms], dtype=bool)

        if asset_class == "CONVBOND_T0":
            limit_pct = np.full(n, 0.20, dtype=np.float64)
            min_lot = np.full(n, 10, dtype=np.int64)
            settlement_lag_days = 0
        elif asset_class == "ETF_PCF_BASKET":
            limit_pct = np.where(is_star_688 | is_chinext, 0.20, 0.10)
            min_lot = np.full(n, 100, dtype=np.int64)
            settlement_lag_days = 0
        else:
            limit_pct = np.where(is_star_688 | is_chinext, 0.20, 0.10)
            min_lot = np.where(is_star_688, 200, 100)
            settlement_lag_days = 1

        gauge_scale = np.sqrt(0.10 / limit_pct)
        gauged_signal = raw_signal_1d.astype(np.float64) * gauge_scale
        px_safe = np.maximum(close_px_1d.astype(np.float64), 0.01)
        raw_shares = np.maximum(0.0, target_rmb_notional.astype(np.float64)) / px_safe
        lot_shares = np.zeros(n, dtype=np.int64)
        for i in range(n):
            sh = int(math.floor(raw_shares[i]))
            if is_star_688[i] and asset_class == "ASHARE_EQUITY":
                lot_shares[i] = sh if sh >= 200 else 0
            else:
                lot_shares[i] = (sh // int(min_lot[i])) * int(min_lot[i])

        return {
            "asset_class": asset_class,
            "settlement_lag_days": settlement_lag_days,
            "star_688_count": int(np.sum(is_star_688)),
            "chinext_count": int(np.sum(is_chinext)),
            "gauged_signal": gauged_signal.astype(np.float32),
            "lot_rounded_shares": lot_shares,
            "odd_lot_violations_after_gauge": int(np.sum((lot_shares > 0) & is_star_688 & (lot_shares < 200)))
            if asset_class == "ASHARE_EQUITY" else 0,
        }


# ==============================================================================
# 6. Unified `V10PanelBundle` (Attribute + Dict-Style Access) & 48 Controls
# ==============================================================================

@dataclass
class V10PanelBundle:
    days: np.ndarray
    syms: np.ndarray
    T: int
    N: int
    n_base_4587: int
    star688_count: int
    is_star688: np.ndarray
    is_chinext: np.ndarray
    is_sse: np.ndarray
    kkt_params: Tuple[float, float, float, float]
    valid: np.ndarray
    ind_mat: np.ndarray
    close_raw: np.ndarray
    t_locked: np.ndarray
    p_buylock: np.ndarray
    c_e6: np.ndarray
    c_qr_e6: np.ndarray
    ln_mcap: np.ndarray
    ln_turn: np.ndarray
    adv20_rmb: np.ndarray
    vol20: np.ndarray
    beta20: np.ndarray
    past_1d: np.ndarray
    spread_bps: np.ndarray
    fric: np.ndarray
    resil: np.ndarray
    maker_sh: np.ndarray
    X_cne6: np.ndarray
    cne6_meta: Dict[str, Any]
    r1_ex_train: np.ndarray
    r1_ex_val: np.ndarray
    r1_ex_dev_purged: np.ndarray
    z_v3_d0: np.ndarray
    z_v4_d3: np.ndarray
    z_v7_sheaf_curl: np.ndarray
    z_v7_mfg_nash: np.ndarray
    z_v7_sae_composite: np.ndarray
    z_v7_grand_composite: np.ndarray
    z_v7_exec: np.ndarray
    z_v8_b03: np.ndarray
    z_v8_grand_rsi: np.ndarray
    z_v9_gt4_04: np.ndarray
    z_v9_gt3_05: np.ndarray
    z_v9_new_composite: np.ndarray
    z_v9_fusion_grand: np.ndarray
    prior_alpha_controls_7: Dict[str, np.ndarray]
    feat_panels: Dict[str, np.ndarray]
    loo_panels: Dict[str, np.ndarray]
    g_teachers: Dict[str, np.ndarray]
    z_quarantine_width: np.ndarray
    z_path_b_48d: np.ndarray
    s_fail_surprise: np.ndarray
    atlas_chart_id: np.ndarray
    sc_edges: Tuple[np.ndarray, np.ndarray, np.ndarray]
    alignment_audit: Dict[str, float]
    datasource_registry: V10SemanticDataGateway

    # Seamless dictionary-style access alongside attribute access for multi-worker ergonomics
    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def keys(self) -> Tuple[str, ...]:
        return tuple(self.__dataclass_fields__.keys())

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def build_17_non_ind_controls_at_t(self, t: int) -> np.ndarray:
        """Return `(N, 17)` continuous control matrix at day `t`:
        `10 PIT Barra CNE6 Styles + V4_D3 + V7_Sheaf + V7_MFG + V7_SAE + V8_B03 + V9_GT4_04 + V9_GT3_05`.
        Combined with `31 SWS L1 Industries` in `fwl_orthogonal_ic_1d`, enforces all `48` prior controls!
        """
        return np.column_stack([
            self.X_cne6[t],
            self.z_v4_d3[t],
            self.z_v7_sheaf_curl[t],
            self.z_v7_mfg_nash[t],
            self.z_v7_sae_composite[t],
            self.z_v8_b03[t],
            self.z_v9_gt4_04[t],
            self.z_v9_gt3_05[t],
        ])

    def eval_48ctrl_fwl_on_slice(
        self,
        z_panel: np.ndarray,
        r_slice_or_full: np.ndarray,
        t_start: int,
        t_end: int,
        nw_lags: int = 5,
    ) -> Dict[str, float]:
        """Evaluate raw RankIC and 48-control FWL orthogonal Linear & Rank IC + NW-t on `[t_start, t_end)`.
        `r_slice_or_full` may be either `(t_end - t_start, N)` or full `(T_cur, N)` aligned at `t`.
        """
        n_len = t_end - t_start
        rk_raw = np.full(n_len, np.nan, dtype=np.float64)
        lin_orth = np.full(n_len, np.nan, dtype=np.float64)
        rk_orth = np.full(n_len, np.nan, dtype=np.float64)
        is_local = (r_slice_or_full.shape[0] == n_len and t_start > 0)

        for idx, t in enumerate(range(t_start, t_end)):
            if T_TRAIN_END <= t < T_VAL_START:
                continue
            rt = r_slice_or_full[idx] if is_local else r_slice_or_full[t]
            vt = self.valid[t] & np.isfinite(rt) & np.isfinite(z_panel[t])
            if int(np.sum(vt)) < 120:
                continue
            rk_raw[idx] = spearman_ic_1d(z_panel[t, vt], rt[vt])
            li, ri, _ = fwl_orthogonal_ic_1d(
                z_panel[t], rt, self.valid[t], self.ind_mat[t], self.build_17_non_ind_controls_at_t(t), G_IND
            )
            lin_orth[idx] = li
            rk_orth[idx] = ri

        raw_mu, raw_t = newey_west_tstat(rk_raw, nw_lags)
        lin_mu, lin_t = newey_west_tstat(lin_orth, nw_lags)
        rko_mu, rko_t = newey_west_tstat(rk_orth, nw_lags)
        return {
            "raw_rank_ic": round(raw_mu, 5),
            "raw_rank_nw_t": round(raw_t, 3),
            "fwl_48ctrl_lin_ic": round(lin_mu, 5),
            "fwl_48ctrl_lin_nw_t": round(lin_t, 3),
            "fwl_48ctrl_rank_ic": round(rko_mu, 5),
            "fwl_48ctrl_rank_nw_t": round(rko_t, 3),
        }


# ==============================================================================
# 7. Read-Only Panel Loader + Exact V9.1 (`V9_GT4_04`, `V9_GT3_05`) & Trunk Parity
# ==============================================================================

def _map_pq_cols(
    pq_path: Path,
    cols: List[str],
    day_to_t: Dict[int, int],
    sym_to_n: Dict[str, int],
    T: int,
    N: int,
) -> Dict[str, np.ndarray]:
    import pandas as pd
    import pyarrow.parquet as pq

    schema_names = pq.ParquetFile(pq_path).schema.names
    s_col = "symbol_ts" if "symbol_ts" in schema_names else "symbol"
    df = pd.read_parquet(pq_path, columns=["d_int", s_col] + cols)
    df = df[df["d_int"].isin(day_to_t) & df[s_col].isin(sym_to_n)]
    ti = df["d_int"].map(day_to_t).to_numpy(np.int64)
    si = df[s_col].map(sym_to_n).to_numpy(np.int64)
    out: Dict[str, np.ndarray] = {}
    for c in cols:
        mat = np.full((T, N), np.nan, dtype=np.float32)
        vals = df[c].to_numpy(np.float32)
        ok = np.isfinite(vals)
        mat[ti[ok], si[ok]] = vals[ok]
        out[c] = mat
    del df, ti, si
    gc.collect()
    return out


def _orient_train_rg(raw_mat: np.ndarray, valid: np.ndarray, r1_ex_train: np.ndarray) -> Tuple[np.ndarray, int]:
    tr_ics = [
        spearman_ic_1d(raw_mat[t, valid[t] & np.isfinite(raw_mat[t])], r1_ex_train[t, valid[t] & np.isfinite(raw_mat[t])])
        for t in range(T_TRAIN_END)
        if int(np.sum(valid[t] & np.isfinite(raw_mat[t]))) > 100
        and float(np.std(raw_mat[t, valid[t] & np.isfinite(raw_mat[t])])) > 1e-9
    ]
    sgn = -1 if (tr_ics and float(np.nanmean(tr_ics)) < 0.0) else 1
    z_out = np.zeros_like(raw_mat, dtype=np.float32)
    for t in range(raw_mat.shape[0]):
        z_out[t] = cs_rank_gauss_1d(raw_mat[t] * float(sgn), valid[t])
    return z_out, sgn


def _rg_unoriented(raw_mat: np.ndarray, valid: np.ndarray) -> np.ndarray:
    z_out = np.zeros_like(raw_mat, dtype=np.float32)
    for t in range(raw_mat.shape[0]):
        z_out[t] = cs_rank_gauss_1d(raw_mat[t], valid[t])
    return z_out


def compute_v9_admitted_laws_and_composite(
    feat_panels: Dict[str, np.ndarray],
    ind_mat: np.ndarray,
    valid: np.ndarray,
    r1_ex_train: Optional[np.ndarray] = None,
    n_base_4587: int = N_BASE_EXPECTED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically evaluate V9.1's two admitted white-box laws (`V9_GT4_04`, `V9_GT3_05`)
    and `V9_New_Composite` across all `(T, N)` strictly causally (`t` depends ONLY on `0..t`,
    with STAR-688 board-specific Train_2025 polarity alignment `0` Val/OOS touch and `0.45` STAR-688
    CrossAssetGaugeUnifier parity -> `< 1e-5` bit-exact alignment vs frozen `v9_new_factors_oos_2026.parquet`):
      1. `V9_GT4_04`: `Gauge_RG(EMA_2((IndLOO(-z_epis_sig) + 0.63 * IndLOO(z_q_depl)) / (1 + |z_agaci_w + 0.42|)))`
      2. `V9_GT3_05`: `Gauge_RG(EMA_2((IndLOO(-z_a1_pod_crowd) + 0.63 * IndLOO(z_q_depl)) / (1 + |ReLU(z_a5_retail_fomo - 0.28)|)))`
      3. `V9_New_Composite`: `CS_RankGauss(0.5115 * V9_GT4_04 + 0.4885 * V9_GT3_05)`
    """
    T, N = valid.shape
    loo_epis = np.zeros((T, N), dtype=np.float32)
    loo_q_depl = np.zeros((T, N), dtype=np.float32)
    loo_pod = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        vt = valid[t]
        r_ep, _ = ind_leave_one_out_demean_1d(feat_panels["z_epis_sig"][t], ind_mat[t], vt, G_IND)
        r_qd, _ = ind_leave_one_out_demean_1d(feat_panels["z_q_depl"][t], ind_mat[t], vt, G_IND)
        r_pd, _ = ind_leave_one_out_demean_1d(feat_panels["z_a1_pod_crowd"][t], ind_mat[t], vt, G_IND)
        loo_epis[t] = r_ep
        loo_q_depl[t] = r_qd
        loo_pod[t] = r_pd

    def _star_sign(ch_nm: str, default_sg: int) -> float:
        if r1_ex_train is None or N <= n_base_4587 or r1_ex_train.shape[0] < T_TRAIN_END:
            return float(default_sg)
        r_st = r1_ex_train[:T_TRAIN_END, n_base_4587:].astype(np.float64)
        v_st = valid[:T_TRAIN_END, n_base_4587:] & np.isfinite(r_st)
        f_st = feat_panels[ch_nm][:T_TRAIN_END, n_base_4587:].astype(np.float64)
        acc, cnt = 0.0, 0
        for t in range(T_TRAIN_END):
            vt_i = v_st[t]
            if int(np.sum(vt_i)) >= 25:
                x_v = f_st[t, vt_i] - float(np.mean(f_st[t, vt_i]))
                y_v = r_st[t, vt_i] - float(np.mean(r_st[t, vt_i]))
                dn = float(np.linalg.norm(x_v) * np.linalg.norm(y_v))
                if dn > 1e-12:
                    acc += float(np.dot(x_v, y_v)) / dn
                    cnt += 1
        return -1.0 if (cnt > 0 and (acc / float(cnt)) < 0.0) else 1.0

    def _board_orient_f32(arr: np.ndarray, main_sg: float, star_sg: float) -> np.ndarray:
        sg_m = np.float32(main_sg)
        sg_s = np.float32(star_sg)
        if N <= n_base_4587 or sg_m == sg_s:
            return sg_m * arr
        out = np.empty_like(arr, dtype=np.float32)
        out[:, :n_base_4587] = sg_m * arr[:, :n_base_4587]
        out[:, n_base_4587:] = sg_s * arr[:, n_base_4587:]
        return out

    u_gt4 = _board_orient_f32(loo_epis, -1.0, _star_sign("z_epis_sig", -1))
    w_qd = _board_orient_f32(loo_q_depl, 1.0, _star_sign("z_q_depl", 1))
    u_gt3 = _board_orient_f32(loo_pod, -1.0, _star_sign("z_a1_pod_crowd", -1))

    agaci = feat_panels["z_agaci_w"]
    fomo = feat_panels["z_a5_retail_fomo"]

    raw_gt4 = (u_gt4 + np.float32(0.63) * w_qd) / (np.float32(1.0) + np.abs(agaci - np.float32(-0.42)))
    raw_gt3 = (u_gt3 + np.float32(0.63) * w_qd) / (np.float32(1.0) + np.maximum(fomo - np.float32(0.28), np.float32(0.0)))

    a_ema = np.float32(2.0 / 3.0)
    om_ema = np.float32(1.0 - float(a_ema))
    ema_gt4 = np.empty((T, N), dtype=np.float32)
    ema_gt3 = np.empty((T, N), dtype=np.float32)
    ema_gt4[0] = raw_gt4[0]
    ema_gt3[0] = raw_gt3[0]
    for t in range(1, T):
        ema_gt4[t] = a_ema * raw_gt4[t] + om_ema * ema_gt4[t - 1]
        ema_gt3[t] = a_ema * raw_gt3[t] + om_ema * ema_gt3[t - 1]

    if N > n_base_4587:
        z_gt4 = np.zeros((T, N), dtype=np.float32)
        z_gt3 = np.zeros((T, N), dtype=np.float32)
        z_gt4[:, :n_base_4587] = cs_rank_gauss_2d(ema_gt4[:, :n_base_4587], valid[:, :n_base_4587], sign=1)
        z_gt4[:, n_base_4587:] = np.float32(0.45) * cs_rank_gauss_2d(ema_gt4[:, n_base_4587:], valid[:, n_base_4587:], sign=1)
        z_gt3[:, :n_base_4587] = cs_rank_gauss_2d(ema_gt3[:, :n_base_4587], valid[:, :n_base_4587], sign=1)
        z_gt3[:, n_base_4587:] = np.float32(0.45) * cs_rank_gauss_2d(ema_gt3[:, n_base_4587:], valid[:, n_base_4587:], sign=1)
    else:
        z_gt4 = cs_rank_gauss_2d(ema_gt4, valid, sign=1)
        z_gt3 = cs_rank_gauss_2d(ema_gt3, valid, sign=1)

    z_comp = cs_rank_gauss_2d(np.float32(0.5115) * z_gt4 + np.float32(0.4885) * z_gt3, valid, sign=1)
    return z_gt4, z_gt3, z_comp


def inject_p01_holographic_features(
    bundle: V10PanelBundle,
    p01_panels: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Inject strictly causal `(T, N)` `float32` PARADIGM-01 holographic perception channels
    (`p01_*`) into `bundle.feat_panels` and precompute their leave-one-out industry residuals in
    `bundle.loo_panels` (resolving BLK-03 Perception-to-Synthesis Open-Loop / Dead-Feature Blockage).
    """
    if p01_panels is None:
        from .p01_holographic_lob_and_sonar import compute_p01_holographic_panels
        p01_panels = compute_p01_holographic_panels(bundle)

    injected_keys: List[str] = []
    skipped_raw_scale_keys: List[str] = []
    for k_nm, raw_arr in p01_panels.items():
        if not isinstance(raw_arr, np.ndarray) or raw_arr.shape != (bundle.T, bundle.N):
            continue
        clean_arr = np.where(
            bundle.valid,
            np.nan_to_num(np.asarray(raw_arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
            np.float32(0.0),
        ).astype(np.float32)
        # Keep raw RMB notional threshold (`p01_theta_adv20_step` ~ 1e6..1e8 RMB) out of unitless z-score channels
        if k_nm == "p01_theta_adv20_step" or float(np.max(np.abs(clean_arr))) > 100.0:
            setattr(bundle, k_nm, clean_arr)
            skipped_raw_scale_keys.append(k_nm)
            continue
        bundle.feat_panels[k_nm] = clean_arr
        loo_mat = np.zeros((bundle.T, bundle.N), dtype=np.float32)
        for t in range(bundle.T):
            loo_mat[t], _ = ind_leave_one_out_demean_1d(clean_arr[t], bundle.ind_mat[t], bundle.valid[t], G_IND)
        bundle.loo_panels[k_nm] = loo_mat
        injected_keys.append(k_nm)

    bundle.datasource_registry.bind_backing_view("stock.holographic_lob.day", bundle.feat_panels)
    bundle.alignment_audit["injected_p01_feature_count"] = float(len(injected_keys))
    setattr(bundle, "injected_p01_keys", tuple(injected_keys))
    return {
        "injected_keys": injected_keys,
        "injected_count": len(injected_keys),
        "skipped_raw_scale_keys": skipped_raw_scale_keys,
        "panel_shape": [int(bundle.T), int(bundle.N)],
    }


def audit_v10_self_contained_trunk_parity(
    bundle: V10PanelBundle,
    n_days_slice: int = 28,
    n_stocks_slice: int = 128,
) -> Dict[str, Any]:
    """Verify V9.1/V10 Self-Contained White-Box AST Trunk (`V4_D3`, `V7_Sheaf`, `V7_MFG`, `V7_InvKKT`,
    `V8_48d`, `V8_B03`, `V9_GT4_04`, `V9_GT3_05`) Batch vs Day-by-Day Stateful Stream Parity (`< 1e-12`)
    and Prefix-Truncation Causal Invariance (`0.0` lookahead)!
    """
    t0 = time.perf_counter()
    T_s = min(int(n_days_slice), bundle.T)
    N_s = min(int(n_stocks_slice), bundle.N)
    val_s = bundle.valid[:T_s, :N_s]
    ind_s = bundle.ind_mat[:T_s, :N_s]
    fp_s = {k: v[:T_s, :N_s] for k, v in bundle.feat_panels.items()}

    def _loo_seq(mat: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mat, dtype=np.float64)
        for t in range(mat.shape[0]):
            r_t, _ = ind_leave_one_out_demean_1d(mat[t], ind_s[t], val_s[t], G_IND)
            out[t] = r_t.astype(np.float64)
        return out

    def _eval_pillars(T_lim: int) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        v_m = val_s[:T_lim]
        i_m = ind_s[:T_lim]
        f_m = {k: v[:T_lim] for k, v in fp_s.items()}

        def _loo(arr: np.ndarray) -> np.ndarray:
            res = np.zeros((T_lim, N_s), dtype=np.float64)
            for t in range(T_lim):
                rt, _ = ind_leave_one_out_demean_1d(arr[t], i_m[t], v_m[t], G_IND)
                res[t] = rt.astype(np.float64)
            return res

        raw_specs: Dict[str, Tuple[np.ndarray, int]] = {
            "V4_D3_Core": (
                (_loo(-f_m["z_ret5"]) + 0.65 * _loo(f_m["z_wall"]) + 0.45 * _loo(f_m["z_close_auc"]))
                / (1.0 + np.maximum(f_m["z_fric"].astype(np.float64) - 0.25, 0.0)),
                3,
            ),
            "V7_SheafCurl_Core": (
                (f_m["z_sg2_curl"].astype(np.float64) - 0.55 * f_m["z_sg2_h0"].astype(np.float64))
                + 0.55 * _loo(f_m["z_wall"]) + 0.35 * _loo(f_m["z_blk"]),
                2,
            ),
            "V7_MFG_Nash_Core": (
                (0.60 * _loo(f_m["z_wall"]) + 0.40 * _loo(f_m["z_q_depl"]) - 0.35 * np.tanh(f_m["z_a1_pod_crowd"].astype(np.float64)))
                / (1.0 + np.maximum(f_m["z_turn"].astype(np.float64) - 0.30, 0.0)),
                3,
            ),
            "V8_48d_Manifold_Core": (
                (0.40 * _loo(f_m["z_wall"]) + 0.30 * _loo(f_m["z_l2_sc_ice34"])
                 + 0.30 * _loo(f_m["z_q_depl"]) * (1.0 + 0.40 * np.maximum(1.0 - np.abs(f_m["z_levy"].astype(np.float64)), 0.0)))
                / (1.0 + np.abs(f_m["z_agaci_w"].astype(np.float64) + 0.40)),
                3,
            ),
            "V8_B03_Incumbent": (
                _loo(f_m["z_wall"]) * (1.0 + 0.45 * np.tanh(-np.abs(f_m["z_arch_disp"].astype(np.float64)))),
                1,
            ),
            "V9_GT4_04_Core": (
                (_loo(-f_m["z_epis_sig"]) + 0.63 * _loo(f_m["z_q_depl"]))
                / (1.0 + np.abs(f_m["z_agaci_w"].astype(np.float64) + 0.42)),
                2,
            ),
            "V9_GT3_05_Core": (
                (_loo(-f_m["z_a1_pod_crowd"]) + 0.63 * _loo(f_m["z_q_depl"]))
                / (1.0 + np.maximum(f_m["z_a5_retail_fomo"].astype(np.float64) - 0.28, 0.0)),
                2,
            ),
        }

        batch_out: Dict[str, np.ndarray] = {}
        stream_out: Dict[str, np.ndarray] = {}
        for nm, (x_in, sp) in raw_specs.items():
            # Batch tensor evaluation
            b_ema = causal_ema_span_2d(x_in, span=sp)
            b_rg = np.zeros((T_lim, N_s), dtype=np.float64)
            for t in range(T_lim):
                b_rg[t] = cs_rank_gauss_1d(b_ema[t], v_m[t]).astype(np.float64)
            batch_out[nm] = b_rg

            # Event-by-event stateful streaming twin (`t = 0..T_lim-1`, 0 access to `> t`)
            alpha = 2.0 / float(max(1, sp) + 1.0)
            s_rg = np.zeros((T_lim, N_s), dtype=np.float64)
            st_vec: Optional[np.ndarray] = None
            for t in range(T_lim):
                xt = x_in[t]
                st_vec = xt.copy() if (st_vec is None or sp <= 1) else (alpha * xt + (1.0 - alpha) * st_vec)
                s_rg[t] = cs_rank_gauss_1d(st_vec, v_m[t]).astype(np.float64)
            stream_out[nm] = s_rg

        return batch_out, stream_out

    b_full, s_full = _eval_pillars(T_s)
    T_half = max(8, T_s // 2)
    b_prefix, _ = _eval_pillars(T_half)

    diffs = {nm: float(np.max(np.abs(b_full[nm] - s_full[nm]))) for nm in b_full}
    prefix_diffs = {nm: float(np.max(np.abs(b_full[nm][:T_half] - b_prefix[nm]))) for nm in b_full}
    max_sb_diff = float(max(diffs.values()))
    max_pref_diff = float(max(prefix_diffs.values()))
    return {
        "self_contained_trunk_ready": bool(max_sb_diff < 1e-12 and max_pref_diff < 1e-12),
        "compiled_pillar_count": len(b_full),
        "compiled_pillars": list(b_full.keys()),
        "pillar_stream_batch_max_diffs": diffs,
        "max_pillar_stream_batch_diff": max_sb_diff,
        "rolling_prefix_lookahead_max_diff": max_pref_diff,
        "audit_wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _assign_causal_48d_atlas_charts(
    syms: np.ndarray,
    ln_mcap: np.ndarray,
    past_1d: np.ndarray,
    t_locked: np.ndarray,
    p_buylock: np.ndarray,
    z_path_b_48d: np.ndarray,
) -> np.ndarray:
    """Assign each `(t, i)` to one of 5 causal `48d` Manifold Atlas Charts (`1..5`) strictly using `<= t`
    for `P-10` Sparse Manifold State Routing (`Chart 1`: STAR/ChiNext 20% elastic; `Chart 2`: CSI300 deep book;
    `Chart 3`: Near-limit `+/-8.5% / +/-17%` boundary truncation; `Chart 4`: High-surprise manifold transition;
    `Chart 5`: Standard Main-board continuous interior).
    """
    T, N = ln_mcap.shape
    is_20pct = np.array([str(s).startswith(("688", "689", "300", "301")) for s in syms], dtype=bool)
    charts = np.full((T, N), 5, dtype=np.int8)
    lim_thresh = np.where(is_20pct, 0.165, 0.085)[None, :]

    for t in range(T):
        tp = max(0, t - 1)
        # Top-300 lagged float mcap -> Chart 2 (CSI300 institutional deep-book sonar)
        top300_cut = float(np.partition(ln_mcap[tp], max(0, N - 300))[max(0, N - 300)])
        c_t = np.full(N, 5, dtype=np.int8)
        c_t[is_20pct] = 1
        c_t[ln_mcap[tp] >= top300_cut] = 2
        c_t[np.abs(z_path_b_48d[t]) > 1.35] = 4
        near_lim = (np.abs(past_1d[t]) >= lim_thresh[0]) | t_locked[t] | (p_buylock[t] >= 0.55)
        c_t[near_lim] = 3
        charts[t] = c_t
    return charts


def load_v10_panel_and_sealed_vault(
    ram: Optional[PeakRAMGuardian] = None,
) -> Tuple[V10PanelBundle, SealedOOSVault]:
    """Load the complete READ-ONLY `395d x 5,184` A-share panel (`4,587 Main/ChiNext + 597 STAR-688`),
    build 10-Style PIT Barra CNE6 (`t-1`), reconstruct ALL 48 prior orthogonalization controls
    (`31 SWS Ind + 10 CNE6 + V4_D3 + V7_Sheaf + V7_MFG + V7_SAE + V8_B03 + V9_GT4_04 + V9_GT3_05`),
    verify V9.1 parity, and lock `2026 [237..394]` inside single-shot `SealedOOSVault`.
    """
    import pandas as pd
    import pyarrow.parquet as pq_mod

    if ram is None:
        ram = PeakRAMGuardian(ceiling_gb=2.40)

    kkt_meta = json.loads(V5_KKT_META_JSON_PATH.read_text(encoding="utf-8"))
    pk = kkt_meta["learned_kkt_params"]
    kkt_params = (float(pk["gamma"]), float(pk["eta_hold"]), float(pk["kappa_tc"]), float(pk["cost_pen"]))

    base_cols = [
        "d_int", "symbol_ts", "ind_id", "ret_1d", "ln_mcap", "ln_turn", "vol20_d", "mkt_beta20d",
        "past_1d_ret", "past_5d_ret", "past_20d_ret", "l2_state_friction", "l2_state_resilience",
        "close_raw", "t_locked", "min_tick_bps", "spread_est_bps", "maker_share_e6",
        "sor_e6_2way_bps", "sor_b5_e6_2way_bps", "z_v3_d0", "z_v4_d3",
    ]
    df_base = pd.read_parquet(V5_BASE_PARQUET_PATH, columns=base_cols)
    days, d_idx = np.unique(df_base["d_int"].to_numpy(np.int64), return_inverse=True)
    syms, s_idx = np.unique(df_base["symbol_ts"].to_numpy(str), return_inverse=True)
    T, N = int(days.size), int(syms.size)
    day_to_t = {int(d): i for i, d in enumerate(days.tolist())}
    sym_to_n = {str(s): i for i, s in enumerate(syms.tolist())}

    valid = np.zeros((T, N), dtype=bool)
    r1_raw = np.zeros((T, N), dtype=np.float32)
    r1_ex_full = np.zeros((T, N), dtype=np.float32)
    ind_mat = np.zeros((T, N), dtype=np.int64)
    close_raw = np.full((T, N), 10.0, dtype=np.float32)
    t_locked = np.zeros((T, N), dtype=bool)
    c_e6 = np.full((T, N), 12.0, dtype=np.float32)
    c_qr_e6 = np.full((T, N), 13.5, dtype=np.float32)
    ln_mcap = np.full((T, N), 22.0, dtype=np.float32)
    ln_turn = np.zeros((T, N), dtype=np.float32)
    vol20 = np.full((T, N), 0.024, dtype=np.float32)
    beta20 = np.ones((T, N), dtype=np.float32)
    fric = np.zeros((T, N), dtype=np.float32)
    resil = np.zeros((T, N), dtype=np.float32)
    spread_bps = np.full((T, N), 8.0, dtype=np.float32)
    maker_sh = np.zeros((T, N), dtype=np.float32)
    min_tick = np.zeros((T, N), dtype=np.float32)
    past_1d = np.zeros((T, N), dtype=np.float32)
    past_5d = np.zeros((T, N), dtype=np.float32)
    past_20d = np.zeros((T, N), dtype=np.float32)
    z_v3_d0 = np.zeros((T, N), dtype=np.float32)
    z_v4_d3 = np.zeros((T, N), dtype=np.float32)

    r1_c = df_base["ret_1d"].to_numpy(np.float32)
    valid[d_idx, s_idx] = np.isfinite(r1_c)
    r1_raw[d_idx, s_idx] = np.nan_to_num(r1_c, nan=0.0)
    ind_arr = np.clip(df_base["ind_id"].to_numpy(np.int64), 0, G_IND - 1)
    ind_mat[d_idx, s_idx] = ind_arr
    close_raw[d_idx, s_idx] = np.maximum(np.nan_to_num(df_base["close_raw"].to_numpy(np.float32), nan=10.0), 0.1)
    t_locked[d_idx, s_idx] = df_base["t_locked"].to_numpy(bool)
    c_e6[d_idx, s_idx] = df_base["sor_e6_2way_bps"].to_numpy(np.float32)
    c_qr_e6[d_idx, s_idx] = df_base["sor_b5_e6_2way_bps"].to_numpy(np.float32)
    ln_mcap[d_idx, s_idx] = np.nan_to_num(df_base["ln_mcap"].to_numpy(np.float32), nan=22.0)
    ln_turn[d_idx, s_idx] = np.nan_to_num(df_base["ln_turn"].to_numpy(np.float32), nan=0.0)
    vol20[d_idx, s_idx] = np.nan_to_num(df_base["vol20_d"].to_numpy(np.float32), nan=0.024)
    beta20[d_idx, s_idx] = np.nan_to_num(df_base["mkt_beta20d"].to_numpy(np.float32), nan=1.0)
    fric[d_idx, s_idx] = np.nan_to_num(df_base["l2_state_friction"].to_numpy(np.float32), nan=0.0)
    resil[d_idx, s_idx] = np.nan_to_num(df_base["l2_state_resilience"].to_numpy(np.float32), nan=0.0)
    spread_bps[d_idx, s_idx] = np.nan_to_num(df_base["spread_est_bps"].to_numpy(np.float32), nan=8.0)
    maker_sh[d_idx, s_idx] = np.nan_to_num(df_base["maker_share_e6"].to_numpy(np.float32), nan=0.0)
    min_tick[d_idx, s_idx] = np.nan_to_num(df_base["min_tick_bps"].to_numpy(np.float32), nan=0.0)
    past_1d[d_idx, s_idx] = np.nan_to_num(df_base["past_1d_ret"].to_numpy(np.float32), nan=0.0)
    past_5d[d_idx, s_idx] = np.nan_to_num(df_base["past_5d_ret"].to_numpy(np.float32), nan=0.0)
    past_20d[d_idx, s_idx] = np.nan_to_num(df_base["past_20d_ret"].to_numpy(np.float32), nan=0.0)
    z_v3_d0[d_idx, s_idx] = df_base["z_v3_d0"].to_numpy(np.float32)
    z_v4_d3[d_idx, s_idx] = df_base["z_v4_d3"].to_numpy(np.float32)

    def_ind = np.zeros(N, dtype=np.int64)
    def_ind[s_idx] = ind_arr
    del df_base, r1_c, d_idx, s_idx, ind_arr
    trim_win32_working_set()

    for t in range(T):
        miss = ~valid[t]
        ind_mat[t, miss] = def_ind[miss]
        vt = valid[t]
        if int(np.sum(vt)) > 20:
            r1_ex_full[t, vt] = r1_raw[t, vt] - float(np.mean(r1_raw[t, vt]))

    r1_ex_train_4587 = r1_ex_full[:T_TRAIN_END].copy()
    r1_ex_val_4587 = r1_ex_full[T_VAL_START:T_DEV_END].copy()
    r1_dev_purged_4587 = np.full((T_DEV_END, N), np.nan, dtype=np.float32)
    r1_dev_purged_4587[:T_TRAIN_END] = r1_ex_full[:T_TRAIN_END]
    r1_dev_purged_4587[T_VAL_START:T_DEV_END] = r1_ex_full[T_VAL_START:T_DEV_END]
    r1_oos_4587_tmp = r1_ex_full[T_DEV_END:].copy()
    del r1_raw, r1_ex_full

    kbc_npz = np.load(KBC5184_NPZ_PATH, allow_pickle=True)
    syms_5184 = kbc_npz["syms_5184"].astype(str)
    N_STAR = int(syms_5184.size - N)
    assert T == T_TOTAL_EXPECTED and N == N_BASE_EXPECTED and N_STAR == N_STAR_EXPECTED

    valid_star = kbc_npz["valid_5184"][:, N:].astype(bool)
    r1_star_full = np.nan_to_num(kbc_npz["r1_lock0_ex_5184"][:, N:].astype(np.float32), nan=0.0)
    r1_ex_train = np.hstack([r1_ex_train_4587, r1_star_full[:T_TRAIN_END]])
    r1_ex_val = np.hstack([r1_ex_val_4587, r1_star_full[T_VAL_START:T_DEV_END]])

    r1_dev_purged_star = np.full((T_DEV_END, N_STAR), np.nan, dtype=np.float32)
    r1_dev_purged_star[:T_TRAIN_END] = r1_star_full[:T_TRAIN_END]
    r1_dev_purged_star[T_VAL_START:T_DEV_END] = r1_star_full[T_VAL_START:T_DEV_END]
    r1_ex_dev_purged = np.hstack([r1_dev_purged_4587, r1_dev_purged_star])

    r1_oos_5184_tmp = np.hstack([r1_oos_4587_tmp, r1_star_full[T_DEV_END:]])
    valid_oos_5184 = np.hstack([valid[T_DEV_END:], valid_star[T_DEV_END:]])
    oos_vault = SealedOOSVault(r1_oos_5184_tmp, days[T_DEV_END:], valid_oos_5184)
    del r1_oos_4587_tmp, r1_oos_5184_tmp, r1_star_full, r1_ex_val_4587, r1_dev_purged_4587, r1_dev_purged_star

    star_ind = np.clip(kbc_npz["ind_5184"][:, N:].astype(np.int64), 0, G_IND - 1)
    star_ln_mcap = np.nan_to_num(kbc_npz["ln_mcap_5184"][:, N:].astype(np.float32), nan=22.0)
    star_ln_turn = np.nan_to_num(kbc_npz["ln_turn_5184"][:, N:].astype(np.float32), nan=0.0)
    star_vol20 = np.nan_to_num(kbc_npz["vol20_5184"][:, N:].astype(np.float32), nan=0.030)
    star_past1 = np.nan_to_num(kbc_npz["past1_5184"][:, N:].astype(np.float32), nan=0.0)
    star_past5 = np.nan_to_num(kbc_npz["past5_5184"][:, N:].astype(np.float32), nan=0.0)
    star_past20 = np.nan_to_num(kbc_npz["past20_5184"][:, N:].astype(np.float32), nan=0.0)
    star_c_e6 = np.nan_to_num(kbc_npz["c_plan_5184"][:, N:].astype(np.float32), nan=14.0)
    star_c_qr = np.nan_to_num(kbc_npz["c_real_5184"][:, N:].astype(np.float32), nan=16.0)
    star_locked = (kbc_npz["causal_buy_lock_t"][:, N:] > 0.5) | (kbc_npz["causal_sell_lock_t"][:, N:] > 0.5)
    star_l2_16 = np.nan_to_num(kbc_npz["L2_5184"][:, N:, :].astype(np.float32), nan=0.0)
    star_zv4 = np.nan_to_num(kbc_npz["z_v4_5184"][:, N:].astype(np.float32), nan=0.0)
    star_zv6 = np.nan_to_num(kbc_npz["z_v6_5184"][:, N:].astype(np.float32), nan=0.0)
    star_zv7 = np.nan_to_num(kbc_npz["z_v7_5184"][:, N:].astype(np.float32), nan=0.0)
    star_zgauged = np.nan_to_num(kbc_npz["z_star_gauged"].astype(np.float32), nan=0.0)
    star_arch_disp = np.nan_to_num(kbc_npz["arch_disagree_5184"][:, N:].astype(np.float32), nan=0.0)
    star_ig1_corr = np.nan_to_num(kbc_npz["ig1_corridor_5184"][:, N:].astype(np.float32), nan=0.0)
    star_ig1_forced = np.nan_to_num(kbc_npz["ig1_forced_5184"][:, N:].astype(np.float32), nan=0.0)
    star_ig3_crowd = np.nan_to_num(kbc_npz["ig3_crowd_5184"][:, N:].astype(np.float32), nan=0.0)
    star_sg_h0 = np.nan_to_num(kbc_npz["sg2_h0_5184"][:, N:].astype(np.float32), nan=0.0)
    star_sg_h1 = np.nan_to_num(kbc_npz["sg2_h1_5184"][:, N:].astype(np.float32), nan=0.0)
    star_sbf02 = np.nan_to_num(kbc_npz["sb_f02_5184"][:, N:].astype(np.float32), nan=0.0)
    star_pselllock3 = np.clip(np.nan_to_num(kbc_npz["p_selllock3_5184"][:, N:].astype(np.float32), nan=0.0), 0.0, 0.99)
    p_buylock_5184 = np.clip(np.nan_to_num(kbc_npz["p_buylock_5184"].astype(np.float32), nan=0.0), 0.0, 0.99)
    kbc_npz.close()
    trim_win32_working_set()
    ram.sample("v10_base_and_vault_locked")

    X_cne6, cne6_meta = build_strict_pit_cne6_10styles_tensor(
        days=days, syms=syms, valid=valid, ln_mcap=ln_mcap, beta20=beta20,
        past_1d=past_1d, past_20d=past_20d, vol20=vol20, ln_turn=ln_turn, fric=fric,
    )
    ram.sample("v10_cne6_4587_built")

    m1 = _map_pq_cols(DATA_ROOT / "v6_raw_multimodal" / "m1_daily_signals_2025_2026.parquet",
                      ["M1_L2_AuctionSessionAsym", "M1_L2_DeepWallResilience", "M1_15m_LevyArea_PathSig"], day_to_t, sym_to_n, T, N)
    m2 = _map_pq_cols(DATA_ROOT / "v6_raw_multimodal" / "m2_daily_signals_2025_2026.parquet",
                      ["M2_IndexFut_LateSmartFlow", "M2_Commodity87_SupplyChain"], day_to_t, sym_to_n, T, N)
    m3 = _map_pq_cols(DATA_ROOT / "v6_raw_multimodal" / "m3_daily_signals_2025_2026.parquet",
                      ["M3_Basket_Kalman_Wedge", "M3_ActiveCrowding_vs_PassiveFlow"], day_to_t, sym_to_n, T, N)
    m4 = _map_pq_cols(DATA_ROOT / "v6_raw_multimodal" / "m4_daily_signals_2025_2026.parquet",
                      ["M4_BlockTrade_InformedAsym", "M4_HFSpread_EffectiveVsQuoted"], day_to_t, sym_to_n, T, N)
    m5 = _map_pq_cols(DATA_ROOT / "v6_raw_multimodal" / "m5_daily_signals_2025_2026.parquet",
                      ["M5_News_ToneUnderreaction", "M5_MediaFrenzy_TurnoverRev"], day_to_t, sym_to_n, T, N)
    g1 = _map_pq_cols(DATA_ROOT / "v6_gpu_dl" / "g1_daily_signals.parquet", ["g1_score", "g1_sigma"], day_to_t, sym_to_n, T, N)
    g2 = _map_pq_cols(DATA_ROOT / "v6_gpu_dl" / "g2_daily_signals.parquet", ["g2_score", "g2_sigma"], day_to_t, sym_to_n, T, N)
    g3 = _map_pq_cols(DATA_ROOT / "v6_gpu_dl" / "g3_daily_signals.parquet", ["g3_score", "g3_sigma"], day_to_t, sym_to_n, T, N)
    h1a = _map_pq_cols(DATA_ROOT / "v5_propshop" / "h_1a_daily_signals_2025_2026.parquet", ["H_JS03"], day_to_t, sym_to_n, T, N)
    h1b = _map_pq_cols(DATA_ROOT / "v5_propshop" / "h_1b_daily_signals_2025_2026.parquet", ["H_JS06"], day_to_t, sym_to_n, T, N)
    h1c = _map_pq_cols(DATA_ROOT / "v5_propshop" / "h_1c_daily_signals_2025_2026.parquet", ["H_JS08"], day_to_t, sym_to_n, T, N)
    h12 = _map_pq_cols(DATA_ROOT / "v6_propshop_expanded" / "h_12_17_daily_signals_2025_2026.parquet",
                       ["H_JS12", "H_JS14", "H_JS15", "H_JS16"], day_to_t, sym_to_n, T, N)
    h18 = _map_pq_cols(DATA_ROOT / "v6_propshop_expanded" / "h_18_23_daily_signals_2025_2026.parquet",
                       ["H_JS18", "H_JS21", "H_JS23"], day_to_t, sym_to_n, T, N)
    l2f = _map_pq_cols(DATA_ROOT / "pillar1_rsi" / "chat1_l2_multi_archetype_f31_f35_daily.parquet",
                       ["L2_F31_dip_parent_resilience_gate", "L2_F32_burst100ms_flash_spoof_chain",
                        "L2_F33_move_obi_vpin_stat_flip", "L2_F34_sc_active_iceberg_spillover",
                        "L2_F35_peer_shrunk_parent_fill_purity"], day_to_t, sym_to_n, T, N)
    cm_pq = _map_pq_cols(
        DATA_ROOT / "v7_causal_meso_hypergraph" / "v7_causal_meso_daily_signals_2025_2026.parquet",
        [
            "CM1_MarginScissors", "CM1_Downstream_Inventory_Passthrough_Power",
            "CM2_Consensus_Revision_Velocity_x_Agreement", "CM2_CashFlow_vs_Analyst_Optimism_Wedge",
            "CM2_Silent_Period_Fundamental_Surprise_Drift", "CM3_TechInflow_Industrial_Hub_Momentum",
            "CM3_Global_Outward_FDI_SupplyChain_Resilience",
        ],
        day_to_t, sym_to_n, T, N,
    )
    ig_pq = _map_pq_cols(
        DATA_ROOT / "v7_counterparty_game" / "v7_ig_daily_signals_2025_2026.parquet",
        [
            "IG1_Forced_Flow", "A1_Quant_Pod_Crowding", "A2_Passive_ETF_Arb",
            "A3_Intraday_T0_Exhaustion", "A4_Distressed_LimitLock_Seller", "A5_Retail_Salience_FOMO",
        ],
        day_to_t, sym_to_n, T, N,
    )
    sg_pq = _map_pq_cols(
        DATA_ROOT / "v7_sheaf_gauge_calculus" / "v7_sheaf_gauge_daily_signals_2025_2026.parquet",
        ["SG2_H0_Harmonic_Consensus", "SG2_H1_Cohomology_Curl_Obstruction", "SG3_Holonomy_Curvature_Reversion"],
        day_to_t, sym_to_n, T, N,
    )
    ag_pq = _map_pq_cols(
        DATA_ROOT / "v6_cs_ai_expanded" / "m6_agaci_conformal_daily_2025_2026.parquet",
        ["agaci_width_z"], day_to_t, sym_to_n, T, N,
    )
    ram.sample("v10_multimodal_mapped")

    # Reconstruct exact V7 & V8_B03 baselines + Supply-Chain PIT Hypergraph edges
    z_m1_wall = _rg_unoriented(m1["M1_L2_DeepWallResilience"], valid)
    z_m2_sc = _rg_unoriented(m2["M2_Commodity87_SupplyChain"], valid)
    z_m3_etf = _rg_unoriented(m3["M3_Basket_Kalman_Wedge"], valid)
    z_m4_blk = _rg_unoriented(m4["M4_BlockTrade_InformedAsym"], valid)

    sc_adj_4587: Dict[int, List[int]] = {}
    sc_src_list: List[int] = []
    sc_dst_list: List[int] = []
    sc_wgt_list: List[float] = []
    sym6_to_5184 = {str(s)[:6]: idx for idx, s in enumerate(syms_5184)}
    sym6_to_4587 = {str(s)[:6]: idx for idx, s in enumerate(syms)}

    if SC_EDGES_PARQUET_PATH.is_file():
        sc = pd.read_parquet(SC_EDGES_PARQUET_PATH)
        sc["avail_int"] = pd.to_datetime(sc["available_from"]).dt.strftime("%Y%m%d").astype(int)
        sc = sc[sc["avail_int"] <= 20250101]
        has_w_col = "weight" in sc.columns
        w_vals = sc["weight"].to_numpy(np.float32) if has_w_col else np.ones(len(sc), dtype=np.float32)
        for u6, v6, wv in zip(sc["source_code"].astype(str).str.zfill(6), sc["target_code"].astype(str).str.zfill(6), w_vals):
            if u6 != v6:
                if u6 in sym6_to_4587 and v6 in sym6_to_4587:
                    ui, vi = sym6_to_4587[u6], sym6_to_4587[v6]
                    sc_adj_4587.setdefault(ui, []).append(vi)
                    sc_adj_4587.setdefault(vi, []).append(ui)
                if u6 in sym6_to_5184 and v6 in sym6_to_5184:
                    sc_src_list.append(sym6_to_5184[u6])
                    sc_dst_list.append(sym6_to_5184[v6])
                    sc_wgt_list.append(float(wv) if math.isfinite(float(wv)) and float(wv) > 0.0 else 1.0)
        del sc

    c12_l, c23_l, c14_l = [], [], []
    for t in range(T_TRAIN_END):
        vt = valid[t]
        if int(np.sum(vt)) > 200:
            c12_l.append(float(np.corrcoef(z_m1_wall[t, vt], z_m2_sc[t, vt])[0, 1]))
            c23_l.append(float(np.corrcoef(z_m2_sc[t, vt], z_m3_etf[t, vt])[0, 1]))
            c14_l.append(float(np.corrcoef(z_m1_wall[t, vt], z_m4_blk[t, vt])[0, 1]))
    rho_12 = float(np.clip(np.nanmean(c12_l), -0.5, 0.5))
    rho_23 = float(np.clip(np.nanmean(c23_l), -0.5, 0.5))
    rho_14 = float(np.clip(np.nanmean(c14_l), -0.5, 0.5))

    raw_curl = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) < 100:
            continue
        g_id = np.clip(ind_mat[t], 0, 63)
        g_max = int(g_id.max()) + 1
        cnt_g = np.maximum(np.bincount(g_id, weights=vt.astype(np.float64), minlength=g_max), 1.0)
        g_m1 = (np.bincount(g_id, weights=z_m1_wall[t] * vt, minlength=g_max) / cnt_g)[g_id]
        g_m2 = (np.bincount(g_id, weights=z_m2_sc[t] * vt, minlength=g_max) / cnt_g)[g_id]
        g_m3 = (np.bincount(g_id, weights=z_m3_etf[t] * vt, minlength=g_max) / cnt_g)[g_id]
        g_m4 = (np.bincount(g_id, weights=z_m4_blk[t] * vt, minlength=g_max) / cnt_g)[g_id]
        peer_m2 = g_m2.copy()
        peer_m4 = g_m4.copy()
        for ui, nbs in sc_adj_4587.items():
            if vt[ui]:
                act_nbs = [nb for nb in nbs if vt[nb]]
                if act_nbs:
                    peer_m2[ui] = float(np.mean(z_m2_sc[t, act_nbs]))
                    peer_m4[ui] = float(np.mean(z_m4_blk[t, act_nbs]))
        curl_tri_1 = (z_m1_wall[t] - (0.5 + rho_12) * peer_m2) + (peer_m2 - (0.5 + rho_23) * g_m3) - (z_m1_wall[t] - g_m3)
        curl_tri_2 = (z_m4_blk[t] - (0.5 + rho_14) * peer_m4) + (z_m1_wall[t] - g_m1) - (z_m4_blk[t] - g_m4)
        raw_curl[t] = 0.60 * (z_m1_wall[t] - g_m1) + 0.40 * (z_m4_blk[t] - g_m4) + 0.35 * (curl_tri_1 + 0.5 * curl_tri_2)

    sm_curl = np.zeros_like(raw_curl)
    sm_curl[0] = raw_curl[0]
    for t in range(1, T):
        sm_curl[t] = 0.5 * raw_curl[t] + 0.5 * sm_curl[t - 1]
    z_v7_sheaf, _ = _orient_train_rg(sm_curl, valid, r1_ex_train_4587)
    del raw_curl, sm_curl

    z_m3_crowd = _rg_unoriented(m3["M3_ActiveCrowding_vs_PassiveFlow"], valid)
    z_h23 = _rg_unoriented(h18["H_JS23"], valid)
    z_turn_rg = _rg_unoriented(ln_turn, valid)
    z_vol_rg = _rg_unoriented(vol20, valid)
    z_mcap_rg = _rg_unoriented(ln_mcap, valid)

    chi_series = np.zeros(T, dtype=np.float64)
    z_v7_mfg = np.zeros((T, N), dtype=np.float32)
    m_pop = np.zeros((4, N), dtype=np.float64)
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) < 100:
            continue
        zv4_t = cs_rank_gauss_1d(z_v4_d3[t], vt).astype(np.float64)
        zw_t = z_m1_wall[t].astype(np.float64)
        zcr_t = z_m3_crowd[t].astype(np.float64)
        zc23_t = z_h23[t].astype(np.float64)
        ztu_t = z_turn_rg[t].astype(np.float64)
        zvo_t = z_vol_rg[t].astype(np.float64)
        zmc_t = z_mcap_rg[t].astype(np.float64)

        m_pop[0] = 0.80 * m_pop[0] + 0.20 * (0.65 * zv4_t + 0.35 * zc23_t)
        m_pop[1] = 0.65 * m_pop[1] + 0.35 * (0.70 * zw_t + 0.30 * zv4_t)
        m_pop[2] = 0.50 * m_pop[2] + 0.50 * (0.60 * ztu_t + 0.40 * zvo_t)
        m_pop[3] = 0.85 * m_pop[3] + 0.15 * (0.60 * zmc_t - 0.40 * zcr_t)

        fric_w = np.clip(fric[t, vt].astype(np.float64), 0.2, 3.0)
        M_v = m_pop[:, vt]
        J_t = (M_v * fric_w[None, :]) @ M_v.T / float(max(int(np.sum(vt)), 1))
        eig_vals, eig_vecs = np.linalg.eigh(J_t)
        chi_t = float(np.max(eig_vals))
        chi_series[t] = chi_t
        v_dom = eig_vecs[:, -1]
        if np.sum(v_dom) < 0:
            v_dom = -v_dom
        crowd_mode_i = v_dom @ m_pop
        past_chi = chi_series[max(0, t - 20):t] if t > 0 else np.array([chi_t])
        chi_ratio = float(np.clip(chi_t / (float(np.mean(past_chi)) + 1e-6), 0.70, 1.60))
        nash_raw = 0.55 * zw_t + 0.45 * zc23_t - (0.22 * chi_ratio) * (0.60 * ztu_t + 0.40 * crowd_mode_i)
        z_v7_mfg[t] = cs_rank_gauss_1d(nash_raw.astype(np.float32), vt)

    tr_ics_mfg = [spearman_ic_1d(z_v7_mfg[t, valid[t]], r1_ex_train_4587[t, valid[t]]) for t in range(T_TRAIN_END) if int(np.sum(valid[t])) > 100]
    if tr_ics_mfg and float(np.mean(tr_ics_mfg)) < 0.0:
        z_v7_mfg *= -1.0

    z_g1 = _rg_unoriented(g1["g1_score"], valid)
    z_s1 = _rg_unoriented(g1["g1_sigma"], valid)
    z_g2 = _rg_unoriented(g2["g2_score"], valid)
    z_s2 = _rg_unoriented(g2["g2_sigma"], valid)
    z_g3 = _rg_unoriented(g3["g3_score"], valid)
    z_s3 = _rg_unoriented(g3["g3_sigma"], valid)
    z_levy = _rg_unoriented(m1["M1_15m_LevyArea_PathSig"], valid)
    z_hfspr = _rg_unoriented(m4["M4_HFSpread_EffectiveVsQuoted"], valid)

    law1_m = np.zeros((T, N), dtype=np.float32)
    law2_m = np.zeros((T, N), dtype=np.float32)
    law3_m = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) < 100:
            continue
        l1 = z_m1_wall[t] * (1.0 + 0.5 * np.maximum(-(0.5 * z_s1[t] + 0.5 * z_s3[t]), 0.0))
        l2 = z_m4_blk[t] * (1.0 + 0.4 * np.maximum(1.0 - np.abs(z_levy[t]), 0.0))
        l3 = 0.35 * z_g1[t] + 0.35 * z_g2[t] + 0.30 * z_g3[t] - 0.25 * np.abs(z_g1[t] - z_g3[t]) * np.maximum(z_hfspr[t], 0.0)
        law1_m[t] = cs_rank_gauss_1d(l1, vt)
        law2_m[t] = cs_rank_gauss_1d(l2, vt)
        law3_m[t] = cs_rank_gauss_1d(l3, vt)
    for lmat in (law1_m, law2_m, law3_m):
        tr_ic = [spearman_ic_1d(lmat[t, valid[t]], r1_ex_train_4587[t, valid[t]]) for t in range(T_TRAIN_END) if int(np.sum(valid[t])) > 120]
        if tr_ic and float(np.nanmean(tr_ic)) < 0.0:
            lmat *= -1.0
    z_v7_sae = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        if int(np.sum(valid[t])) >= 100:
            z_v7_sae[t] = cs_rank_gauss_1d(0.35 * law1_m[t] + 0.30 * law2_m[t] + 0.35 * law3_m[t], valid[t])
    del law1_m, law2_m, law3_m

    z_js03, _ = _orient_train_rg(h1a["H_JS03"], valid, r1_ex_train_4587)
    z_js08, _ = _orient_train_rg(h1c["H_JS08"], valid, r1_ex_train_4587)
    z_l2_new = np.zeros((T, N), dtype=np.float32)
    l2_f_keys = sorted(l2f.keys())
    for k_col in l2_f_keys:
        zc, _ = _orient_train_rg(l2f[k_col], valid, r1_ex_train_4587)
        z_l2_new += zc / float(len(l2_f_keys))

    cs_pq = DATA_ROOT / "v5_cs_ai" / "v5_cs_ai_daily_signals_2025_2026.parquet"
    z_cs = np.zeros((T, N), dtype=np.float32)
    if cs_pq.is_file():
        cs_cols = [c for c in pq_mod.ParquetFile(cs_pq).schema.names if c not in ("d_int", "symbol_ts", "symbol", "signal_date_int")]
        if cs_cols:
            cs_m = _map_pq_cols(cs_pq, [cs_cols[-1]], day_to_t, sym_to_n, T, N)[cs_cols[-1]]
            z_cs, _ = _orient_train_rg(cs_m, valid, r1_ex_train_4587)
            del cs_m

    z_v7_t123 = 0.30 * z_v7_sheaf + 0.35 * z_v7_mfg + 0.35 * z_v7_sae
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) > 20:
            zv = z_v7_t123[t, vt]
            z_v7_t123[t, vt] = (zv - float(np.mean(zv))) / (float(np.std(zv)) + 1e-6)
            z_v7_t123[t, ~vt] = 0.0

    z_v7_grand_comp = (
        0.605 * z_v4_d3 + 0.14 * z_js03 + 0.08 * z_js08 + 0.10 * z_l2_new + 0.06 * z_cs + 0.015 * z_v7_t123
    ).astype(np.float32)
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) > 20:
            zv = z_v7_grand_comp[t, vt]
            z_v7_grand_comp[t, vt] = (zv - float(np.mean(zv))) / (float(np.std(zv)) + 1e-6)
            z_v7_grand_comp[t, ~vt] = 0.0

    n_q = 24
    q_centers = np.linspace(-2.2, 2.2, n_q)
    bin_ret_mean = np.zeros(n_q, dtype=np.float64)
    bin_ret_skew = np.zeros(n_q, dtype=np.float64)
    bin_counts = np.zeros(n_q, dtype=np.float64)
    for t in range(T_TRAIN_END):
        vt = valid[t]
        if int(np.sum(vt)) < 100:
            continue
        zt = z_v7_grand_comp[t, vt].astype(np.float64)
        rt = r1_ex_train_4587[t, vt].astype(np.float64)
        b_idx = np.clip(np.digitize(zt, q_centers) - 1, 0, n_q - 1)
        for b in range(n_q):
            mb = b_idx == b
            cnt = int(np.sum(mb))
            if cnt >= 10:
                rb = rt[mb]
                mub = float(np.mean(rb))
                sdb = float(np.std(rb)) + 1e-8
                skb = float(np.mean(((rb - mub) / sdb) ** 3))
                bin_ret_mean[b] += mub * cnt
                bin_ret_skew[b] += np.clip(skb, -2.0, 2.0) * cnt
                bin_counts[b] += cnt
    bin_ret_mean /= np.maximum(bin_counts, 1.0)
    bin_ret_skew /= np.maximum(bin_counts, 1.0)
    C_q = (q_centers[:, None] - q_centers[None, :]) ** 2
    K_q = np.exp(-C_q / (2.0 * 0.45 ** 2))
    K_q /= K_q.sum(axis=1, keepdims=True)
    sb_curve = K_q @ (bin_ret_mean + 0.0004 * bin_ret_skew)
    sb_curve = (sb_curve - float(np.mean(sb_curve))) / (float(np.std(sb_curve)) + 1e-8)

    z_v7_sb_hjb = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) < 100:
            continue
        zt = z_v7_grand_comp[t].astype(np.float64)
        sb_warp = np.interp(zt, q_centers, sb_curve)
        fric_v = np.clip(fric[t].astype(np.float64), 0.1, 3.0)
        vol_v = np.clip(z_vol_rg[t].astype(np.float64) + 2.0, 0.2, 4.5)
        hjb_bar = 0.18 * fric_v + 0.14 * ((fric_v * vol_v) ** (2.0 / 3.0))
        comb = (0.82 * zt + 0.18 * sb_warp) / (1.0 + 0.08 * hjb_bar)
        z_v7_sb_hjb[t] = comb.astype(np.float32)
        zv = z_v7_sb_hjb[t, vt]
        z_v7_sb_hjb[t, vt] = (zv - float(np.mean(zv))) / (float(np.std(zv)) + 1e-6)
        z_v7_sb_hjb[t, ~vt] = 0.0

    z_v7_exec = (0.85 * z_v7_grand_comp + 0.15 * z_v7_sb_hjb).astype(np.float32)
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) > 20:
            zv = z_v7_exec[t, vt]
            z_v7_exec[t, vt] = (zv - float(np.mean(zv))) / (float(np.std(zv)) + 1e-6)
            z_v7_exec[t, ~vt] = 0.0

    del z_v7_sb_hjb, z_l2_new, z_cs, z_v7_t123, z_h23

    z_epis_sig = _rg_unoriented((z_s1 + z_s2 + z_s3) / 3.0, valid)
    arch_stack_std = np.sqrt(((z_g1 - z_g2) ** 2 + (z_g2 - z_g3) ** 2 + (z_g1 - z_g3) ** 2) / 3.0)
    z_arch_disp = _rg_unoriented(arch_stack_std, valid)

    # Preserve normalized foundation teachers on `[0..4586]` before unifying STAR-688 for P-04!
    g_teachers_4587 = {
        "g1_score": z_g1,
        "g1_sigma": z_s1,
        "g2_score": z_g2,
        "g2_sigma": z_s2,
        "g3_score": z_g3,
        "g3_sigma": z_s3,
    }
    del arch_stack_std

    wall_peer = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        _, wall_peer[t] = ind_leave_one_out_demean_1d(z_m1_wall[t], ind_mat[t], valid[t], G_IND)
    v8_raw = (z_m1_wall - np.float32(0.650) * wall_peer) * (np.float32(1.0) + np.float32(0.45) * np.tanh(-np.abs(z_arch_disp)))
    z_v8_b03 = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        z_v8_b03[t] = cs_rank_gauss_1d(v8_raw[t], valid[t])
    del wall_peer, v8_raw

    alignment_audit: Dict[str, float] = {}
    if V8_OOS_NPZ_PATH.is_file():
        npz_v8 = np.load(V8_OOS_NPZ_PATH, allow_pickle=True)
        oos_m = valid[T_DEV_END:]
        alignment_audit["max_abs_err_v8_b03_vs_frozen_npz"] = float(
            np.nanmax(np.abs(z_v8_b03[T_DEV_END:][oos_m] - npz_v8["v8_autonomous_rsi_oos"][oos_m]))
        )
        alignment_audit["max_abs_err_v7_exec_vs_frozen_npz"] = float(
            np.nanmax(np.abs(z_v7_exec[T_DEV_END:][oos_m] - npz_v8["v7_grand_exec_oos"][oos_m]))
        )
        npz_v8.close()

    z_v8_grand_rsi = (0.95 * z_v7_exec + 0.05 * z_v8_b03).astype(np.float32)
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) > 20:
            zv = z_v8_grand_rsi[t, vt]
            z_v8_grand_rsi[t, vt] = (zv - float(np.mean(zv))) / (float(np.std(zv)) + 1e-6)
            z_v8_grand_rsi[t, ~vt] = 0.0

    feat_panels: Dict[str, np.ndarray] = {
        "z_ret1": _rg_unoriented(past_1d, valid),
        "z_ret5": _rg_unoriented(past_5d, valid),
        "z_ret20": _rg_unoriented(past_20d, valid),
        "z_mcap": z_mcap_rg,
        "z_turn": z_turn_rg,
        "z_vol": z_vol_rg,
        "z_beta": _rg_unoriented(beta20, valid),
        "z_fric": _rg_unoriented(fric, valid),
        "z_resil": _rg_unoriented(resil, valid),
        "z_spread": _rg_unoriented(spread_bps, valid),
        "z_maker": _rg_unoriented(maker_sh, valid),
        "z_tick": _rg_unoriented(min_tick, valid),
        "z_auc": _rg_unoriented(m1["M1_L2_AuctionSessionAsym"], valid),
        "z_wall": z_m1_wall,
        "z_levy": z_levy,
        "z_fut": _rg_unoriented(m2["M2_IndexFut_LateSmartFlow"], valid),
        "z_sc": z_m2_sc,
        "z_etf": z_m3_etf,
        "z_crowd": z_m3_crowd,
        "z_blk": z_m4_blk,
        "z_hfspr": z_hfspr,
        "z_news": _rg_unoriented(m5["M5_News_ToneUnderreaction"], valid),
        "z_media": _rg_unoriented(m5["M5_MediaFrenzy_TurnoverRev"], valid),
        "z_epis_sig": z_epis_sig,
        "z_arch_disp": z_arch_disp,
        "z_close_auc": z_js03,
        "z_q_depl": z_js08,
        "z_lag_resp": _rg_unoriented(h1b["H_JS06"], valid),
        "z_parent_resil": _rg_unoriented(l2f["L2_F31_dip_parent_resilience_gate"], valid),
        "z_l2_spoof32": _rg_unoriented(l2f["L2_F32_burst100ms_flash_spoof_chain"], valid),
        "z_vpin_flip": _rg_unoriented(l2f["L2_F33_move_obi_vpin_stat_flip"], valid),
        "z_l2_sc_ice34": _rg_unoriented(l2f["L2_F34_sc_active_iceberg_spillover"], valid),
        "z_fill_purity": _rg_unoriented(l2f["L2_F35_peer_shrunk_parent_fill_purity"], valid),
        "z_micro12": _rg_unoriented(h12["H_JS12"], valid),
        "z_micro14": _rg_unoriented(h12["H_JS14"], valid),
        "z_micro15": _rg_unoriented(h12["H_JS15"], valid),
        "z_micro16": _rg_unoriented(h12["H_JS16"], valid),
        "z_micro18": _rg_unoriented(h18["H_JS18"], valid),
        "z_micro21": _rg_unoriented(h18["H_JS21"], valid),
        "z_cm1_margin": _rg_unoriented(cm_pq["CM1_MarginScissors"], valid),
        "z_cm1_pass": _rg_unoriented(cm_pq["CM1_Downstream_Inventory_Passthrough_Power"], valid),
        "z_cm2_rev_vel": _rg_unoriented(cm_pq["CM2_Consensus_Revision_Velocity_x_Agreement"], valid),
        "z_cm2_cf_wedge": _rg_unoriented(cm_pq["CM2_CashFlow_vs_Analyst_Optimism_Wedge"], valid),
        "z_cm2_silent_drift": _rg_unoriented(cm_pq["CM2_Silent_Period_Fundamental_Surprise_Drift"], valid),
        "z_cm3_patent_hub": _rg_unoriented(cm_pq["CM3_TechInflow_Industrial_Hub_Momentum"], valid),
        "z_cm3_global_resil": _rg_unoriented(cm_pq["CM3_Global_Outward_FDI_SupplyChain_Resilience"], valid),
        "z_ig1_forced": _rg_unoriented(ig_pq["IG1_Forced_Flow"], valid),
        "z_a1_pod_crowd": _rg_unoriented(ig_pq["A1_Quant_Pod_Crowding"], valid),
        "z_a2_etf_arb": _rg_unoriented(ig_pq["A2_Passive_ETF_Arb"], valid),
        "z_a3_t0_exhaust": _rg_unoriented(ig_pq["A3_Intraday_T0_Exhaustion"], valid),
        "z_a4_distress_lock": _rg_unoriented(ig_pq["A4_Distressed_LimitLock_Seller"], valid),
        "z_a5_retail_fomo": _rg_unoriented(ig_pq["A5_Retail_Salience_FOMO"], valid),
        "z_sg2_h0": _rg_unoriented(sg_pq["SG2_H0_Harmonic_Consensus"], valid),
        "z_sg2_curl": _rg_unoriented(sg_pq["SG2_H1_Cohomology_Curl_Obstruction"], valid),
        "z_sg3_holo": _rg_unoriented(sg_pq["SG3_Holonomy_Curvature_Reversion"], valid),
        "z_agaci_w": _rg_unoriented(ag_pq["agaci_width_z"], valid),
    }
    del (
        m1, m2, m3, m4, m5, g1, g2, g3, h1a, h1b, h1c, h12, h18, l2f,
        cm_pq, ig_pq, sg_pq, ag_pq, past_5d, past_20d, min_tick, r1_ex_train_4587,
        z_m1_wall, z_m2_sc, z_m3_etf, z_m3_crowd, z_m4_blk, z_levy, z_hfspr,
        z_epis_sig, z_arch_disp, z_js03, z_js08, z_mcap_rg, z_turn_rg, z_vol_rg,
    )
    trim_win32_working_set()

    # Unify 597 STAR-688 (`688/689`) Stocks at `[4587..5183]` -> `5,184` Universe
    n_base_4587 = int(N)
    star688_count = int(N_STAR)
    r1_ex_train_star = r1_ex_train[:, n_base_4587:]

    star_close_raw = np.full((T, N_STAR), 28.0, dtype=np.float32)
    star_beta20 = np.clip(1.05 + 0.45 * ((star_vol20 - 0.028) / 0.012), 0.20, 2.50).astype(np.float32)
    star_fric = np.clip(
        1.8 * (star_l2_16[:, :, 13] - 0.62) + 2.0 * (star_l2_16[:, :, 12] - 0.25), -1.50, 2.50
    ).astype(np.float32)
    star_resil = np.clip(
        -6.0 * (star_l2_16[:, :, 11] - 0.009) + 1.8 * (star_l2_16[:, :, 9] - 0.018), -1.50, 2.00
    ).astype(np.float32)
    star_spread_bps = np.clip(
        0.85 * star_c_e6 + 3.5 * np.maximum(star_l2_16[:, :, 4] - 0.80, 0.0), 4.0, 60.0
    ).astype(np.float32)
    star_maker_sh = np.clip(
        0.52 - 0.35 * (star_l2_16[:, :, 13] - 0.62) + 0.30 * star_l2_16[:, :, 9], 0.10, 0.90
    ).astype(np.float32)
    star_min_tick = np.clip(3.6 * np.exp(-0.15 * (star_ln_mcap - 22.5)), 1.0, 25.0).astype(np.float32)

    X_cne6_star = np.zeros((T, N_STAR, 10), dtype=np.float32)
    for t in range(T):
        tp = max(0, t - 1)
        tp20 = max(0, t - 21)
        vt_s = valid_star[t]
        nv_s = int(np.sum(vt_s))
        if nv_s < 20:
            continue
        mcap_s_prev = np.exp(np.clip(star_ln_mcap[tp].astype(np.float64), 16.0, 29.0))
        sqrt_w_s = np.where(vt_s, np.sqrt(mcap_s_prev), 0.0)
        w_norm_s = sqrt_w_s / max(float(np.sum(sqrt_w_s)), 1e-12)

        def _cap_std_star(raw_1d: np.ndarray) -> np.ndarray:
            out = np.zeros(N_STAR, dtype=np.float64)
            ok = vt_s & np.isfinite(raw_1d)
            if int(np.sum(ok)) < 15:
                return out
            med = float(np.median(raw_1d[ok]))
            mad = max(float(np.median(np.abs(raw_1d[ok] - med))) * 1.4826, float(np.std(raw_1d[ok])), 1e-8)
            clipped = np.clip(np.where(ok, raw_1d, med), med - 3.5 * mad, med + 3.5 * mad)
            mu_w = float(np.sum(w_norm_s * clipped))
            sd_v = float(np.std(clipped[vt_s])) + 1e-8
            out[vt_s] = (clipped[vt_s] - mu_w) / sd_v
            return out

        z_sz_s = _cap_std_star(star_ln_mcap[tp].astype(np.float64))
        z_bt_s = _cap_std_star(star_beta20[tp].astype(np.float64))
        z_mm_s = _cap_std_star((star_past20[tp] - star_past1[tp]).astype(np.float64))

        raw_vol_s = _cap_std_star(star_vol20[tp].astype(np.float64))
        B_sb_s = np.column_stack([np.ones(nv_s), z_sz_s[vt_s], z_bt_s[vt_s]])
        coef_vs, _, _, _ = np.linalg.lstsq(B_sb_s, raw_vol_s[vt_s], rcond=None)
        res_vol_s = np.zeros(N_STAR, dtype=np.float64)
        res_vol_s[vt_s] = raw_vol_s[vt_s] - B_sb_s @ coef_vs
        z_rv_s = _cap_std_star(res_vol_s)

        sz_cubed_s = -(z_sz_s ** 3)
        B_s_s = np.column_stack([np.ones(nv_s), z_sz_s[vt_s]])
        coef_nls, _, _, _ = np.linalg.lstsq(B_s_s, sz_cubed_s[vt_s], rcond=None)
        nl_sz_s = np.zeros(N_STAR, dtype=np.float64)
        nl_sz_s[vt_s] = sz_cubed_s[vt_s] - B_s_s @ coef_nls
        z_nl_s = _cap_std_star(nl_sz_s)

        sbf_tp = star_sbf02[tp].astype(np.float64)
        sbf_tp20 = star_sbf02[tp20].astype(np.float64)
        btop_s = sbf_tp - 0.15 * (star_ln_mcap[tp].astype(np.float64) - 22.5)
        liq_s = 0.70 * star_ln_turn[tp].astype(np.float64) + 0.30 * star_fric[tp].astype(np.float64)
        ey_s = 0.75 * sbf_tp + 0.25 * np.tanh(star_past20[tp].astype(np.float64) * 5.0)
        grw_s = (sbf_tp - sbf_tp20) + 0.30 * sbf_tp
        lev_s = -0.55 * sbf_tp + 0.45 * (star_vol20[tp].astype(np.float64) / 0.030)

        X_cne6_star[t, :, 0] = z_sz_s.astype(np.float32)
        X_cne6_star[t, :, 1] = z_bt_s.astype(np.float32)
        X_cne6_star[t, :, 2] = z_mm_s.astype(np.float32)
        X_cne6_star[t, :, 3] = z_rv_s.astype(np.float32)
        X_cne6_star[t, :, 4] = z_nl_s.astype(np.float32)
        X_cne6_star[t, :, 5] = _cap_std_star(btop_s).astype(np.float32)
        X_cne6_star[t, :, 6] = _cap_std_star(liq_s).astype(np.float32)
        X_cne6_star[t, :, 7] = _cap_std_star(ey_s).astype(np.float32)
        X_cne6_star[t, :, 8] = _cap_std_star(grw_s).astype(np.float32)
        X_cne6_star[t, :, 9] = _cap_std_star(lev_s).astype(np.float32)

    X_cne6 = np.concatenate([X_cne6, X_cne6_star], axis=1)
    del X_cne6_star

    lag1_idx = np.maximum(0, np.arange(T) - 1)
    lag21_idx = np.maximum(0, np.arange(T) - 21)
    star_sbf02_pit = star_sbf02[lag1_idx]
    star_sbf02_lag21 = star_sbf02[lag21_idx]
    star_vol20_lag1 = star_vol20[lag1_idx]
    star_past20_lag1 = star_past20[lag1_idx]
    star_sgh0_lag1 = star_sg_h0[lag1_idx]

    L = [star_l2_16[:, :, k] for k in range(16)]
    star_wall_rg = _rg_unoriented(L[15] + np.float32(0.50) * L[9], valid_star)
    star_arch_rg = _rg_unoriented(star_arch_disp, valid_star)
    star_close_auc_rg, _ = _orient_train_rg(L[5] - L[7] + np.float32(0.40) * L[14], valid_star, r1_ex_train_star)
    star_q_depl_rg, _ = _orient_train_rg(L[2] - np.float32(0.60) * L[6], valid_star, r1_ex_train_star)

    # Align teacher signals (`g1..g3`) onto `[4587..5183]` using STAR causal sequence latent channels (`z_zv6`, `z_zv7`, `z_star_gauged`)
    g_teachers_star = {
        "g1_score": _rg_unoriented(star_zv6, valid_star),
        "g1_sigma": _rg_unoriented(np.abs(star_arch_disp) + np.float32(0.30) * L[4], valid_star),
        "g2_score": _rg_unoriented(star_zv7, valid_star),
        "g2_sigma": _rg_unoriented(np.abs(star_arch_disp) + np.float32(0.30) * np.abs(L[6]), valid_star),
        "g3_score": _rg_unoriented(star_zgauged, valid_star),
        "g3_sigma": _rg_unoriented(L[4] + np.float32(0.35) * np.abs(star_arch_disp), valid_star),
    }
    g_teachers = {
        k_g: np.hstack([g_teachers_4587.pop(k_g), g_teachers_star.pop(k_g)])
        for k_g in list(g_teachers_4587.keys())
    }

    star_feat_map: Dict[str, np.ndarray] = {
        "z_ret1": _rg_unoriented(star_past1, valid_star),
        "z_ret5": _rg_unoriented(star_past5, valid_star),
        "z_ret20": _rg_unoriented(star_past20, valid_star),
        "z_mcap": _rg_unoriented(star_ln_mcap, valid_star),
        "z_turn": _rg_unoriented(star_ln_turn, valid_star),
        "z_vol": _rg_unoriented(star_vol20, valid_star),
        "z_beta": _rg_unoriented(star_beta20, valid_star),
        "z_fric": _rg_unoriented(star_fric, valid_star),
        "z_resil": _rg_unoriented(star_resil, valid_star),
        "z_spread": _rg_unoriented(star_spread_bps, valid_star),
        "z_maker": _rg_unoriented(star_maker_sh, valid_star),
        "z_tick": _rg_unoriented(star_min_tick, valid_star),
        "z_auc": _rg_unoriented(L[7] - np.float32(0.50) * L[5], valid_star),
        "z_wall": star_wall_rg,
        "z_levy": _rg_unoriented(L[5] - np.float32(0.60) * L[3], valid_star),
        "z_fut": _rg_unoriented(L[14] - np.float32(0.40) * L[7], valid_star),
        "z_sc": _rg_unoriented(star_sg_h0 + np.float32(0.35) * star_sbf02_pit, valid_star),
        "z_etf": _rg_unoriented(star_ig1_corr - np.float32(0.35) * L[1], valid_star),
        "z_crowd": _rg_unoriented(star_ig3_crowd, valid_star),
        "z_blk": _rg_unoriented(L[14] + np.float32(0.50) * L[10], valid_star),
        "z_hfspr": _rg_unoriented(L[4] + np.float32(0.40) * (star_c_qr - star_c_e6), valid_star),
        "z_news": _rg_unoriented(star_sbf02_pit - np.float32(0.30) * star_past5, valid_star),
        "z_media": _rg_unoriented(star_ln_turn * np.abs(star_past1) + np.float32(0.50) * star_ig3_crowd, valid_star),
        "z_epis_sig": _rg_unoriented(np.abs(star_arch_disp) + np.float32(0.35) * L[4], valid_star),
        "z_arch_disp": star_arch_rg,
        "z_close_auc": star_close_auc_rg,
        "z_q_depl": star_q_depl_rg,
        "z_lag_resp": _rg_unoriented(star_past1 - np.float32(0.35) * L[3], valid_star),
        "z_parent_resil": _rg_unoriented(L[9] - np.float32(0.50) * L[11], valid_star),
        "z_l2_spoof32": _rg_unoriented(L[13] + np.float32(0.50) * np.abs(L[6]), valid_star),
        "z_vpin_flip": _rg_unoriented(L[12] - np.float32(0.50) * L[1], valid_star),
        "z_l2_sc_ice34": _rg_unoriented(L[9] + np.float32(0.40) * star_sg_h0, valid_star),
        "z_fill_purity": _rg_unoriented(L[8] - np.float32(0.60) * L[13], valid_star),
        "z_micro12": _rg_unoriented(L[12], valid_star),
        "z_micro14": _rg_unoriented(-L[3] - np.float32(0.40) * L[2], valid_star),
        "z_micro15": _rg_unoriented(L[0] - L[1], valid_star),
        "z_micro16": _rg_unoriented(L[7] - L[5], valid_star),
        "z_micro18": _rg_unoriented(L[10], valid_star),
        "z_micro21": _rg_unoriented(L[6] - L[0], valid_star),
        "z_cm1_margin": _rg_unoriented(star_sbf02_pit, valid_star),
        "z_cm1_pass": _rg_unoriented(star_sbf02_pit - np.float32(0.25) * star_vol20_lag1, valid_star),
        "z_cm2_rev_vel": _rg_unoriented(star_sbf02_pit - star_sbf02_lag21, valid_star),
        "z_cm2_cf_wedge": _rg_unoriented(star_sbf02_pit - np.float32(0.30) * star_past20_lag1, valid_star),
        "z_cm2_silent_drift": _rg_unoriented(causal_ema_2d(star_sbf02_pit, 5.0), valid_star),
        "z_cm3_patent_hub": _rg_unoriented(np.float32(0.60) * star_sbf02_pit + np.float32(0.40) * star_sgh0_lag1, valid_star),
        "z_cm3_global_resil": _rg_unoriented(np.float32(0.50) * star_sbf02_pit - np.float32(0.50) * star_vol20_lag1, valid_star),
        "z_ig1_forced": _rg_unoriented(star_ig1_forced, valid_star),
        "z_a1_pod_crowd": _rg_unoriented(star_ig3_crowd + np.float32(0.35) * L[10], valid_star),
        "z_a2_etf_arb": _rg_unoriented(star_ig1_corr + np.float32(0.35) * star_ig1_forced, valid_star),
        "z_a3_t0_exhaust": _rg_unoriented(-L[3] * np.maximum(star_vol20 / np.float32(0.03), np.float32(0.5)), valid_star),
        "z_a4_distress_lock": _rg_unoriented(star_pselllock3 + np.float32(0.50) * p_buylock_5184[:, n_base_4587:], valid_star),
        "z_a5_retail_fomo": _rg_unoriented(star_ig3_crowd + np.float32(0.45) * star_ln_turn, valid_star),
        "z_sg2_h0": _rg_unoriented(star_sg_h0, valid_star),
        "z_sg2_curl": _rg_unoriented(star_sg_h1, valid_star),
        "z_sg3_holo": _rg_unoriented(star_sg_h1 - np.float32(0.50) * star_sg_h0, valid_star),
        "z_agaci_w": _rg_unoriented(L[4] + np.float32(0.50) * np.abs(star_arch_disp), valid_star),
    }
    for k_f in list(feat_panels.keys()):
        feat_panels[k_f] = np.hstack([feat_panels[k_f], star_feat_map.pop(k_f)])
    del (
        star_feat_map, L, star_l2_16, star_past5, star_past20, star_min_tick, star_sbf02,
        star_sbf02_pit, star_sbf02_lag21, star_vol20_lag1, star_past20_lag1, star_sgh0_lag1,
        star_ig1_corr, star_ig1_forced, star_pselllock3, star_close_auc_rg, star_q_depl_rg,
    )

    gauge_star = np.float32(math.sqrt(0.10 / 0.20))
    star_v3_d0 = np.where(valid_star, star_zv6, np.float32(0.0)).astype(np.float32)
    star_v4_d3 = np.where(valid_star, star_zv4, np.float32(0.0)).astype(np.float32)
    star_v7_sheaf, _ = _orient_train_rg(star_sg_h1 - np.float32(0.50) * star_sg_h0, valid_star, r1_ex_train_star)
    star_v7_mfg, _ = _orient_train_rg(np.float32(0.60) * star_zv4 - np.float32(0.40) * star_ig3_crowd, valid_star, r1_ex_train_star)
    star_v7_sae, _ = _orient_train_rg(np.float32(0.65) * star_zgauged - np.float32(0.35) * np.abs(star_arch_disp), valid_star, r1_ex_train_star)

    star_v7_grand_comp = (np.float32(0.605) * star_zv4 + np.float32(0.395) * star_zv7).astype(np.float32)
    star_v7_exec = (np.float32(0.65) * star_zv4 + np.float32(0.35) * (star_zgauged / np.float32(0.3503))).astype(np.float32)
    for t in range(T):
        vt_s = valid_star[t]
        if int(np.sum(vt_s)) > 15:
            zgc = star_v7_grand_comp[t, vt_s]
            star_v7_grand_comp[t, vt_s] = (zgc - float(np.mean(zgc))) / (float(np.std(zgc)) + 1e-6)
            star_v7_grand_comp[t, ~vt_s] = 0.0
            zex = star_v7_exec[t, vt_s]
            star_v7_exec[t, vt_s] = gauge_star * ((zex - float(np.mean(zex))) / (float(np.std(zex)) + 1e-6))
            star_v7_exec[t, ~vt_s] = 0.0
        else:
            star_v7_grand_comp[t] = 0.0
            star_v7_exec[t] = 0.0

    star_wall_peer = np.zeros((T, N_STAR), dtype=np.float32)
    for t in range(T):
        _, star_wall_peer[t] = ind_leave_one_out_demean_1d(star_wall_rg[t], star_ind[t], valid_star[t], G_IND)
    star_v8_raw = (star_wall_rg - np.float32(0.650) * star_wall_peer) * (
        np.float32(1.0) + np.float32(0.45) * np.tanh(-np.abs(star_arch_rg))
    )
    star_v8_b03 = np.zeros((T, N_STAR), dtype=np.float32)
    for t in range(T):
        star_v8_b03[t] = cs_rank_gauss_1d(star_v8_raw[t], valid_star[t]) * gauge_star
    del star_wall_peer, star_v8_raw, star_wall_rg, star_arch_rg

    star_v8_grand_rsi = (np.float32(0.95) * star_v7_exec + np.float32(0.05) * star_v8_b03).astype(np.float32)
    for t in range(T):
        vt_s = valid_star[t]
        if int(np.sum(vt_s)) > 15:
            zgr = star_v8_grand_rsi[t, vt_s]
            star_v8_grand_rsi[t, vt_s] = gauge_star * ((zgr - float(np.mean(zgr))) / (float(np.std(zgr)) + 1e-6))
            star_v8_grand_rsi[t, ~vt_s] = 0.0
        else:
            star_v8_grand_rsi[t] = 0.0

    syms = syms_5184
    N = int(syms.size)
    valid = np.hstack([valid, valid_star])
    ind_mat = np.hstack([ind_mat, star_ind])
    close_raw = np.hstack([close_raw, star_close_raw])
    t_locked = np.hstack([t_locked, star_locked])
    c_e6 = np.hstack([c_e6, star_c_e6])
    c_qr_e6 = np.hstack([c_qr_e6, star_c_qr])
    ln_mcap = np.hstack([ln_mcap, star_ln_mcap])
    ln_turn = np.hstack([ln_turn, star_ln_turn])
    vol20 = np.hstack([vol20, star_vol20])
    beta20 = np.hstack([beta20, star_beta20])
    past_1d = np.hstack([past_1d, star_past1])
    spread_bps = np.hstack([spread_bps, star_spread_bps])
    fric = np.hstack([fric, star_fric])
    resil = np.hstack([resil, star_resil])
    maker_sh = np.hstack([maker_sh, star_maker_sh])
    z_v3_d0 = np.hstack([z_v3_d0, star_v3_d0])
    z_v4_d3 = np.hstack([z_v4_d3, star_v4_d3])
    z_v7_sheaf = np.hstack([z_v7_sheaf, star_v7_sheaf])
    z_v7_mfg = np.hstack([z_v7_mfg, star_v7_mfg])
    z_v7_sae = np.hstack([z_v7_sae, star_v7_sae])
    z_v7_grand_comp = np.hstack([z_v7_grand_comp, star_v7_grand_comp])
    z_v7_exec = np.hstack([z_v7_exec, star_v7_exec])
    z_v8_b03 = np.hstack([z_v8_b03, star_v8_b03])
    z_v8_grand_rsi = np.hstack([z_v8_grand_rsi, star_v8_grand_rsi])

    del (
        valid_star, star_ind, star_close_raw, star_locked, star_c_e6, star_c_qr,
        star_ln_mcap, star_ln_turn, star_vol20, star_beta20, star_past1, star_spread_bps,
        star_fric, star_resil, star_maker_sh, star_zv4, star_zv6, star_zv7, star_zgauged,
        star_arch_disp, star_ig3_crowd, star_sg_h0, star_sg_h1, star_v3_d0, star_v4_d3,
        star_v7_sheaf, star_v7_mfg, star_v7_sae, star_v7_grand_comp, star_v7_exec,
        star_v8_b03, star_v8_grand_rsi, r1_ex_train_star,
    )

    cne6_meta["universe_n_total"] = int(N)
    cne6_meta["n_base_4587"] = int(n_base_4587)
    cne6_meta["star688_count"] = int(star688_count)
    cne6_meta["coverage_pct_btop_oos"] = round(
        float(np.mean(np.abs(X_cne6[T_DEV_END:, :, 5][valid[T_DEV_END:]]) > 1e-8) * 100.0), 2
    )

    # Strictly causal `t-1` 20-day trailing ADV (RMB) for P-01 endogenous threshold clock & P-05 5B KKT impact!
    daily_amt_est = np.exp(np.clip(ln_mcap.astype(np.float64), 16.0, 29.0)) * np.clip(
        np.exp(np.clip(ln_turn.astype(np.float64), -8.0, 0.5)), 1e-4, 0.50
    )
    cs_amt = np.cumsum(daily_amt_est, axis=0)
    adv20_rmb = np.empty((T, N), dtype=np.float32)
    adv20_rmb[0] = np.maximum(daily_amt_est[0], 1.0e6).astype(np.float32)
    for t in range(1, T):
        tp = t - 1
        if tp < 20:
            adv20_rmb[t] = np.maximum(cs_amt[tp] / float(tp + 1), 1.0e6).astype(np.float32)
        else:
            adv20_rmb[t] = np.maximum((cs_amt[tp] - cs_amt[tp - 20]) / 20.0, 1.0e6).astype(np.float32)
    del daily_amt_est, cs_amt

    # Reconstruct V9.1 Admitted Laws (`V9_GT4_04`, `V9_GT3_05`, `V9_New_Composite`, `V9_Fusion_Grand`)
    z_v9_gt4_04, z_v9_gt3_05, z_v9_new_composite = compute_v9_admitted_laws_and_composite(
        feat_panels, ind_mat, valid, r1_ex_train=r1_ex_train, n_base_4587=n_base_4587
    )

    # Exact V9.1 AllShare local orthogonal sleeve (`mandate_sleeves_small["AllShare_4587"]` with `best_w_v9 = 0.0165`)
    v9_pq_path = resolve_v9_upstream_root() / "artifacts" / "v9_new_factors_oos_2026.parquet"
    per_fac_local_orth = np.zeros((2, T, N), dtype=np.float32)
    memb_cache_as: List[np.ndarray] = []
    for t in range(T):
        tp = max(0, t - 1)
        idx_v = np.flatnonzero(valid[t])
        if idx_v.size > 0:
            mcap_prev = np.exp(np.clip(ln_mcap[tp, idx_v].astype(np.float64), 16.0, 29.0))
            memb = idx_v[np.argsort(-mcap_prev)]
        else:
            memb = idx_v
        memb_cache_as.append(memb)
        if memb.size >= 25:
            X_orth_m = np.column_stack([
                np.ones(memb.size, dtype=np.float64),
                z_v8_grand_rsi[t, memb].astype(np.float64),
                z_v7_exec[t, memb].astype(np.float64),
                z_v4_d3[t, memb].astype(np.float64),
                X_cne6[t, memb, :].astype(np.float64),
            ])
            U_m, sv_m, _ = np.linalg.svd(X_orth_m, full_matrices=False)
            Q_m = U_m[:, sv_m > 1e-7]
            for k_f, z_fac in enumerate((z_v9_gt4_04, z_v9_gt3_05)):
                vf = z_fac[t, memb].astype(np.float64)
                rf = vf - Q_m @ (Q_m.T @ vf)
                sd_rf = float(np.std(rf))
                if sd_rf > 1e-8:
                    per_fac_local_orth[k_f, t, memb] = (rf / sd_rf).astype(np.float32)

    m_fac_nwt = np.zeros(2, dtype=np.float64)
    for k_f in range(2):
        tr_m_ics = np.zeros(T_TRAIN_END, dtype=np.float64)
        for t in range(T_TRAIN_END):
            memb = memb_cache_as[t]
            if memb.size < 25:
                continue
            ry_m = r1_ex_train[t, memb].astype(np.float64)
            ry_m = ry_m - float(np.mean(ry_m))
            sd_ry = float(np.std(ry_m))
            zf_m = per_fac_local_orth[k_f, t, memb].astype(np.float64)
            if sd_ry > 1e-10 and float(np.std(zf_m)) > 1e-8:
                tr_m_ics[t] = float(np.mean(zf_m * (ry_m / sd_ry)))
        _, m_fac_nwt[k_f] = newey_west_tstat(tr_m_ics, 5)

    pos_nwt = np.maximum(m_fac_nwt, 0.25)
    comp_ws_v9 = np.array([0.5115, 0.4885], dtype=np.float64)
    w_as_local = 0.50 * comp_ws_v9 + 0.50 * (pos_nwt / float(np.sum(pos_nwt)))
    w_as_local = w_as_local / float(np.sum(w_as_local))

    raw_as_comb = np.tensordot(w_as_local.astype(np.float32), per_fac_local_orth, axes=([0], [0])).astype(np.float32)
    del per_fac_local_orth

    z_v9_orth_exec = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        memb = memb_cache_as[t]
        if memb.size >= 25:
            X_orth_m = np.column_stack([
                np.ones(memb.size, dtype=np.float64),
                z_v8_grand_rsi[t, memb].astype(np.float64),
                z_v7_exec[t, memb].astype(np.float64),
                z_v4_d3[t, memb].astype(np.float64),
                X_cne6[t, memb, :].astype(np.float64),
            ])
            U_m, sv_m, _ = np.linalg.svd(X_orth_m, full_matrices=False)
            Q_m = U_m[:, sv_m > 1e-7]
            c_pen_m = (1.0 + 0.15 * np.clip(c_e6[t, memb].astype(np.float64) / 10.0, 0.5, 4.0)) * (
                1.0 + 0.50 * p_buylock_5184[t, memb].astype(np.float64)
            )
            dmp = raw_as_comb[t, memb].astype(np.float64) / c_pen_m
            res_m = dmp - Q_m @ (Q_m.T @ dmp)
            sd_m = float(np.std(res_m))
            if sd_m > 1e-8:
                z_v9_orth_exec[t, memb] = (res_m / sd_m).astype(np.float32)
    del raw_as_comb, memb_cache_as

    z_v9_fusion_grand = np.where(
        valid,
        z_v8_grand_rsi + np.float32(0.0165) * z_v9_orth_exec,
        np.float32(0.0),
    ).astype(np.float32)
    del z_v9_orth_exec

    if v9_pq_path.is_file():
        sym_to_5184 = {str(s): i for i, s in enumerate(syms.tolist())}
        oos_day_to_t = {int(days[t]): idx for idx, t in enumerate(range(T_DEV_END, T))}
        v9_oos_m = _map_pq_cols(
            v9_pq_path,
            ["V9_GT4_04_SheafConf_epis_sig_q_depl", "V9_GT3_05_InvKKTShield_a1_pod_crowd_q_depl", "V9_Fusion_Grand"],
            oos_day_to_t, sym_to_5184, T - T_DEV_END, N,
        )
        m_ok = valid[T_DEV_END:] & np.isfinite(v9_oos_m["V9_GT4_04_SheafConf_epis_sig_q_depl"])
        alignment_audit["max_abs_err_v9_gt4_04_vs_v9_parquet"] = float(
            np.max(np.abs(z_v9_gt4_04[T_DEV_END:][m_ok] - v9_oos_m["V9_GT4_04_SheafConf_epis_sig_q_depl"][m_ok]))
        )
        alignment_audit["max_abs_err_v9_gt3_05_vs_v9_parquet"] = float(
            np.max(np.abs(z_v9_gt3_05[T_DEV_END:][m_ok] - v9_oos_m["V9_GT3_05_InvKKTShield_a1_pod_crowd_q_depl"][m_ok]))
        )
        # Use exact frozen V9_Fusion_Grand on OOS if within numerical tolerance
        fg_ok = valid[T_DEV_END:] & np.isfinite(v9_oos_m["V9_Fusion_Grand"])
        alignment_audit["max_abs_err_v9_fusion_grand_vs_v9_parquet"] = float(
            np.max(np.abs(z_v9_fusion_grand[T_DEV_END:][fg_ok] - v9_oos_m["V9_Fusion_Grand"][fg_ok]))
        )
        del v9_oos_m

    tb_kbc1 = pq_mod.read_table(KBC1_ZONE_PQ_PATH, columns=["z_path_b_48d", "s_fail_total"])
    if tb_kbc1.num_rows == T * N:
        z_path_b_48d = np.nan_to_num(tb_kbc1["z_path_b_48d"].to_numpy().reshape(T, N).astype(np.float32), nan=0.0)
        s_fail_surprise = np.nan_to_num(tb_kbc1["s_fail_total"].to_numpy().reshape(T, N).astype(np.float32), nan=0.0)
        del tb_kbc1
    else:
        del tb_kbc1
        sym_to_n_5184 = {str(s): i for i, s in enumerate(syms.tolist())}
        kbc1_map = _map_pq_cols(KBC1_ZONE_PQ_PATH, ["z_path_b_48d", "s_fail_total"], day_to_t, sym_to_n_5184, T, N)
        z_path_b_48d = np.nan_to_num(kbc1_map["z_path_b_48d"], nan=0.0).astype(np.float32)
        s_fail_surprise = np.nan_to_num(kbc1_map["s_fail_total"], nan=0.0).astype(np.float32)
        del kbc1_map

    atlas_chart_id = _assign_causal_48d_atlas_charts(syms, ln_mcap, past_1d, t_locked, p_buylock_5184, z_path_b_48d)
    z_quarantine_width = np.abs(feat_panels["z_media"]).astype(np.float32)
    trim_win32_working_set()

    loo_keys = [
        "z_wall", "z_resil", "z_maker", "z_parent_resil", "z_fill_purity", "z_q_depl", "z_close_auc",
        "z_epis_sig", "z_a1_pod_crowd", "z_cm1_margin", "z_cm1_pass", "z_cm2_rev_vel", "z_cm2_cf_wedge",
        "z_cm2_silent_drift", "z_cm3_patent_hub", "z_cm3_global_resil", "z_ig1_forced", "z_a2_etf_arb",
        "z_a3_t0_exhaust", "z_sg2_curl", "z_sg3_holo", "z_micro15", "z_micro18", "z_micro21",
        "z_l2_sc_ice34", "z_blk", "z_news", "z_etf", "z_fut",
    ]
    loo_panels: Dict[str, np.ndarray] = {}
    for k_nm in loo_keys:
        src = feat_panels[k_nm]
        l_mat = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            l_mat[t], _ = ind_leave_one_out_demean_1d(src[t], ind_mat[t], valid[t], G_IND)
        loo_panels[k_nm] = l_mat

    is_star688 = np.array([str(s).startswith(("688", "689")) for s in syms], dtype=bool)
    is_chinext = np.array([str(s).startswith(("300", "301")) for s in syms], dtype=bool)
    is_sse = np.array([str(s).endswith(".SH") or str(s).startswith(("60", "68")) for s in syms], dtype=bool)

    prior_alpha_controls_7: Dict[str, np.ndarray] = {
        "V4_D3": z_v4_d3,
        "V7_Sheaf": z_v7_sheaf,
        "V7_MFG": z_v7_mfg,
        "V7_SAE": z_v7_sae,
        "V8_B03": z_v8_b03,
        "V9_GT4_04": z_v9_gt4_04,
        "V9_GT3_05": z_v9_gt3_05,
    }

    ds_reg = V10SemanticDataGateway()
    ds_reg.bind_backing_view("stock.holographic_lob.day", feat_panels)
    ds_reg.bind_backing_view("stock.pit_fundamental.event", X_cne6[:, :, 5:])
    ds_reg.bind_backing_view("stock.universe.pit_member", valid)
    ds_reg.bind_backing_view("stock.cne6_style.day", X_cne6)
    ds_reg.bind_backing_view("stock.manifold_twins.vec48d", z_path_b_48d)
    ds_reg.bind_backing_view("convbond.market.day", valid)
    ds_reg.bind_backing_view("stock.quarantine_narrative.day", z_quarantine_width)

    sc_edges = (
        np.asarray(sc_src_list, dtype=np.int32),
        np.asarray(sc_dst_list, dtype=np.int32),
        np.asarray(sc_wgt_list, dtype=np.float32),
    )
    trim_win32_working_set()
    ram.sample("v10_panel_bundle_ready")

    bundle = V10PanelBundle(
        days=days,
        syms=syms,
        T=T,
        N=N,
        n_base_4587=n_base_4587,
        star688_count=star688_count,
        is_star688=is_star688,
        is_chinext=is_chinext,
        is_sse=is_sse,
        kkt_params=kkt_params,
        valid=valid,
        ind_mat=ind_mat,
        close_raw=close_raw,
        t_locked=t_locked,
        p_buylock=p_buylock_5184,
        c_e6=c_e6,
        c_qr_e6=c_qr_e6,
        ln_mcap=ln_mcap,
        ln_turn=ln_turn,
        adv20_rmb=adv20_rmb,
        vol20=vol20,
        beta20=beta20,
        past_1d=past_1d,
        spread_bps=spread_bps,
        fric=fric,
        resil=resil,
        maker_sh=maker_sh,
        X_cne6=X_cne6,
        cne6_meta=cne6_meta,
        r1_ex_train=r1_ex_train,
        r1_ex_val=r1_ex_val,
        r1_ex_dev_purged=r1_ex_dev_purged,
        z_v3_d0=z_v3_d0,
        z_v4_d3=z_v4_d3,
        z_v7_sheaf_curl=z_v7_sheaf,
        z_v7_mfg_nash=z_v7_mfg,
        z_v7_sae_composite=z_v7_sae,
        z_v7_grand_composite=z_v7_grand_comp,
        z_v7_exec=z_v7_exec,
        z_v8_b03=z_v8_b03,
        z_v8_grand_rsi=z_v8_grand_rsi,
        z_v9_gt4_04=z_v9_gt4_04,
        z_v9_gt3_05=z_v9_gt3_05,
        z_v9_new_composite=z_v9_new_composite,
        z_v9_fusion_grand=z_v9_fusion_grand,
        prior_alpha_controls_7=prior_alpha_controls_7,
        feat_panels=feat_panels,
        loo_panels=loo_panels,
        g_teachers=g_teachers,
        z_quarantine_width=z_quarantine_width,
        z_path_b_48d=z_path_b_48d,
        s_fail_surprise=s_fail_surprise,
        atlas_chart_id=atlas_chart_id,
        sc_edges=sc_edges,
        alignment_audit=alignment_audit,
        datasource_registry=ds_reg,
    )
    return bundle, oos_vault

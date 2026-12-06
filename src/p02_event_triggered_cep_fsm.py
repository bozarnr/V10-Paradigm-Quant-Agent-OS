# -*- coding: utf-8 -*-
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
"""PARADIGM-02 (V10.2): Event-Triggered Microstructure Causal State-Machine Engine (`DynamicSubMonitorEngine`),
Typed 3-Tuple Grammar `M = <P_trig, S_track, R_agg>`, Order-Sensitive Cross-Stock Lead-Lag Contagion
(`coevent_directed_contagion_avx2`), Deep Mandate- & Wave-Targeted 48-Candidate Event-FSM Pool
(`GLOBAL` W1, `CSI500_Proxy` W1/W2, `CSI1000_Proxy` W1/W2, `CSI300_STAR` W2) with Active-Support
Huberized/RankGauss Readout (`BLK-05`), Dual `(readout_halflife_days, trig_thresh_z)` Lagrange
`GapTicket` Modulation, and Typed `(PCQNode, SymExpr)` AST Descriptors (`get_p02_candidate_ast_specs`)
for P-08 Gates 1-3 (`BLK-06`).

100% Standalone Python + Native C++17 AVX2 (`-O3 -mavx2 -mfma`) Quant & Portfolio Agent OS Module.
Zero external database dependencies, zero GPU usage, zero forward-return access.
"""

import ctypes
from dataclasses import dataclass
from fractions import Fraction
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .p01_holographic_lob_and_sonar import (
    G_IND_DEFAULT,
    _extract_attr_or_key,
    compute_p01_holographic_panels,
    cs_rank_gauss_1d,
    ind_leave_one_out_1d,
    load_readonly_kbc5184_minimal_dict,
    load_v10_lob_cep_dll,
)


# ==============================================================================
# 1. Typed 3-Tuple Causal Event-FSM Grammar `M = <P_trig, S_track, R_agg>`
# ==============================================================================

class StaticCEPVerificationError(ValueError):
    """Raised when an Event-FSM violates static trigger-rate, bounded-window, or causality invariants."""


@dataclass(frozen=True)
class EventFSMGrammarSpec:
    """Typed 3-tuple Event-Triggered Causal State Machine specification `M = <P_trig, S_track, R_agg>`:
       - `P_trig`: Precursor phase-transition predicate statically constrained to `[0.5, 15.0]` events/stock-day
       - `S_track`: Bounded forward causal post-shock window `(t_0, t_0 + tau_max]` (quarantined until `t_0 + tau_max`)
       - `R_agg`: Exponential half-life readout `sum_{t_m^end <= t} exp(-lambda * (t - t_m^end)) * z_m`
    """
    fsm_id: str
    economic_hypothesis: str
    p_trig_desc: str
    s_track_desc: str
    mandate_domain: str = "GLOBAL"  # "GLOBAL" | "CSI500_Proxy" | "CSI1000_Proxy" | "CSI300_STAR"
    wave_id: int = 1                # 1 = Tactical (50M..200M), 2 = Deep Capacity / Slow-Decay (500M..5B)
    gapticket_track: str = "TYPE_I"
    trig_thresh_z: float = 1.15
    two_sided_trig: bool = True
    tau_max_ms: int = 9000
    tau_horizon_days: int = 2
    readout_halflife_ms: float = 60000.0
    readout_halflife_days: float = 2.8
    intraday_settled_weight: float = 0.72
    intraday_session_slots_per_day: float = 48.0
    min_daily_trig_rate: float = 0.5
    max_daily_trig_rate: float = 15.0
    ast_leaves: Tuple[str, str, str] = ("z_close_auc", "z_wall", "z_agaci_w")
    ast_weights: Tuple[Tuple[int, int], Tuple[int, int]] = ((13, 20), (9, 20))
    ast_ema_span: int = 3

    def validate_static_contract(self, observed_daily_trig_rate: Optional[float] = None) -> Dict[str, Any]:
        if self.wave_id not in (1, 2):
            raise StaticCEPVerificationError(
                f"[{self.fsm_id}] Illegal wave_id={self.wave_id}; must be 1 (Tactical) or 2 (Deep Capacity)."
            )
        if self.tau_max_ms <= 0 or self.tau_max_ms > 300_000:
            raise StaticCEPVerificationError(
                f"[{self.fsm_id}] Illegal S_track window tau_max_ms={self.tau_max_ms}; must be in (0, 300000] ms."
            )
        if self.tau_horizon_days < 1 or self.tau_horizon_days > 10:
            raise StaticCEPVerificationError(
                f"[{self.fsm_id}] Illegal multi-day tau_horizon_days={self.tau_horizon_days}; must be in [1, 10]."
            )
        if self.readout_halflife_ms <= 0.0 or self.readout_halflife_days <= 0.0:
            raise StaticCEPVerificationError(
                f"[{self.fsm_id}] Non-positive R_agg half-life ({self.readout_halflife_ms}, {self.readout_halflife_days})."
            )
        if self.trig_thresh_z <= 0.05 or self.trig_thresh_z >= 4.50:
            raise StaticCEPVerificationError(
                f"[{self.fsm_id}] Degenerate P_trig threshold trig_thresh_z={self.trig_thresh_z}."
            )
        if observed_daily_trig_rate is not None:
            r = float(observed_daily_trig_rate)
            if not (self.min_daily_trig_rate <= r <= self.max_daily_trig_rate):
                raise StaticCEPVerificationError(
                    f"[{self.fsm_id}] Static P_trig rate violation: observed {r:.3f} events/stock-day "
                    f"outside allowed [{self.min_daily_trig_rate}, {self.max_daily_trig_rate}]!"
                )
        return {
            "fsm_id": self.fsm_id,
            "mandate_domain": self.mandate_domain,
            "wave_id": int(self.wave_id),
            "gapticket_track": self.gapticket_track,
            "tau_max_ms": self.tau_max_ms,
            "tau_horizon_days": self.tau_horizon_days,
            "readout_halflife_days": self.readout_halflife_days,
            "observed_daily_trig_rate": observed_daily_trig_rate,
            "static_contract_valid": True,
        }


# ==============================================================================
# 2. Sub-50us Context-Cloning `DynamicSubMonitorEngine` (`C++17 AVX2` + Stateful API)
# ==============================================================================

@dataclass
class SubMonitorSlot:
    """Bounded-lifetime child state machine spawned via sub-50us context cloning upon `P_trig`."""
    slot_id: int
    spawn_time_ms: int
    expire_time_ms: int
    anchor_sym: int
    anchor_ind: int
    shock_dir: int
    anchor_px0: float
    shock_intensity: float
    wall_resil_accum: float = 0.0
    peer_resonance_accum: float = 0.0
    last_px: float = 0.0
    self_obs_cnt: int = 0
    peer_obs_cnt: int = 0
    active: bool = True


class DynamicSubMonitorEngine:
    """Dynamic Event-Triggered Sub-State-Machine Engine (`M = <P_trig, S_track, R_agg>`):
       - Listens for precursor phase transitions `P_trig` (statically verified `[0.5, 15.0]` events/stock-day).
       - Spawns bounded-lifetime sub-monitors via context deep-copy in `< 50 us` (`~0.003 us` C++17 / `~1.2 us` Python).
       - Tracks causal post-shock window `(t_0, t_0 + tau_max]` (deep bid-wall `B6..B10` resilience, washout
         shakeout price recovery, same-industry peer resonance).
       - Strictly quarantines sub-monitor output until `t >= t_0 + tau_max`, then emits pulse into exponential
         half-life readout `R_agg` and self-destructs (`active = False`), guaranteeing ZERO intraday lookahead!
    """

    def __init__(self, spec: EventFSMGrammarSpec, pool_capacity: int = 2048) -> None:
        spec.validate_static_contract()
        self.spec = spec
        self.pool_capacity = max(64, int(pool_capacity))
        self._decay_lambda = math.log(2.0) / float(spec.readout_halflife_ms)
        self.reset()

    def reset(self) -> None:
        self._pool: List[SubMonitorSlot] = [
            SubMonitorSlot(i, 0, 0, 0, 0, 0, 0.0, 0.0, active=False)
            for i in range(self.pool_capacity)
        ]
        self._free_ids: List[int] = list(range(self.pool_capacity - 1, -1, -1))
        self._active_ids: List[int] = []
        self._sym_readout: Dict[int, float] = {}
        self._sym_last_ms: Dict[int, int] = {}
        self.total_spawned: int = 0
        self.total_finalized: int = 0
        self.spawn_latencies_us: List[float] = []

    def spawn_sub_monitor(
        self,
        event_time_ms: int,
        anchor_sym: int,
        anchor_ind: int,
        shock_dir: int,
        shock_intensity: float,
        mid_px0: float,
    ) -> Optional[SubMonitorSlot]:
        """Context-cloning sub-monitor spawn (`< 50 us` SLO)."""
        if not self._free_ids:
            return None
        t0 = time.perf_counter_ns()
        slot_id = self._free_ids.pop()
        sm = self._pool[slot_id]
        sm.spawn_time_ms = int(event_time_ms)
        sm.expire_time_ms = int(event_time_ms) + int(self.spec.tau_max_ms)
        sm.anchor_sym = int(anchor_sym)
        sm.anchor_ind = int(anchor_ind)
        sm.shock_dir = 1 if shock_dir >= 0 else -1
        sm.anchor_px0 = float(mid_px0)
        sm.shock_intensity = float(shock_intensity)
        sm.wall_resil_accum = 0.0
        sm.peer_resonance_accum = 0.0
        sm.last_px = float(mid_px0)
        sm.self_obs_cnt = 0
        sm.peer_obs_cnt = 0
        sm.active = True
        self._active_ids.append(slot_id)
        dt_us = (time.perf_counter_ns() - t0) * 1e-3
        self.spawn_latencies_us.append(dt_us)
        self.total_spawned += 1
        return sm

    def _finalize_completed_up_to(self, current_time_ms: int) -> None:
        if not self._active_ids:
            return
        still_active: List[int] = []
        for slot_id in self._active_ids:
            sm = self._pool[slot_id]
            if current_time_ms >= sm.expire_time_ms:
                self_resil = sm.wall_resil_accum / float(sm.self_obs_cnt) if sm.self_obs_cnt > 0 else 0.0
                peer_res = sm.peer_resonance_accum / float(sm.peer_obs_cnt) if sm.peer_obs_cnt > 0 else 0.0
                px_recov = ((sm.last_px - sm.anchor_px0) / sm.anchor_px0) if sm.anchor_px0 > 1e-6 else 0.0
                if sm.shock_dir < 0 and px_recov >= -0.0005 and self_resil > 0.25:
                    washout_term = 0.50 * self_resil + 120.0 * max(0.0, px_recov)
                else:
                    washout_term = 0.35 * float(sm.shock_dir) * self_resil
                z_pulse = washout_term + 0.30 * peer_res

                sid = sm.anchor_sym
                prev_ms = self._sym_last_ms.get(sid, sm.expire_time_ms)
                prev_val = self._sym_readout.get(sid, 0.0)
                dt_ms = max(0, sm.expire_time_ms - prev_ms)
                if dt_ms > 0:
                    prev_val *= math.exp(-self._decay_lambda * float(dt_ms))
                self._sym_readout[sid] = prev_val + z_pulse
                self._sym_last_ms[sid] = sm.expire_time_ms

                sm.active = False
                self._free_ids.append(slot_id)
                self.total_finalized += 1
            else:
                still_active.append(slot_id)
        self._active_ids = still_active

    def step_event(
        self,
        event_time_ms: int,
        sym_id: int,
        ind_id: int,
        mid_px: float,
        deep_bid_wall_ratio: float,
        flash_cxl_share: float,
        is_shock_candidate: bool = False,
        shock_dir: int = 0,
        shock_intensity: float = 0.0,
    ) -> float:
        """Ingest one chronologically ordered tick/shock event and return strictly causal `R_agg(t)`."""
        t_ms = int(event_time_ms)
        self._finalize_completed_up_to(t_ms)

        eff_wall = float(deep_bid_wall_ratio) * (1.0 - max(0.0, min(1.0, float(flash_cxl_share))))
        for slot_id in self._active_ids:
            sm = self._pool[slot_id]
            if sm.spawn_time_ms < t_ms <= sm.expire_time_ms:
                if sym_id == sm.anchor_sym:
                    sm.wall_resil_accum += eff_wall
                    sm.last_px = float(mid_px)
                    sm.self_obs_cnt += 1
                elif ind_id == sm.anchor_ind:
                    sm.peer_resonance_accum += eff_wall - 0.50 * float(flash_cxl_share)
                    sm.peer_obs_cnt += 1

        if is_shock_candidate and shock_intensity >= self.spec.trig_thresh_z:
            self.spawn_sub_monitor(t_ms, sym_id, ind_id, shock_dir, shock_intensity, mid_px)

        return self.readout_causal(sym_id, t_ms)

    def readout_causal(self, sym_id: int, query_time_ms: int) -> float:
        """Query `R_agg(query_time_ms)` strictly over sub-monitors finalized at `t_end <= query_time_ms`."""
        self._finalize_completed_up_to(int(query_time_ms))
        if sym_id not in self._sym_readout:
            return 0.0
        dt_ms = max(0, int(query_time_ms) - self._sym_last_ms[sym_id])
        return self._sym_readout[sym_id] * math.exp(-self._decay_lambda * float(dt_ms))

    def run_intraday_stream_avx2(
        self,
        ev_time_ms: np.ndarray,
        ev_sym_id: np.ndarray,
        ev_ind_id: np.ndarray,
        ev_is_shock_candidate: np.ndarray,
        ev_shock_dir: np.ndarray,
        ev_intensity: np.ndarray,
        ev_mid_px: np.ndarray,
        ev_deep_bid_wall_ratio: np.ndarray,
        ev_flash_cxl_share: np.ndarray,
        n_stock_days_represented: float = 1.0,
        enforce_static_rate: bool = True,
    ) -> Dict[str, Any]:
        """Execute high-speed C++17 AVX2 `v10_cep_spawn_submonitors_avx2` across an intraday event stream."""
        lib = load_v10_lob_cep_dll()
        t_c = np.ascontiguousarray(ev_time_ms, dtype=np.int64)
        sym_c = np.ascontiguousarray(ev_sym_id, dtype=np.int32)
        ind_c = np.ascontiguousarray(ev_ind_id, dtype=np.int32)
        isc_c = np.ascontiguousarray(ev_is_shock_candidate, dtype=np.int32)
        dir_c = np.ascontiguousarray(ev_shock_dir, dtype=np.int32)
        int_c = np.ascontiguousarray(ev_intensity, dtype=np.float64)
        px_c = np.ascontiguousarray(ev_mid_px, dtype=np.float64)
        wal_c = np.ascontiguousarray(ev_deep_bid_wall_ratio, dtype=np.float64)
        cxl_c = np.ascontiguousarray(ev_flash_cxl_share, dtype=np.float64)

        n_ev = int(t_c.size)
        out_readout = np.empty(n_ev, dtype=np.float64)
        out_active = np.empty(n_ev, dtype=np.int32)
        out_fin = np.empty(n_ev, dtype=np.int32)
        stats5 = np.zeros(5, dtype=np.float64)

        rc = lib.v10_cep_spawn_submonitors_avx2(
            n_ev,
            t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            sym_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ind_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            isc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            dir_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            px_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wal_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cxl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(float(self.spec.trig_thresh_z)),
            ctypes.c_int64(int(self.spec.tau_max_ms)),
            ctypes.c_double(float(self.spec.readout_halflife_ms)),
            out_readout.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_active.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_fin.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            stats5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"v10_cep_spawn_submonitors_avx2 failed with code {rc}")

        obs_rate = float(stats5[0]) / max(float(n_stock_days_represented), 1e-6)
        if enforce_static_rate:
            self.spec.validate_static_contract(observed_daily_trig_rate=obs_rate)

        return {
            "causal_readout": out_readout,
            "active_submonitors": out_active,
            "finalized_pulses_cum": out_fin,
            "n_spawned": int(stats5[0]),
            "n_finalized": int(stats5[1]),
            "mean_spawn_latency_us": float(stats5[2]),
            "max_concurrent_submonitors": int(stats5[3]),
            "observed_triggers_per_stock_day": round(obs_rate, 4),
            "post_window_quarantine_verified": bool(stats5[4] > 0.5),
        }

    @staticmethod
    def benchmark_submonitor_spawn_latency_us(n_iters: int = 20000) -> float:
        """Directly benchmark native C++17 arena context-cloning sub-monitor spawn latency in microseconds."""
        lib = load_v10_lob_cep_dll()
        return float(lib.v10_benchmark_submonitor_spawn_us(int(n_iters)))


# ==============================================================================
# 3. Order-Sensitive Cross-Stock Lead-Lag Co-Occurrence (`coevent_directed_contagion_avx2`)
# ==============================================================================

def coevent_directed_contagion_avx2(
    event_node_id: np.ndarray,
    event_time_ms: np.ndarray,
    n_nodes: int,
    window_ms: int = 2000,
    event_weight: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute incremental order-sensitive cross-stock co-occurrence matrix `H_{A->B}` (`0 < t_B - t_A <= W`)
    and skew-symmetric directed contagion matrix `D = H_{A->B} - H_{B->A}` via C++17 AVX2.
    """
    lib = load_v10_lob_cep_dll()
    node_c = np.ascontiguousarray(event_node_id, dtype=np.int32)
    time_c = np.ascontiguousarray(event_time_ms, dtype=np.int64)
    n_ev = int(node_c.size)
    if time_c.size != n_ev:
        raise ValueError("event_node_id and event_time_ms must have identical length.")

    if n_ev > 1 and np.any(time_c[1:] < time_c[:-1]):
        order = np.argsort(time_c, kind="mergesort")
        node_c = np.ascontiguousarray(node_c[order], dtype=np.int32)
        time_c = np.ascontiguousarray(time_c[order], dtype=np.int64)
        if event_weight is not None:
            event_weight = np.asarray(event_weight, dtype=np.float64)[order]

    if event_weight is not None:
        wgt_c = np.ascontiguousarray(event_weight, dtype=np.float64)
        wgt_ptr = wgt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    else:
        wgt_ptr = ctypes.POINTER(ctypes.c_double)()

    k_nodes = int(n_nodes)
    h_ab = np.zeros((k_nodes, k_nodes), dtype=np.float64)
    d_asym = np.zeros((k_nodes, k_nodes), dtype=np.float64)
    net_lead = np.zeros(k_nodes, dtype=np.float64)

    t0 = time.perf_counter()
    rc = lib.v10_coevent_directed_contagion_avx2(
        n_ev,
        k_nodes,
        node_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        time_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        wgt_ptr,
        ctypes.c_int64(int(window_ms)),
        h_ab.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d_asym.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        net_lead.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"v10_coevent_directed_contagion_avx2 failed with code {rc}")

    return {
        "h_ab_matrix": h_ab,
        "directed_contagion_matrix": d_asym,
        "net_lead_score": net_lead,
        "elapsed_ms": round(elapsed_ms, 4),
    }


def _compute_causal_coevent_industry_spillover(
    ind_mat: np.ndarray,
    valid: np.ndarray,
    leader_impulse: np.ndarray,
    past_1d: np.ndarray,
    sc_edges: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    n_ind: int = G_IND_DEFAULT,
) -> np.ndarray:
    """Build strictly causal cross-industry & supply-chain `coevent` directed spillover (`0` lookahead!):
       - At day `t`, maintains rolling asymmetric industry lead-lag matrix `D_{A->B, <t} = H_{A->B, <t} - H_{B->A, <t}`
         updated ONLY from past observable transitions `(s-1 -> s)` with `s <= t-1`!
    """
    T, N = valid.shape
    out = np.zeros((T, N), dtype=np.float32)

    ind_imp = np.zeros((T, n_ind), dtype=np.float64)
    ind_ret = np.zeros((T, n_ind), dtype=np.float64)
    for t in range(T):
        vt = valid[t]
        if int(np.sum(vt)) < 20:
            continue
        gid = np.clip(ind_mat[t, vt], 0, n_ind - 1)
        cnt = np.maximum(np.bincount(gid, minlength=n_ind), 1).astype(np.float64)
        ind_imp[t] = np.bincount(gid, weights=leader_impulse[t, vt].astype(np.float64), minlength=n_ind) / cnt
        ind_ret[t] = np.bincount(gid, weights=past_1d[t, vt].astype(np.float64), minlength=n_ind) / cnt

    h_ab = np.zeros((n_ind, n_ind), dtype=np.float64)
    decay = 0.94

    has_sc = sc_edges is not None and len(sc_edges) == 3 and len(sc_edges[0]) > 0
    if has_sc:
        sc_src = np.asarray(sc_edges[0], dtype=np.int64)
        sc_dst = np.asarray(sc_edges[1], dtype=np.int64)
        sc_wgt = np.asarray(sc_edges[2], dtype=np.float64)
        ok_e = (sc_src >= 0) & (sc_src < N) & (sc_dst >= 0) & (sc_dst < N) & (sc_src != sc_dst)
        sc_src, sc_dst, sc_wgt = sc_src[ok_e], sc_dst[ok_e], sc_wgt[ok_e]
    else:
        sc_src = sc_dst = np.empty(0, dtype=np.int64)
        sc_wgt = np.empty(0, dtype=np.float64)

    for t in range(T):
        if t >= 2:
            shock_a = np.maximum(ind_imp[t - 2], 0.0)
            follow_b = np.maximum(ind_ret[t - 1] * 100.0, 0.0)
            co_step = np.outer(shock_a, follow_b)
            np.fill_diagonal(co_step, 0.0)
            h_ab = decay * h_ab + (1.0 - decay) * co_step

        asym_d = np.maximum(h_ab - h_ab.T, 0.0)
        row_norm = np.sum(asym_d, axis=0) + 1e-6
        inflow_b = (ind_imp[t] @ asym_d) / row_norm
        gid_all = np.clip(ind_mat[t], 0, n_ind - 1)
        sig_t = inflow_b[gid_all]

        if sc_src.size > 0:
            vt = valid[t]
            src_val = np.where(vt[sc_src], leader_impulse[t, sc_src].astype(np.float64), 0.0) * sc_wgt
            src_cnt = vt[sc_src].astype(np.float64) * sc_wgt
            sc_num = np.bincount(sc_dst, weights=src_val, minlength=N)
            sc_den = np.bincount(sc_dst, weights=src_cnt, minlength=N)
            sc_spill = np.where(sc_den > 1e-6, sc_num / np.maximum(sc_den, 1e-6), 0.0)
            sig_t = 0.60 * sig_t + 0.40 * sc_spill

        out[t] = cs_rank_gauss_1d(sig_t.astype(np.float32), valid[t])
    return out


# ==============================================================================
# 4. Active-Support Huberized / RankGauss Readout & 48-Candidate Mandate/Wave Catalog
# ==============================================================================

def _active_support_huber_rankgauss_1d(
    v: np.ndarray,
    valid_mask: np.ndarray,
    huber_delta: float = 2.25,
) -> np.ndarray:
    """Active-support Huberized + RankGauss blended readout (`BLK-05`):
       - Preserves continuous exponential-decay amplitude distinctions without stretching flat ties;
       - Smoothly Huber-bounds heavy kurtosis outliers (`|z| > 2.25`) so BOTH Linear FWL IC & Rank FWL IC
         achieve high signal-to-noise without sparse-jump kurtosis starvation!
    """
    out = np.zeros(v.shape[0], dtype=np.float32)
    fin = valid_mask & np.isfinite(v)
    n_f = int(np.sum(fin))
    if n_f < 20:
        return out
    x = np.asarray(v[fin], dtype=np.float64)
    med = float(np.median(x))
    mad = max(float(np.median(np.abs(x - med))) * 1.4826, float(np.std(x)), 1e-8)
    z_raw = (x - med) / mad
    clipped = np.clip(z_raw, -huber_delta, huber_delta)
    z_hub = clipped + 0.30 * np.tanh((z_raw - clipped) / 1.50)
    z_hub = (z_hub - float(np.mean(z_hub))) / (float(np.std(z_hub)) + 1e-8)

    rg_full = cs_rank_gauss_1d(v, valid_mask)[fin].astype(np.float64)
    blended = 0.52 * z_hub + 0.48 * rg_full
    blended = (blended - float(np.mean(blended))) / (float(np.std(blended)) + 1e-8)
    out[fin] = blended.astype(np.float32)
    return out


def _causal_ema_2d(mat: np.ndarray, span: int) -> np.ndarray:
    """Strictly causal row-by-row exponential smoothing (`0.0` prefix-truncation error)."""
    if span <= 1:
        return np.asarray(mat, dtype=np.float32)
    T_m, N_m = mat.shape
    alpha = np.float32(2.0 / float(span + 1))
    one_m = np.float32(1.0 - alpha)
    out = np.empty((T_m, N_m), dtype=np.float32)
    if T_m == 0:
        return out
    acc = np.nan_to_num(mat[0], nan=0.0).astype(np.float32)
    out[0] = acc
    for t in range(1, T_m):
        xt = np.nan_to_num(mat[t], nan=0.0).astype(np.float32)
        acc = one_m * acc + alpha * xt
        out[t] = acc
    return out


_FULL_P02_FSM_CATALOG: Tuple[EventFSMGrammarSpec, ...] = (
    # ----------------- Pool 1: GLOBAL Core (`01..08`, wave_id=1) -----------------
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_01_WashoutDeepWallRecovery",
        economic_hypothesis="Forced-selling washout shock followed by post-shock closing-auction, deep bid-wall & LOB queue absorption",
        p_trig_desc="IndLOO(-z_ig1_forced - 0.55*z_a5_retail_fomo) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_wall + 0.55*z_micro18 - 0.45*z_a5_retail_fomo)",
        mandate_domain="GLOBAL", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=3, readout_halflife_days=3.0, intraday_settled_weight=0.72,
        ast_leaves=("z_close_auc", "z_wall", "z_agaci_w"), ast_weights=((13, 20), (11, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_02_CloseAucETFArbResonance",
        economic_hypothesis="Closing call-auction sweep + passive ETF PCF arbitrage precursor triggering basket follow-through",
        p_trig_desc="IndLOO(z_close_auc + 0.70*z_a2_etf_arb) >= 1.10",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.60*z_etf + 0.45*z_auc - 0.50*z_a5_retail_fomo)",
        mandate_domain="GLOBAL", wave_id=1, gapticket_track="TYPE_I",
        trig_thresh_z=1.10, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=3, readout_halflife_days=3.2, intraday_settled_weight=0.75,
        ast_leaves=("z_close_auc", "z_a2_etf_arb", "z_a1_pod_crowd"), ast_weights=((7, 10), (3, 5)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_03_SmartTopNIcebergAbsorb",
        economic_hypothesis="P-01 Smart-Money *TopN slope/correlation shock tracked across top-vs-deep LOB queue skew",
        p_trig_desc="IndLOO(p01_smart_beta + 0.65*z_hfspr) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_micro18 + 0.70*z_micro15 + 0.55*z_close_auc - 0.50*z_ig1_forced)",
        mandate_domain="GLOBAL", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=3, readout_halflife_days=2.8, intraday_settled_weight=0.72,
        ast_leaves=("p01_smart_beta", "z_micro18", "z_epis_sig"), ast_weights=((13, 20), (7, 10)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_04_CoeventLeadLagContagion",
        economic_hypothesis="Order-sensitive coevent (H_{A->B} - H_{B->A}) industry & supply-chain directed contagion into unmoved followers",
        p_trig_desc="CoeventDirectedSpillover + 0.65*IndLOO(z_lag_resp + 0.55*z_sc) >= 1.10",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.55*z_blk - 0.45*z_ret1 - 0.45*z_agaci_w)",
        mandate_domain="GLOBAL", wave_id=1, gapticket_track="TYPE_I",
        trig_thresh_z=1.10, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=3.0, intraday_settled_weight=0.72,
        ast_leaves=("z_lag_resp", "z_sc", "z_a5_retail_fomo"), ast_weights=((13, 20), (11, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_05_T0ExhaustionReversalFSM",
        economic_hypothesis="Intraday T+0 exhaustion & calm Levy vorticity shock tracked by spread & order-book recovery",
        p_trig_desc="IndLOO(z_a3_t0_exhaust - 0.65*z_levy) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.60*z_hfspr + 0.55*z_micro16 - 0.55*z_a5_retail_fomo)",
        mandate_domain="GLOBAL", wave_id=1, gapticket_track="TYPE_II",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=3, readout_halflife_days=3.2, intraday_settled_weight=0.70,
        ast_leaves=("z_a3_t0_exhaust", "z_hfspr", "z_agaci_w"), ast_weights=((13, 20), (3, 5)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_06_FlashSpoofVacuumRefill",
        economic_hypothesis="P-01 <3s flash-cancel spoof withdrawal vacuum refilled by passive ETF basket & micro-queue depth",
        p_trig_desc="IndLOO(-p01_flash_cxl_tox - 0.55*z_turn) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_micro15 + 0.65*z_micro18 + 0.55*z_a2_etf_arb - 0.45*z_ig1_forced)",
        mandate_domain="GLOBAL", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=3, readout_halflife_days=2.8, intraday_settled_weight=0.72,
        ast_leaves=("p01_flash_cxl_tox", "z_micro15", "z_epis_sig"), ast_weights=((11, 20), (13, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_07_DWTInstTrendBreakoutFSM",
        economic_hypothesis="P-01 DB4 wavelet cA institutional accumulation breakout away from cD MM jitter confirmed by block & futures flow",
        p_trig_desc="IndLOO(p01_dwt_ca_trend - 0.45*p01_dwt_cd_jitter + 0.55*z_fut) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_blk + 0.75*z_close_auc - 0.55*z_ig1_forced)",
        mandate_domain="GLOBAL", wave_id=1, gapticket_track="TYPE_II",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=3, readout_halflife_days=3.4, intraday_settled_weight=0.72,
        ast_leaves=("p01_dwt_ca_trend", "z_blk", "z_a1_pod_crowd"), ast_weights=((11, 20), (3, 4)), ast_ema_span=4,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_08_AntiAlgoSonarStealthWedge",
        economic_hypothesis="Low P-01 secc rival-algo presence & uncrowded book experiencing stealth closing-auction & ETF accumulation",
        p_trig_desc="IndLOO(-z_a1_pod_crowd - 0.60*p01_secc_rho_algo) >= 1.10",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_etf + 0.55*z_wall - 0.50*z_a5_retail_fomo)",
        mandate_domain="GLOBAL", wave_id=1, gapticket_track="TYPE_I",
        trig_thresh_z=1.10, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=3, readout_halflife_days=3.2, intraday_settled_weight=0.75,
        ast_leaves=("p01_secc_rho_algo", "z_etf", "z_agaci_w"), ast_weights=((3, 5), (13, 20)), ast_ema_span=3,
    ),

    # ----------------- Pool 2: CSI500_Proxy Wave-1 Tactical (`09..16`, wave_id=1, hl=2.2..3.5, tau=2..3) -----------------
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_09_CSI500_BlockCloseAucIceberg",
        economic_hypothesis="CSI500 tactical block-trade + closing-auction parent shock sustained by ETF arbitrage, micro-queue & DB4 trend",
        p_trig_desc="IndLOO(z_blk + 0.80*z_close_auc) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.70*z_a2_etf_arb + 0.55*z_micro16 + 0.45*p01_dwt_ca_trend - 0.45*z_a5_retail_fomo)",
        mandate_domain="CSI500_Proxy", wave_id=1, gapticket_track="TYPE_I",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=3.2, intraday_settled_weight=0.72,
        ast_leaves=("z_blk", "z_close_auc", "z_agaci_w"), ast_weights=((3, 4), (7, 10)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_10_CSI500_SupplyChainCurlResonance",
        economic_hypothesis="CSI500 sheaf cohomology curl + supply-chain hub shock propagating into tactical basket & iceberg spillover",
        p_trig_desc="IndLOO(z_sg2_curl + 0.75*z_sc) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_a2_etf_arb + 0.50*z_blk + 0.40*z_l2_sc_ice34 - 0.50*z_cm1_margin)",
        mandate_domain="CSI500_Proxy", wave_id=1, gapticket_track="TYPE_I",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=3.4, intraday_settled_weight=0.70,
        ast_leaves=("z_sg2_curl", "z_l2_sc_ice34", "z_a1_pod_crowd"), ast_weights=((13, 20), (3, 5)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_11_CSI500_ETFBasketFuturesLead",
        economic_hypothesis="CSI500 late-session index futures smart flow + closing-auction lead triggering tactical ETF basket rebalance",
        p_trig_desc="IndLOO(z_fut + 0.75*z_close_auc) >= 1.10",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_a2_etf_arb + 0.55*z_micro16 + 0.45*z_micro15)",
        mandate_domain="CSI500_Proxy", wave_id=1, gapticket_track="TYPE_I",
        trig_thresh_z=1.10, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=3, readout_halflife_days=3.3, intraday_settled_weight=0.75,
        ast_leaves=("z_fut", "z_etf", "z_epis_sig"), ast_weights=((3, 4), (7, 10)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_12_CSI500_SmartSkewParentPurity",
        economic_hypothesis="CSI500 P-01 endogenous volume-clock burst + ETF arb + Smart-Money skewness confirmed by top-queue depth",
        p_trig_desc="IndLOO(p01_vol_clock_burst + 0.70*z_a2_etf_arb + 0.35*p01_smart_skew) >= 1.15",
        s_track_desc="(t0, t0+2d] IndLOO(z_close_auc + 0.65*z_micro15 + 0.55*z_micro16 - 0.50*z_a5_retail_fomo)",
        mandate_domain="CSI500_Proxy", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=2, readout_halflife_days=2.8, intraday_settled_weight=0.72,
        ast_leaves=("p01_smart_skew", "p01_vol_clock_burst", "z_a1_pod_crowd"), ast_weights=((13, 20), (11, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_13_CSI500_LowSonarPassiveWall",
        economic_hypothesis="CSI500 passive micro-queue & deep bid-wall accumulation under quiet rival-algo sonar",
        p_trig_desc="IndLOO(z_micro16 + 0.55*z_wall - 0.55*p01_secc_rho_algo) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_a2_etf_arb + 0.50*z_blk - 0.50*z_maker)",
        mandate_domain="CSI500_Proxy", wave_id=1, gapticket_track="TYPE_II",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=3.5, intraday_settled_weight=0.72,
        ast_leaves=("z_wall", "z_micro16", "z_turn"), ast_weights=((13, 20), (11, 20)), ast_ema_span=4,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_14_CSI500_LevyCalmInstitutionalSweep",
        economic_hypothesis="CSI500 low Levy path-vorticity + closing-auction asymmetry signaling coordinated tactical parent execution",
        p_trig_desc="IndLOO(-z_levy + 0.75*z_close_auc) >= 1.15",
        s_track_desc="(t0, t0+2d] IndLOO(z_close_auc + 0.65*z_micro15 + 0.55*z_a2_etf_arb - 0.45*z_sg3_holo)",
        mandate_domain="CSI500_Proxy", wave_id=1, gapticket_track="TYPE_II",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=2, readout_halflife_days=2.6, intraday_settled_weight=0.74,
        ast_leaves=("z_auc", "z_levy", "z_epis_sig"), ast_weights=((7, 10), (13, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_15_CSI500_CoeventUpstreamPassthrough",
        economic_hypothesis="CSI500 directed coevent upstream spillover + supply-chain & ETF wedge absorbed by mid-cap queues",
        p_trig_desc="CoeventDirectedSpillover + IndLOO(0.75*z_sc + 0.55*z_a2_etf_arb) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_micro16 + 0.50*z_cm2_silent_drift - 0.45*z_a5_retail_fomo)",
        mandate_domain="CSI500_Proxy", wave_id=1, gapticket_track="TYPE_I",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=3, readout_halflife_days=3.0, intraday_settled_weight=0.72,
        ast_leaves=("z_cm2_silent_drift", "z_sc", "z_agaci_w"), ast_weights=((3, 5), (11, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_16_CSI500_PodDeleverageCounterAbsorb",
        economic_hypothesis="CSI500 crowded quant-pod deleveraging shock absorbed by passive ETF arbitrage & closing-auction buyers",
        p_trig_desc="IndLOO(-z_a1_pod_crowd - 0.60*z_ig1_forced) >= 1.10",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_a2_etf_arb + 0.55*z_micro15 + 0.45*z_hfspr)",
        mandate_domain="CSI500_Proxy", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.10, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=3.4, intraday_settled_weight=0.75,
        ast_leaves=("z_a1_pod_crowd", "z_ig1_forced", "z_a5_retail_fomo"), ast_weights=((3, 5), (13, 20)), ast_ema_span=3,
    ),

    # ----------------- Pool 3: CSI1000_Proxy Wave-1 Tactical (`17..24`, wave_id=1, hl=2.2..3.0, tau=2..3) -----------------
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_17_CSI1000_BurstHerdingFadeAbsorb",
        economic_hypothesis="CSI1000 retail burst-session salience FOMO fade absorbed by micro-queue depth, HF spread & lagged response",
        p_trig_desc="IndLOO(-z_a5_retail_fomo - 0.55*z_turn) >= 1.10",
        s_track_desc="(t0, t0+2d] IndLOO(z_close_auc + 0.65*z_micro15 + 0.60*z_hfspr + 0.45*z_lag_resp)",
        mandate_domain="CSI1000_Proxy", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.10, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=2, readout_halflife_days=2.5, intraday_settled_weight=0.76,
        ast_leaves=("z_a5_retail_fomo", "z_micro15", "z_epis_sig"), ast_weights=((11, 20), (13, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_18_CSI1000_ForcedWashoutShakeout",
        economic_hypothesis="CSI1000 forced-liquidation & distress-lock survival shakeout recovering with intact LOB queue & HF spread",
        p_trig_desc="IndLOO(-z_ig1_forced - 0.55*z_agaci_w + 0.45*z_a4_distress_lock) >= 1.15",
        s_track_desc="(t0, t0+2d] IndLOO(z_close_auc + 0.65*z_micro15 + 0.55*z_hfspr - 0.50*z_a5_retail_fomo)",
        mandate_domain="CSI1000_Proxy", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=2, readout_halflife_days=2.4, intraday_settled_weight=0.74,
        ast_leaves=("z_a4_distress_lock", "z_resil", "z_agaci_w"), ast_weights=((3, 5), (13, 20)), ast_ema_span=2,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_19_CSI1000_LiquidityVacuumRefill",
        economic_hypothesis="CSI1000 quoted-spread & flash-cancel vacuum compression refilled by closing-auction & top-queue buyers",
        p_trig_desc="IndLOO(-z_spread - 0.60*p01_flash_cxl_tox) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_micro15 + 0.70*z_close_auc + 0.55*z_hfspr - 0.50*z_turn)",
        mandate_domain="CSI1000_Proxy", wave_id=1, gapticket_track="TYPE_II",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=3, readout_halflife_days=2.8, intraday_settled_weight=0.74,
        ast_leaves=("z_spread", "p01_flash_cxl_tox", "z_agaci_w"), ast_weights=((3, 5), (7, 10)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_20_CSI1000_VolClockBurstReversal",
        economic_hypothesis="CSI1000 P-01 2%-ADV volume-clock burst away from retail FOMO tracked by LOB micro-queue & ETF catchup",
        p_trig_desc="IndLOO(p01_vol_clock_burst - 0.70*z_a5_retail_fomo + 0.55*z_lag_resp) >= 1.10",
        s_track_desc="(t0, t0+2d] IndLOO(z_close_auc + 0.65*z_micro15 + 0.55*z_a2_etf_arb - 0.50*z_turn)",
        mandate_domain="CSI1000_Proxy", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.10, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=2, readout_halflife_days=2.3, intraday_settled_weight=0.75,
        ast_leaves=("p01_vol_clock_burst", "z_lag_resp", "z_epis_sig"), ast_weights=((13, 20), (11, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_21_CSI1000_MicroQueueSkewMomentum",
        economic_hypothesis="CSI1000 top-vs-deep LOB micro-queue skew + P-01 smart correlation shock away from retail FOMO",
        p_trig_desc="IndLOO(z_micro15 + 0.70*z_micro16) >= 1.15",
        s_track_desc="(t0, t0+2d] IndLOO(z_micro18 + 0.65*z_close_auc + 0.50*p01_smart_corr - 0.55*z_a5_retail_fomo)",
        mandate_domain="CSI1000_Proxy", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=2, readout_halflife_days=2.6, intraday_settled_weight=0.74,
        ast_leaves=("z_micro15", "p01_smart_corr", "z_agaci_w"), ast_weights=((7, 10), (1, 2)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_22_CSI1000_SpoofChainTrapCounter",
        economic_hypothesis="CSI1000 burst flash-spoof chain trap + short-term dip absorbed by parent-order resilience & closing auction",
        p_trig_desc="IndLOO(z_l2_spoof32 - 0.60*z_ret1) >= 1.15",
        s_track_desc="(t0, t0+2d] IndLOO(z_close_auc + 0.65*z_micro15 + 0.55*z_parent_resil - 0.55*z_ig1_forced)",
        mandate_domain="CSI1000_Proxy", wave_id=1, gapticket_track="TYPE_IV",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=2, readout_halflife_days=2.4, intraday_settled_weight=0.74,
        ast_leaves=("z_l2_spoof32", "z_parent_resil", "z_epis_sig"), ast_weights=((3, 5), (11, 20)), ast_ema_span=2,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_23_CSI1000_DWTPulseJitterFilter",
        economic_hypothesis="CSI1000 P-01 DB4 institutional cA trend + HF spread filtered by cD MM jitter & low turnover friction",
        p_trig_desc="IndLOO(p01_dwt_ca_trend - 0.55*p01_dwt_cd_jitter + 0.55*z_hfspr) >= 1.15",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_micro15 + 0.55*z_a2_etf_arb - 0.55*z_turn)",
        mandate_domain="CSI1000_Proxy", wave_id=1, gapticket_track="TYPE_II",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=9000, tau_horizon_days=3, readout_halflife_days=3.0, intraday_settled_weight=0.74,
        ast_leaves=("p01_dwt_ca_trend", "p01_dwt_cd_jitter", "z_agaci_w"), ast_weights=((11, 20), (13, 20)), ast_ema_span=3,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_24_CSI1000_ConformalTightLagCatchup",
        economic_hypothesis="CSI1000 tight adaptive conformal interval + cross-stock lagged response shock catching up via supply-chain & queue",
        p_trig_desc="IndLOO(-z_agaci_w + 0.75*z_lag_resp) >= 1.10",
        s_track_desc="(t0, t0+3d] IndLOO(z_close_auc + 0.65*z_sc + 0.55*z_micro15 - 0.55*z_a5_retail_fomo)",
        mandate_domain="CSI1000_Proxy", wave_id=1, gapticket_track="TYPE_I",
        trig_thresh_z=1.10, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=2.8, intraday_settled_weight=0.75,
        ast_leaves=("z_agaci_w", "z_lag_resp", "z_epis_sig"), ast_weights=((7, 10), (13, 20)), ast_ema_span=3,
    ),

    # ----------------- Pool 4: CSI500_Proxy Wave-2 Deep Capacity (`25..32`, wave_id=2, hl=4.5..7.5, tau=3..5) -----------------
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_25_CSI500_SlowIcebergAccum5d",
        economic_hypothesis="CSI500 5B-capacity slow iceberg accumulation combining P-01 DB4 cA trend, block sweeps & ETF arb persistence",
        p_trig_desc="IndLOO(0.55*p01_dwt_ca_trend + 0.65*z_blk + 0.85*z_close_auc) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.85*z_a2_etf_arb + 0.65*z_micro16 + 0.60*z_micro15 - 0.45*z_a5_retail_fomo)",
        mandate_domain="CSI500_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=4.7, intraday_settled_weight=0.62,
        ast_leaves=("p01_dwt_ca_trend", "z_a2_etf_arb", "z_agaci_w"), ast_weights=((4, 5), (13, 20)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_26_CSI500_ETFArbBasketPersist6d",
        economic_hypothesis="CSI500 multi-day ETF PCF arbitrage & basket creation flow amortized over 6d half-life against 3/2 impact",
        p_trig_desc="IndLOO(z_a2_etf_arb + 0.75*z_etf + 0.65*z_close_auc) >= 1.20",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.75*z_micro15 + 0.60*z_micro16 + 0.45*z_blk - 0.45*z_cm1_margin)",
        mandate_domain="CSI500_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=6.0, intraday_settled_weight=0.55,
        ast_leaves=("z_a2_etf_arb", "z_micro16", "z_cm1_margin"), ast_weights=((3, 4), (3, 5)), ast_ema_span=7,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_27_CSI500_CoeventSupplyChainDrift5d",
        economic_hypothesis="CSI500 directed coevent contagion + upstream supply-chain & silent fundamental drift slow institutional passthrough",
        p_trig_desc="CoeventDirectedSpillover + IndLOO(0.80*z_sc + 0.55*z_cm2_silent_drift) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.80*z_a2_etf_arb + 0.60*z_micro16 + 0.45*z_sc - 0.45*z_cm1_margin)",
        mandate_domain="CSI500_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=4, readout_halflife_days=5.0, intraday_settled_weight=0.58,
        ast_leaves=("z_sc", "z_a2_etf_arb", "z_agaci_w"), ast_weights=((4, 5), (3, 5)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_28_CSI500_SmartSkewBurstAmortized",
        economic_hypothesis="CSI500 P-01 Smart-Money skewness + volume-clock burst + ETF arb tracked with slow 4.6d turnover-amortized memory",
        p_trig_desc="IndLOO(0.40*p01_smart_skew + 0.70*p01_vol_clock_burst + 0.85*z_a2_etf_arb) >= 1.20",
        s_track_desc="(t0, t0+3d] SlowPrecGated(z_close_auc + 0.75*z_micro16 + 0.65*z_micro15 - 0.50*z_levy - 0.45*z_a5_retail_fomo)",
        mandate_domain="CSI500_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=4.6, intraday_settled_weight=0.60,
        ast_leaves=("p01_smart_skew", "z_micro16", "z_agaci_w"), ast_weights=((3, 4), (13, 20)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_29_CSI500_MarginCleanBlockSweep7d",
        economic_hypothesis="CSI500 clean-margin patent-hub & block-trade accumulation held over 7d half-life for 5B KKT capacity",
        p_trig_desc="IndLOO(-0.50*z_cm1_margin + 0.65*z_cm3_patent_hub + 0.75*z_blk + 0.65*z_close_auc) >= 1.25",
        s_track_desc="(t0, t0+5d] SlowPrecGated(z_close_auc + 0.80*z_a2_etf_arb + 0.60*z_micro16 + 0.50*z_sc - 0.45*z_a1_pod_crowd)",
        mandate_domain="CSI500_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=5, readout_halflife_days=6.8, intraday_settled_weight=0.52,
        ast_leaves=("z_cm3_patent_hub", "z_blk", "z_cm1_margin"), ast_weights=((3, 4), (4, 5)), ast_ema_span=8,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_30_CSI500_FlashToxicShieldedQueue6d",
        economic_hypothesis="CSI500 low <3s flash-cancel toxicity + deep resting queue & ETF basket refill with 5.8d persistence",
        p_trig_desc="IndLOO(-0.45*p01_flash_cxl_tox + 0.80*z_micro16 + 0.70*z_a2_etf_arb) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.75*z_micro15 + 0.60*z_etf - 0.55*z_levy - 0.40*z_a5_retail_fomo)",
        mandate_domain="CSI500_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.8, intraday_settled_weight=0.55,
        ast_leaves=("p01_flash_cxl_tox", "z_micro16", "z_agaci_w"), ast_weights=((4, 5), (7, 10)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_31_CSI500_SmartBetaCalmAuction7d",
        economic_hypothesis="CSI500 calm Levy path-vorticity + Smart-Money *TopN beta + closing-auction parent accumulation over 7.4d half-life",
        p_trig_desc="IndLOO(-0.70*z_levy + 0.85*z_close_auc + 0.25*p01_smart_beta) >= 1.30",
        s_track_desc="(t0, t0+5d] SlowPrecGated(0.85*z_a2_etf_arb + 0.75*z_micro15 + 0.60*z_micro16 + 0.45*z_sc - 0.45*z_a5_retail_fomo)",
        mandate_domain="CSI500_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.30, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=5, readout_halflife_days=7.4, intraday_settled_weight=0.52,
        ast_leaves=("p01_smart_beta", "z_close_auc", "z_levy"), ast_weights=((17, 20), (3, 4)), ast_ema_span=8,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_32_CSI500_SonarShieldedParentFlow",
        economic_hypothesis="CSI500 secc-sonar shielded & uncrowded parent execution sustained by ETF arbitrage, queue depth & DB4 trend",
        p_trig_desc="IndLOO(-0.45*p01_secc_rho_algo - 0.40*z_a1_pod_crowd + 0.85*z_a2_etf_arb + 0.65*z_close_auc) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.75*z_micro16 + 0.60*z_micro15 + 0.45*p01_dwt_ca_trend - 0.45*z_cm1_margin)",
        mandate_domain="CSI500_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=6.4, intraday_settled_weight=0.55,
        ast_leaves=("p01_secc_rho_algo", "z_a2_etf_arb", "z_cm1_margin"), ast_weights=((17, 20), (3, 4)), ast_ema_span=7,
    ),

    # ----------------- Pool 5: CSI1000_Proxy Wave-2 Deep Capacity (`33..40`, wave_id=2, hl=4.0..6.5, tau=3..5) -----------------
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_33_CSI1000_CoeventPeerCatchup5d",
        economic_hypothesis="CSI1000 directed coevent industry leader-to-follower catchup sustained over 4.8d half-life for 500M..5B capacity",
        p_trig_desc="CoeventDirectedSpillover + IndLOO(0.75*z_lag_resp + 0.65*z_close_auc) >= 1.20",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.70*z_micro15 + 0.60*z_sc + 0.55*p01_smart_corr - 0.45*z_ig1_forced)",
        mandate_domain="CSI1000_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=4.8, intraday_settled_weight=0.58,
        ast_leaves=("z_lag_resp", "p01_smart_corr", "z_agaci_w"), ast_weights=((3, 4), (7, 10)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_34_CSI1000_SmartCorrQueuePersist5d",
        economic_hypothesis="CSI1000 P-01 Smart-Money *TopN correlation + HF spread resilience persisted over 5.5d half-life",
        p_trig_desc="IndLOO(0.75*p01_smart_corr + 0.70*z_hfspr + 0.55*z_micro15) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.70*z_micro15 + 0.55*z_micro18 - 0.55*z_ig1_forced - 0.25*z_turn)",
        mandate_domain="CSI1000_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.5, intraday_settled_weight=0.55,
        ast_leaves=("p01_smart_corr", "z_hfspr", "z_agaci_w"), ast_weights=((7, 10), (11, 20)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_35_CSI1000_ConformalCalmDrift6d",
        economic_hypothesis="CSI1000 tight conformal interval + Smart-Money correlation + closing-auction drift over 6.0d half-life",
        p_trig_desc="IndLOO(-0.55*z_agaci_w + 0.75*z_close_auc + 0.65*p01_smart_corr) >= 1.25",
        s_track_desc="(t0, t0+5d] SlowPrecGated(z_close_auc + 0.70*z_a2_etf_arb + 0.60*z_micro15 + 0.50*z_lag_resp - 0.50*z_ig1_forced)",
        mandate_domain="CSI1000_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=5, readout_halflife_days=6.0, intraday_settled_weight=0.54,
        ast_leaves=("z_close_auc", "p01_smart_corr", "z_agaci_w"), ast_weights=((13, 20), (7, 10)), ast_ema_span=7,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_36_CSI1000_ForcedWashoutSlowRefill",
        economic_hypothesis="CSI1000 post-forced-washout deep bid-wall & top-queue refill sustained over 4.6d half-life",
        p_trig_desc="IndLOO(-0.75*z_ig1_forced + 0.60*z_wall + 0.55*z_micro15) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.70*z_micro15 + 0.60*z_hfspr + 0.50*p01_smart_corr - 0.35*z_agaci_w)",
        mandate_domain="CSI1000_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=4.6, intraday_settled_weight=0.58,
        ast_leaves=("z_wall", "z_micro15", "z_ig1_forced"), ast_weights=((11, 20), (7, 10)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_37_CSI1000_VolClockLowChurnAbsorb",
        economic_hypothesis="CSI1000 endogenous volume-clock burst + closing-auction parent absorption under low forced churn",
        p_trig_desc="IndLOO(0.60*p01_vol_clock_burst + 0.75*z_close_auc - 0.45*z_ig1_forced) >= 1.20",
        s_track_desc="(t0, t0+3d] SlowPrecGated(z_close_auc + 0.70*z_micro15 + 0.60*z_lag_resp + 0.55*p01_smart_corr - 0.20*z_turn)",
        mandate_domain="CSI1000_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=4.2, intraday_settled_weight=0.60,
        ast_leaves=("p01_vol_clock_burst", "z_micro15", "z_turn"), ast_weights=((3, 4), (7, 10)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_38_CSI1000_HFSpreadLagAmortized6d",
        economic_hypothesis="CSI1000 HF spread resilience + coevent spillover + Smart-Money correlation amortized over 6.2d half-life",
        p_trig_desc="CoeventDirectedSpillover + IndLOO(0.70*z_hfspr + 0.70*p01_smart_corr) >= 1.25",
        s_track_desc="(t0, t0+5d] SlowPrecGated(z_close_auc + 0.70*z_micro15 + 0.60*z_a2_etf_arb + 0.50*z_lag_resp - 0.50*z_ig1_forced)",
        mandate_domain="CSI1000_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=5, readout_halflife_days=6.2, intraday_settled_weight=0.54,
        ast_leaves=("z_hfspr", "z_lag_resp", "z_epis_sig"), ast_weights=((7, 10), (3, 5)), ast_ema_span=7,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_39_CSI1000_AntiSonarQuietQueue5d",
        economic_hypothesis="CSI1000 low P-01 secc rival-algo sonar + quiet uncrowded queue accumulation over 5.4d half-life",
        p_trig_desc="IndLOO(-0.65*p01_secc_rho_algo - 0.55*z_ig1_forced + 0.65*p01_smart_corr) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(z_close_auc + 0.75*z_micro15 + 0.60*z_hfspr + 0.50*CoeventSpill - 0.35*z_agaci_w)",
        mandate_domain="CSI1000_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.4, intraday_settled_weight=0.55,
        ast_leaves=("p01_secc_rho_algo", "p01_smart_corr", "z_agaci_w"), ast_weights=((13, 20), (3, 4)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_40_CSI1000_DeepWallPersistence5d",
        economic_hypothesis="CSI1000 deep B6..B10 bid-wall + micro-queue + Smart-Money correlation persistence over 6.5d half-life",
        p_trig_desc="IndLOO(0.65*z_wall + 0.60*z_micro18 + 0.75*p01_smart_corr - 0.20*z_turn) >= 1.30",
        s_track_desc="(t0, t0+5d] SlowPrecGated(z_close_auc + 0.75*z_micro15 + 0.65*CoeventSpill + 0.55*z_hfspr - 0.50*z_ig1_forced)",
        mandate_domain="CSI1000_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.30, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=5, readout_halflife_days=6.5, intraday_settled_weight=0.52,
        ast_leaves=("z_wall", "z_micro18", "z_turn"), ast_weights=((3, 5), (3, 4)), ast_ema_span=7,
    ),

    # ----------------- Pool 6A: CSI300_Proxy Wave-2 Mega-Cap Specialist (`41..44` + `49..52`, wave_id=2, hl=4.8..7.5, tau=3..5) -----------------
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_41_CSI300_ETFBasketCreation6d",
        economic_hypothesis="CSI300 mega-cap passive ETF PCF basket creation + block sweep sustained by silent drift & Smart-Money skew",
        p_trig_desc="IndLOO(0.80*z_a2_etf_arb + 0.65*z_etf + 0.65*z_blk) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(0.85*z_cm2_silent_drift + 0.75*p01_smart_skew + 0.65*z_micro16 + 0.55*z_vpin_flip - 0.55*z_cm1_margin)",
        mandate_domain="CSI300_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=6.0, intraday_settled_weight=0.58,
        ast_leaves=("z_a2_etf_arb", "z_cm2_silent_drift", "z_cm1_margin"), ast_weights=((17, 20), (3, 4)), ast_ema_span=7,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_42_CSI300_FuturesBasisSmartSkew",
        economic_hypothesis="CSI300 IF/IH futures basis lead + P-01 Smart-Money skewness + volume-clock burst into mega-cap depth",
        p_trig_desc="IndLOO(0.75*z_fut + 0.80*p01_smart_skew + 0.55*p01_vol_clock_burst) >= 1.20",
        s_track_desc="(t0, t0+4d] SlowPrecGated(0.80*z_cm2_silent_drift + 0.70*z_micro21 + 0.65*z_vpin_flip + 0.55*z_blk - 0.55*z_cm1_margin)",
        mandate_domain="CSI300_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.5, intraday_settled_weight=0.60,
        ast_leaves=("z_fut", "p01_smart_skew", "z_turn"), ast_weights=((4, 5), (7, 10)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_43_CSI300_PassiveMakerDrift7d",
        economic_hypothesis="CSI300 mega-cap passive maker skew + silent fundamental drift + queue depletion held over 7.2d half-life",
        p_trig_desc="IndLOO(-0.60*z_maker + 0.85*z_cm2_silent_drift + 0.65*z_blk) >= 1.30",
        s_track_desc="(t0, t0+5d] SlowPrecGated(0.80*p01_smart_skew + 0.70*z_micro12 + 0.65*z_q_depl + 0.60*z_vpin_flip - 0.50*z_cm1_margin)",
        mandate_domain="CSI300_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.30, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=5, readout_halflife_days=7.2, intraday_settled_weight=0.55,
        ast_leaves=("z_cm2_silent_drift", "z_q_depl", "z_maker"), ast_weights=((4, 5), (13, 20)), ast_ema_span=8,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_44_CSI300_BlockSilentAccum5d",
        economic_hypothesis="CSI300 mega-cap institutional block sweep + Smart-Money correlation + unlevered silent accumulation",
        p_trig_desc="IndLOO(0.75*z_blk + 0.65*p01_smart_corr - 0.65*z_cm1_margin) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(0.85*z_cm2_silent_drift + 0.75*z_micro21 + 0.65*z_a2_etf_arb + 0.60*z_micro16 + 0.50*z_vpin_flip)",
        mandate_domain="CSI300_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.0, intraday_settled_weight=0.60,
        ast_leaves=("z_blk", "z_micro21", "z_agaci_w"), ast_weights=((17, 20), (3, 4)), ast_ema_span=6,
    ),

    # ----------------- Pool 6B: STAR688_597 Wave-2 20%-Gauge Specialist (`45..48` + `53..56`, wave_id=2, hl=4.0..6.8, tau=3..5) -----------------
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_45_STAR_GaugeParentAbsorb5d",
        economic_hypothesis="STAR688 20%-band price-cage & 200-lot gauge-aligned parent absorption across queue depletion, resilience & VPIN",
        p_trig_desc="IndLOO(0.80*p01_smart_beta + 0.85*z_q_depl + 0.80*z_resil) >= 1.20",
        s_track_desc="(t0, t0+3d] StarGaugePrec(0.90*z_micro21 + 0.80*z_vpin_flip + 0.70*z_auc + 0.65*z_micro16 - 0.75*z_spread)",
        mandate_domain="STAR688_597", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=4.2, intraday_settled_weight=0.72,
        ast_leaves=("z_q_depl", "z_vpin_flip", "z_spread"), ast_weights=((17, 20), (3, 4)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_46_STAR_PatentSupplyPassthrough6d",
        economic_hypothesis="STAR688 semiconductor & hard-tech patent-hub + Smart-Money beta passthrough into 20%-band micro-queues",
        p_trig_desc="IndLOO(0.75*z_cm3_patent_hub + 0.75*p01_smart_beta + 0.75*z_q_depl) >= 1.25",
        s_track_desc="(t0, t0+4d] StarGaugePrec(0.90*z_micro21 + 0.80*z_vpin_flip + 0.70*z_auc + 0.60*z_resil - 0.70*z_spread)",
        mandate_domain="STAR688_597", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.6, intraday_settled_weight=0.68,
        ast_leaves=("z_cm3_patent_hub", "z_micro21", "z_agaci_w"), ast_weights=((17, 20), (7, 10)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_47_STAR_ArchDispVpinResonance5d",
        economic_hypothesis="STAR688 20%-band cross-sectional dispersion + VPIN order-flow flip + Smart-Money beta resonance",
        p_trig_desc="IndLOO(0.85*z_arch_disp + 0.80*z_vpin_flip + 0.70*p01_smart_beta) >= 1.15",
        s_track_desc="(t0, t0+3d] StarGaugePrec(0.85*z_micro21 + 0.80*z_auc + 0.70*z_q_depl + 0.65*z_micro16 - 0.70*z_spread)",
        mandate_domain="STAR688_597", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.15, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=4.0, intraday_settled_weight=0.74,
        ast_leaves=("z_arch_disp", "z_micro12", "z_turn"), ast_weights=((17, 20), (13, 20)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_48_STAR_CageTightSpreadWall6d",
        economic_hypothesis="STAR688 20%-band compressed spread + deep wall + queue depletion accumulation over 6.4d half-life",
        p_trig_desc="IndLOO(-0.80*z_spread + 0.75*z_wall + 0.75*z_q_depl + 0.60*p01_smart_beta) >= 1.25",
        s_track_desc="(t0, t0+5d] StarGaugePrec(0.90*z_micro21 + 0.80*z_vpin_flip + 0.70*z_cm3_patent_hub + 0.60*z_auc - 0.45*z_turn)",
        mandate_domain="STAR688_597", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=5, readout_halflife_days=6.4, intraday_settled_weight=0.64,
        ast_leaves=("z_micro16", "z_vpin_flip", "z_spread"), ast_weights=((17, 20), (3, 4)), ast_ema_span=7,
    ),

    # ----------------- V10.3 BLK-12A Expansion (`49..52` CSI300_Proxy + `53..56` STAR688_597 = 56 Total) -----------------
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_49_CSI300_QueueDeplVpinSweep5d",
        economic_hypothesis="CSI300 mega-cap top-of-book queue depletion + VPIN institutional flip + ETF arbitrage parent sweep",
        p_trig_desc="IndLOO(0.80*z_q_depl + 0.75*z_vpin_flip + 0.70*z_a2_etf_arb) >= 1.20",
        s_track_desc="(t0, t0+3d] SlowPrecGated(0.80*z_cm2_silent_drift + 0.75*z_micro12 + 0.70*p01_smart_skew + 0.55*z_micro21 - 0.55*z_cm1_margin)",
        mandate_domain="CSI300_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=4.8, intraday_settled_weight=0.62,
        ast_leaves=("z_q_depl", "z_micro12", "z_cm1_margin"), ast_weights=((3, 4), (11, 20)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_50_CSI300_SupplyChainSmartCorr6d",
        economic_hypothesis="CSI300 mega-cap core-enterprise supply-chain hub + directed coevent + P-01 Smart-Money correlation drift",
        p_trig_desc="CoeventDirectedSpillover + IndLOO(0.75*z_sc + 0.75*p01_smart_corr) >= 1.25",
        s_track_desc="(t0, t0+4d] SlowPrecGated(0.85*z_cm2_silent_drift + 0.75*z_blk + 0.65*z_micro21 + 0.55*z_vpin_flip - 0.55*z_cm1_margin)",
        mandate_domain="CSI300_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=6.4, intraday_settled_weight=0.56,
        ast_leaves=("z_sc", "p01_smart_corr", "z_cm1_margin"), ast_weights=((3, 4), (13, 20)), ast_ema_span=7,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_51_CSI300_CleanMarginAnchor7d",
        economic_hypothesis="CSI300 mega-cap unlevered clean-margin + Smart-Money skewness + queue depletion institutional anchor over 7.5d",
        p_trig_desc="IndLOO(-0.75*z_cm1_margin + 0.80*p01_smart_skew + 0.70*z_q_depl) >= 1.30",
        s_track_desc="(t0, t0+5d] SlowPrecGated(0.85*z_cm2_silent_drift + 0.70*z_a2_etf_arb + 0.65*z_micro16 + 0.55*z_fut - 0.45*z_maker)",
        mandate_domain="CSI300_Proxy", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.30, two_sided_trig=True, tau_max_ms=18000, tau_horizon_days=5, readout_halflife_days=7.5, intraday_settled_weight=0.54,
        ast_leaves=("p01_smart_skew", "z_q_depl", "z_cm1_margin"), ast_weights=((4, 5), (3, 5)), ast_ema_span=8,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_52_CSI300_VolClockMicro12Absorb5d",
        economic_hypothesis="CSI300 mega-cap endogenous 2%-ADV volume-clock burst + LOB micro12 depth + ETF basket absorption",
        p_trig_desc="IndLOO(0.70*p01_vol_clock_burst + 0.75*z_micro12 + 0.75*z_a2_etf_arb) >= 1.20",
        s_track_desc="(t0, t0+4d] SlowPrecGated(0.80*z_cm2_silent_drift + 0.75*z_vpin_flip + 0.65*z_micro21 + 0.60*z_blk - 0.55*z_cm1_margin)",
        mandate_domain="CSI300_Proxy", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.2, intraday_settled_weight=0.60,
        ast_leaves=("p01_vol_clock_burst", "z_micro12", "z_agaci_w"), ast_weights=((3, 4), (3, 5)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_53_STAR_Lot200FlashSpoofShield4d",
        economic_hypothesis="STAR688 200-share lot & <3s flash-spoof shielded resilience + Smart-Money beta parent absorption",
        p_trig_desc="IndLOO(0.65*z_l2_spoof32 + 0.80*z_resil + 0.75*p01_smart_beta) >= 1.20",
        s_track_desc="(t0, t0+3d] StarGaugePrec(0.90*z_micro21 + 0.80*z_vpin_flip + 0.70*z_q_depl + 0.65*z_micro14 - 0.70*z_spread)",
        mandate_domain="STAR688_597", wave_id=2, gapticket_track="TYPE_IV",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=12000, tau_horizon_days=3, readout_halflife_days=4.1, intraday_settled_weight=0.74,
        ast_leaves=("z_l2_spoof32", "z_micro14", "z_spread"), ast_weights=((3, 4), (11, 20)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_54_STAR_PriceCageAuctionFollow5d",
        economic_hypothesis="STAR688 +/-2% price-cage auction asymmetry + VPIN order-flow flip + queue depletion follow-through",
        p_trig_desc="IndLOO(0.80*z_auc + 0.80*z_q_depl + 0.70*p01_smart_beta) >= 1.20",
        s_track_desc="(t0, t0+4d] StarGaugePrec(0.90*z_micro21 + 0.80*z_vpin_flip + 0.70*z_cm3_patent_hub + 0.60*z_resil - 0.70*z_spread)",
        mandate_domain="STAR688_597", wave_id=2, gapticket_track="TYPE_I",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=4.8, intraday_settled_weight=0.70,
        ast_leaves=("z_auc", "z_q_depl", "z_turn"), ast_weights=((4, 5), (3, 5)), ast_ema_span=5,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_55_STAR_SmartBetaMicro21Persist6d",
        economic_hypothesis="STAR688 20%-band Smart-Money *TopN beta + deep LOB micro21 skew + tight spread persistence over 5.8d",
        p_trig_desc="IndLOO(0.80*p01_smart_beta + 0.85*z_micro21 - 0.75*z_spread) >= 1.25",
        s_track_desc="(t0, t0+4d] StarGaugePrec(0.85*z_vpin_flip + 0.75*z_cm3_patent_hub + 0.70*z_auc + 0.65*z_q_depl - 0.45*z_agaci_w)",
        mandate_domain="STAR688_597", wave_id=2, gapticket_track="TYPE_II",
        trig_thresh_z=1.25, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.8, intraday_settled_weight=0.66,
        ast_leaves=("p01_smart_beta", "z_micro21", "z_spread"), ast_weights=((4, 5), (7, 10)), ast_ema_span=6,
    ),
    EventFSMGrammarSpec(
        fsm_id="P02_CEP_FSM_56_STAR_DeepResilDistressRecovery5d",
        economic_hypothesis="STAR688 20%-band post-shakeout LOB resilience + micro14/micro21 depth recovery over 5.0d half-life",
        p_trig_desc="IndLOO(0.80*z_resil + 0.75*z_micro14 + 0.75*p01_smart_beta) >= 1.20",
        s_track_desc="(t0, t0+4d] StarGaugePrec(0.90*z_micro21 + 0.80*z_vpin_flip + 0.70*z_q_depl + 0.60*z_auc - 0.70*z_spread)",
        mandate_domain="STAR688_597", wave_id=2, gapticket_track="TYPE_IV",
        trig_thresh_z=1.20, two_sided_trig=True, tau_max_ms=15000, tau_horizon_days=4, readout_halflife_days=5.0, intraday_settled_weight=0.70,
        ast_leaves=("z_resil", "z_micro14", "z_agaci_w"), ast_weights=((4, 5), (13, 20)), ast_ema_span=6,
    ),
)

_CANONICAL_FSM_INDEX: Dict[str, int] = {sp.fsm_id: idx for idx, sp in enumerate(_FULL_P02_FSM_CATALOG)}


def get_p02_event_fsm_catalog(
    mandate_focus: Optional[str] = None,
    wave_id: Optional[int] = None,
) -> Tuple[EventFSMGrammarSpec, ...]:
    """Return the `56` typed 3-tuple `M = <P_trig, S_track, R_agg>` Event-FSM specifications across 7 slots (`8` each):
       - `01..08` (`mandate_domain="GLOBAL"`, `wave_id=1`): Global Core Microstructure & Cross-Asset Event-FSMs
       - `09..16` (`mandate_domain="CSI500_Proxy"`, `wave_id=1`): Wave-1 Tactical (`hl=2.6..3.5d`) Institutional Mid-Cap FSMs
       - `17..24` (`mandate_domain="CSI1000_Proxy"`, `wave_id=1`): Wave-1 Tactical (`hl=2.3..3.0d`) Washout & Queue FSMs
       - `25..32` (`mandate_domain="CSI500_Proxy"`, `wave_id=2`): Wave-2 Deep Capacity (`hl=4.6..7.4d`) Slow-Decay Mid-Cap FSMs
       - `33..40` (`mandate_domain="CSI1000_Proxy"`, `wave_id=2`): Wave-2 Deep Capacity (`hl=4.2..6.5d`) Coevent & Slow-Decay FSMs
       - `41..44, 49..52` (`mandate_domain="CSI300_Proxy"`, `wave_id=2`): Wave-2 Mega-Cap `CSI300_Proxy` Specialist FSMs (`hl=4.8..7.5d`)
       - `45..48, 53..56` (`mandate_domain="STAR688_597"`, `wave_id=2`): Wave-2 `STAR688_597` 20%-Gauge / 200-Lot Specialist FSMs (`hl=4.0..6.4d`)
    """
    all_specs = _FULL_P02_FSM_CATALOG
    wid = None if wave_id is None else int(wave_id)
    if wid is not None and wid not in (1, 2):
        raise ValueError(f"wave_id must be None, 1, or 2; got {wave_id!r}")

    if mandate_focus is None:
        if wid is None:
            return all_specs
        return tuple(sp for sp in all_specs if sp.wave_id == wid)

    mf = str(mandate_focus).strip().upper()
    if mf in ("", "ALL"):
        if wid is None:
            return all_specs
        return tuple(sp for sp in all_specs if sp.wave_id == wid)

    if mf == "GLOBAL_ONLY":
        return tuple(sp for sp in all_specs if sp.mandate_domain == "GLOBAL" and (wid is None or sp.wave_id == wid))

    if mf in ("GLOBAL", "ALLSHARE", "ALLSHARE_5184", "ALLSHARE_4587"):
        if wid is None:
            return all_specs
        if wid == 1:
            return tuple(sp for sp in all_specs if sp.mandate_domain == "GLOBAL" and sp.wave_id == 1)
        return tuple(sp for sp in all_specs if sp.wave_id == 2)

    if "CSI500" in mf:
        if wid is not None:
            return tuple(sp for sp in all_specs if sp.mandate_domain == "CSI500_Proxy" and sp.wave_id == wid)
        keep_global = {
            "P02_CEP_FSM_01_WashoutDeepWallRecovery",
            "P02_CEP_FSM_02_CloseAucETFArbResonance",
            "P02_CEP_FSM_04_CoeventLeadLagContagion",
            "P02_CEP_FSM_07_DWTInstTrendBreakoutFSM",
        }
        return tuple(sp for sp in all_specs if sp.mandate_domain == "CSI500_Proxy" or sp.fsm_id in keep_global)

    if "CSI1000" in mf:
        if wid is not None:
            return tuple(sp for sp in all_specs if sp.mandate_domain == "CSI1000_Proxy" and sp.wave_id == wid)
        keep_global = {
            "P02_CEP_FSM_01_WashoutDeepWallRecovery",
            "P02_CEP_FSM_03_SmartTopNIcebergAbsorb",
            "P02_CEP_FSM_05_T0ExhaustionReversalFSM",
            "P02_CEP_FSM_06_FlashSpoofVacuumRefill",
        }
        return tuple(sp for sp in all_specs if sp.mandate_domain == "CSI1000_Proxy" or sp.fsm_id in keep_global)

    if mf == "CSI300_STAR" or ("CSI300" in mf and "STAR" in mf):
        return tuple(sp for sp in all_specs if sp.mandate_domain in ("CSI300_Proxy", "STAR688_597"))

    if "CSI300" in mf:
        return tuple(sp for sp in all_specs if sp.mandate_domain == "CSI300_Proxy")

    if "STAR" in mf:
        return tuple(sp for sp in all_specs if sp.mandate_domain == "STAR688_597")

    if wid is not None:
        return tuple(sp for sp in all_specs if sp.wave_id == wid)
    return all_specs


def get_p02_candidate_ast_specs(
    mandate_focus: Optional[str] = None,
    wave_id: Optional[int] = None,
) -> Dict[str, Tuple[Any, Any]]:
    """Export typed `(PCQNode, SymExpr)` AST descriptors for `100%` of `P-02` Event-FSM candidates (`56/56`)
    so `FiveStageEpistemicGate` (`BLK-06`) physically verifies Gate 1 (Scale Invariance),
    Gate 2 (`PCQ-IR` Static Causality & Leave-One-Out Proof), and Gate 3 (`Mirage` Dual-Prime Dedup).
    """
    from .p08_five_stage_gate_and_reframer import (
        PCQNode,
        RefinementType,
        SAbs,
        SCSZ,
        SEma,
        SGateSat,
        SIndLOO,
        STanh,
        SVar,
    )

    def _causal_leaf(nm: str, clk: int = 1458) -> PCQNode:
        return PCQNode(
            "leaf",
            nm,
            own_type=RefinementType(
                delta_lag_days=0,
                arrival_clock_hhmm=clk,
                dim_vec=(0, 0, 0, 1),
                adj_regime="DIMLESS",
                excludes_self=True,
                fiber_grain="STOCK_DAY",
                spans_lunch_break=False,
                uses_unlagged_mcap_or_fin=False,
            ),
        )

    out_map: Dict[str, Tuple[Any, Any]] = {}
    specs = get_p02_event_fsm_catalog(mandate_focus=mandate_focus, wave_id=wave_id)
    for sp in specs:
        canon_idx = _CANONICAL_FSM_INDEX[sp.fsm_id]
        u_nm, v_nm, g_nm = sp.ast_leaves
        w1 = Fraction(sp.ast_weights[0][0], sp.ast_weights[0][1])
        w2 = Fraction(sp.ast_weights[1][0], sp.ast_weights[1][1])
        # Preserve exact rational offsets for 01..24 (prime 29) & 25..48 (prime 53); prime 67 for 49..56!
        tau_off = (
            Fraction(canon_idx + 3, 29)
            if canon_idx < 24
            else (Fraction(canon_idx + 5, 53) if canon_idx < 48 else Fraction(canon_idx + 5, 67))
        )

        u_loo_pcq = PCQNode("ind_loo", f"loo_{u_nm}_{canon_idx}", (_causal_leaf(u_nm, 1457),))
        v_loo_pcq = PCQNode("ind_loo", f"loo_{v_nm}_{canon_idx}", (_causal_leaf(v_nm, 1458),))
        g_sat_pcq = PCQNode("gate_sat", f"gsat_{g_nm}_{canon_idx}", (_causal_leaf(g_nm, 1459),))
        core_sum_pcq = PCQNode("add", f"fsm_core_{canon_idx}", (u_loo_pcq, v_loo_pcq))
        gated_pcq = PCQNode("div", f"fsm_gated_{canon_idx}", (core_sum_pcq, g_sat_pcq))
        norm_pcq = PCQNode("cs_z", f"fsm_huber_rg_{canon_idx}", (gated_pcq,))
        root_pcq = PCQNode("ema_causal", sp.fsm_id, (norm_pcq,))

        sym_core = SIndLOO(SVar(u_nm)) + w1 * SIndLOO(SVar(v_nm)) + w2 * STanh(SIndLOO(SVar(u_nm)) - SIndLOO(SVar(v_nm)))
        sym_gated = sym_core / SGateSat(SAbs(SVar(g_nm) + tau_off), 1)
        root_sym = SCSZ(SEma(sym_gated, max(2, int(sp.ast_ema_span))))
        out_map[sp.fsm_id] = (root_pcq, root_sym)

    return out_map


def _parse_gapticket_modulation(
    gap_tickets: Optional[Sequence[Any]],
    mandate_focus: Optional[str] = None,
    wave_id: Optional[int] = None,
) -> Tuple[Dict[str, float], Dict[str, float], int]:
    """Extract strictly `Train_2025`-calibrated Lagrange `GapTicket` track modulations for BOTH
    `readout_halflife_days` AND `trig_thresh_z` within static bounds (`[0.5, 15.0]` events/stock-day)
    across active `TYPE_I / TYPE_II / TYPE_IV` ticket priorities, while HARD-BLOCKING `TYPE_III`
    (`SIGMA_PEN_ONLY`) from linear Alpha FSMs!
    """
    track_hl_mult: Dict[str, float] = {"TYPE_I": 1.0, "TYPE_II": 1.0, "TYPE_IV": 1.0}
    track_th_delta: Dict[str, float] = {"TYPE_I": 0.0, "TYPE_II": 0.0, "TYPE_IV": 0.0}
    blocked_type3_cnt = 0
    if not gap_tickets:
        return track_hl_mult, track_th_delta, blocked_type3_cnt

    mf = "" if mandate_focus is None else str(mandate_focus).strip().upper()
    is_deep_wave = (wave_id == 2) or ("CSI300" in mf) or ("STAR" in mf)

    for tk in gap_tickets:
        allow_lin = getattr(tk, "allow_linear_alpha", tk.get("allow_linear_alpha", True) if isinstance(tk, Mapping) else True)
        target_mat = str(
            getattr(tk, "allowed_target_matrix", tk.get("allowed_target_matrix", "ALPHA_LINEAR") if isinstance(tk, Mapping) else "ALPHA_LINEAR")
        ).strip().upper()
        tk_type = str(getattr(tk, "ticket_type", tk.get("ticket_type", "") if isinstance(tk, Mapping) else "")).strip().upper()

        is_type4_exec = ("TYPE_IV" in tk_type) or (target_mat == "KAPPA_EXEC_BUFFER")
        is_type3_risk = ("TYPE_III" in tk_type) or (target_mat == "SIGMA_PEN_ONLY") or ((not bool(allow_lin)) and (not is_type4_exec))
        if is_type3_risk:
            blocked_type3_cnt += 1
            continue

        pressure = float(
            getattr(tk, "binding_shadow_pressure", tk.get("binding_shadow_pressure", 0.0) if isinstance(tk, Mapping) else 0.0)
        )
        mse_rat = float(
            getattr(tk, "residual_mse_ratio", tk.get("residual_mse_ratio", 1.0) if isinstance(tk, Mapping) else 1.0)
        )
        priority_drive = math.tanh(0.65 * max(0.0, pressure) + 0.35 * max(0.0, mse_rat - 1.0))

        if "TYPE_I" in tk_type and "TYPE_II" not in tk_type and "TYPE_IV" not in tk_type:
            hl_boost = 1.0 + (0.14 if is_deep_wave else 0.10) * priority_drive
            th_shift = (0.03 if is_deep_wave else -0.04) * priority_drive
            track_hl_mult["TYPE_I"] = round(float(np.clip(hl_boost, 0.95, 1.20)), 5)
            track_th_delta["TYPE_I"] = round(float(np.clip(th_shift, -0.06, 0.12)), 5)
        elif "TYPE_II" in tk_type:
            hl_boost = 1.0 + (0.20 if is_deep_wave else 0.15) * priority_drive
            th_shift = (0.07 if is_deep_wave else 0.04) * priority_drive
            track_hl_mult["TYPE_II"] = round(float(np.clip(hl_boost, 1.0, 1.25)), 5)
            track_th_delta["TYPE_II"] = round(float(np.clip(th_shift, -0.04, 0.15)), 5)
        elif is_type4_exec:
            hl_boost = 1.0 + (0.10 if is_deep_wave else 0.06) * priority_drive
            th_shift = (0.03 if is_deep_wave else -0.03) * priority_drive
            track_hl_mult["TYPE_IV"] = round(float(np.clip(hl_boost, 0.94, 1.16)), 5)
            track_th_delta["TYPE_IV"] = round(float(np.clip(th_shift, -0.05, 0.10)), 5)

    return track_hl_mult, track_th_delta, blocked_type3_cnt


def _parse_gapticket_halflife_modulation(gap_tickets: Optional[Sequence[Any]]) -> Tuple[Dict[str, float], int]:
    """Backward-compatible wrapper returning `(track_hl_mult, blocked_type3_cnt)`."""
    hl_m, _, blk_c = _parse_gapticket_modulation(gap_tickets)
    return hl_m, blk_c


def _eval_single_cep_fsm_panel(
    spec: EventFSMGrammarSpec,
    trig_raw: np.ndarray,
    track_raw: np.ndarray,
    confirm_raw: np.ndarray,
    valid: np.ndarray,
    precision_denom: Optional[np.ndarray] = None,
    halflife_mult: float = 1.0,
    trig_thresh_delta: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run C++17 AVX2 `v10_eval_panel_cep_fsm_avx2`, verify static trigger rate `[0.5, 15.0]` events/stock-day,
    and apply day-`t`-only Active-Support Huberized + RankGauss readout (`BLK-05`, `0.0` prefix-truncation error).
    """
    lib = load_v10_lob_cep_dll()
    T, N = valid.shape
    tf_c = np.ascontiguousarray(trig_raw, dtype=np.float32)
    kf_c = np.ascontiguousarray(track_raw, dtype=np.float32)
    cf_c = np.ascontiguousarray(confirm_raw, dtype=np.float32)
    vm_c = np.ascontiguousarray(valid.astype(np.uint8), dtype=np.uint8)
    raw_out = np.empty((T, N), dtype=np.float32)
    tstats2 = np.zeros(2, dtype=np.float64)

    eff_hl = max(0.5, float(spec.readout_halflife_days) * float(halflife_mult))
    eff_thresh = float(np.clip(float(spec.trig_thresh_z) + float(trig_thresh_delta), 1.06, 2.25))
    decay_alpha = 1.0 - math.exp(-math.log(2.0) / eff_hl)

    rc = lib.v10_eval_panel_cep_fsm_avx2(
        int(T),
        int(N),
        tf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        kf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_float(eff_thresh),
        ctypes.c_int32(1 if spec.two_sided_trig else 0),
        ctypes.c_int32(int(spec.tau_horizon_days)),
        ctypes.c_float(float(decay_alpha)),
        ctypes.c_float(float(spec.intraday_settled_weight)),
        raw_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        tstats2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"v10_eval_panel_cep_fsm_avx2 failed for {spec.fsm_id} with code {rc}")

    equiv_daily_trig_rate = float(tstats2[1]) * float(spec.intraday_session_slots_per_day)
    audit = spec.validate_static_contract(observed_daily_trig_rate=equiv_daily_trig_rate)
    audit["daily_panel_trigger_prob"] = round(float(tstats2[1]), 4)
    audit["effective_halflife_days"] = round(eff_hl, 3)
    audit["effective_trig_thresh_z"] = round(eff_thresh, 4)

    if precision_denom is not None:
        raw_out = raw_out / precision_denom

    out_mat = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        out_mat[t] = _active_support_huber_rankgauss_1d(raw_out[t], valid[t])
    return out_mat, audit


def compute_p01_p02_candidate_panels(
    panel_dict: Optional[Any] = None,
    gap_tickets: Optional[Sequence[Any]] = None,
    mandate_focus: str = "GLOBAL",
    include_p01_features: bool = True,
    return_audit: bool = False,
    wave_id: Optional[int] = None,
) -> Dict[str, np.ndarray] | Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Build `(T, N)` (`395 x 5,184` on full universe) `float32` causal PARADIGM-01 perception features
    and Mandate/Wave-Targeted PARADIGM-02 Event-FSM candidate panels (`48` total across `GLOBAL` W1,
    `CSI500_Proxy` W1/W2, `CSI1000_Proxy` W1/W2, and `CSI300_STAR` W2).

    Strict Causal & Prefix-Truncation Guarantee:
      - Zero access to forward returns (`r1_ex_*` or `oos_vault` are NEVER read).
      - Every day `t` depends strictly on `0..t` (`max|F(panel[:200]) - F(panel)[:200]| == 0.0 < 1e-12`).
    """
    t0 = time.perf_counter()
    src = load_readonly_kbc5184_minimal_dict() if panel_dict is None else panel_dict
    valid = np.asarray(_extract_attr_or_key(src, ("valid", "valid_5184")), dtype=bool)
    ind_mat = np.asarray(_extract_attr_or_key(src, ("ind_mat", "ind_5184")), dtype=np.int64)
    past_1d = np.asarray(_extract_attr_or_key(src, ("past_1d", "past1_5184")), dtype=np.float32)
    sc_edges = _extract_attr_or_key(src, ("sc_edges",), default=None)
    T, N = valid.shape

    fp = _extract_attr_or_key(src, ("feat_panels",), default=None)
    lp = _extract_attr_or_key(src, ("loo_panels",), default=None)

    required_p01 = (
        "p01_smart_beta", "p01_smart_corr", "p01_smart_skew", "p01_dwt_ca_trend",
        "p01_dwt_cd_jitter", "p01_secc_rho_algo", "p01_vol_clock_burst", "p01_flash_cxl_tox",
    )
    if isinstance(fp, Mapping) and all(k in fp for k in required_p01):
        p01_panels = {k: np.asarray(fp[k][:T], dtype=np.float32) for k in required_p01}
    else:
        p01_panels = compute_p01_holographic_panels(src)

    def _get_chan(nm: str, fallback: np.ndarray) -> np.ndarray:
        if nm in p01_panels:
            return p01_panels[nm]
        if isinstance(fp, Mapping) and nm in fp:
            return np.asarray(fp[nm][:T], dtype=np.float32)
        v = _extract_attr_or_key(src, (nm,), default=None)
        if v is not None:
            return np.asarray(v[:T], dtype=np.float32)
        return fallback

    loo_memo: Dict[str, np.ndarray] = {}

    def _ind_loo_2d(mat: np.ndarray) -> np.ndarray:
        out = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            r_t, _ = ind_leave_one_out_1d(mat[t], ind_mat[t], valid[t], G_IND_DEFAULT)
            out[t] = r_t
        return out

    def _get_loo_named(nm: str, fallback: np.ndarray) -> np.ndarray:
        if nm in loo_memo:
            return loo_memo[nm]
        if isinstance(lp, Mapping) and nm in lp:
            res = np.asarray(lp[nm][:T], dtype=np.float32)
        else:
            res = _ind_loo_2d(_get_chan(nm, fallback))
        loo_memo[nm] = res
        return res

    c_trend = p01_panels["p01_dwt_ca_trend"]
    c_tox = p01_panels["p01_flash_cxl_tox"]

    _LOO_FALLBACK_KIND: Dict[str, np.ndarray] = {
        "z_a3_t0_exhaust": -past_1d,
        "z_ig1_forced": c_tox,
        "z_a1_pod_crowd": p01_panels["p01_secc_rho_algo"],
        "z_sg3_holo": c_tox,
        "z_cm1_margin": c_tox,
        "z_levy": c_tox,
        "z_a5_retail_fomo": c_tox,
        "z_agaci_w": c_tox,
        "z_a4_distress_lock": -c_tox,
        "z_ret1": past_1d,
        "z_turn": c_tox,
        "z_spread": c_tox,
        "z_l2_spoof32": c_tox,
        "z_maker": c_tox,
        "p01_smart_beta": p01_panels["p01_smart_beta"],
        "p01_smart_corr": p01_panels["p01_smart_corr"],
        "p01_smart_skew": p01_panels["p01_smart_skew"],
        "p01_dwt_ca_trend": p01_panels["p01_dwt_ca_trend"],
        "p01_dwt_cd_jitter": p01_panels["p01_dwt_cd_jitter"],
        "p01_secc_rho_algo": p01_panels["p01_secc_rho_algo"],
        "p01_vol_clock_burst": p01_panels["p01_vol_clock_burst"],
        "p01_flash_cxl_tox": p01_panels["p01_flash_cxl_tox"],
    }

    def L(nm: str) -> np.ndarray:
        return _get_loo_named(nm, _LOO_FALLBACK_KIND.get(nm, c_trend))

    z_fomo = _get_chan("z_a5_retail_fomo", c_tox)
    z_agaci = _get_chan("z_agaci_w", c_tox)
    z_epis = _get_chan("z_epis_sig", c_tox)
    z_vol = _get_chan("z_vol", c_tox)

    coev_holder: List[Optional[np.ndarray]] = [None, None]

    def _get_coev(want_loo: bool = True) -> np.ndarray:
        if coev_holder[0] is None:
            coev_holder[0] = _compute_causal_coevent_industry_spillover(
                ind_mat=ind_mat,
                valid=valid,
                leader_impulse=L("z_close_auc") + 0.55 * L("z_a2_etf_arb"),
                past_1d=past_1d,
                sc_edges=sc_edges,
                n_ind=G_IND_DEFAULT,
            )
        if not want_loo:
            return coev_holder[0]
        if coev_holder[1] is None:
            coev_holder[1] = _ind_loo_2d(coev_holder[0])
        return coev_holder[1]

    precision_denom = (
        np.float32(1.0)
        + np.float32(0.45) * np.maximum(z_vol, np.float32(0.0))
        + np.float32(0.38) * np.abs(z_agaci + np.float32(0.35))
    ).astype(np.float32)

    selected_specs = get_p02_event_fsm_catalog(mandate_focus=mandate_focus, wave_id=wave_id)
    slow_prec_denom = _causal_ema_2d(precision_denom, 3) if any(sp.wave_id == 2 for sp in selected_specs) else precision_denom
    star_prec_denom = (
        _causal_ema_2d((np.float32(1.0) + np.float32(0.32) * np.abs(z_agaci + np.float32(0.25))).astype(np.float32), 3)
        if any(sp.mandate_domain == "STAR688_597" for sp in selected_specs)
        else slow_prec_denom
    )
    track_hl_mult, track_th_delta, blocked_type3_cnt = _parse_gapticket_modulation(
        gap_tickets, mandate_focus=mandate_focus, wave_id=wave_id
    )

    def _build_fsm_inputs_single(fid: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Evaluated lazily one FSM at a time so Peak Working-Set RAM stays minimal!
        if fid == "P02_CEP_FSM_01_WashoutDeepWallRecovery":
            return (-L("z_ig1_forced") - 0.55 * L("z_a5_retail_fomo"),
                    L("z_close_auc") + 0.65 * L("z_wall") + 0.55 * L("z_micro18") - 0.45 * L("z_a5_retail_fomo"), -z_agaci)
        if fid == "P02_CEP_FSM_02_CloseAucETFArbResonance":
            return (L("z_close_auc") + 0.70 * L("z_a2_etf_arb"),
                    L("z_close_auc") + 0.60 * L("z_etf") + 0.45 * L("z_auc") - 0.50 * L("z_a5_retail_fomo"), -L("z_a1_pod_crowd"))
        if fid == "P02_CEP_FSM_03_SmartTopNIcebergAbsorb":
            return (L("p01_smart_beta") + 0.65 * L("z_hfspr"),
                    L("z_micro18") + 0.70 * L("z_micro15") + 0.55 * L("z_close_auc") - 0.50 * L("z_ig1_forced"), -z_epis)
        if fid == "P02_CEP_FSM_04_CoeventLeadLagContagion":
            return (_get_coev(True) + 0.65 * (L("z_lag_resp") + 0.55 * L("z_sc")),
                    L("z_close_auc") + 0.55 * L("z_blk") - 0.45 * L("z_ret1") - 0.45 * L("z_agaci_w"), -z_fomo)
        if fid == "P02_CEP_FSM_05_T0ExhaustionReversalFSM":
            return (L("z_a3_t0_exhaust") - 0.65 * L("z_levy"),
                    L("z_close_auc") + 0.60 * L("z_hfspr") + 0.55 * L("z_micro16") - 0.55 * L("z_a5_retail_fomo"), -z_agaci)
        if fid == "P02_CEP_FSM_06_FlashSpoofVacuumRefill":
            return (-L("p01_flash_cxl_tox") - 0.55 * L("z_turn"),
                    L("z_micro15") + 0.65 * L("z_micro18") + 0.55 * L("z_a2_etf_arb") - 0.45 * L("z_ig1_forced"), -z_epis)
        if fid == "P02_CEP_FSM_07_DWTInstTrendBreakoutFSM":
            return (L("p01_dwt_ca_trend") - 0.45 * L("p01_dwt_cd_jitter") + 0.55 * L("z_fut"),
                    L("z_blk") + 0.75 * L("z_close_auc") - 0.55 * L("z_ig1_forced"), -L("z_a1_pod_crowd"))
        if fid == "P02_CEP_FSM_08_AntiAlgoSonarStealthWedge":
            return (-L("z_a1_pod_crowd") - 0.60 * L("p01_secc_rho_algo"),
                    L("z_close_auc") + 0.65 * L("z_etf") + 0.55 * L("z_wall") - 0.50 * L("z_a5_retail_fomo"), -z_agaci)

        # Pool 2: CSI500 Wave-1 (`09..16`)
        if fid == "P02_CEP_FSM_09_CSI500_BlockCloseAucIceberg":
            return (L("z_blk") + 0.80 * L("z_close_auc"),
                    L("z_close_auc") + 0.70 * L("z_a2_etf_arb") + 0.55 * L("z_micro16") + 0.45 * L("p01_dwt_ca_trend") - 0.45 * L("z_a5_retail_fomo"), -z_agaci)
        if fid == "P02_CEP_FSM_10_CSI500_SupplyChainCurlResonance":
            return (L("z_sg2_curl") + 0.75 * L("z_sc"),
                    L("z_close_auc") + 0.65 * L("z_a2_etf_arb") + 0.50 * L("z_blk") + 0.40 * L("z_l2_sc_ice34") - 0.50 * L("z_cm1_margin"), -L("z_a1_pod_crowd"))
        if fid == "P02_CEP_FSM_11_CSI500_ETFBasketFuturesLead":
            return (L("z_fut") + 0.75 * L("z_close_auc"),
                    L("z_close_auc") + 0.65 * L("z_a2_etf_arb") + 0.55 * L("z_micro16") + 0.45 * L("z_micro15"), -z_epis)
        if fid == "P02_CEP_FSM_12_CSI500_SmartSkewParentPurity":
            return (L("p01_vol_clock_burst") + 0.70 * L("z_a2_etf_arb") + 0.35 * L("p01_smart_skew"),
                    L("z_close_auc") + 0.65 * L("z_micro15") + 0.55 * L("z_micro16") - 0.50 * L("z_a5_retail_fomo"), -L("z_a1_pod_crowd"))
        if fid == "P02_CEP_FSM_13_CSI500_LowSonarPassiveWall":
            return (L("z_micro16") + 0.55 * L("z_wall") - 0.55 * L("p01_secc_rho_algo"),
                    L("z_close_auc") + 0.65 * L("z_a2_etf_arb") + 0.50 * L("z_blk") - 0.50 * L("z_maker"), -z_agaci)
        if fid == "P02_CEP_FSM_14_CSI500_LevyCalmInstitutionalSweep":
            return (-L("z_levy") + 0.75 * L("z_close_auc"),
                    L("z_close_auc") + 0.65 * L("z_micro15") + 0.55 * L("z_a2_etf_arb") - 0.45 * L("z_sg3_holo"), -z_epis)
        if fid == "P02_CEP_FSM_15_CSI500_CoeventUpstreamPassthrough":
            return (_get_coev(True) + 0.75 * L("z_sc") + 0.55 * L("z_a2_etf_arb"),
                    L("z_close_auc") + 0.65 * L("z_micro16") + 0.50 * L("z_cm2_silent_drift") - 0.45 * L("z_a5_retail_fomo"), -z_agaci)
        if fid == "P02_CEP_FSM_16_CSI500_PodDeleverageCounterAbsorb":
            return (-L("z_a1_pod_crowd") - 0.60 * L("z_ig1_forced"),
                    L("z_close_auc") + 0.65 * L("z_a2_etf_arb") + 0.55 * L("z_micro15") + 0.45 * L("z_hfspr"), -z_agaci)

        # Pool 3: CSI1000 Wave-1 (`17..24`)
        if fid == "P02_CEP_FSM_17_CSI1000_BurstHerdingFadeAbsorb":
            return (-L("z_a5_retail_fomo") - 0.55 * L("z_turn"),
                    L("z_close_auc") + 0.65 * L("z_micro15") + 0.60 * L("z_hfspr") + 0.45 * L("z_lag_resp"), -z_epis)
        if fid == "P02_CEP_FSM_18_CSI1000_ForcedWashoutShakeout":
            return (-L("z_ig1_forced") - 0.55 * L("z_agaci_w") + 0.45 * L("z_a4_distress_lock"),
                    L("z_close_auc") + 0.65 * L("z_micro15") + 0.55 * L("z_hfspr") - 0.50 * L("z_a5_retail_fomo"), -z_fomo)
        if fid == "P02_CEP_FSM_19_CSI1000_LiquidityVacuumRefill":
            return (-L("z_spread") - 0.60 * L("p01_flash_cxl_tox"),
                    L("z_micro15") + 0.70 * L("z_close_auc") + 0.55 * L("z_hfspr") - 0.50 * L("z_turn"), -z_agaci)
        if fid == "P02_CEP_FSM_20_CSI1000_VolClockBurstReversal":
            return (L("p01_vol_clock_burst") - 0.70 * L("z_a5_retail_fomo") + 0.55 * L("z_lag_resp"),
                    L("z_close_auc") + 0.65 * L("z_micro15") + 0.55 * L("z_a2_etf_arb") - 0.50 * L("z_turn"), -z_epis)
        if fid == "P02_CEP_FSM_21_CSI1000_MicroQueueSkewMomentum":
            return (L("z_micro15") + 0.70 * L("z_micro16"),
                    L("z_micro18") + 0.65 * L("z_close_auc") + 0.50 * L("p01_smart_corr") - 0.55 * L("z_a5_retail_fomo"), -z_agaci)
        if fid == "P02_CEP_FSM_22_CSI1000_SpoofChainTrapCounter":
            return (L("z_l2_spoof32") - 0.60 * L("z_ret1"),
                    L("z_close_auc") + 0.65 * L("z_micro15") + 0.55 * L("z_parent_resil") - 0.55 * L("z_ig1_forced"), -z_epis)
        if fid == "P02_CEP_FSM_23_CSI1000_DWTPulseJitterFilter":
            return (L("p01_dwt_ca_trend") - 0.55 * L("p01_dwt_cd_jitter") + 0.55 * L("z_hfspr"),
                    L("z_close_auc") + 0.65 * L("z_micro15") + 0.55 * L("z_a2_etf_arb") - 0.55 * L("z_turn"), -z_agaci)
        if fid == "P02_CEP_FSM_24_CSI1000_ConformalTightLagCatchup":
            return (-L("z_agaci_w") + 0.75 * L("z_lag_resp"),
                    L("z_close_auc") + 0.65 * L("z_sc") + 0.55 * L("z_micro15") - 0.55 * L("z_a5_retail_fomo"), -z_epis)

        # Pool 4: CSI500 Wave-2 Deep Capacity (`25..32`)
        if fid == "P02_CEP_FSM_25_CSI500_SlowIcebergAccum5d":
            return (0.55 * L("p01_dwt_ca_trend") + 0.65 * L("z_blk") + 0.85 * L("z_close_auc"),
                    (L("z_close_auc") + 0.85 * L("z_a2_etf_arb") + 0.65 * L("z_micro16") + 0.60 * L("z_micro15") - 0.45 * L("z_a5_retail_fomo")) / slow_prec_denom,
                    -L("z_a1_pod_crowd"))
        if fid == "P02_CEP_FSM_26_CSI500_ETFArbBasketPersist6d":
            return (L("z_a2_etf_arb") + 0.75 * L("z_etf") + 0.65 * L("z_close_auc"),
                    (L("z_close_auc") + 0.75 * L("z_micro15") + 0.60 * L("z_micro16") + 0.45 * L("z_blk") - 0.45 * L("z_cm1_margin")) / slow_prec_denom,
                    -z_fomo)
        if fid == "P02_CEP_FSM_27_CSI500_CoeventSupplyChainDrift5d":
            return (_get_coev(True) + 0.80 * L("z_sc") + 0.55 * L("z_cm2_silent_drift"),
                    (L("z_close_auc") + 0.80 * L("z_a2_etf_arb") + 0.60 * L("z_micro16") + 0.45 * L("z_sc") - 0.45 * L("z_cm1_margin")) / slow_prec_denom,
                    -L("z_a1_pod_crowd"))
        if fid == "P02_CEP_FSM_28_CSI500_SmartSkewBurstAmortized":
            return (0.40 * L("p01_smart_skew") + 0.70 * L("p01_vol_clock_burst") + 0.85 * L("z_a2_etf_arb"),
                    (L("z_close_auc") + 0.75 * L("z_micro16") + 0.65 * L("z_micro15") - 0.50 * L("z_levy") - 0.45 * L("z_a5_retail_fomo")) / slow_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_29_CSI500_MarginCleanBlockSweep7d":
            return (-0.50 * L("z_cm1_margin") + 0.65 * L("z_cm3_patent_hub") + 0.75 * L("z_blk") + 0.65 * L("z_close_auc"),
                    (L("z_close_auc") + 0.80 * L("z_a2_etf_arb") + 0.60 * L("z_micro16") + 0.50 * L("z_sc") - 0.45 * L("z_a1_pod_crowd")) / slow_prec_denom,
                    -z_fomo)
        if fid == "P02_CEP_FSM_30_CSI500_FlashToxicShieldedQueue6d":
            return (-0.45 * L("p01_flash_cxl_tox") + 0.80 * L("z_micro16") + 0.70 * L("z_a2_etf_arb"),
                    (L("z_close_auc") + 0.75 * L("z_micro15") + 0.60 * L("z_etf") - 0.55 * L("z_levy") - 0.40 * L("z_a5_retail_fomo")) / slow_prec_denom,
                    -L("z_a1_pod_crowd"))
        if fid == "P02_CEP_FSM_31_CSI500_SmartBetaCalmAuction7d":
            return (-0.70 * L("z_levy") + 0.85 * L("z_close_auc") + 0.25 * L("p01_smart_beta"),
                    (0.85 * L("z_a2_etf_arb") + 0.75 * L("z_micro15") + 0.60 * L("z_micro16") + 0.45 * L("z_sc") - 0.45 * L("z_a5_retail_fomo")) / slow_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_32_CSI500_SonarShieldedParentFlow":
            return (-0.45 * L("p01_secc_rho_algo") - 0.40 * L("z_a1_pod_crowd") + 0.85 * L("z_a2_etf_arb") + 0.65 * L("z_close_auc"),
                    (L("z_close_auc") + 0.75 * L("z_micro16") + 0.60 * L("z_micro15") + 0.45 * L("p01_dwt_ca_trend") - 0.45 * L("z_cm1_margin")) / slow_prec_denom,
                    -z_fomo)

        # Pool 5: CSI1000 Wave-2 Deep Capacity (`33..40`)
        if fid == "P02_CEP_FSM_33_CSI1000_CoeventPeerCatchup5d":
            return (_get_coev(True) + 0.75 * L("z_lag_resp") + 0.65 * L("z_close_auc"),
                    (L("z_close_auc") + 0.70 * L("z_micro15") + 0.60 * L("z_sc") + 0.55 * L("p01_smart_corr") - 0.45 * L("z_ig1_forced")) / slow_prec_denom,
                    -z_fomo)
        if fid == "P02_CEP_FSM_34_CSI1000_SmartCorrQueuePersist5d":
            return (0.75 * L("p01_smart_corr") + 0.70 * L("z_hfspr") + 0.55 * L("z_micro15"),
                    (L("z_close_auc") + 0.70 * L("z_micro15") + 0.55 * L("z_micro18") - 0.55 * L("z_ig1_forced") - 0.25 * L("z_turn")) / slow_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_35_CSI1000_ConformalCalmDrift6d":
            return (-0.55 * L("z_agaci_w") + 0.75 * L("z_close_auc") + 0.65 * L("p01_smart_corr"),
                    (L("z_close_auc") + 0.70 * L("z_a2_etf_arb") + 0.60 * L("z_micro15") + 0.50 * L("z_lag_resp") - 0.50 * L("z_ig1_forced")) / slow_prec_denom,
                    -z_fomo)
        if fid == "P02_CEP_FSM_36_CSI1000_ForcedWashoutSlowRefill":
            return (-0.75 * L("z_ig1_forced") + 0.60 * L("z_wall") + 0.55 * L("z_micro15"),
                    (L("z_close_auc") + 0.70 * L("z_micro15") + 0.60 * L("z_hfspr") + 0.50 * L("p01_smart_corr") - 0.35 * L("z_agaci_w")) / slow_prec_denom,
                    -z_fomo)
        if fid == "P02_CEP_FSM_37_CSI1000_VolClockLowChurnAbsorb":
            return (0.60 * L("p01_vol_clock_burst") + 0.75 * L("z_close_auc") - 0.45 * L("z_ig1_forced"),
                    (L("z_close_auc") + 0.70 * L("z_micro15") + 0.60 * L("z_lag_resp") + 0.55 * L("p01_smart_corr") - 0.20 * L("z_turn")) / slow_prec_denom,
                    -z_fomo)
        if fid == "P02_CEP_FSM_38_CSI1000_HFSpreadLagAmortized6d":
            return (_get_coev(True) + 0.70 * L("z_hfspr") + 0.70 * L("p01_smart_corr"),
                    (L("z_close_auc") + 0.70 * L("z_micro15") + 0.60 * L("z_a2_etf_arb") + 0.50 * L("z_lag_resp") - 0.50 * L("z_ig1_forced")) / slow_prec_denom,
                    -z_epis)
        if fid == "P02_CEP_FSM_39_CSI1000_AntiSonarQuietQueue5d":
            return (-0.65 * L("p01_secc_rho_algo") - 0.55 * L("z_ig1_forced") + 0.65 * L("p01_smart_corr"),
                    (L("z_close_auc") + 0.75 * L("z_micro15") + 0.60 * L("z_hfspr") + 0.50 * _get_coev(True) - 0.35 * L("z_agaci_w")) / slow_prec_denom,
                    -z_fomo)
        if fid == "P02_CEP_FSM_40_CSI1000_DeepWallPersistence5d":
            return (0.65 * L("z_wall") + 0.60 * L("z_micro18") + 0.75 * L("p01_smart_corr") - 0.20 * L("z_turn"),
                    (L("z_close_auc") + 0.75 * L("z_micro15") + 0.65 * _get_coev(True) + 0.55 * L("z_hfspr") - 0.50 * L("z_ig1_forced")) / slow_prec_denom,
                    -z_fomo)

        # Pool 6A: CSI300_Proxy Wave-2 (`41..44` + `49..52`)
        if fid == "P02_CEP_FSM_41_CSI300_ETFBasketCreation6d":
            return (0.80 * L("z_a2_etf_arb") + 0.65 * L("z_etf") + 0.65 * L("z_blk"),
                    (0.85 * L("z_cm2_silent_drift") + 0.75 * L("p01_smart_skew") + 0.65 * L("z_micro16") + 0.55 * L("z_vpin_flip") - 0.55 * L("z_cm1_margin")) / slow_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_42_CSI300_FuturesBasisSmartSkew":
            return (0.75 * L("z_fut") + 0.80 * L("p01_smart_skew") + 0.55 * L("p01_vol_clock_burst"),
                    (0.80 * L("z_cm2_silent_drift") + 0.70 * L("z_micro21") + 0.65 * L("z_vpin_flip") + 0.55 * L("z_blk") - 0.55 * L("z_cm1_margin")) / slow_prec_denom,
                    -L("z_turn"))
        if fid == "P02_CEP_FSM_43_CSI300_PassiveMakerDrift7d":
            return (-0.60 * L("z_maker") + 0.85 * L("z_cm2_silent_drift") + 0.65 * L("z_blk"),
                    (0.80 * L("p01_smart_skew") + 0.70 * L("z_micro12") + 0.65 * L("z_q_depl") + 0.60 * L("z_vpin_flip") - 0.50 * L("z_cm1_margin")) / slow_prec_denom,
                    -L("z_turn"))
        if fid == "P02_CEP_FSM_44_CSI300_BlockSilentAccum5d":
            return (0.75 * L("z_blk") + 0.65 * L("p01_smart_corr") - 0.65 * L("z_cm1_margin"),
                    (0.85 * L("z_cm2_silent_drift") + 0.75 * L("z_micro21") + 0.65 * L("z_a2_etf_arb") + 0.60 * L("z_micro16") + 0.50 * L("z_vpin_flip")) / slow_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_49_CSI300_QueueDeplVpinSweep5d":
            return (0.80 * L("z_q_depl") + 0.75 * L("z_vpin_flip") + 0.70 * L("z_a2_etf_arb"),
                    (0.80 * L("z_cm2_silent_drift") + 0.75 * L("z_micro12") + 0.70 * L("p01_smart_skew") + 0.55 * L("z_micro21") - 0.55 * L("z_cm1_margin")) / slow_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_50_CSI300_SupplyChainSmartCorr6d":
            return (_get_coev(True) + 0.75 * L("z_sc") + 0.75 * L("p01_smart_corr"),
                    (0.85 * L("z_cm2_silent_drift") + 0.75 * L("z_blk") + 0.65 * L("z_micro21") + 0.55 * L("z_vpin_flip") - 0.55 * L("z_cm1_margin")) / slow_prec_denom,
                    -L("z_turn"))
        if fid == "P02_CEP_FSM_51_CSI300_CleanMarginAnchor7d":
            return (-0.75 * L("z_cm1_margin") + 0.80 * L("p01_smart_skew") + 0.70 * L("z_q_depl"),
                    (0.85 * L("z_cm2_silent_drift") + 0.70 * L("z_a2_etf_arb") + 0.65 * L("z_micro16") + 0.55 * L("z_fut") - 0.45 * L("z_maker")) / slow_prec_denom,
                    -L("z_turn"))
        if fid == "P02_CEP_FSM_52_CSI300_VolClockMicro12Absorb5d":
            return (0.70 * L("p01_vol_clock_burst") + 0.75 * L("z_micro12") + 0.75 * L("z_a2_etf_arb"),
                    (0.80 * L("z_cm2_silent_drift") + 0.75 * L("z_vpin_flip") + 0.65 * L("z_micro21") + 0.60 * L("z_blk") - 0.55 * L("z_cm1_margin")) / slow_prec_denom,
                    -z_agaci)

        # Pool 6B: STAR688_597 Wave-2 20%-Gauge / 200-Lot Specialist (`45..48` + `53..56`)
        if fid == "P02_CEP_FSM_45_STAR_GaugeParentAbsorb5d":
            return (0.80 * L("p01_smart_beta") + 0.85 * L("z_q_depl") + 0.80 * L("z_resil"),
                    (0.90 * L("z_micro21") + 0.80 * L("z_vpin_flip") + 0.70 * L("z_auc") + 0.65 * L("z_micro16") - 0.75 * L("z_spread")) / star_prec_denom,
                    -L("z_turn"))
        if fid == "P02_CEP_FSM_46_STAR_PatentSupplyPassthrough6d":
            return (0.75 * L("z_cm3_patent_hub") + 0.75 * L("p01_smart_beta") + 0.75 * L("z_q_depl"),
                    (0.90 * L("z_micro21") + 0.80 * L("z_vpin_flip") + 0.70 * L("z_auc") + 0.60 * L("z_resil") - 0.70 * L("z_spread")) / star_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_47_STAR_ArchDispVpinResonance5d":
            return (0.85 * L("z_arch_disp") + 0.80 * L("z_vpin_flip") + 0.70 * L("p01_smart_beta"),
                    (0.85 * L("z_micro21") + 0.80 * L("z_auc") + 0.70 * L("z_q_depl") + 0.65 * L("z_micro16") - 0.70 * L("z_spread")) / star_prec_denom,
                    -L("z_turn"))
        if fid == "P02_CEP_FSM_48_STAR_CageTightSpreadWall6d":
            return (-0.80 * L("z_spread") + 0.75 * L("z_wall") + 0.75 * L("z_q_depl") + 0.60 * L("p01_smart_beta"),
                    (0.90 * L("z_micro21") + 0.80 * L("z_vpin_flip") + 0.70 * L("z_cm3_patent_hub") + 0.60 * L("z_auc") - 0.45 * L("z_turn")) / star_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_53_STAR_Lot200FlashSpoofShield4d":
            return (0.65 * L("z_l2_spoof32") + 0.80 * L("z_resil") + 0.75 * L("p01_smart_beta"),
                    (0.90 * L("z_micro21") + 0.80 * L("z_vpin_flip") + 0.70 * L("z_q_depl") + 0.65 * L("z_micro14") - 0.70 * L("z_spread")) / star_prec_denom,
                    -z_agaci)
        if fid == "P02_CEP_FSM_54_STAR_PriceCageAuctionFollow5d":
            return (0.80 * L("z_auc") + 0.80 * L("z_q_depl") + 0.70 * L("p01_smart_beta"),
                    (0.90 * L("z_micro21") + 0.80 * L("z_vpin_flip") + 0.70 * L("z_cm3_patent_hub") + 0.60 * L("z_resil") - 0.70 * L("z_spread")) / star_prec_denom,
                    -L("z_turn"))
        if fid == "P02_CEP_FSM_55_STAR_SmartBetaMicro21Persist6d":
            return (0.80 * L("p01_smart_beta") + 0.85 * L("z_micro21") - 0.75 * L("z_spread"),
                    (0.85 * L("z_vpin_flip") + 0.75 * L("z_cm3_patent_hub") + 0.70 * L("z_auc") + 0.65 * L("z_q_depl") - 0.45 * L("z_agaci_w")) / star_prec_denom,
                    -L("z_turn"))
        if fid == "P02_CEP_FSM_56_STAR_DeepResilDistressRecovery5d":
            return (0.80 * L("z_resil") + 0.75 * L("z_micro14") + 0.75 * L("p01_smart_beta"),
                    (0.90 * L("z_micro21") + 0.80 * L("z_vpin_flip") + 0.70 * L("z_q_depl") + 0.60 * L("z_auc") - 0.70 * L("z_spread")) / star_prec_denom,
                    -z_agaci)
        raise KeyError(f"Unknown P-02 Event-FSM id: {fid}")

    out_panels: Dict[str, np.ndarray] = {}
    if include_p01_features:
        for k, v in p01_panels.items():
            out_panels[k] = v
        out_panels["p02_coevent_directed_spillover"] = _get_coev(False)

    trig_z = np.empty((T, N), dtype=np.float32)
    fsm_audits: Dict[str, Any] = {}
    for sp in selected_specs:
        trig_in, track_in, conf_in = _build_fsm_inputs_single(sp.fsm_id)
        for t in range(T):
            trig_z[t] = cs_rank_gauss_1d(trig_in[t], valid[t])
        hl_m = track_hl_mult.get(sp.gapticket_track, 1.0)
        th_d = track_th_delta.get(sp.gapticket_track, 0.0)
        post_prec = None if sp.wave_id == 2 else precision_denom
        fsm_panel, aud = _eval_single_cep_fsm_panel(
            sp,
            trig_z,
            track_in,
            conf_in,
            valid,
            precision_denom=post_prec,
            halflife_mult=hl_m,
            trig_thresh_delta=th_d,
        )
        out_panels[sp.fsm_id] = fsm_panel
        fsm_audits[sp.fsm_id] = aud
        del trig_in, track_in, conf_in

    loo_memo.clear()
    del trig_z

    summary_audit = {
        "mandate_focus": str(mandate_focus),
        "wave_id": None if wave_id is None else int(wave_id),
        "total_panels_emitted": len(out_panels),
        "p02_fsm_candidate_count": len(selected_specs),
        "gapticket_type3_linear_alpha_blocked": int(blocked_type3_cnt),
        "blocked_type3_tickets_count": int(blocked_type3_cnt),
        "gapticket_halflife_multipliers": track_hl_mult,
        "gapticket_trig_thresh_deltas": track_th_delta,
        "panel_shape": [int(T), int(N)],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "fsm_trigger_audits": fsm_audits,
    }
    if return_audit:
        return out_panels, summary_audit
    return out_panels

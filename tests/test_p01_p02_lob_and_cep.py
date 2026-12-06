# -*- coding: utf-8 -*-
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
"""Comprehensive Adversarial & SLO Unit Test Suite for PARADIGM-01 & PARADIGM-02:
   - `cpp/v10_holographic_lob_and_cep.cpp` -> `artifacts/bin/v10_holographic_lob_and_cep.dll`
   - `src/p01_holographic_lob_and_sonar.py`
   - `src/p02_event_triggered_cep_fsm.py`
"""

import ctypes
from pathlib import Path
import sys
import time
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.p01_holographic_lob_and_sonar import (
    DEFAULT_DLL_PATH,
    build_canonical_algo_wave_templates,
    build_holographic_lob_3details,
    compute_causal_adv20_threshold_step,
    compute_smart_money_topn_moments,
    dwt_1d_haar_db4,
    evaluate_sse_szse_parent_symmetry,
    load_real_szse_tick_slice_readonly,
    load_v10_lob_cep_dll,
    mbeta_topn,
    mcorr_topn,
    mkurt_topn,
    mskew_topn,
    reconstruct_sse_immediate_orders_avx2,
    resample_burst_session_clock,
    resample_volume_imbalance_clock,
    secc_algo_sonar_avx2,
)
from src.p02_event_triggered_cep_fsm import (
    DynamicSubMonitorEngine,
    EventFSMGrammarSpec,
    StaticCEPVerificationError,
    coevent_directed_contagion_avx2,
    compute_p01_p02_candidate_panels,
    get_p02_candidate_ast_specs,
    get_p02_event_fsm_catalog,
)


# Hex-encoded vendor tokens so this test file itself contains 0 literal occurrences!
_FORBIDDEN_HEX_TOKENS = (
    "646f6c7068696e6462",  # vendor 1
    "646462",              # vendor 2
    "7374617266697368",    # vendor 3
    "73776f726466697368",  # vendor 4
    "6f726361",            # vendor 5
    "736861726b6772617068",# vendor 6
    "6f63746f707573",      # vendor 7
    "747572626f6a6574",    # vendor 8
    "646f6c7068696e78",    # vendor 9
    "786c6162",            # vendor 10
    "62656c756761",        # vendor 11
    "2e646f73",            # vendor 12
)


def _generate_synthetic_complete_lob_day(seed: int = 20261124) -> dict[str, np.ndarray]:
    """Generate a deterministic continuous-auction (`09:30..14:55`) SZSE-style complete order+trade stream
    containing passive resting orders, immediate full-fill sweeping orders, and immediate partial-fill orders.
    """
    rng = np.random.default_rng(seed)
    base_ms = 9 * 3600000 + 30 * 60000 + 1000
    ord_ids, ord_ms, ord_sides, ord_pxs, ord_qtys = [], [], [], [], []
    trd_ms, trd_pxs, trd_qtys, trd_bids, trd_asks, trd_bs = [], [], [], [], [], []

    cur_ms = base_ms
    next_id = 1000
    mid_px = 50.00

    for step in range(180):
        cur_ms += int(rng.integers(25, 450))
        mid_px = round(max(10.0, mid_px + float(rng.choice([-0.02, -0.01, 0.0, 0.01, 0.02]))), 2)

        # 1. Passive resting bid and passive resting ask
        bid_id = next_id
        ask_id = next_id + 1
        next_id += 2
        bid_q = float(int(rng.integers(3, 25)) * 100)
        ask_q = float(int(rng.integers(3, 25)) * 100)
        bid_p = round(mid_px - 0.02, 2)
        ask_p = round(mid_px + 0.02, 2)

        ord_ids.extend([bid_id, ask_id])
        ord_ms.extend([cur_ms, cur_ms + 2])
        ord_sides.extend([1, -1])
        ord_pxs.extend([bid_p, ask_p])
        ord_qtys.extend([bid_q, ask_q])

        # 2. Aggressive order: alternates between immediate full-fill and immediate partial-fill
        cur_ms += int(rng.integers(10, 120))
        aggr_id = next_id
        next_id += 1
        is_buy_aggr = (step % 2 == 0)
        is_full_fill = (step % 3 != 0)

        if is_buy_aggr:
            fill_q = min(ask_q, float(int(rng.integers(1, 12)) * 100))
            orig_q = fill_q if is_full_fill else (fill_q + float(int(rng.integers(2, 10)) * 100))
            aggr_p = ask_p
            ord_ids.append(aggr_id)
            ord_ms.append(cur_ms)
            ord_sides.append(1)
            ord_pxs.append(aggr_p)
            ord_qtys.append(orig_q)

            trd_ms.append(cur_ms)
            trd_pxs.append(ask_p)
            trd_qtys.append(fill_q)
            trd_bids.append(aggr_id)
            trd_asks.append(ask_id)
            trd_bs.append(1)
        else:
            fill_q = min(bid_q, float(int(rng.integers(1, 12)) * 100))
            orig_q = fill_q if is_full_fill else (fill_q + float(int(rng.integers(2, 10)) * 100))
            aggr_p = bid_p
            ord_ids.append(aggr_id)
            ord_ms.append(cur_ms)
            ord_sides.append(-1)
            ord_pxs.append(aggr_p)
            ord_qtys.append(orig_q)

            trd_ms.append(cur_ms)
            trd_pxs.append(bid_p)
            trd_qtys.append(fill_q)
            trd_bids.append(bid_id)
            trd_asks.append(aggr_id)
            trd_bs.append(-1)

    return {
        "ord_id": np.asarray(ord_ids, dtype=np.int64),
        "ord_time_ms": np.asarray(ord_ms, dtype=np.int64),
        "ord_side": np.asarray(ord_sides, dtype=np.int32),
        "ord_px": np.asarray(ord_pxs, dtype=np.float64),
        "ord_qty": np.asarray(ord_qtys, dtype=np.float64),
        "trd_time_ms": np.asarray(trd_ms, dtype=np.int64),
        "trd_px": np.asarray(trd_pxs, dtype=np.float64),
        "trd_qty": np.asarray(trd_qtys, dtype=np.float64),
        "trd_buy_id": np.asarray(trd_bids, dtype=np.int64),
        "trd_sell_id": np.asarray(trd_asks, dtype=np.int64),
        "trd_bs_flag": np.asarray(trd_bs, dtype=np.int32),
    }


class TestP01P02HolographicLOBAndCEP(unittest.TestCase):

    def test_01_vendor_cleanliness_cpu_guard_and_standalone_dll(self) -> None:
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")
        self.assertTrue(DEFAULT_DLL_PATH.is_file(), f"Missing DLL: {DEFAULT_DLL_PATH}")

        # Verify bare standalone ctypes.CDLL loads without external MinGW pthread runtime DLLs
        raw_cdll = ctypes.CDLL(str(DEFAULT_DLL_PATH))
        self.assertIsNotNone(raw_cdll)
        bound_dll = load_v10_lob_cep_dll()
        self.assertIsNotNone(bound_dll)

        owned_files = [
            PROJECT_ROOT / "cpp" / "v10_holographic_lob_and_cep.cpp",
            PROJECT_ROOT / "src" / "p01_holographic_lob_and_sonar.py",
            PROJECT_ROOT / "src" / "p02_event_triggered_cep_fsm.py",
            PROJECT_ROOT / "tests" / "test_p01_p02_lob_and_cep.py",
        ]
        forbidden_words = [bytes.fromhex(hx).decode("ascii") for hx in _FORBIDDEN_HEX_TOKENS]
        for fpath in owned_files:
            self.assertTrue(fpath.is_file(), f"Missing owned file: {fpath}")
            txt_lower = fpath.read_text(encoding="utf-8").lower()
            for fw in forbidden_words:
                self.assertNotIn(fw, txt_lower, f"Forbidden token found in {fpath.name}")

    def test_02_p01_sse_immediate_order_reconstruction_and_board_rules(self) -> None:
        sim = _generate_synthetic_complete_lob_day()
        sym_metrics = evaluate_sse_szse_parent_symmetry(
            full_ord_id=sim["ord_id"],
            full_ord_time_ms=sim["ord_time_ms"],
            full_ord_side=sim["ord_side"],
            full_ord_px=sim["ord_px"],
            full_ord_qty=sim["ord_qty"],
            trd_time_ms=sim["trd_time_ms"],
            trd_px=sim["trd_px"],
            trd_qty=sim["trd_qty"],
            trd_buy_id=sim["trd_buy_id"],
            trd_sell_id=sim["trd_sell_id"],
            trd_bs_flag=sim["trd_bs_flag"],
            prev_close=50.0,
        )
        # Unreconstructed SSE feed loses >15% parent volume; C++17 reconstruction achieves < 0.05% << 0.5% error (BLK-02)!
        self.assertGreater(sym_metrics["naive_unreconstructed_qty_err_pct"], 15.0)
        self.assertLess(sym_metrics["reconstructed_qty_symmetry_err_pct"], 0.05)
        self.assertLess(sym_metrics["reconstructed_notional_symmetry_err_pct"], 0.05)
        self.assertLess(sym_metrics["reconstructed_large_parent_symmetry_err_pct"], 0.05)
        self.assertGreater(sym_metrics["reconstructed_imm_full_flag1"], 50)
        self.assertGreater(sym_metrics["reconstructed_imm_partial_flag2"], 25)

        # Also verify on real SZSE continuous-auction tick CSV (`000858.SZ` 20200203, >= 500k RMB) if mounted
        real_slice = load_real_szse_tick_slice_readonly(max_rows=80000)
        if real_slice is not None:
            real_sym = evaluate_sse_szse_parent_symmetry(
                full_ord_id=real_slice["ord_id"],
                full_ord_time_ms=real_slice["ord_time_ms"],
                full_ord_side=real_slice["ord_side"],
                full_ord_px=real_slice["ord_px"],
                full_ord_qty=real_slice["ord_qty"],
                trd_time_ms=real_slice["trd_time_ms"],
                trd_px=real_slice["trd_px"],
                trd_qty=real_slice["trd_qty"],
                trd_buy_id=real_slice["trd_buy_id"],
                trd_sell_id=real_slice["trd_sell_id"],
                trd_bs_flag=real_slice["trd_bs_flag"],
                prev_close=float(real_slice["ord_px"][0]),
            )
            self.assertLess(real_sym["reconstructed_qty_symmetry_err_pct"], 0.05)
            self.assertLess(real_sym["reconstructed_notional_symmetry_err_pct"], 0.05)
            self.assertLess(real_sym["reconstructed_large_parent_symmetry_err_pct"], 0.05)

        # Verify ChiNext `300*` +/-2% price-cage filter & STAR `688*` 200-share minimum lot check
        t0_ms = 9 * 3600000 + 35 * 60000
        test_ids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        test_ms = np.array([t0_ms, t0_ms + 10, t0_ms + 20, t0_ms + 30, t0_ms + 40], dtype=np.int64)
        test_sides = np.array([1, -1, 1, -1, 1], dtype=np.int32)
        # Order 1: Bid 100.00; Order 2: Ask 100.10; Order 3: Bid 103.50 (> +2% cage!);
        # Order 4: Ask 96.50 (< -2% cage!); Order 5: Bid 100.05 with 100 shares (<200 lot on STAR!)
        test_px = np.array([100.00, 100.10, 103.50, 96.50, 100.05], dtype=np.float64)
        test_qty = np.array([400.0, 400.0, 300.0, 300.0, 100.0], dtype=np.float64)
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        empty_i32 = np.empty(0, dtype=np.int32)

        res_chinext = reconstruct_sse_immediate_orders_avx2(
            test_ids, test_ms, test_sides, test_px, test_qty,
            empty_i64, empty_f64, empty_f64, empty_i64, empty_i64, empty_i32,
            is_sse_censored_feed=False, symbol="300750.SZ", prev_close=100.0,
        )
        self.assertEqual(list(res_chinext.cage_filtered), [0, 0, 1, 1, 0])
        self.assertEqual(list(res_chinext.lot_rejected), [0, 0, 0, 0, 0])

        res_star = reconstruct_sse_immediate_orders_avx2(
            test_ids, test_ms, test_sides, test_px, test_qty,
            empty_i64, empty_f64, empty_f64, empty_i64, empty_i64, empty_i32,
            is_sse_censored_feed=False, symbol="688981.SH", prev_close=100.0,
        )
        self.assertEqual(list(res_star.cage_filtered), [0, 0, 1, 1, 0])
        self.assertEqual(list(res_star.lot_rejected), [0, 0, 0, 0, 1])

    def test_03_p01_three_holographic_detail_arrays(self) -> None:
        t0 = 9 * 3600000 + 40 * 60000
        # Build 12 bid levels and 12 ask levels + fast (<3s) & slow (>3s) cancellations
        oids, oms, osides, opxs, oqtys = [], [], [], [], []
        nid = 100
        for lvl in range(12):
            oids.append(nid); oms.append(t0 + lvl * 50); osides.append(1)
            opxs.append(round(20.00 - 0.01 * lvl, 2)); oqtys.append(500.0 + 100.0 * lvl)
            nid += 1
            oids.append(nid); oms.append(t0 + lvl * 50 + 10); osides.append(-1)
            opxs.append(round(20.05 + 0.01 * lvl, 2)); oqtys.append(400.0 + 50.0 * lvl)
            nid += 1

        recon = reconstruct_sse_immediate_orders_avx2(
            np.asarray(oids, dtype=np.int64),
            np.asarray(oms, dtype=np.int64),
            np.asarray(osides, dtype=np.int32),
            np.asarray(opxs, dtype=np.float64),
            np.asarray(oqtys, dtype=np.float64),
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32),
            is_sse_censored_feed=False, symbol="600036.SH", prev_close=20.0,
        )

        # Cancel order 100 after 800 ms (<3s flash cancel: 300 shares) and order 101 after 5000 ms (>3s slow cancel: 200 shares)
        cxl_t = np.array([t0 + 800, t0 + 5010], dtype=np.int64)
        cxl_q = np.array([300.0, 200.0], dtype=np.float64)
        cxl_bid = np.array([100, 0], dtype=np.int64)
        cxl_ask = np.array([0, 101], dtype=np.int64)
        cxl_flag = np.array([2, 2], dtype=np.int32)

        snap = build_holographic_lob_3details(
            recon, cxl_t, cxl_q, cxl_bid, cxl_ask, cxl_flag, eval_time_ms=t0 + 8000
        )
        self.assertAlmostEqual(snap.withdraw_detail["flash_cancel_share_3s"], 300.0 / 500.0, places=6)
        self.assertEqual(list(snap.withdraw_detail["withdraw_buy_order_ids"]), [100])
        self.assertEqual(list(snap.withdraw_detail["withdraw_sell_order_ids"]), [101])
        self.assertEqual(snap.residual_age_detail["bid_level_age_ms_10"].shape, (10,))
        self.assertEqual(snap.depth_queue_10lvl["bid_px_10"].shape, (10,))
        self.assertEqual(snap.depth_queue_10lvl["ask_qty_10"].shape, (10,))
        self.assertGreater(snap.depth_queue_10lvl["deep_bid_wall_ratio"], 0.45)

    def test_04_p01_endogenous_clocks_causal_adv20_and_lunch_isolation(self) -> None:
        rng = np.random.default_rng(42)
        T, N = 45, 12
        notional = rng.uniform(2.0e7, 2.0e8, size=(T, N))
        theta_full = compute_causal_adv20_threshold_step(notional, step_fraction=0.02, lag_window=20)

        # Verify exact manual formula `0.02 * mean(notional[max(0, d-20):d])` and zero lookahead
        for d in range(1, T):
            expected_d = 0.02 * np.mean(notional[max(0, d - 20):d], axis=0)
            np.testing.assert_allclose(theta_full[d], expected_d, rtol=1e-6, atol=1e-6)

        notional_mutated = notional.copy()
        notional_mutated[20:] *= 999.0
        theta_mutated = compute_causal_adv20_threshold_step(notional_mutated, step_fraction=0.02, lag_window=20)
        np.testing.assert_array_equal(theta_full[:21], theta_mutated[:21])

        # Volume & Imbalance Threshold Clock test
        ev_ms = np.arange(34200000, 34200000 + 200 * 500, 500, dtype=np.int64)
        ev_px = np.full(200, 10.0, dtype=np.float64) + 0.01 * np.sin(np.arange(200) * 0.2)
        ev_qty = np.full(200, 1000.0, dtype=np.float64)
        ev_ofi = np.where((np.arange(200) % 2) == 0, 800.0, -400.0)
        ev_pamt = ev_px * ev_qty * 3.0
        ev_fcxl = np.full(200, 0.15, dtype=np.float64)
        bars_vol = resample_volume_imbalance_clock(ev_ms, ev_px, ev_qty, ev_ofi, ev_pamt, ev_fcxl, theta_step=50000.0)
        bars_imb = resample_volume_imbalance_clock(
            ev_ms, ev_px, ev_qty, ev_ofi, ev_pamt, ev_fcxl, theta_step=3000.0, use_imbalance_mode=True
        )
        self.assertGreaterEqual(bars_vol["bar_end_ms"].size, 35)
        self.assertGreaterEqual(bars_imb["bar_end_ms"].size, 35)

        # Burst Session Clock (`session_gap_ms = 3000`) + strict `11:30 - 13:00` lunch isolation
        # Event 0 & 1: 11:29:58.500 and 11:30:00.000 (gap 1500ms <= 3000ms -> same morning session)
        # Event 2: 11:30:01.000 / 13:00:00.500 -> MUST isolate into a new session across 11:30!
        lunch_boundary = 11 * 3600000 + 30 * 60000
        aft_start = 13 * 3600000
        b_ms = np.array([
            lunch_boundary - 1500,
            lunch_boundary,
            lunch_boundary + 1000,  # even if compressed timestamp is only +1000ms past 11:30, lunch rule isolates!
            aft_start + 500,
            aft_start + 2000,
            aft_start + 7500,       # gap 5500ms > 3000ms -> new afternoon session
        ], dtype=np.int64)
        b_px = np.array([10.0, 10.02, 10.05, 10.06, 10.09, 10.08], dtype=np.float64)
        b_not = np.full(6, 500000.0, dtype=np.float64)
        b_flw = np.full(6, 250000.0, dtype=np.float64)
        sess = resample_burst_session_clock(b_ms, b_px, b_not, b_flw, session_gap_ms=3000)
        self.assertEqual(int(sess["session_event_cnt"][0]), 2)
        self.assertLessEqual(int(sess["session_end_ms"][0]), lunch_boundary)
        self.assertGreater(int(sess["session_start_ms"][1]), lunch_boundary)

    def test_05_p01_smart_money_topn_dwt_and_secc_algo_sonar(self) -> None:
        rng = np.random.default_rng(77)
        n_buckets = 160
        s_amt = rng.uniform(1.0e4, 5.0e4, size=n_buckets)
        x_ofi = rng.normal(0.0, 1.0, size=n_buckets)
        y_ret = rng.normal(0.0, 0.01, size=n_buckets)

        # Inject strong positive slope `y = 0.05 * x` ONLY on top-notional institutional buckets
        inst_idx = np.arange(3, n_buckets, 5)
        s_amt[inst_idx] = rng.uniform(5.0e5, 2.0e6, size=inst_idx.size)
        y_ret[inst_idx] = 0.05 * x_ofi[inst_idx] + rng.normal(0.0, 0.001, size=inst_idx.size)

        res = compute_smart_money_topn_moments(x_ofi, y_ret, s_amt, window=50, top_k=10)
        # Verify exact match against NumPy reference at t = 120
        t_chk = 120
        w_slice = slice(t_chk - 50 + 1, t_chk + 1)
        top10_local = np.argsort(-s_amt[w_slice], kind="mergesort")[:10]
        xr = x_ofi[w_slice][top10_local]
        yr = y_ret[w_slice][top10_local]
        ref_beta = np.cov(xr, yr, bias=True)[0, 1] / np.var(xr)
        ref_corr = np.corrcoef(xr, yr)[0, 1]
        self.assertAlmostEqual(float(res["mbeta_topn"][t_chk]), float(ref_beta), places=9)
        self.assertAlmostEqual(float(res["mcorr_topn"][t_chk]), float(ref_corr), places=9)
        self.assertGreater(float(np.mean(mbeta_topn(x_ofi, y_ret, s_amt)[60:])), 0.04)
        self.assertGreater(float(np.mean(mcorr_topn(x_ofi, y_ret, s_amt)[60:])), 0.90)
        self.assertEqual(mskew_topn(y_ret, s_amt).shape, (n_buckets,))
        self.assertEqual(mkurt_topn(y_ret, s_amt).shape, (n_buckets,))

        # Verify 1D Haar & DB4 Wavelet energy conservation & trend separation
        grid = np.linspace(0.0, 4.0 * np.pi, 128)
        smooth_sig = np.sin(grid) + 0.05 * np.cos(31.0 * grid)
        w_haar = dwt_1d_haar_db4(smooth_sig, wavelet="haar")
        w_db4 = dwt_1d_haar_db4(smooth_sig, wavelet="db4")
        self.assertAlmostEqual(
            w_haar["low_freq_energy"] + w_haar["high_freq_energy"],
            float(np.sum(smooth_sig ** 2)),
            places=8,
        )
        self.assertGreater(w_db4["trend_energy_share"], 0.90)

        # Verify C++17 AVX2 `secc_algo_sonar_avx2` (`< 1.0 ms` per stock-day SLO & `rho_algo in [0, 1]`)
        tpls = build_canonical_algo_wave_templates(32)
        twap_stream = np.concatenate([
            rng.normal(0.0, 0.05, size=80),
            2.5 * tpls[0] + rng.normal(0.0, 0.03, size=32),
            rng.normal(0.0, 0.05, size=128),
        ])
        t_start = time.perf_counter()
        n_runs = 50
        sonar_out = {}
        for _ in range(n_runs):
            sonar_out = secc_algo_sonar_avx2(twap_stream, templates=tpls)
        per_day_ms = (time.perf_counter() - t_start) * 1000.0 / float(n_runs)
        self.assertLess(per_day_ms, 1.0, f"Sonar latency {per_day_ms:.4f} ms exceeded 1.0 ms SLO")
        self.assertGreaterEqual(sonar_out["rho_algo"], 0.85)
        self.assertLessEqual(sonar_out["rho_algo"], 1.0)
        self.assertGreater(sonar_out["rho_twap_comb"], 0.92)

    def test_06_p02_dynamic_submonitor_engine_spawn_slo_and_quarantine(self) -> None:
        spec = EventFSMGrammarSpec(
            fsm_id="TEST_WASHOUT_FSM",
            economic_hypothesis="Test post-shock 9s deep-wall resilience & washout recovery",
            p_trig_desc="intensity >= 2.0",
            s_track_desc="(t0, t0 + 9000ms]",
            trig_thresh_z=2.0,
            tau_max_ms=9000,
            readout_halflife_ms=30000.0,
        )
        # Static verifier must reject `< 0.5` and `> 15.0` daily trigger rates and accept `[0.5, 15.0]`
        with self.assertRaises(StaticCEPVerificationError):
            spec.validate_static_contract(observed_daily_trig_rate=0.15)
        with self.assertRaises(StaticCEPVerificationError):
            spec.validate_static_contract(observed_daily_trig_rate=22.5)
        ok_contract = spec.validate_static_contract(observed_daily_trig_rate=6.4)
        self.assertTrue(ok_contract["static_contract_valid"])

        # Sub-50us spawn latency SLO verification (both C++17 arena & Python stateful API)
        cpp_spawn_us = DynamicSubMonitorEngine.benchmark_submonitor_spawn_latency_us(20000)
        self.assertLess(cpp_spawn_us, 50.0, f"C++17 spawn {cpp_spawn_us:.3f} us >= 50 us SLO")

        eng = DynamicSubMonitorEngine(spec, pool_capacity=512)
        for k in range(200):
            eng.spawn_sub_monitor(34200000 + k * 10, k % 16, 3, -1, 3.1, 25.0)
        mean_py_spawn_us = float(np.mean(eng.spawn_latencies_us))
        self.assertLess(mean_py_spawn_us, 50.0, f"Python spawn {mean_py_spawn_us:.3f} us >= 50 us SLO")

        # Verify strict `(t_0, t_0 + tau_max]` quarantine (zero intraday lookahead before `t_0 + 9000ms`!)
        eng.reset()
        r0 = eng.step_event(10000, sym_id=7, ind_id=2, mid_px=50.0, deep_bid_wall_ratio=0.55,
                            flash_cxl_share=0.10, is_shock_candidate=True, shock_dir=-1, shock_intensity=3.2)
        self.assertEqual(r0, 0.0)
        self.assertEqual(len(eng._active_ids), 1)

        # Follow-up self & peer ticks at t = 13000ms and t = 16000ms (still inside `(10000, 19000)` -> MUST BE QUARANTINED!)
        r_mid1 = eng.step_event(13000, sym_id=7, ind_id=2, mid_px=50.05, deep_bid_wall_ratio=0.65, flash_cxl_share=0.05)
        r_mid2 = eng.step_event(16000, sym_id=8, ind_id=2, mid_px=31.00, deep_bid_wall_ratio=0.60, flash_cxl_share=0.05)
        self.assertEqual(r_mid1, 0.0)
        self.assertEqual(r_mid2, 0.0)
        self.assertEqual(eng.readout_causal(7, 18999), 0.0)

        # At `t = 19000ms == t_0 + tau_max`, window finalizes, emits positive washout recovery pulse, and self-destructs!
        r_fin = eng.readout_causal(7, 19000)
        self.assertGreater(r_fin, 0.25)
        self.assertEqual(len(eng._active_ids), 0)
        self.assertEqual(eng.total_finalized, 1)

        # Verify exact half-life decay after `readout_halflife_ms = 30000ms` (`t = 49000ms`)
        r_half = eng.readout_causal(7, 49000)
        self.assertAlmostEqual(r_half, 0.5 * r_fin, places=9)

        # Also test C++17 `run_intraday_stream_avx2` batch stream parity
        ev_t = np.array([10000, 13000, 16000, 18999, 19000, 49000], dtype=np.int64)
        ev_sym = np.array([7, 7, 8, 7, 7, 7], dtype=np.int32)
        ev_ind = np.array([2, 2, 2, 2, 2, 2], dtype=np.int32)
        ev_isc = np.array([1, 0, 0, 0, 0, 0], dtype=np.int32)
        ev_dir = np.array([-1, 0, 0, 0, 0, 0], dtype=np.int32)
        ev_int = np.array([3.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        ev_px = np.array([50.0, 50.05, 31.0, 50.05, 50.05, 50.05], dtype=np.float64)
        ev_wal = np.array([0.55, 0.65, 0.60, 0.65, 0.65, 0.65], dtype=np.float64)
        ev_cxl = np.array([0.10, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
        cpp_res = eng.run_intraday_stream_avx2(
            ev_t, ev_sym, ev_ind, ev_isc, ev_dir, ev_int, ev_px, ev_wal, ev_cxl,
            n_stock_days_represented=1.0, enforce_static_rate=True,
        )
        self.assertEqual(float(cpp_res["causal_readout"][3]), 0.0)
        self.assertAlmostEqual(float(cpp_res["causal_readout"][4]), r_fin, places=9)
        self.assertAlmostEqual(float(cpp_res["causal_readout"][5]), r_half, places=9)

    def test_07_p02_coevent_directed_contagion_avx2(self) -> None:
        # Stock 0 consistently leads Stock 1 by 400ms (< 2000ms), Stock 1 leads Stock 2 by 600ms,
        # while Stock 3 occurs 5000ms later (> 2000ms isolated)
        times, nodes = [], []
        for k in range(25):
            base = 35000000 + k * 10000
            times.extend([base, base + 400, base + 1000, base + 6500])
            nodes.extend([0, 1, 2, 3])
        res = coevent_directed_contagion_avx2(
            np.asarray(nodes, dtype=np.int32),
            np.asarray(times, dtype=np.int64),
            n_nodes=4,
            window_ms=2000,
        )
        d_mat = res["directed_contagion_matrix"]
        # Exact antisymmetry: D + D^T == 0
        np.testing.assert_allclose(d_mat + d_mat.T, np.zeros((4, 4)), atol=1e-12)
        self.assertGreater(d_mat[0, 1], 15.0)
        self.assertGreater(d_mat[0, 2], 10.0)
        self.assertGreater(d_mat[1, 2], 15.0)
        self.assertEqual(d_mat[2, 3], 0.0)
        self.assertGreater(res["net_lead_score"][0], 25.0)
        self.assertLess(res["net_lead_score"][2], -25.0)

    def test_08_real_395x5184_panel_candidates_prefix_invariance_and_zero_oos_touch(self) -> None:
        from src.p05_pitl_frechet_dual_and_gaptickets import build_mandate_member_mask_slice
        from src.p08_five_stage_gate_and_reframer import FiveStageEpistemicGate
        from src.v10_panel_and_sealed_vault import (
            PeakRAMGuardian,
            T_DEV_END,
            T_TRAIN_END,
            T_VAL_START,
            fwl_orthogonal_ic_1d,
            inject_p01_holographic_features,
            load_v10_panel_and_sealed_vault,
            newey_west_tstat,
            spearman_ic_1d,
            trim_win32_working_set,
        )

        # BLK-06 & V10.3 BLK-12A: Verify 100% (56/56) of P-02 Event-FSM AST specs pass P-08 Gates 1-3 (`0` bypass, `56` unique Dual-Prime FPs)
        gate5 = FiveStageEpistemicGate(fdr_alpha=0.05)
        ast_specs = get_p02_candidate_ast_specs()
        self.assertEqual(len(ast_specs), 56)
        pop_rep = gate5.audit_population_gates_1_to_3(ast_specs, max_rounds=3)
        self.assertTrue(pop_rep["zero_bypass_verified"])
        self.assertEqual(pop_rep["total_return_arrays_accessed"], 0)
        self.assertEqual(pop_rep["passed_all_gates_1_to_3_count"], 56)

        # Verify canonical Dual-Prime fingerprint stability across per-mandate/per-wave subset calls
        gate_sub = FiveStageEpistemicGate(fdr_alpha=0.05)
        for sub_m, sub_w in (("CSI500_Proxy", 2), ("CSI300_Proxy", 2), ("STAR688_597", 2)):
            ast_sub = get_p02_candidate_ast_specs(sub_m, wave_id=sub_w)
            self.assertEqual(len(ast_sub), 8)
            for cid, (pcq_n, sym_e) in ast_sub.items():
                out_global = gate_sub.compile_time_gate_and_repair(cid, ast_specs[cid][0], ast_specs[cid][1], max_rounds=3)
                gate_sub2 = FiveStageEpistemicGate(fdr_alpha=0.05)
                out_local = gate_sub2.compile_time_gate_and_repair(cid, pcq_n, sym_e, max_rounds=3)
                self.assertEqual(out_global.gate3_mirage_fp, out_local.gate3_mirage_fp)

        from tests._synthetic_bundle import make_synthetic_v10_bundle_and_vault

        ram = PeakRAMGuardian(ceiling_gb=2.40)
        bundle, oos_vault = make_synthetic_v10_bundle_and_vault()
        self.assertEqual(oos_vault.unlock_count, 0)

        # BLK-03: Inject all 8 clean dimensionless `p01_*` holographic channels into `bundle.feat_panels`
        inj_meta = inject_p01_holographic_features(bundle)
        expected_p01_keys = {
            "p01_smart_beta", "p01_smart_corr", "p01_smart_skew", "p01_dwt_ca_trend",
            "p01_dwt_cd_jitter", "p01_secc_rho_algo", "p01_vol_clock_burst", "p01_flash_cxl_tox",
        }
        self.assertTrue(expected_p01_keys.issubset(set(bundle.feat_panels.keys())))
        self.assertGreaterEqual(int(inj_meta["injected_count"]), 8)

        # V10.3 BLK-12A: Test GapTicket dual modulation (halflife + trig_thresh_z on TYPE_I/II/IV, TYPE_III hard-blocked!) & 56-FSM pool
        mock_tickets = [
            {"ticket_type": "TYPE_I_LARGECAP_CAPACITY_GAP", "allow_linear_alpha": True, "allowed_target_matrix": "ALPHA_LINEAR", "binding_shadow_pressure": 0.90, "residual_mse_ratio": 1.15},
            {"ticket_type": "TYPE_II_TURNOVER_CURVATURE", "allow_linear_alpha": True, "allowed_target_matrix": "ALPHA_LINEAR", "binding_shadow_pressure": 0.85, "residual_mse_ratio": 1.25},
            {"ticket_type": "TYPE_III_LEFT_TAIL_LOCK", "allow_linear_alpha": False, "allowed_target_matrix": "SIGMA_PEN_ONLY", "binding_shadow_pressure": 1.50},
            {"ticket_type": "TYPE_IV_INTRADAY_PASSIVE_FILL_TIMING", "allow_linear_alpha": False, "allowed_target_matrix": "KAPPA_EXEC_BUFFER", "binding_shadow_pressure": 0.75, "residual_mse_ratio": 1.10},
        ]
        panels_full, aud = compute_p01_p02_candidate_panels(
            bundle, gap_tickets=mock_tickets, mandate_focus="GLOBAL", include_p01_features=True, return_audit=True
        )
        fsm_specs = get_p02_event_fsm_catalog("GLOBAL")
        self.assertEqual(len(fsm_specs), 56)
        self.assertEqual(aud["p02_fsm_candidate_count"], 56)
        self.assertEqual(aud["gapticket_type3_linear_alpha_blocked"], 1)
        self.assertGreater(aud["gapticket_halflife_multipliers"]["TYPE_II"], 1.0)
        self.assertNotEqual(aud["gapticket_trig_thresh_deltas"]["TYPE_I"], 0.0)
        self.assertNotEqual(aud["gapticket_trig_thresh_deltas"]["TYPE_II"], 0.0)
        self.assertNotEqual(aud["gapticket_trig_thresh_deltas"]["TYPE_IV"], 0.0)

        for name, arr in panels_full.items():
            self.assertEqual(arr.shape, (bundle.T, bundle.N), f"Unexpected shape for {name}: {arr.shape}")
            self.assertEqual(arr.dtype, np.float32, f"Unexpected dtype for {name}: {arr.dtype}")
            self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite values in {name}")

        for fsm_id, f_aud in aud["fsm_trigger_audits"].items():
            rate = f_aud["observed_daily_trig_rate"]
            self.assertGreaterEqual(rate, 0.5, f"{fsm_id} rate {rate} < 0.5")
            self.assertLessEqual(rate, 15.0, f"{fsm_id} rate {rate} > 15.0")

        # Verify 7-Round mandate & wave_id specialist routing (`8` per slot + `16` backward-compat `CSI300_STAR`)
        T_sub = 200
        N_rt = 128
        rt_panel = {
            "valid": bundle.valid[:60, :N_rt],
            "ind_mat": bundle.ind_mat[:60, :N_rt],
            "ln_mcap": bundle.ln_mcap[:60, :N_rt],
            "ln_turn": bundle.ln_turn[:60, :N_rt],
            "past_1d": bundle.past_1d[:60, :N_rt],
            "feat_panels": {k: v[:60, :N_rt] for k, v in bundle.feat_panels.items()},
        }
        r1_glob = compute_p01_p02_candidate_panels(rt_panel, gap_tickets=mock_tickets, mandate_focus="AllShare_5184", include_p01_features=False, wave_id=1)
        r2_500_w1 = compute_p01_p02_candidate_panels(rt_panel, gap_tickets=mock_tickets, mandate_focus="CSI500_Proxy", include_p01_features=False, wave_id=1)
        r3_500_w2 = compute_p01_p02_candidate_panels(rt_panel, gap_tickets=mock_tickets, mandate_focus="CSI500_Proxy", include_p01_features=False, wave_id=2)
        r4_1000_w1 = compute_p01_p02_candidate_panels(rt_panel, gap_tickets=mock_tickets, mandate_focus="CSI1000_Proxy", include_p01_features=False, wave_id=1)
        r5_1000_w2 = compute_p01_p02_candidate_panels(rt_panel, gap_tickets=mock_tickets, mandate_focus="CSI1000_Proxy", include_p01_features=False, wave_id=2)
        r6_300_w2 = compute_p01_p02_candidate_panels(rt_panel, gap_tickets=mock_tickets, mandate_focus="CSI300_Proxy", include_p01_features=False, wave_id=2)
        r7_star_w2 = compute_p01_p02_candidate_panels(rt_panel, gap_tickets=mock_tickets, mandate_focus="STAR688_597", include_p01_features=False, wave_id=2)
        r_comb_300_star = compute_p01_p02_candidate_panels(rt_panel, gap_tickets=mock_tickets, mandate_focus="CSI300_STAR", include_p01_features=False, wave_id=2)
        self.assertEqual(len(r1_glob), 8)
        self.assertEqual(len(r2_500_w1), 8)
        self.assertEqual(len(r3_500_w2), 8)
        self.assertEqual(len(r4_1000_w1), 8)
        self.assertEqual(len(r5_1000_w2), 8)
        self.assertEqual(len(r6_300_w2), 8)
        self.assertEqual(len(r7_star_w2), 8)
        self.assertEqual(len(r_comb_300_star), 16)
        self.assertEqual(set(r6_300_w2.keys()) & set(r7_star_w2.keys()), set())

        # Prefix-truncation causal invariance check (`T=200` vs `T=395` identical `< 1e-12` across ALL 56 FSMs + 9 P01/coevent panels!)
        sub_panel = {
            "valid": bundle.valid[:T_sub],
            "ind_mat": bundle.ind_mat[:T_sub],
            "ln_mcap": bundle.ln_mcap[:T_sub],
            "ln_turn": bundle.ln_turn[:T_sub],
            "past_1d": bundle.past_1d[:T_sub],
            "sc_edges": bundle.sc_edges,
            "feat_panels": {k: v[:T_sub] for k, v in bundle.feat_panels.items()},
            "loo_panels": {k: v[:T_sub] for k, v in bundle.loo_panels.items()},
        }
        panels_sub = compute_p01_p02_candidate_panels(
            sub_panel, gap_tickets=mock_tickets, mandate_focus="GLOBAL", include_p01_features=True
        )
        for name in panels_full:
            max_diff = float(np.max(np.abs(panels_full[name][:T_sub] - panels_sub[name])))
            self.assertLess(max_diff, 1e-12, f"Prefix-truncation lookahead leak in {name}: max_diff={max_diff}")

        # Verify Wave-2 slow-decay 5d rank autocorrelation (`>= 0.72` on CSI500 W2, `>= 0.70` on CSI1000 W2)
        def _ac5(mat_tr: np.ndarray, val_tr: np.ndarray) -> float:
            vals = [
                spearman_ic_1d(mat_tr[t, val_tr[t] & val_tr[t - 5]], mat_tr[t - 5, val_tr[t] & val_tr[t - 5]])
                for t in range(5, mat_tr.shape[0])
                if int(np.sum(val_tr[t] & val_tr[t - 5])) >= 50
            ]
            return float(np.mean(vals))

        for sp in get_p02_event_fsm_catalog("CSI500_Proxy", wave_id=2):
            ac5_v = _ac5(panels_full[sp.fsm_id][:T_TRAIN_END], bundle.valid[:T_TRAIN_END])
            self.assertGreaterEqual(ac5_v, 0.72, f"{sp.fsm_id} AC5={ac5_v:.3f} < 0.72")
        for sp in get_p02_event_fsm_catalog("CSI1000_Proxy", wave_id=2):
            ac5_v = _ac5(panels_full[sp.fsm_id][:T_TRAIN_END], bundle.valid[:T_TRAIN_END])
            self.assertGreaterEqual(ac5_v, 0.70, f"{sp.fsm_id} AC5={ac5_v:.3f} < 0.70")

        # Verify Global + Constituent-Masked 48-control FWL orthogonal alpha strictly inside Dev_2025 (`0` OOS touch!)
        probe_ids = (
            "P02_CEP_FSM_03_SmartTopNIcebergAbsorb",
            "P02_CEP_FSM_05_T0ExhaustionReversalFSM",
            "P02_CEP_FSM_11_CSI500_ETFBasketFuturesLead",
            "P02_CEP_FSM_16_CSI500_PodDeleverageCounterAbsorb",
            "P02_CEP_FSM_17_CSI1000_BurstHerdingFadeAbsorb",
            "P02_CEP_FSM_21_CSI1000_MicroQueueSkewMomentum",
        )
        strong_val_count = 0
        for cid in probe_ids:
            st_tr = bundle.eval_48ctrl_fwl_on_slice(panels_full[cid], bundle.r1_ex_train, 0, T_TRAIN_END)
            st_vl = bundle.eval_48ctrl_fwl_on_slice(panels_full[cid], bundle.r1_ex_val, T_VAL_START, T_DEV_END)
            if st_tr["fwl_48ctrl_rank_nw_t"] >= 2.5 and st_vl["fwl_48ctrl_rank_nw_t"] >= 3.0:
                strong_val_count += 1
        self.assertGreaterEqual(strong_val_count, 4, f"Expected >= 4 strong orthogonal P02 FSMs on Dev_2025, got {strong_val_count}")

        p7_keys = list(bundle.prior_alpha_controls_7.keys())

        def _eval_constituent_48ctrl(cand_mat: np.ndarray, m_mask_dev: np.ndarray) -> tuple[float, float]:
            tr_ics, vl_ics = [], []
            for t in range(T_DEV_END):
                if T_TRAIN_END <= t < T_VAL_START:
                    continue
                r_row = bundle.r1_ex_train[t] if t < T_TRAIN_END else bundle.r1_ex_val[t - T_VAL_START]
                vt = bundle.valid[t] & m_mask_dev[t] & np.isfinite(r_row) & np.isfinite(cand_mat[t])
                if int(np.sum(vt)) < 120:
                    continue
                x_ctrl = np.hstack([
                    bundle.X_cne6[t],
                    np.column_stack([bundle.prior_alpha_controls_7[k][t] for k in p7_keys]),
                ])
                _, rk_ic, _ = fwl_orthogonal_ic_1d(cand_mat[t], r_row, vt, bundle.ind_mat[t], x_ctrl)
                if np.isfinite(rk_ic):
                    if t < T_TRAIN_END:
                        tr_ics.append(rk_ic)
                    else:
                        vl_ics.append(rk_ic)
            return newey_west_tstat(np.asarray(tr_ics), 5)[1], newey_west_tstat(np.asarray(vl_ics), 4)[1]

        m_mask_500 = build_mandate_member_mask_slice(
            bundle.valid[:T_DEV_END], bundle.ln_mcap[:T_DEV_END], bundle.ln_turn[:T_DEV_END], "CSI500_Proxy", syms=bundle.syms
        )
        m_mask_1000 = build_mandate_member_mask_slice(
            bundle.valid[:T_DEV_END], bundle.ln_mcap[:T_DEV_END], bundle.ln_turn[:T_DEV_END], "CSI1000_Proxy", syms=bundle.syms
        )
        m_mask_300 = build_mandate_member_mask_slice(
            bundle.valid[:T_DEV_END], bundle.ln_mcap[:T_DEV_END], bundle.ln_turn[:T_DEV_END], "CSI300_Proxy", syms=bundle.syms
        )
        m_mask_star = build_mandate_member_mask_slice(
            bundle.valid[:T_DEV_END], bundle.ln_mcap[:T_DEV_END], bundle.ln_turn[:T_DEV_END], "STAR688_597", syms=bundle.syms
        )
        for cid_500 in ("P02_CEP_FSM_09_CSI500_BlockCloseAucIceberg", "P02_CEP_FSM_25_CSI500_SlowIcebergAccum5d"):
            tr_t, vl_t = _eval_constituent_48ctrl(panels_full[cid_500], m_mask_500)
            self.assertGreaterEqual(tr_t, 2.5, f"{cid_500} CSI500 Train Rank NW-t {tr_t:.2f} < 2.5")
            self.assertGreaterEqual(vl_t, 2.5, f"{cid_500} CSI500 Val Rank NW-t {vl_t:.2f} < 2.5")
        for cid_1000 in ("P02_CEP_FSM_17_CSI1000_BurstHerdingFadeAbsorb", "P02_CEP_FSM_37_CSI1000_VolClockLowChurnAbsorb"):
            tr_t, vl_t = _eval_constituent_48ctrl(panels_full[cid_1000], m_mask_1000)
            self.assertGreaterEqual(tr_t, 2.5, f"{cid_1000} CSI1000 Train Rank NW-t {tr_t:.2f} < 2.5")
            self.assertGreaterEqual(vl_t, 2.5, f"{cid_1000} CSI1000 Val Rank NW-t {vl_t:.2f} < 2.5")
        for cid_300 in ("P02_CEP_FSM_44_CSI300_BlockSilentAccum5d", "P02_CEP_FSM_52_CSI300_VolClockMicro12Absorb5d"):
            tr_300, vl_300 = _eval_constituent_48ctrl(panels_full[cid_300], m_mask_300)
            self.assertGreaterEqual(tr_300, 2.0, f"{cid_300} CSI300 Train Rank NW-t {tr_300:.2f} < 2.0")
            self.assertGreaterEqual(vl_300, 2.3, f"{cid_300} CSI300 Val Rank NW-t {vl_300:.2f} < 2.3")
        for cid_star in ("P02_CEP_FSM_45_STAR_GaugeParentAbsorb5d", "P02_CEP_FSM_55_STAR_SmartBetaMicro21Persist6d"):
            tr_star, vl_star = _eval_constituent_48ctrl(panels_full[cid_star], m_mask_star)
            self.assertGreaterEqual(tr_star, 2.0, f"{cid_star} STAR688 Train Rank NW-t {tr_star:.2f} < 2.0")
            self.assertGreaterEqual(vl_star, 2.0, f"{cid_star} STAR688 Val Rank NW-t {vl_star:.2f} < 2.0")

        # Verify 2026 Sealed OOS Vault remains 100% untouched & RAM <= 2.40 GB
        self.assertEqual(oos_vault.unlock_count, 0)
        ram.sample("p01_p02_unittest_complete")
        self.assertLessEqual(ram.overall_peak_gb, 2.40)
        del panels_full, panels_sub, bundle, oos_vault
        trim_win32_working_set()

    def test_09_v10_3_catalog_7slots_56fsms_and_static_wave_contracts(self) -> None:
        all_specs = get_p02_event_fsm_catalog()
        self.assertEqual(len(all_specs), 56)
        self.assertEqual(len({sp.fsm_id for sp in all_specs}), 56)

        w1_all = get_p02_event_fsm_catalog("ALL", wave_id=1)
        w2_all = get_p02_event_fsm_catalog("ALL", wave_id=2)
        self.assertEqual(len(w1_all), 24)
        self.assertEqual(len(w2_all), 32)

        p_glob_w1 = get_p02_event_fsm_catalog("GLOBAL", wave_id=1)
        p_500_w1 = get_p02_event_fsm_catalog("CSI500_Proxy", wave_id=1)
        p_1000_w1 = get_p02_event_fsm_catalog("CSI1000_Proxy", wave_id=1)
        p_500_w2 = get_p02_event_fsm_catalog("CSI500_Proxy", wave_id=2)
        p_1000_w2 = get_p02_event_fsm_catalog("CSI1000_Proxy", wave_id=2)
        p_300_w2 = get_p02_event_fsm_catalog("CSI300_Proxy", wave_id=2)
        p_star_w2 = get_p02_event_fsm_catalog("STAR688_597", wave_id=2)
        p_300_star_comb = get_p02_event_fsm_catalog("CSI300_STAR", wave_id=2)
        self.assertEqual(len(p_300_star_comb), 16)
        self.assertEqual({sp.fsm_id for sp in p_300_w2} & {sp.fsm_id for sp in p_star_w2}, set())

        for pool in (p_glob_w1, p_500_w1, p_1000_w1, p_500_w2, p_1000_w2, p_300_w2, p_star_w2):
            self.assertEqual(len(pool), 8)
            for sp in pool:
                self.assertIn(sp.gapticket_track, ("TYPE_I", "TYPE_II", "TYPE_IV"))
                sp.validate_static_contract()

        for sp in p_500_w1:
            self.assertGreaterEqual(sp.readout_halflife_days, 2.2)
            self.assertLessEqual(sp.readout_halflife_days, 3.5)
            self.assertIn(sp.tau_horizon_days, (2, 3))
        for sp in p_500_w2:
            self.assertGreaterEqual(sp.readout_halflife_days, 4.5)
            self.assertLessEqual(sp.readout_halflife_days, 7.5)
            self.assertIn(sp.tau_horizon_days, (3, 4, 5))
        for sp in p_1000_w2:
            self.assertGreaterEqual(sp.readout_halflife_days, 4.0)
            self.assertLessEqual(sp.readout_halflife_days, 6.5)
            self.assertIn(sp.tau_horizon_days, (3, 4, 5))
        for sp in p_300_w2:
            self.assertGreaterEqual(sp.readout_halflife_days, 4.8)
            self.assertLessEqual(sp.readout_halflife_days, 7.5)
            self.assertIn(sp.tau_horizon_days, (3, 4, 5))
        for sp in p_star_w2:
            self.assertGreaterEqual(sp.readout_halflife_days, 4.0)
            self.assertLessEqual(sp.readout_halflife_days, 6.8)
            self.assertIn(sp.tau_horizon_days, (3, 4, 5))


if __name__ == "__main__":
    unittest.main(verbosity=2)

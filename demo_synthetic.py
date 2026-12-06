#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Self-contained synthetic demo for V10-Paradigm-Quant-Agent-OS (P-01..P-12).

Zero private market data or external repositories required:
  1. Compiles (into a temporary directory if `artifacts/bin/` is empty) & loads all
     4 native C++17 AVX2+FMA shared libraries;
  2. Runs P-01 synthetic holographic parent-order symmetry verification;
  3. Runs P-03 C++17 AVX2 causal Hawkes toxicity automaton & prefix-truncation check;
  4. Runs P-05 5,184-stock, 31-industry, 10-CNE6 proximal IRLS-KKT portfolio solver;
  5. Runs P-07 mutable limit order book & CFR+ stealth slicing benchmark vs TWAP;
  6. Runs P-12 SQLite SAVEPOINT ontology audit & reads archived 2026 OOS summary.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_cpp import KERNEL_SPECS, build_all_kernels  # noqa: E402
from src._native_lib import resolve_bin_dir, resolve_native_lib_path, shared_lib_ext  # noqa: E402


def main() -> int:
    t_start = time.perf_counter()
    bin_dir = resolve_bin_dir()
    ext = shared_lib_ext()
    temp_dir: str | None = None
    if not all((bin_dir / f"{stem}{ext}").is_file() for stem, _ in KERNEL_SPECS):
        temp_dir = tempfile.mkdtemp(prefix="v10_demo_bin_")
        os.environ["V10_BIN_DIR"] = temp_dir
        print(f"[demo] Compiling 4 C++17 AVX2+FMA kernels into temporary dir...")
        build_all_kernels(out_dir=Path(temp_dir), quiet=False)

    try:
        from src.p01_holographic_lob_and_sonar import evaluate_sse_szse_parent_symmetry
        from src.p07_multi_agent_exchange_and_cfr_stealth import benchmark_cfr_stealth_vs_twap

        print("\n=== 1. P-01 Holographic Parent-Order Reconstruction (Synthetic LOB) ===")
        t0_ms = 9 * 3600000 + 35 * 60000
        rng = np.random.default_rng(2026)
        n_ord = 200
        full_oid = np.arange(1001, 1001 + n_ord, dtype=np.int64)
        full_tms = (t0_ms + np.cumsum(rng.integers(5, 30, size=n_ord))).astype(np.int64)
        full_side = rng.choice(np.array([1, -1], dtype=np.int32), size=n_ord)
        full_px = np.round(25.0 + 0.01 * rng.integers(-6, 7, size=n_ord), 2)
        full_qty = (rng.choice(np.array([4, 10, 25, 220]), size=n_ord) * 100).astype(np.float64)
        buy_ids = full_oid[full_side == 1]
        sell_ids = full_oid[full_side == -1]
        n_trd = min(len(buy_ids), len(sell_ids), 60)
        trd_bid, trd_ask = buy_ids[:n_trd], sell_ids[:n_trd]
        trd_tms = np.maximum(full_tms[trd_bid - 1001], full_tms[trd_ask - 1001]) + 2
        trd_px = 0.5 * (full_px[trd_bid - 1001] + full_px[trd_ask - 1001])
        trd_qty = np.minimum(full_qty[trd_bid - 1001], full_qty[trd_ask - 1001]) * 0.5
        trd_bs = np.where((np.arange(n_trd) % 2) == 0, 1, -1).astype(np.int32)
        sym = evaluate_sse_szse_parent_symmetry(
            full_oid, full_tms, full_side, full_px, full_qty,
            trd_tms, trd_px, trd_qty, trd_bid, trd_ask, trd_bs,
        )
        print(f"  Qty symmetry err: {sym['reconstructed_qty_symmetry_err_pct']:.4f}% | "
              f"Notional err: {sym['reconstructed_notional_symmetry_err_pct']:.4f}%")

        print("\n=== 2. P-03 C++17 AVX2 Causal Automaton & Prefix Invariance ===")
        auto_lib = ctypes.CDLL(str(resolve_native_lib_path("v10_jit_causal_automata")))
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        auto_lib.v10_panel_hawkes_toxicity_automaton_avx2.argtypes = [
            c_f32_p, c_f32_p, c_f32_p, c_u8_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, c_f32_p,
        ]
        auto_lib.v10_panel_hawkes_toxicity_automaton_avx2.restype = ctypes.c_int32
        T_full, T_pref, N_pan = 395, 200, 512
        sb = rng.standard_normal((T_full, N_pan)).astype(np.float32)
        bc = rng.standard_normal((T_full, N_pan)).astype(np.float32)
        md = rng.standard_normal((T_full, N_pan)).astype(np.float32)
        vl = np.ones((T_full, N_pan), dtype=np.uint8)
        out_395 = np.zeros((T_full, N_pan), dtype=np.float32)
        out_200 = np.zeros((T_pref, N_pan), dtype=np.float32)
        t0 = time.perf_counter()
        rc1 = auto_lib.v10_panel_hawkes_toxicity_automaton_avx2(
            sb.ctypes.data_as(c_f32_p), bc.ctypes.data_as(c_f32_p), md.ctypes.data_as(c_f32_p),
            vl.ctypes.data_as(c_u8_p), T_full, N_pan, 0.05, 0.35, 0.30, 0.35, 0.60, 0.25, 20.0,
            out_395.ctypes.data_as(c_f32_p),
        )
        dt = max(time.perf_counter() - t0, 1e-9)
        rc2 = auto_lib.v10_panel_hawkes_toxicity_automaton_avx2(
            np.ascontiguousarray(sb[:T_pref]).ctypes.data_as(c_f32_p),
            np.ascontiguousarray(bc[:T_pref]).ctypes.data_as(c_f32_p),
            np.ascontiguousarray(md[:T_pref]).ctypes.data_as(c_f32_p),
            np.ascontiguousarray(vl[:T_pref]).ctypes.data_as(c_u8_p),
            T_pref, N_pan, 0.05, 0.35, 0.30, 0.35, 0.60, 0.25, 20.0,
            out_200.ctypes.data_as(c_f32_p),
        )
        assert rc1 == 0 and rc2 == 0
        pref_diff = float(np.max(np.abs(out_395[:T_pref] - out_200)))
        print(f"  Throughput: {(T_full * N_pan) / dt:,.0f} state steps/sec | Prefix diff (T=200 vs 395): {pref_diff:.2e}")

        print("\n=== 3. P-05 5,184-Stock x 31-Industry C++17 10-CNE6 IRLS-KKT Solver ===")
        klib = ctypes.CDLL(str(resolve_native_lib_path("v10_kkt_and_mirage_fp")))
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        klib.v10_solve_cne6_proximal_irls_kkt_avx2.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_i64_p, c_f64_p,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ]
        klib.v10_solve_cne6_proximal_irls_kkt_avx2.restype = ctypes.c_int
        N, G = 5184, 31
        alpha_b = (rng.standard_normal(N) * 0.002).astype(np.float64)
        X_sty = rng.standard_normal((N, 10)).astype(np.float64)
        sig_sty = np.full(10, 0.0004, dtype=np.float64)
        d_idio = np.full(N, 0.04, dtype=np.float64)
        d_turn = np.full(N, 0.05, dtype=np.float64)
        imp_q = np.full(N, 0.015, dtype=np.float64)
        tau_b = np.full(N, 1e-4, dtype=np.float64)
        w_bench = np.full(N, 1.0 / N, dtype=np.float64)
        w_prev = w_bench.copy()
        lb = np.zeros(N, dtype=np.float64)
        ub = np.full(N, 0.012, dtype=np.float64)
        gid = np.arange(N, dtype=np.int64) % G
        gsum = np.bincount(gid, weights=w_bench, minlength=G).astype(np.float64)
        w_out = np.zeros(N, dtype=np.float64)
        nu_out = np.zeros(G, dtype=np.float64)
        null_p = ctypes.POINTER(ctypes.c_double)()
        t_k0 = time.perf_counter()
        for _ in range(20):
            rc_k = klib.v10_solve_cne6_proximal_irls_kkt_avx2(
                N, G, 10, 2, 2, 1e-4, 15.0,
                alpha_b.ctypes.data_as(c_f64_p), X_sty.ctypes.data_as(c_f64_p), sig_sty.ctypes.data_as(c_f64_p),
                d_idio.ctypes.data_as(c_f64_p), d_turn.ctypes.data_as(c_f64_p), imp_q.ctypes.data_as(c_f64_p),
                tau_b.ctypes.data_as(c_f64_p), w_bench.ctypes.data_as(c_f64_p), w_prev.ctypes.data_as(c_f64_p),
                lb.ctypes.data_as(c_f64_p), ub.ctypes.data_as(c_f64_p), gid.ctypes.data_as(c_i64_p), gsum.ctypes.data_as(c_f64_p),
                w_out.ctypes.data_as(c_f64_p), nu_out.ctypes.data_as(c_f64_p), null_p, null_p, null_p,
            )
            assert rc_k == 0
        kkt_ms = (time.perf_counter() - t_k0) * 1000.0 / 20.0
        ind_err = float(np.max(np.abs(np.bincount(gid, weights=w_out, minlength=G) - gsum)))
        print(f"  5,184-stock 10-CNE6 KKT solve: {kkt_ms:.3f} ms/day | 31-industry err: {ind_err:.2e}")

        print("\n=== 4. P-07 Mutable LOB Exchange & CFR+ Stealth Execution vs TWAP ===")
        cfr_bench = benchmark_cfr_stealth_vs_twap(n_episodes=6, n_cfr_iters=40, crowd_capital_billion=2.0)
        print(f"  TWAP IS: {cfr_bench['twap_mean_shortfall_bps']:.2f} bps -> "
              f"CFR+ Stealth IS: {cfr_bench['cfr_stealth_mean_shortfall_bps']:.2f} bps "
              f"(-{cfr_bench['shortfall_reduction_vs_twap_pct']:.2f}%)")

        print("\n=== 5. P-12 Persisted SQLite SAVEPOINT Ontology & Audited Summary ===")
        from scripts.init_ontology import materialize_ontology_sqlite
        onto_tmp_dir = tempfile.mkdtemp(prefix="v10_demo_onto_")
        try:
            sqlite_path = materialize_ontology_sqlite(Path(onto_tmp_dir) / "v10_semantic_ontology.sqlite")
            conn = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
            n_laws = conn.execute("SELECT COUNT(*) FROM ontology_objects").fetchone()[0]
            conn.close()
        finally:
            shutil.rmtree(onto_tmp_dir, ignore_errors=True)
        audit_j = json.loads((REPO_ROOT / "artifacts" / "v10_paradigm_grand_audit.json").read_text(encoding="utf-8"))
        prog = audit_j["daily_cne6_neutral_portfolio_progression_oos_2026"]
        st6 = prog["Stage_6_V10_FullStack_MPPC_CFR_RobustConic_LS"]
        print(f"  SAVEPOINT-committed SQLite ontology laws: {n_laws} | Archived Stage_6 2026 OOS Net Sharpe: {st6['net_sharpe_or_ir']:.3f}")
        print(f"\n[demo] Synthetic end-to-end verification completed in {time.perf_counter() - t_start:.2f}s.")
        return 0
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
            os.environ.pop("V10_BIN_DIR", None)


if __name__ == "__main__":
    raise SystemExit(main())

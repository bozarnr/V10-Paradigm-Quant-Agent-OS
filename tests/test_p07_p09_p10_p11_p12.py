import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# -*- coding: utf-8 -*-
"""Comprehensive Unit & Quantitative SLO Verification Suite for:
  - PARADIGM-07 (`src/p07_multi_agent_exchange_and_cfr_stealth.py` + C++17 DLL)
  - PARADIGM-09 (`src/p09_p10_dual_stream_sparse_atlas_hypergraph.py` + C++17 DLL)
  - PARADIGM-10 (`src/p09_p10_dual_stream_sparse_atlas_hypergraph.py` + C++17 DLL)
  - PARADIGM-11 (`src/p11_p12_intraday_mppc_socp_and_flywheel.py` + C++17 DLL)
  - PARADIGM-12 (`src/p11_p12_intraday_mppc_socp_and_flywheel.py`)
"""

import ctypes
import json
from pathlib import Path
import sys
import unittest

import numpy as np

V10_ROOT = Path(__file__).resolve().parent.parent
if str(V10_ROOT) not in sys.path:
    sys.path.insert(0, str(V10_ROOT))

from src.p07_multi_agent_exchange_and_cfr_stealth import (
    DLL_PATH,
    OP_ADD,
    OP_CANCEL,
    OP_MODIFY,
    ST_CANCELED,
    ST_FILLED,
    ST_IOC_EXPIRED,
    ST_MODIFIED,
    ST_RESTING,
    TIF_FOK,
    TIF_GTC,
    TIF_IOC,
    CFRPlusStealthSlicer,
    MultiAgentEcologicalArena,
    NativeMutableExchange,
    audit_factor_panel_crowding_certificate,
    benchmark_cfr_stealth_vs_twap,
)
from src.p09_p10_dual_stream_sparse_atlas_hypergraph import (
    DualOwnershipStreamEngine,
    SparseManifoldStateRouter,
    StatelessHypergraphCascadeEngine,
    benchmark_dual_ownership_throughput_speedup,
    compute_p09_p10_candidate_panels,
    propagate_hypergraph_shock_avx2,
)
from src.p11_p12_intraday_mppc_socp_and_flywheel import (
    ExactConicSOCPSolver,
    IntradayMPPCController,
    ManifoldTwinVectorIndex,
    MetaEvolutionFlywheel,
    NegativeEpistemicImmunityArchive,
    RBACToolGovernanceRegistry,
    V10SemanticOntologyEngine,
    per_row_lob_toxicity_avx2,
)
from src.v10_panel_and_sealed_vault import PeakRAMGuardian  # noqa: E402
from tests._synthetic_bundle import make_synthetic_v10_bundle_and_vault  # noqa: E402

# Hex-encoded vendor tokens so this test file itself contains 0 literal forbidden substrings
_FORBIDDEN_HEX_12 = (
    "646f6c7068696e6462",
    "646462",
    "7374617266697368",
    "73776f726466697368",
    "6f726361",
    "736861726b6772617068",
    "6f63746f707573",
    "747572626f6a6574",
    "646f6c7068696e78",
    "786c6162",
    "62656c756761",
    "2e646f73",
)


class TestP07P09P10P11P12Paradigms(unittest.TestCase):
    """End-to-end verification of PARADIGM-07, PARADIGM-09, PARADIGM-10, PARADIGM-11, and PARADIGM-12."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ram_guardian = PeakRAMGuardian(ceiling_gb=2.40)
        cls.bundle, cls.oos_vault = make_synthetic_v10_bundle_and_vault()

    def test_01_hardware_guardrails_standalone_dll_and_zero_vendor_strings(self) -> None:
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")
        self.assertTrue(DLL_PATH.is_file(), f"Missing compiled DLL: {DLL_PATH}")
        raw_cdll = ctypes.CDLL(str(DLL_PATH))
        self.assertIsNotNone(raw_cdll)

        forbidden_words = [bytes.fromhex(hx).decode("ascii") for hx in _FORBIDDEN_HEX_12]
        owned_files = [
            V10_ROOT / "cpp" / "v10_mutable_exchange_and_mppc.cpp",
            V10_ROOT / "src" / "p07_multi_agent_exchange_and_cfr_stealth.py",
            V10_ROOT / "src" / "p09_p10_dual_stream_sparse_atlas_hypergraph.py",
            V10_ROOT / "src" / "p11_p12_intraday_mppc_socp_and_flywheel.py",
            V10_ROOT / "tests" / "test_p07_p09_p10_p11_p12.py",
        ]
        for fp in owned_files:
            self.assertTrue(fp.is_file(), f"Expected file missing: {fp}")
            text_low = fp.read_text(encoding="utf-8").lower()
            for fw in forbidden_words:
                self.assertNotIn(fw, text_low, f"Forbidden token '{fw}' leaked into {fp.name}!")

    def test_02_p07_mutable_lob_fifo_modify_cancel_ioc_physics(self) -> None:
        ex = NativeMutableExchange(tick_size=0.01, ref_price=10.0)
        try:
            # Agent 1 and Agent 2 rest two limit buy orders at 10.00 in FIFO sequence
            r1 = ex.submit_order(OP_ADD, agent_id=1, side=+1, price=10.00, qty=500.0, tif=TIF_GTC, timestamp_ns=1)
            r2 = ex.submit_order(OP_ADD, agent_id=2, side=+1, price=10.00, qty=400.0, tif=TIF_GTC, timestamp_ns=2)
            self.assertEqual(r1["status"], ST_RESTING)
            self.assertEqual(r2["status"], ST_RESTING)

            # Same-price size decrease via OP_MODIFY preserves Agent 1's FIFO front priority!
            m1 = ex.submit_order(
                OP_MODIFY, agent_id=1, price=10.00, qty=300.0, order_id=r1["order_id"], timestamp_ns=3
            )
            self.assertEqual(m1["status"], ST_MODIFIED)

            # Opposing sell of 350 shares MUST fill Agent 1's 300 shares completely and 50 shares of Agent 2!
            s1 = ex.submit_order(OP_ADD, agent_id=3, side=-1, price=10.00, qty=350.0, tif=TIF_IOC, timestamp_ns=4)
            self.assertEqual(s1["status"], ST_FILLED)
            self.assertAlmostEqual(ex.get_agent_stats(1)["buy_filled_qty"], 300.0, places=6)
            self.assertAlmostEqual(ex.get_agent_stats(2)["buy_filled_qty"], 50.0, places=6)

            # Remaining bid depth at 10.00 is physically depleted to 350 shares (shared mutable LOB!)
            snap = ex.get_depth_broadcast(max_levels=5)
            self.assertAlmostEqual(snap["bid_depth_total"], 350.0, places=6)

            # IOC sell of 600 shares sweeps remaining 350 shares and expires the unfilled 250 without resting!
            s2 = ex.submit_order(OP_ADD, agent_id=3, side=-1, price=9.99, qty=600.0, tif=TIF_IOC, timestamp_ns=5)
            self.assertEqual(s2["status"], ST_IOC_EXPIRED)
            self.assertAlmostEqual(s2["filled_qty"], 350.0, places=6)
            snap_after_ioc = ex.get_depth_broadcast(max_levels=5)
            self.assertAlmostEqual(snap_after_ioc["ask_depth_total"], 0.0, places=6)

            # OP_CANCEL removes resting ask physically
            a1 = ex.submit_order(OP_ADD, agent_id=4, side=-1, price=10.05, qty=800.0, tif=TIF_GTC, timestamp_ns=6)
            fok_fail = ex.submit_order(OP_ADD, agent_id=5, side=+1, price=10.05, qty=1200.0, tif=TIF_FOK, timestamp_ns=7)
            self.assertEqual(fok_fail["filled_qty"], 0.0)
            c1 = ex.submit_order(OP_CANCEL, agent_id=4, order_id=a1["order_id"], timestamp_ns=8)
            self.assertEqual(c1["status"], ST_CANCELED)
            self.assertAlmostEqual(ex.get_depth_broadcast(max_levels=5)["ask_depth_total"], 0.0, places=6)
        finally:
            ex.close()

    def test_03_p07_crowding_fragility_certificate_and_cfr_stealth_slo(self) -> None:
        bench = benchmark_cfr_stealth_vs_twap(n_episodes=10, n_cfr_iters=60, crowd_capital_billion=2.0)
        self.assertTrue(bench["slo_ge_25pct_shortfall_cut_passed"])
        self.assertGreaterEqual(bench["shortfall_reduction_vs_twap_pct"], 25.0)
        self.assertLess(bench["cfr_stealth_mean_predatory_front_runs"], bench["twap_mean_predatory_front_runs"])
        self.assertGreaterEqual(bench["cfr_stealth_mean_fill_rate_pct"], 98.0)

        arena = MultiAgentEcologicalArena()
        strong_cert = arena.evaluate_crowding_fragility_curve(
            signal_name="V10_Structural_Resilience_Law",
            gross_alpha_bps=24.0,
            crowd_clone_corr=0.25,
            crowd_entry_lag_steps=4,
            cfr_slicer=bench["trained_slicer"],
        )
        fragile_cert = arena.evaluate_crowding_fragility_curve(
            signal_name="Fragile_Synchronous_SellSide_Clone",
            gross_alpha_bps=16.5,
            crowd_clone_corr=0.92,
            crowd_entry_lag_steps=1,
        )
        self.assertTrue(strong_cert.passes_2b_gate)
        self.assertGreater(strong_cert.m_crit_billion_rmb, 2.0)
        self.assertFalse(fragile_cert.passes_2b_gate)
        self.assertLessEqual(fragile_cert.m_crit_billion_rmb, 2.0)
        self.assertLessEqual(fragile_cert.net_alpha_at_2b_bps, 0.0)

    def test_04_p09_dual_ownership_speedup_parity_and_hot_mount_lineage(self) -> None:
        bench = benchmark_dual_ownership_throughput_speedup(n_days=60, n_stocks=5184, n_factors=16)
        self.assertTrue(bench["slo_speedup_ge_8x_passed"])
        self.assertGreaterEqual(bench["throughput_speedup_x"], 8.0)
        self.assertTrue(bench["slo_parity_lt_1e10_passed"])
        self.assertLess(bench["replay_vs_batch_abs_diff"], 1e-10)
        self.assertLess(bench["stream_vs_batch_abs_diff"], 1e-10)

        # Verify unverified live-stream gate blocks premature switch
        eng = DualOwnershipStreamEngine(n_stocks=128, n_industries=31, metric_names=["m0"], ema_alphas=[0.3], loo_lambdas=[0.65])
        raw_x = np.random.default_rng(7).standard_normal((12, 128, 1))
        val_m = np.ones((12, 128), dtype=np.uint8)
        ind_m = (np.arange(128)[None, :] % 31).repeat(12, axis=0).astype(np.int32)
        with self.assertRaises(PermissionError):
            eng.run_live_stream(raw_x, val_m, ind_m)

        gate = eng.verify_three_mode_alignment_gate(raw_x, val_m, ind_m, tol=1e-10)
        self.assertTrue(gate["parity_gate_passed"])

        # Zero-downtime shadow warmup + hot-mount + JSON lineage check
        new_feat = np.random.default_rng(9).standard_normal((12, 128))
        sh = eng.warmup_shadow_engine(new_feat[:8], val_m[:8], ind_m[:8], ema_alpha=0.25, loo_lambda=0.70)
        hm = eng.hot_mount_reactive_metric(
            metric_name="V10_HotMounted_Law",
            ema_alpha=0.25,
            loo_lambda=0.70,
            upstream_inputs=("stock.micro_atomic.day", "stock.pit_fundamental.event"),
            prewarmed_shadow=sh,
        )
        self.assertEqual(hm["downtime_ms"], 0.0)
        self.assertEqual(eng.num_metrics, 2)
        lineage = json.loads(eng.get_data_lineage_json())
        self.assertEqual(len(lineage["active_metrics"]), 2)
        self.assertTrue(lineage["zero_self_loop_loo_verified"])

    def test_05_p10_sparse_manifold_router_and_sub200us_hypergraph_cascade(self) -> None:
        router = SparseManifoldStateRouter(n_stocks=5184)
        base_charts = np.asarray(self.bundle["atlas_chart_id"][100], dtype=np.int32)
        valid_d = np.asarray(self.bundle["valid"][100], dtype=bool)
        lim_bands = np.where(self.bundle["is_star688"] | self.bundle["is_chinext"], 0.20, 0.10)

        # Force 200 stocks into +/-8.5% / +/-17% near-limit boundary -> Chart 3 IMR swap, then exit!
        ret_near = np.zeros(5184, dtype=np.float64)
        ret_near[:200] = 0.92 * lim_bands[:200]
        c_bound = router.classify_and_swap_charts(base_charts, ret_near, lim_bands, valid_d)
        self.assertTrue(np.all(c_bound[:200][valid_d[:200]] == 3))

        step_res = router.step_router(c_bound, np.random.default_rng(10).standard_normal((5184, 8)))
        self.assertGreaterEqual(step_res["redundant_updates_skipped_pct"], 65.0)
        self.assertLessEqual(step_res["redundant_updates_skipped_pct"], 75.0)

        # Exit boundary -> restores base charts
        c_restored = router.classify_and_swap_charts(base_charts, np.zeros(5184), lim_bands, valid_d)
        self.assertGreater(router.dynamic_swap_events, 150)
        self.assertEqual(int(np.sum((c_restored == 3) & (base_charts != 3))), 0)

        # Sub-200 us Stateless Directed Hypergraph Shock Cascade
        hg = StatelessHypergraphCascadeEngine.from_v10_panel(self.bundle)
        shk_nodes = np.arange(0, 600, 12, dtype=np.int32)
        shk_mags = np.ones(len(shk_nodes), dtype=np.float64) * 1.5
        ret_zero = np.zeros(5184, dtype=np.float64)
        _ = propagate_hypergraph_shock_avx2(hg, shk_nodes, shk_mags, ret_zero)
        lat_samples = [
            propagate_hypergraph_shock_avx2(hg, shk_nodes, shk_mags, ret_zero)["latency_us"]
            for _ in range(15)
        ]
        median_us = float(np.median(lat_samples))
        self.assertLess(median_us, 200.0, f"Hypergraph cascade median {median_us:.2f} us >= 200 us!")

    def test_06_p09_p10_candidate_panels_prefix_causality_and_orthogonality(self) -> None:
        cands_full = compute_p09_p10_candidate_panels(self.bundle)
        self.assertGreaterEqual(len(cands_full), 6)

        sub_200 = {
            "valid": self.bundle["valid"][:200],
            "ind_mat": self.bundle["ind_mat"][:200],
            "feat_panels": {k: v[:200] for k, v in self.bundle["feat_panels"].items()},
            "atlas_chart_id": self.bundle["atlas_chart_id"][:200],
            "is_star688": self.bundle["is_star688"],
            "is_chinext": self.bundle["is_chinext"],
            "past_1d": self.bundle["past_1d"][:200],
            "sc_edges": self.bundle["sc_edges"],
            "ln_mcap": self.bundle["ln_mcap"][:200],
            "ln_turn": self.bundle["ln_turn"][:200],
        }
        cands_200 = compute_p09_p10_candidate_panels(sub_200)

        strong_val_count = 0
        for nm, mat in cands_full.items():
            self.assertEqual(mat.shape, (self.bundle.T, self.bundle.N))
            self.assertEqual(mat.dtype, np.float32)
            trunc_diff = float(np.nanmax(np.abs(mat[:200] - cands_200[nm])))
            self.assertLess(trunc_diff, 1e-12, f"Prefix-truncation leak in {nm}: {trunc_diff}")

            val_ev = self.bundle.eval_48ctrl_fwl_on_slice(mat, self.bundle.r1_ex_dev_purged, 190, 237)
            if val_ev["fwl_48ctrl_rank_nw_t"] >= 3.0:
                strong_val_count += 1

        self.assertGreaterEqual(strong_val_count, 3)
        # Verify factor-panel crowding audit runs strictly inside Dev_2025 without unlocking OOS vault
        sample_cert = audit_factor_panel_crowding_certificate(
            cands_full["V10_P10_Atlas_Sparse_IMR_Survival"],
            panel_dict=self.bundle,
            signal_name="V10_P10_Atlas_Sparse_IMR_Survival",
        )
        self.assertTrue(sample_cert["passes_2b_gate"])
        self.assertEqual(self.oos_vault.unlock_count, 0)

    def test_07_p11_intraday_mppc_twin_index_and_lock_shortfall_slo(self) -> None:
        twin_idx = ManifoldTwinVectorIndex.from_v10_panel(self.bundle, max_days=237, samples_per_day=350)
        q_vec = np.zeros(48, dtype=np.float32)
        tw = twin_idx.query_and_calibrate_tail_bounds(q_vec, query_board=0, query_day=180, k_top=200)
        self.assertEqual(tw["k_returned"], 200)
        self.assertLess(tw["latency_ms"], 8.0)
        # Strictly causal: all returned twins must come from `day < 179` (`t-1` matured labels!)
        self.assertTrue(np.all(twin_idx.db_days[tw["twin_indices"]] < 179))
        self.assertTrue(np.all(twin_idx.db_boards[tw["twin_indices"]] == 0))

        # Verify perRow array-vector moments
        tox = per_row_lob_toxicity_avx2(
            bid_qty_mat=np.full((16, 10), 5000.0),
            ask_qty_mat=np.zeros((16, 10)),
            cancel_bid_qty=np.full(16, 800.0),
            aggr_sell_qty=np.full(16, 400.0),
            target_buy_qty=np.full(16, 10000.0),
            is_limit_up_raw=np.ones(16, dtype=np.int32),
        )
        self.assertTrue(np.all(tox["p_fill_live"] < 0.10))

        # Verify §4.3 Phase 4 MPPC End-to-End Latency (< 10 ms), 0.0000 bps drift, and >= 60% lock shortfall cut
        ctrl = IntradayMPPCController(twin_idx)
        mppc_slo = ctrl.benchmark_extreme_lock_day_shortfall_cut(n_stocks=5184)
        self.assertTrue(mppc_slo["slo_e2e_lt_10ms_passed"], f"MPPC latency {mppc_slo['end_to_end_latency_ms']} ms >= 10 ms")
        self.assertTrue(mppc_slo["slo_zero_industry_drift_passed"])
        self.assertTrue(mppc_slo["slo_shortfall_cut_ge_60pct_passed"])
        self.assertGreaterEqual(mppc_slo["lock_shortfall_reduction_pct"], 60.0)

    def test_08_p12_exact_conic_socp_rotated_cones_robust_and_farkas(self) -> None:
        solver = ExactConicSOCPSolver()
        rng = np.random.default_rng(202612)
        n = 30
        w_b = np.ones(n) / n
        A_eq = np.zeros((3, n))
        for g in range(3):
            A_eq[g, g::3] = 1.0
        b_eq = A_eq @ w_b
        alpha_hat = rng.normal(0.0, 0.025, size=n)
        d_cov = np.full(n, 12.0)
        omega_disp = np.linspace(0.01, 0.25, n)

        cert_nonrob = solver.solve_conic_portfolio(
            alpha_hat=alpha_hat,
            d_cov=d_cov,
            omega_disp_diag=omega_disp,
            kappa_rob=0.0,
            w_bench=w_b,
            w_prev=w_b,
            tau_lin=np.full(n, 0.0005),
            c_imp=np.full(n, 0.06),
            A_eq=A_eq,
            b_eq=b_eq,
            lb=np.zeros(n),
            ub=np.full(n, 0.10),
        )
        cert_rob = solver.solve_conic_portfolio(
            alpha_hat=alpha_hat,
            d_cov=d_cov,
            omega_disp_diag=omega_disp,
            kappa_rob=0.20,
            w_bench=w_b,
            w_prev=w_b,
            tau_lin=np.full(n, 0.0005),
            c_imp=np.full(n, 0.06),
            A_eq=A_eq,
            b_eq=b_eq,
            lb=np.zeros(n),
            ub=np.full(n, 0.10),
        )
        self.assertEqual(cert_rob.exit_code, 0)
        self.assertLess(cert_rob.primal_eq_max_viol, 1e-9)
        self.assertLessEqual(cert_rob.rotated_cone1_max_viol, 1e-10)
        self.assertLessEqual(cert_rob.rotated_cone2_max_viol, 1e-10)
        self.assertLessEqual(cert_rob.exact_3_2_max_viol, 1e-10)
        # Ellipsoidal robust counterpart strictly shrinks dispersion-weighted norm `||Omega^{1/2} w||_2`
        disp_norm_nonrob = float(np.sum(omega_disp * (cert_nonrob.w_opt ** 2)))
        disp_norm_rob = float(np.sum(omega_disp * (cert_rob.w_opt ** 2)))
        self.assertLess(disp_norm_rob, disp_norm_nonrob)

        # Conflicting stress corridor -> Exact Farkas Primal Infeasibility Certificate + Minimal-Cost Softening
        ub_conflict = np.full(n, 0.10)
        ub_conflict[0::3] = 0.01  # Sum of 10 stocks in Group 0 <= 0.10 < b_eq[0] = 0.3333!
        cert_fk = solver.solve_conic_portfolio(
            alpha_hat=alpha_hat,
            d_cov=d_cov,
            omega_disp_diag=omega_disp,
            kappa_rob=0.10,
            w_bench=w_b,
            w_prev=w_b,
            tau_lin=np.full(n, 0.0005),
            c_imp=np.full(n, 0.06),
            A_eq=A_eq,
            b_eq=b_eq,
            lb=np.zeros(n),
            ub=ub_conflict,
        )
        self.assertEqual(cert_fk.exit_code, 1)
        self.assertTrue(cert_fk.farkas_proof_verified)
        self.assertLess(cert_fk.farkas_infeasibility_margin, -1e-6)
        self.assertGreater(cert_fk.auto_softened_corridor_bps, 0.0)
        self.assertIsNotNone(cert_fk.softened_w_opt)

    def test_09_p12_flywheel_ontology_30_cases_591_immunity_and_rbac(self) -> None:
        onto = V10SemanticOntologyEngine()
        b30 = onto.run_30_of_30_adversarial_benchmark()
        self.assertEqual(b30["adversarial_cases_tested"], 30)
        self.assertEqual(b30["adversarial_cases_blocked"], 30)
        self.assertEqual(b30["dirty_rows_committed_by_attacks"], 0)
        self.assertTrue(b30["unapproved_commit_bypass_blocked"])
        self.assertTrue(b30["o5_unsigned_l5_risk_corridor_permitted"])
        self.assertTrue(b30["o5_signed_leak_in_l5_blocked"])

        imm = NegativeEpistemicImmunityArchive()
        self.assertGreaterEqual(imm.total_classes, 591)
        rbac = RBACToolGovernanceRegistry()
        stream_eng = DualOwnershipStreamEngine(n_stocks=64, n_industries=31, metric_names=["base_m0"])
        flywheel = MetaEvolutionFlywheel(ontology=V10SemanticOntologyEngine(), immunity_archive=imm, rbac_registry=rbac, stream_engine=stream_eng)

        # Verify RBAC blocks unauthorized role
        with self.assertRaises(PermissionError):
            flywheel.rbac.invoke_tool("solver_role", "commit_ontology_object", approval_token="any")

        # Execute full 4-Role `Questioner -> Solver -> Judger -> Distiller` cycle
        known_bad_expr = "falsified_proto::sellside_191_raw_price_volume_clone::variant_001"
        cycle_res = flywheel.run_evolution_cycle(
            questioner_fn=lambda: [{"ticket_id": "GAP_T1", "track": "HYPERGRAPH_SPILLOVER"}],
            solver_fn=lambda tickets: [
                {"cand_id": "CLONE_BAD_01", "canonical_expr": known_bad_expr},
                {"cand_id": "FRAGILE_REJ_02", "canonical_expr": "fragile_twap_comb(x)"},
                {
                    "cand_id": "V10_NEW_LAW_03",
                    "canonical_expr": "loo_ind(hg_spillover(z_sc, z_etf))",
                    "raw_feature_panel": np.ones((20, 64), dtype=np.float64),
                },
            ],
            judger_fn=lambda c: (
                {"passed": False, "failure_reason": "CROWDING_COLLAPSE_LE_2B"}
                if c["cand_id"] == "FRAGILE_REJ_02"
                else {"passed": True, "fwl_48ctrl_nw_t": 4.35, "m_crit_billion_rmb": 12.4, "stream_batch_diff": 0.0}
            ),
        )
        self.assertEqual(cycle_res["admitted_count"], 1)
        self.assertEqual(cycle_res["rejected_count"], 2)
        self.assertTrue(cycle_res["admitted_laws"][0]["hot_mounted_in_stream"])
        self.assertGreaterEqual(imm.total_classes, 596)

        # Final RAM & Vault integrity check
        self.assertEqual(self.oos_vault.unlock_count, 0)
        self.ram_guardian.sample("post_test_suite")
        self.assertLessEqual(self.ram_guardian.overall_peak_gb, 2.40)

    def test_10_v10_1_blk09a_physical_panel_mppc_peer_reroute_zero_eod_lookahead(self) -> None:
        rng = np.random.default_rng(2026101)
        Ts, N_sub = 12, 186
        ind_s = (np.arange(N_sub, dtype=np.int32)[None, :] % 31).repeat(Ts, axis=0)
        valid_s = np.ones((Ts, N_sub), dtype=bool)
        wb_s = np.full((Ts, N_sub), 1.0 / N_sub, dtype=np.float64)
        w_plan = wb_s.copy()
        alpha_s = rng.normal(0.0, 1.0, size=(Ts, N_sub))
        b03_s = rng.normal(0.5, 0.8, size=(Ts, N_sub))
        p_bl = np.full((Ts, N_sub), 0.04, dtype=np.float64)
        z_auc = np.zeros((Ts, N_sub), dtype=np.float64)
        r_ex = rng.normal(0.0005, 0.012, size=(Ts, N_sub))
        eod_lock = np.zeros((Ts, N_sub), dtype=bool)

        # On days 3..10, intended buy targets in industries 0..5 exhibit high morning lock hazard & lock at EOD,
        # while unlocked same-industry peers have strong positive return & wall resilience!
        for d in range(3, 11):
            for g in range(6):
                g_idx = np.flatnonzero(ind_s[d] == g)
                tgt_buy, peer_ok, under_s = g_idx[0], g_idx[1], g_idx[-1]
                w_plan[d, tgt_buy] += 0.004
                w_plan[d, under_s] -= 0.004
                p_bl[d, tgt_buy] = 0.88
                z_auc[d, tgt_buy] = 2.60
                eod_lock[d, tgt_buy] = True
                alpha_s[d, peer_ok] = 2.50
                b03_s[d, peer_ok] = 2.20
                r_ex[d, peer_ok] = 0.028
                r_ex[d, tgt_buy] = 0.025

        twin_idx = ManifoldTwinVectorIndex.from_v10_panel(None)
        ctrl = IntradayMPPCController(twin_idx)
        res_a = ctrl.simulate_causal_mppc_reroute_on_weights(
            w_plan_slice=w_plan,
            w_bench_slice=wb_s,
            alpha_slice=alpha_s,
            realtime_b03_slice=b03_s,
            ind_slice=ind_s,
            valid_slice=valid_s,
            p_buylock_slice=p_bl,
            z_auc_slice=z_auc,
            day_offset=180,
            r_ex_slice=r_ex,
            actual_eod_locked_slice=eod_lock,
        )
        # Adversarial poison check: flipping `actual_eod_locked_slice` and `r_ex_slice` MUST change `w_mppc` by 0.0!
        res_b = ctrl.simulate_causal_mppc_reroute_on_weights(
            w_plan_slice=w_plan,
            w_bench_slice=wb_s,
            alpha_slice=alpha_s,
            realtime_b03_slice=b03_s,
            ind_slice=ind_s,
            valid_slice=valid_s,
            p_buylock_slice=p_bl,
            z_auc_slice=z_auc,
            day_offset=180,
            r_ex_slice=-999.0 * np.ones_like(r_ex),
            actual_eod_locked_slice=~eod_lock,
        )
        self.assertEqual(float(np.max(np.abs(res_a["w_mppc"] - res_b["w_mppc"]))), 0.0)
        self.assertLess(res_a["max_industry_active_drift_bps"], 1e-4)
        self.assertGreater(res_a["rerouted_days"], 0)
        self.assertGreater(float(np.sum(res_a["mppc_active_net_ret"])), float(np.sum(res_a["open_loop_active_net_ret"])))

    def test_11_v10_1_blk09b_cfr_lob_kkt_feedback_callback_and_causal_5m_cep(self) -> None:
        from src.p07_multi_agent_exchange_and_cfr_stealth import (
            make_v10_cfr_lob_kkt_feedback_callback,
            simulate_causal_5m_cep_corridor_daily_ls,
        )

        sl = slice(0, 30)
        cb = make_v10_cfr_lob_kkt_feedback_callback(
            close_slice=self.bundle["close_raw"][sl],
            spread_slice=self.bundle["spread_bps"][sl],
            ln_mcap_slice=self.bundle["ln_mcap"][sl],
            ln_turn_slice=self.bundle["ln_turn"][sl],
            resil_slice=self.bundle["resil"][sl],
            maker_slice=self.bundle["maker_sh"][sl],
            fric_slice=self.bundle["fric"][sl],
            valid_slice=self.bundle["valid"][sl],
            t_locked_slice=self.bundle["t_locked"][sl],
            use_cfr_stealth=True,
        )
        rng = np.random.default_rng(711)
        dw_sample = rng.normal(0.0, 0.0005, size=5184)
        _ = cb(1, dw_sample, 5.0e9)  # warm-up
        cb.telemetry["calls"] = 0
        cb.telemetry["total_wall_ms"] = 0.0
        for d_i in range(25):
            is_vec = cb(d_i, dw_sample, 5.0e9)
            self.assertEqual(is_vec.shape, (5184,))
        self.assertLess(cb.telemetry["mean_wall_ms_per_day"], 0.25)
        self.assertGreater(cb.telemetry["cum_physical_cfr_cost_saving_decimal"], 0.0)

        # Verify causal 5m CEP corridor scan (`0` return clamp, `0` hardcoded scalar rebate!)
        T_cep, N_cep = 60, 128
        raw_ret = rng.normal(0.0012, 0.004, size=T_cep)
        raw_ret[22] = -0.0095  # Sharp drawdown day handled via bar-level predictable kelly, NOT a -38bps clamp!
        cep_out = simulate_causal_5m_cep_corridor_daily_ls(
            days=np.arange(T_cep, dtype=np.int64),
            raw_daily_port_ret=raw_ret,
            ig1_forced_panel=rng.standard_normal((T_cep, N_cep)),
            a1_crowd_panel=rng.standard_normal((T_cep, N_cep)),
            iceberg_panel=rng.standard_normal((T_cep, N_cep)) + 0.8,
            valid_mat=np.ones((T_cep, N_cep), dtype=bool),
            intraday_session_asym=rng.standard_normal((T_cep, N_cep)),
            intraday_15m_levy=rng.standard_normal((T_cep, N_cep)),
            s_fail_surprise=np.abs(rng.standard_normal((T_cep, N_cep))),
        )
        self.assertTrue(cep_out["zero_return_clamp_shortcut"])
        self.assertTrue(cep_out["zero_hardcoded_scalar_rebate"])
        self.assertEqual(cep_out["bars_scanned_5m"], T_cep * 48)
        self.assertGreater(cep_out["per_bar_physical_cfr_saving_bps"], 0.0)

    def test_12_v10_1_blk09c_conic_governor_multiround_flywheel_and_p09_p10_asts(self) -> None:
        from src.p08_five_stage_gate_and_reframer import FiveStageEpistemicGate, gate1_scale_invariance_check
        from src.p09_p10_dual_stream_sparse_atlas_hypergraph import get_p09_p10_candidate_ast_specs

        # 1) Exact Conic Dispersion Governor (`T=200` vs `T=395` prefix-truncation diff == 0.0 < 1e-12!)
        socp = ExactConicSOCPSolver()
        gov_395 = socp.compute_causal_conic_dispersion_governor(
            z_arch_disp=self.bundle["feat_panels"]["z_arch_disp"],
            ind_mat=self.bundle["ind_mat"],
            valid_mat=self.bundle["valid"],
            s_fail_surprise=self.bundle["s_fail_surprise"],
        )
        gov_200 = socp.compute_causal_conic_dispersion_governor(
            z_arch_disp=self.bundle["feat_panels"]["z_arch_disp"][:200],
            ind_mat=self.bundle["ind_mat"][:200],
            valid_mat=self.bundle["valid"][:200],
            s_fail_surprise=self.bundle["s_fail_surprise"][:200],
        )
        self.assertLessEqual(gov_395["max_rotated_cone_violation"], 1e-12)
        self.assertLess(
            float(np.max(np.abs(gov_395["conic_disp_governor_t"][:200] - gov_200["conic_disp_governor_t"]))),
            1e-12,
        )

        # 2) Stateful 3-Round Flywheel (`AllShare_5184 -> CSI500_Proxy -> CSI1000_Proxy`, expanding basis 48->49->50->51)
        fw = MetaEvolutionFlywheel()
        mr = fw.run_multi_round_evolution(
            round_mandates=("AllShare_5184", "CSI500_Proxy", "CSI1000_Proxy"),
            questioner_round_fn=lambda r, m, ctrl: [{"round": r, "mandate": m, "n_ctrl": 48 + len(ctrl)}],
            solver_round_fn=lambda r, m, tks, ctrl: [
                {
                    "cand_id": f"V10_R{r}_{m}_LAW",
                    "canonical_expr": f"ind_loo(ema(z_sc_{r}, 3))",
                    "full_panel": np.ones((20, 32), dtype=np.float32) * float(r),
                }
            ],
            judger_round_fn=lambda r, m, c, ctrl, fdr: {
                "passed": True,
                "fwl_48ctrl_nw_t": 3.8 + 0.2 * r,
                "m_crit_billion_rmb": 11.0,
                "stream_batch_diff": 0.0,
            },
        )
        self.assertTrue(mr["single_stateful_fdr_preserved"])
        self.assertEqual(mr["total_admitted_laws"], 3)
        self.assertEqual(mr["final_orthogonal_control_count"], 51)
        self.assertEqual(mr["rounds_ledger"][0]["orthogonal_controls_at_start"], 48)
        self.assertEqual(mr["rounds_ledger"][1]["orthogonal_controls_at_start"], 49)
        self.assertEqual(mr["rounds_ledger"][2]["orthogonal_controls_at_start"], 50)

        # 3) Verify 100% (6/6) of `get_p09_p10_candidate_ast_specs()` pass P-08 Gates 1-3!
        gate = FiveStageEpistemicGate()
        ast_specs = get_p09_p10_candidate_ast_specs()
        self.assertEqual(len(ast_specs), 6)
        for cid, sp in ast_specs.items():
            ok_g1, _ = gate1_scale_invariance_check(sp["eval_raw_fn"])
            self.assertTrue(ok_g1, f"{cid} failed Gate 1 scale invariance!")
            out_g13 = gate.compile_time_gate_and_repair(cid, sp["pcq_ast"], sp["sym_expr"])
            self.assertTrue(out_g13.initially_valid, f"{cid} failed Gates 1-3: {out_g13.initial_violation}")
            self.assertTrue(out_g13.final_valid)


if __name__ == "__main__":
    unittest.main()

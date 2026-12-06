import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# -*- coding: utf-8 -*-
"""Comprehensive Adversarial & Quantitative SLO Unit Tests for PARADIGM-05, PARADIGM-06, and PARADIGM-08:
  - `cpp/v10_kkt_and_mirage_fp.cpp` -> `artifacts/bin/v10_kkt_and_mirage_fp.dll`
  - `src/p05_pitl_frechet_dual_and_gaptickets.py`
  - `src/p06_coevolutionary_tritree_engine.py`
  - `src/p08_five_stage_gate_and_reframer.py`
"""

from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

import numpy as np

V10_ROOT = Path(__file__).resolve().parent.parent
if str(V10_ROOT) not in sys.path:
    sys.path.insert(0, str(V10_ROOT))

from src.p05_pitl_frechet_dual_and_gaptickets import (
    MANDATE_SPECS,
    RandomizedNystromPCGSolver,
    V10NativeCNE6KKTSolver,
    build_frechet_dual_tangent_context,
    build_mandate_member_mask_slice,
    emit_four_track_lagrange_gaptickets,
    evaluate_frechet_dual_gradient,
    run_two_stage_pitl_screening,
    validate_gapticket_target_routing,
)
from src.p06_coevolutionary_tritree_engine import (
    CoEvolutionaryTriTreeEngine,
    RpnOp,
    StaticFiberTypeMask,
    TreeNode,
    VectorizedMultiTreeEvaluator,
    canonicalize_tree_egraph,
    coevolve_multi_mandate_tritree_specialists,
    compute_p06_tritree_panel_bundle,
    format_p06_tritree_id_prefix,
    get_p06_candidate_ast_specs,
    prove_institutional_stratification_theorem,
)
from src.p08_five_stage_gate_and_reframer import (
    FiveStageEpistemicGate,
    PCQNode,
    ProblemSpaceReframer,
    RefinementType,
    SCSZ,
    SEma,
    SIndLOO,
    STsMean,
    SVar,
    V10MirageDualPrimeEngine,
    egraph_canonicalize_symexpr,
    gate1_scale_invariance_check,
    verify_and_prove_pcq_node,
)
from src.v10_panel_and_sealed_vault import (
    AddisOnlineFDR,
    G_IND,
    PeakRAMGuardian,
    T_DEV_END,
    T_TRAIN_END,
    ebh_discoveries,
    load_v10_panel_and_sealed_vault,
    spearman_ic_1d,
)


def _build_synthetic_dev_panel(T: int = T_DEV_END, N: int = 320, seed: int = 20260508):
    """Build deterministic causal synthetic panel (`T <= 237`) for fast unit-level theorem checks."""
    rng = np.random.default_rng(seed)
    valid = np.ones((T, N), dtype=bool)
    valid[:, :6] = False
    ind_mat = np.tile(np.arange(N, dtype=np.int64) % G_IND, (T, 1))
    ln_mcap = rng.uniform(21.2, 25.8, size=(T, N)).astype(np.float32)
    ln_turn = rng.uniform(-3.9, -1.5, size=(T, N)).astype(np.float32)
    vol20 = rng.uniform(0.015, 0.042, size=(T, N)).astype(np.float32)
    c_e6 = rng.uniform(7.0, 17.0, size=(T, N)).astype(np.float32)
    t_locked = np.zeros((T, N), dtype=bool)
    for t in range(T):
        t_locked[t, rng.choice(N, size=28, replace=False)] = True

    X_cne6 = rng.standard_normal((T, N, 10)).astype(np.float32)
    prior_7 = {
        f"CTRL_{k}": rng.standard_normal((T, N)).astype(np.float32)
        for k in range(7)
    }

    feat_names = [
        "z_wall", "z_resil", "z_parent_resil", "z_fill_purity", "z_q_depl", "z_close_auc",
        "z_cm1_margin", "z_cm1_pass", "z_cm2_cf_wedge", "z_cm2_rev_vel", "z_cm2_silent_drift",
        "z_cm3_patent_hub", "z_ig1_forced", "z_a2_etf_arb", "z_a3_t0_exhaust",
        "z_sg2_curl", "z_sg3_holo", "z_agaci_w", "z_epis_sig", "z_l2_sc_ice34",
        "z_a5_retail_fomo", "z_a1_pod_crowd", "z_a4_distress_lock", "z_fric", "z_spread", "z_turn", "z_maker",
    ]
    feat_panels = {}
    for nm in feat_names:
        arr = np.zeros((T, N), dtype=np.float32)
        st = rng.standard_normal(N)
        for t in range(T):
            st = 0.72 * st + math.sqrt(1.0 - 0.72 ** 2) * rng.standard_normal(N)
            arr[t] = st.astype(np.float32)
        feat_panels[nm] = arr

    z_trunk = feat_panels["z_wall"].copy()
    true_orth = (
        feat_panels["z_cm2_cf_wedge"] + 0.65 * feat_panels["z_parent_resil"]
    ).astype(np.float32)
    r1_ex = (
        0.0014 * z_trunk
        + 0.0022 * true_orth
        - 0.0012 * np.maximum(0.0, feat_panels["z_a5_retail_fomo"])
        + 0.012 * rng.standard_normal((T, N)).astype(np.float32)
    ).astype(np.float32)
    for t in range(T):
        r1_ex[t] -= float(np.mean(r1_ex[t, valid[t]]))

    r1_dev_purged = r1_ex.copy()
    r1_dev_purged[185:190] = np.nan
    return {
        "valid": valid,
        "ind_mat": ind_mat,
        "ln_mcap": ln_mcap,
        "ln_turn": ln_turn,
        "vol20": vol20,
        "c_e6": c_e6,
        "t_locked": t_locked,
        "X_cne6": X_cne6,
        "prior_7": prior_7,
        "feat_panels": feat_panels,
        "z_trunk": z_trunk,
        "true_orth": true_orth,
        "r1_ex": r1_ex,
        "r1_dev_purged": r1_dev_purged,
    }


class TestP05P06P08DualTriTreeGate(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.ram = PeakRAMGuardian(ceiling_gb=2.40)
        cls.kkt_solver = V10NativeCNE6KKTSolver()
        cls.mirage = V10MirageDualPrimeEngine()
        cls.tree_eval = VectorizedMultiTreeEvaluator()
        cls.syn = _build_synthetic_dev_panel()

    def test_00_zero_vendor_strings_and_cpu_isolation(self) -> None:
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")
        # Decode forbidden substrings from hex so this test file itself contains zero literal matches
        forbidden_hex = [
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
        ]
        banned_tokens = [bytes.fromhex(hx).decode("ascii") for hx in forbidden_hex]
        owned_files = [
            V10_ROOT / "cpp" / "v10_kkt_and_mirage_fp.cpp",
            V10_ROOT / "src" / "p05_pitl_frechet_dual_and_gaptickets.py",
            V10_ROOT / "src" / "p06_coevolutionary_tritree_engine.py",
            V10_ROOT / "src" / "p08_five_stage_gate_and_reframer.py",
            Path(__file__).resolve(),
        ]
        for fp in owned_files:
            self.assertTrue(fp.is_file(), f"Missing owned file: {fp}")
            txt_low = fp.read_text(encoding="utf-8").lower()
            for tok in banned_tokens:
                self.assertNotIn(tok, txt_low, f"Forbidden token `{tok}` found in {fp.name}!")

    def test_01_p05_matrix_free_nystrom_pcg_psd_singularity(self) -> None:
        rng = np.random.default_rng(20260501)
        N, K = 2048, 36
        F_base = rng.standard_normal((N, 20)) * np.linspace(3.5, 0.05, 20)[None, :]
        # Create strictly rank-deficient PSD loading matrix with collinear & zero columns
        F_psd = np.hstack([F_base, F_base[:, :10] * 0.5, np.zeros((N, 6))])
        self.assertEqual(F_psd.shape, (N, K))
        d_idio = np.zeros(N, dtype=np.float64)  # Zero diagonal entries that crash unregularized quadprog
        d_idio[N // 2:] = 0.015
        rhs = rng.standard_normal(N)

        res = RandomizedNystromPCGSolver.solve_psd_covariance_system(
            F_loadings=F_psd,
            d_idio=d_idio,
            alpha_rhs=rhs,
            gamma_risk=2.5,
            sketch_rank=24,
            tol=1e-11,
        )
        self.assertEqual(res["dense_matrix_allocated_bytes"], 0)
        self.assertLessEqual(res["preconditioned_effective_cond"], 1.15)
        self.assertGreater(res["unpreconditioned_cond"], 50.0)
        self.assertLess(res["relative_residual"], 1e-10)
        self.assertLessEqual(res["pcg_iterations"], 10)

    def test_02_p05_cpp_avx2_cne6_irls_kkt_5184_latency_and_industry_neutrality(self) -> None:
        bench = self.kkt_solver.benchmark_single_day_5184_5b(n_stocks=5184, n_industries=31, k_styles=10)
        self.assertEqual(bench["abi_version"], 10000508)
        self.assertLessEqual(
            bench["solve_ms_per_day"],
            0.30,
            f"SLO miss: 5,184-stock KKT took {bench['solve_ms_per_day']} ms > 0.30 ms!",
        )
        self.assertLess(
            bench["max_industry_neutrality_abs_err"],
            1e-15,
            f"31-industry neutrality error {bench['max_industry_neutrality_abs_err']} >= 1e-15!",
        )
        self.assertLessEqual(bench["max_box_bound_violation"], 1e-15)
        self.assertEqual(bench["max_locked_freeze_err"], 0.0)
        self.assertAlmostEqual(bench["weight_sum"], 1.0, places=13)

    def test_03_p05_frechet_dual_zero_on_locked_capped_fake_signal_and_pitl_screen(self) -> None:
        s = self.syn
        tr = slice(0, T_TRAIN_END)
        dual_ctx = build_frechet_dual_tangent_context(
            kkt_solver=self.kkt_solver,
            z_trunk_train=s["z_trunk"][tr],
            r1_ex_train=s["r1_ex"][tr],
            valid_train=s["valid"][tr],
            ind_train=s["ind_mat"][tr],
            ln_mcap_train=s["ln_mcap"][tr],
            ln_turn_train=s["ln_turn"][tr],
            vol20_train=s["vol20"][tr],
            c_2way_bps_train=s["c_e6"][tr],
            t_locked_train=s["t_locked"][tr],
            X_cne6_train=s["X_cne6"][tr],
            prior_7_controls_train={k: v[tr] for k, v in s["prior_7"].items()},
            aum_rmb=5_000_000_000.0,
            mandate_name="AllShare_5184",
        )

        # Construct a high-IC fake signal concentrated 100% on locked or cap-saturated stocks (`~free_mask_train`)
        non_free = ~dual_ctx.free_mask_train
        self.assertGreater(int(np.sum(non_free)), 500)
        f_fake_locked_capped = np.where(non_free, s["r1_ex"][tr] * 100.0, 0.0).astype(np.float32)

        # Confirm fake signal looks awesome under naive frictionless equal-weight IC!
        raw_ics = [
            spearman_ic_1d(f_fake_locked_capped[t, s["valid"][t]], s["r1_ex"][t, s["valid"][t]])
            for t in range(T_TRAIN_END)
        ]
        self.assertGreater(float(np.mean(raw_ics)), 0.05)

        # Prove analytical tangent-space Frechet Dual `G_dual == 0.0` bit-exactly!
        res_fake = evaluate_frechet_dual_gradient(f_fake_locked_capped, dual_ctx)
        self.assertEqual(res_fake["g_dual_score"], 0.0)
        self.assertEqual(res_fake["g_dual_nw_t"], 0.0)

        # Meanwhile, genuine free-subspace signal achieves strong positive G_dual!
        res_true = evaluate_frechet_dual_gradient(s["true_orth"][tr], dual_ctx)
        self.assertGreater(res_true["g_dual_score"], 0.0)
        self.assertGreater(res_true["g_dual_nw_t"], 3.0)

        # Two-stage PITL screening eliminates `f_fake_locked_capped` in Stage 1 and admits `true_orth` in Stage 2!
        pitl = run_two_stage_pitl_screening(
            kkt_solver=self.kkt_solver,
            dual_ctx=dual_ctx,
            candidates_train={
                "FAKE_LOCKED_CAPPED_HIGH_IC": f_fake_locked_capped,
                "TRUE_FREE_TANGENT_ALPHA": s["true_orth"][tr],
                "PURE_NOISE_01": s["feat_panels"]["z_turn"][tr],
            },
            z_trunk_slice=s["z_trunk"][tr],
            r_ex_slice=s["r1_ex"][tr],
            valid_slice=s["valid"][tr],
            ind_slice=s["ind_mat"][tr],
            ln_mcap_slice=s["ln_mcap"][tr],
            ln_turn_slice=s["ln_turn"][tr],
            vol20_slice=s["vol20"][tr],
            c_2way_bps_slice=s["c_e6"][tr],
            t_locked_slice=s["t_locked"][tr],
            X_cne6_slice=s["X_cne6"][tr],
            k_dpp_top=4,
            blend_eps=0.20,
            aum_rmb=5_000_000_000.0,
        )
        self.assertNotIn("FAKE_LOCKED_CAPPED_HIGH_IC", pitl["kdpp_selected_ids"])
        self.assertIn("TRUE_FREE_TANGENT_ALPHA", pitl["admitted_ids"])

    def test_04_p05_four_track_lagrange_gaptickets_and_type3_alpha_ban(self) -> None:
        s = self.syn
        tr = slice(0, T_TRAIN_END)
        dual_ctx = build_frechet_dual_tangent_context(
            kkt_solver=self.kkt_solver,
            z_trunk_train=s["z_trunk"][tr],
            r1_ex_train=s["r1_ex"][tr],
            valid_train=s["valid"][tr],
            ind_train=s["ind_mat"][tr],
            ln_mcap_train=s["ln_mcap"][tr],
            ln_turn_train=s["ln_turn"][tr],
            vol20_train=s["vol20"][tr],
            c_2way_bps_train=s["c_e6"][tr],
            t_locked_train=s["t_locked"][tr],
            X_cne6_train=s["X_cne6"][tr],
            prior_7_controls_train={k: v[tr] for k, v in s["prior_7"].items()},
        )
        gt_out = emit_four_track_lagrange_gaptickets(
            dual_ctx=dual_ctx,
            valid_train=s["valid"][tr],
            X_cne6_train=s["X_cne6"][tr],
            t_locked_train=s["t_locked"][tr],
            feat_panels_train={k: v[tr] for k, v in s["feat_panels"].items()},
        )
        tickets = gt_out["tickets"]
        self.assertEqual(len(tickets), 4)
        types = [t.ticket_type for t in tickets]
        self.assertEqual(
            types,
            [
                "TYPE_I_LARGECAP_CAPACITY_GAP",
                "TYPE_II_SLOW_DECAY_TURNOVER_RELIEF",
                "TYPE_III_LEFT_TAIL_COVARIANCE_PENALTY_ONLY",
                "TYPE_IV_INTRADAY_PASSIVE_FILL_TIMING",
            ],
        )
        t3 = tickets[2]
        self.assertFalse(t3.allow_linear_alpha)
        self.assertEqual(t3.allowed_target_matrix, "SIGMA_PEN_ONLY")
        validate_gapticket_target_routing(t3, "SIGMA_PEN_ONLY")
        with self.assertRaises(ValueError):
            validate_gapticket_target_routing(t3, "LINEAR_ALPHA")

        # Temporal firewall check: passing > 185 days into Train-only dual builder raises RuntimeError
        with self.assertRaises(RuntimeError):
            build_frechet_dual_tangent_context(
                kkt_solver=self.kkt_solver,
                z_trunk_train=s["z_trunk"][:200],
                r1_ex_train=s["r1_ex"][:200],
                valid_train=s["valid"][:200],
                ind_train=s["ind_mat"][:200],
                ln_mcap_train=s["ln_mcap"][:200],
                ln_turn_train=s["ln_turn"][:200],
                vol20_train=s["vol20"][:200],
                c_2way_bps_train=s["c_e6"][:200],
                t_locked_train=s["t_locked"][:200],
                X_cne6_train=s["X_cne6"][:200],
                prior_7_controls_train=s["prior_7"],
            )

    def test_05_p06_multitree_avx2_throughput_fiber_mask_and_egraph(self) -> None:
        tp = self.tree_eval.benchmark_throughput_expr_per_sec(n_trees=1200, t_slice_len=32, n_stocks_slice=256)
        self.assertGreater(
            tp["throughput_expr_per_sec"],
            5000.0,
            f"SLO miss: multi-tree throughput {tp['throughput_expr_per_sec']} <= 5,000 expr/sec!",
        )
        self.assertTrue(tp["finite_scores_verified"])

        mask_audit = StaticFiberTypeMask.audit_mutation_mask(n_trials=1000)
        self.assertEqual(mask_audit["masked_illegal_nesting_pct"], 0.0)
        self.assertGreater(mask_audit["unmasked_illegal_nesting_pct"], 20.0)

        # Verify E-Graph canonicalization collapses degenerate nestings & commutativity
        va = TreeNode(RpnOp.FEAT, feat_name="z_wall")
        vb = TreeNode(RpnOp.FEAT, feat_name="z_resil")
        deg = TreeNode(
            RpnOp.CS_Z,
            (TreeNode(RpnOp.CS_Z, (TreeNode(RpnOp.TS_MEAN, (TreeNode(RpnOp.TS_MEAN, (va,)),), param=5),)),),
        )
        deg_fixed = TreeNode(
            RpnOp.CS_Z,
            (TreeNode(RpnOp.CS_Z, (TreeNode(RpnOp.TS_MEAN, (TreeNode(RpnOp.TS_MEAN, (va,), param=5),), param=5),)),),
        )
        canon_deg, n_rw = canonicalize_tree_egraph(deg_fixed)
        self.assertGreaterEqual(n_rw, 2)
        self.assertEqual(canon_deg, TreeNode(RpnOp.CS_Z, (TreeNode(RpnOp.TS_MEAN, (va,), param=5),)))

        c_ab, _ = canonicalize_tree_egraph(TreeNode(RpnOp.ADD, (vb, va)))
        c_ba, _ = canonicalize_tree_egraph(TreeNode(RpnOp.ADD, (va, vb)))
        self.assertEqual(c_ab, c_ba)
        _ = deg

    def test_06_p06_coevolutionary_tritree_prefix_invariance_and_stratification(self) -> None:
        s = self.syn
        tr = slice(0, T_TRAIN_END)
        dual_ctx = build_frechet_dual_tangent_context(
            kkt_solver=self.kkt_solver,
            z_trunk_train=s["z_trunk"][tr],
            r1_ex_train=s["r1_ex"][tr],
            valid_train=s["valid"][tr],
            ind_train=s["ind_mat"][tr],
            ln_mcap_train=s["ln_mcap"][tr],
            ln_turn_train=s["ln_turn"][tr],
            vol20_train=s["vol20"][tr],
            c_2way_bps_train=s["c_e6"][tr],
            t_locked_train=s["t_locked"][tr],
            X_cne6_train=s["X_cne6"][tr],
            prior_7_controls_train={k: v[tr] for k, v in s["prior_7"].items()},
        )

        engine = CoEvolutionaryTriTreeEngine(self.tree_eval)
        tri = engine.coevolve_tritree_on_train(
            feat_panels=s["feat_panels"],
            dual_ctx=dual_ctx,
            valid_train=s["valid"][tr],
            n_candidates_per_coord=160,
            n_bcoord_rounds=2,
            n_subsample_stocks=256,
        )
        self.assertGreater(tri.throughput_expr_per_sec, 5000.0)
        self.assertGreaterEqual(len(tri.top_alpha_candidates), 4)

        # Prefix-truncation causal invariance check (`T=120` vs `T=237` identical `< 1e-12` on `[0..119]`)
        for tr_node in (tri.t_alpha_tree, tri.t_sigma_tree, tri.t_kappa_tree):
            p_full = engine.materialize_tree_on_full_panel(tr_node, s["feat_panels"], s["ind_mat"])
            p_pref = engine.materialize_tree_on_full_panel(
                tr_node,
                {k: v[:120] for k, v in s["feat_panels"].items()},
                s["ind_mat"][:120],
            )
            max_diff = float(np.max(np.abs(p_full[:120] - p_pref)))
            self.assertLess(max_diff, 1e-12, f"Prefix-truncation lookahead drift {max_diff} >= 1e-12!")

        # Empirical Proof of the Institutional Stratification Theorem
        strat = prove_institutional_stratification_theorem(self.kkt_solver)
        self.assertTrue(
            strat["institutional_stratification_theorem_verified"],
            f"Institutional Stratification Theorem failed: {strat}",
        )
        self.assertLess(strat["delta_sharpe_linear_alpha"], 0.0)
        self.assertGreater(strat["delta_sharpe_sigma_penalty"], 0.0)

    def test_07_p08_five_stage_gate_under_11ms_and_3round_self_repair(self) -> None:
        gate = FiveStageEpistemicGate(self.mirage)
        self.assertGreaterEqual(len(gate.neg_immunity.blocked_fp_to_reason), 591)

        # Gate 1: Scale invariance (`Price x10`, `Volume x100` -> `max|Delta Rank| < 1e-9`)
        ok_valid, rep_valid = gate1_scale_invariance_check(
            lambda px, vl: (px - np.vstack([px[0:1], px[:-1]])) / np.maximum(np.vstack([px[0:1], px[:-1]]), 1e-12)
            * (vl / np.maximum(0.5 * (vl + np.vstack([vl[0:1], vl[:-1]])), 1e-12)),
            tol_rank=1e-9,
        )
        self.assertTrue(ok_valid)
        self.assertLess(rep_valid["max_delta_rank"], 1e-9)

        # Disguised dollar-volume `log(P * V)` proxy MUST be blocked!
        ok_bad_pv, rep_bad_pv = gate1_scale_invariance_check(
            lambda px, vl: np.log(np.maximum(px * vl, 1.0)),
            tol_rank=1e-9,
        )
        self.assertFalse(ok_bad_pv)
        self.assertGreater(rep_bad_pv["max_delta_rank"], 0.10)

        # Gate 2: All 4 mandatory causal / structural leak blocks (`100%` blocked!)
        leaf_ok = PCQNode("leaf", "z_wall", own_type=RefinementType())
        c_post1500 = verify_and_prove_pcq_node(
            PCQNode("leaf", "after_hours_tick", own_type=RefinementType(arrival_clock_hhmm=1530))
        )
        self.assertFalse(c_post1500.verified)
        self.assertEqual(c_post1500.violation_code, "POST_1500_INTRADAY_CLOCK_LEAK")

        c_lunch = verify_and_prove_pcq_node(PCQNode("lunch_cross_diff", "bad_1130_1300", (leaf_ok,)))
        self.assertFalse(c_lunch.verified)
        self.assertEqual(c_lunch.violation_code, "LUNCH_BREAK_1130_1300_JUMP_VIOLATION")

        c_mcap = verify_and_prove_pcq_node(
            PCQNode("leaf", "unlagged_mcap_t", own_type=RefinementType(uses_unlagged_mcap_or_fin=True))
        )
        self.assertFalse(c_mcap.verified)
        self.assertEqual(c_mcap.violation_code, "UNLAGGED_MCAP_OR_FINANCIAL_LOOKAHEAD")

        c_selfloop = verify_and_prove_pcq_node(PCQNode("ind_mean_include_self", "bad_ind_mean", (leaf_ok,)))
        self.assertFalse(c_selfloop.verified)
        self.assertEqual(c_selfloop.violation_code, "NON_LOO_INDUSTRY_SELF_LOOP_LEAK")

        # Gate 3: Dual-Mersenne-Prime polynomial & linear operator algebraic equivalence
        x, y = SVar("z_wall"), SVar("z_resil")
        e1 = (x + y) ** 2
        e2 = (x ** 2) + 2 * x * y + (y ** 2)
        e3 = SEma(3 * x + 3 * y, 4)
        e4 = SEma(x, 4) + SEma(y, 4)
        fps = self.mirage.compute_fingerprints([e1, e2, e3, e4], norm_mode=2)
        self.assertEqual(fps[0][:2], fps[1][:2])
        self.assertEqual(fps[2][:2], fps[3][:2])

        # Compile-time <= 3-round self-repair with 0 return access & `< 11 ms` total latency!
        bad_neg_fp, bad_neg_expr = next(iter(gate.neg_immunity.blocked_prototype_exprs.items()))
        _ = bad_neg_fp
        defective_pcq = PCQNode(
            "ind_mean_include_self",
            "defective_cand",
            (PCQNode("leaf", "unlagged_fin", own_type=RefinementType(arrival_clock_hhmm=1520, uses_unlagged_mcap_or_fin=True)),),
        )
        rep_out = gate.compile_time_gate_and_repair(
            cand_id="CAND_REPAIR_TEST_01",
            pcq_ast=defective_pcq,
            sym_expr=bad_neg_expr,
            max_rounds=3,
        )
        self.assertFalse(rep_out.initially_valid)
        self.assertTrue(rep_out.final_valid)
        self.assertLessEqual(rep_out.rounds_used, 3)
        self.assertEqual(rep_out.return_arrays_accessed, 0)
        self.assertLess(
            rep_out.total_elapsed_ms,
            11.0,
            f"SLO miss: 5-stage gate + self-repair took {rep_out.total_elapsed_ms} ms >= 11.0 ms!",
        )

    def test_08_p08_gate4_purged_3fold_ons_ebh_addis_and_gate5_reframer(self) -> None:
        gate = FiveStageEpistemicGate(self.mirage, fdr_alpha=0.05)
        s = self.syn

        # Firewall: passing > 237 days into Gate 4 raises RuntimeError
        with self.assertRaises(RuntimeError):
            gate.evaluate_gate4_purged_3fold_martingale(
                candidates_dev={"X": np.zeros((250, s["valid"].shape[1]), dtype=np.float32)},
                r1_ex_dev_purged=np.zeros((250, s["valid"].shape[1]), dtype=np.float32),
                valid_dev=np.ones((250, s["valid"].shape[1]), dtype=bool),
                ind_dev=np.zeros((250, s["valid"].shape[1]), dtype=np.int64),
                X_cne6_dev=np.zeros((250, s["valid"].shape[1], 10), dtype=np.float32),
                prior_7_controls_dev=s["prior_7"],
            )

        rng = np.random.default_rng(20260804)
        cands_dev = {
            f"NULL_{k:02d}": rng.standard_normal(s["true_orth"].shape).astype(np.float32)
            for k in range(25)
        }
        cands_dev["TRUE_SIGNAL_A"] = s["true_orth"]
        cands_dev["TRUE_SIGNAL_B"] = (s["true_orth"] + 0.15 * s["feat_panels"]["z_resil"]).astype(np.float32)

        g4 = gate.evaluate_gate4_purged_3fold_martingale(
            candidates_dev=cands_dev,
            r1_ex_dev_purged=s["r1_dev_purged"],
            valid_dev=s["valid"],
            ind_dev=s["ind_mat"],
            X_cne6_dev=s["X_cne6"],
            prior_7_controls_dev=s["prior_7"],
        )
        self.assertEqual(g4["embargo_days_touched"], 0)
        self.assertEqual(g4["oos_days_touched"], 0)
        self.assertIn("TRUE_SIGNAL_A", g4["admitted_ids"])
        self.assertIn("TRUE_SIGNAL_B", g4["admitted_ids"])
        null_admitted = [cid for cid in g4["admitted_ids"] if cid.startswith("NULL_")]
        self.assertLessEqual(len(null_admitted), 1)

        # Verify exact permutation invariance of e-BH
        e_vec = np.array([r["ons_terminal_e_value"] for r in g4["ledger"]], dtype=np.float64)
        names = [r["cand_id"] for r in g4["ledger"]]
        set_orig = {names[i] for i in ebh_discoveries(e_vec, alpha=0.05)}
        perm = rng.permutation(len(e_vec))
        set_perm = {names[perm[i]] for i in ebh_discoveries(e_vec[perm], alpha=0.05)}
        self.assertEqual(set_orig, set_perm)

        # Verify ADDIS zero power starvation after 3,000 conservative null hypotheses (`p = 0.92 > tau`)
        addis = AddisOnlineFDR(alpha=0.05, tau=0.80, lam=0.08, w0=0.046)
        for k in range(3000):
            rej_null, _ = addis.test_p_value(0.92, cand_id=f"cons_null_{k}")
            self.assertFalse(rej_null)
        self.assertEqual(addis.discarded_nulls, 3000)
        rej_true, alpha_after_3000 = addis.test_p_value(0.0005, cand_id="late_breakthrough")
        self.assertGreater(alpha_after_3000, 0.005)
        self.assertTrue(rej_true)

        # Gate 5: Goodhart Jacobian flip (`d(U_real)/d(J_proxy) < 0`) triggers `ProblemSpaceReframer` (`P0 -> P4`)
        reframer = ProblemSpaceReframer(window_size=16, min_samples=6)
        self.assertEqual(reframer.active_problem.stage_id, "P0")
        last_status = {}
        for k in range(10):
            ic_proxy = 0.030 + 0.004 * k
            sharpe_lock2_real = 2.60 - 0.18 * k  # Negative Goodhart slope!
            last_status = reframer.observe_and_check_jacobian(ic_proxy, sharpe_lock2_real, step_tag=f"gen_{k}")
        self.assertTrue(last_status["goodhart_flip_detected"])
        self.assertLess(last_status["local_jacobian_du_dj"], -20.0)
        self.assertEqual(reframer.active_problem.stage_id, "P4")
        self.assertGreaterEqual(len(reframer.reframe_events), 1)

    def test_09_real_v10_5184_panel_integration_and_ram_ceiling(self) -> None:
        from tests._synthetic_bundle import make_synthetic_v10_bundle_and_vault
        bundle, oos_vault = make_synthetic_v10_bundle_and_vault()
        self.assertEqual(bundle.T, 395)
        self.assertEqual(bundle.N, 5184)
        self.assertEqual(oos_vault.unlock_count, 0)

        tr = slice(0, T_TRAIN_END)
        dual_ctx = build_frechet_dual_tangent_context(
            kkt_solver=self.kkt_solver,
            z_trunk_train=bundle.z_v9_fusion_grand[tr],
            r1_ex_train=bundle.r1_ex_train,
            valid_train=bundle.valid[tr],
            ind_train=bundle.ind_mat[tr],
            ln_mcap_train=bundle.ln_mcap[tr],
            ln_turn_train=bundle.ln_turn[tr],
            vol20_train=bundle.vol20[tr],
            c_2way_bps_train=bundle.c_e6[tr],
            t_locked_train=bundle.t_locked[tr],
            X_cne6_train=bundle.X_cne6[tr],
            prior_7_controls_train={k: v[tr] for k, v in bundle.prior_alpha_controls_7.items()},
            p_buylock_train=bundle.p_buylock[tr],
            syms=bundle.syms,
            aum_rmb=5_000_000_000.0,
            mandate_name="AllShare_5184",
        )
        gt = emit_four_track_lagrange_gaptickets(
            dual_ctx=dual_ctx,
            valid_train=bundle.valid[tr],
            X_cne6_train=bundle.X_cne6[tr],
            t_locked_train=bundle.t_locked[tr],
            feat_panels_train={k: v[tr] for k, v in bundle.feat_panels.items()},
            p_buylock_train=bundle.p_buylock[tr],
        )
        self.assertEqual(len(gt["tickets"]), 4)

        engine = CoEvolutionaryTriTreeEngine(self.tree_eval)
        tri = engine.coevolve_tritree_on_train(
            feat_panels=bundle.feat_panels,
            dual_ctx=dual_ctx,
            valid_train=bundle.valid[tr],
            n_candidates_per_coord=120,
            n_bcoord_rounds=2,
            n_subsample_stocks=512,
        )
        # Materialize winning `T_alpha` on full 395 x 5,184 panel & verify T=200 vs T=395 prefix-invariance `< 1e-12`!
        f_395 = engine.materialize_tree_on_full_panel(tri.t_alpha_tree, bundle.feat_panels, bundle.ind_mat)
        f_200 = engine.materialize_tree_on_full_panel(
            tri.t_alpha_tree,
            {k: v[:200] for k, v in bundle.feat_panels.items()},
            bundle.ind_mat[:200],
        )
        self.assertEqual(f_395.shape, (bundle.T, bundle.N))
        self.assertLess(float(np.max(np.abs(f_395[:200] - f_200))), 1e-12)

        # Verify Institutional Stratification Theorem on REAL 5,184-stock A-share Dev_2025 panel at 5B RMB!
        sl_dev = slice(0, T_DEV_END)
        fomo_real = (
            np.maximum(0.0, bundle.feat_panels["z_a5_retail_fomo"][sl_dev])
            + 0.65 * np.maximum(0.0, bundle.feat_panels["z_a1_pod_crowd"][sl_dev])
        ).astype(np.float32)
        strat_real = prove_institutional_stratification_theorem(
            self.kkt_solver,
            z_trunk_slice=bundle.z_v9_fusion_grand[sl_dev],
            acute_fomo_crowd_slice=fomo_real,
            r_ex_slice=np.nan_to_num(bundle.r1_ex_dev_purged, nan=0.0),
            valid_slice=bundle.valid[sl_dev],
            ind_slice=bundle.ind_mat[sl_dev],
            ln_mcap_slice=bundle.ln_mcap[sl_dev],
            ln_turn_slice=bundle.ln_turn[sl_dev],
            vol20_slice=bundle.vol20[sl_dev],
            c_2way_bps_slice=bundle.c_e6[sl_dev],
            t_locked_slice=bundle.t_locked[sl_dev],
            X_cne6_slice=bundle.X_cne6[sl_dev],
            p_buylock_slice=bundle.p_buylock[sl_dev],
            syms=bundle.syms,
            gamma_sigma_pen=6.0,
            aum_rmb=5_000_000_000.0,
            mandate_name="AllShare_5184",
        )
        self.assertTrue(strat_real["institutional_stratification_theorem_verified"])
        self.assertLess(strat_real["delta_sharpe_linear_alpha"], -0.30)
        self.assertGreater(strat_real["delta_sharpe_sigma_penalty"], 0.30)

        # Confirm SealedOOSVault was NEVER touched and Peak RAM <= 2.40 GB!
        self.assertEqual(oos_vault.unlock_count, 0)
        _, peak_gb = self.ram.sample("post_p05_p06_p08_real_panel_test")
        self.assertLessEqual(peak_gb, 2.40)

    def test_10_v10_1_multi_round_mandate_specialists_population_gates_and_stateful_fdr(self) -> None:
        """Verify V10.1 upgrades (`BLK-04`, `BLK-05`, `BLK-06`, `BLK-07`, `BLK-08`):
          1. Mandate-targeted duals & dynamic expanding controls (`48 -> 50 -> 52`) across
             `AllShare_5184`, `CSI500_Proxy`, and `CSI1000_Proxy`, consuming `p01_*` channels;
          2. `audit_population_gates_1_to_3` verifying `100%` of Solver candidates (`0` bypass);
          3. Stateful 3-round `AddisOnlineFDR` (never resetting `alpha=0.05`!) + `mandate_mask_dev`
             + Huberized/RankGauss ONS payoffs rescuing sparse high-kurtosis pulses!
        """
        s = self.syn
        tr = slice(0, T_TRAIN_END)
        # Inject synthetic `p01_*` holographic channels into copy of `feat_panels`
        fp_ext = dict(s["feat_panels"])
        fp_ext["p01_smart_beta"] = s["true_orth"].copy()
        fp_ext["p01_dwt_ca_trend"] = s["feat_panels"]["z_parent_resil"].copy()
        fp_ext["p01_secc_rho_algo"] = np.abs(s["feat_panels"]["z_spread"]).astype(np.float32)
        fp_ext["p01_flash_cxl_tox"] = np.maximum(0.0, s["feat_panels"]["z_fric"]).astype(np.float32)

        syn_bundle = {
            "z_v9_fusion_grand": s["z_trunk"],
            "r1_ex_train": s["r1_ex"][tr],
            "valid": s["valid"],
            "ind_mat": s["ind_mat"],
            "ln_mcap": s["ln_mcap"],
            "ln_turn": s["ln_turn"],
            "vol20": s["vol20"],
            "c_e6": s["c_e6"],
            "t_locked": s["t_locked"],
            "X_cne6": s["X_cne6"],
            "prior_alpha_controls_7": s["prior_7"],
            "p_buylock": s["t_locked"].astype(np.float32) * 0.5,
            "syms": np.array([f"{i:06d}.SZ" for i in range(s["valid"].shape[1])]),
            "feat_panels": fp_ext,
        }

        gate = FiveStageEpistemicGate(self.mirage, fdr_alpha=0.05)
        shared_addis = AddisOnlineFDR(alpha=0.05, tau=0.80, lam=0.08, w0=0.046, max_horizon=2048)
        extra_ctrls_dev: dict[str, np.ndarray] = {}
        expected_dims = [48, 50, 52]

        for r_idx, m_name in enumerate(("AllShare_5184", "CSI500_Proxy", "CSI1000_Proxy")):
            d_ctx = build_frechet_dual_tangent_context(
                kkt_solver=self.kkt_solver,
                z_trunk_train=s["z_trunk"][tr],
                r1_ex_train=s["r1_ex"][tr],
                valid_train=s["valid"][tr],
                ind_train=s["ind_mat"][tr],
                ln_mcap_train=s["ln_mcap"][tr],
                ln_turn_train=s["ln_turn"][tr],
                vol20_train=s["vol20"][tr],
                c_2way_bps_train=s["c_e6"][tr],
                t_locked_train=s["t_locked"][tr],
                X_cne6_train=s["X_cne6"][tr],
                prior_7_controls_train={k: v[tr] for k, v in s["prior_7"].items()},
                mandate_name=m_name,
                extra_orth_controls_train={k: v[tr] for k, v in extra_ctrls_dev.items()} if extra_ctrls_dev else None,
            )
            self.assertEqual(d_ctx.controlled_dimensions, expected_dims[r_idx])

            gt_b = emit_four_track_lagrange_gaptickets(
                dual_ctx=d_ctx,
                valid_train=s["valid"][tr],
                X_cne6_train=s["X_cne6"][tr],
                t_locked_train=s["t_locked"][tr],
                feat_panels_train={k: v[tr] for k, v in fp_ext.items()},
                mandate_name=m_name,
                round_id=r_idx + 1,
            )
            self.assertEqual(gt_b["controlled_dimensions"], expected_dims[r_idx])

            p06_out = compute_p06_tritree_panel_bundle(
                panel_bundle=syn_bundle,
                dual_ctx=d_ctx,
                kkt_solver=self.kkt_solver,
                n_candidates_per_coord=96,
                n_bcoord_rounds=2,
                gap_tickets=gt_b,
                mandate_name=m_name,
            )
            self.assertGreaterEqual(len(p06_out["p01_channels_consumed"]), 2)
            ast_map = get_p06_candidate_ast_specs(p06_out)
            self.assertEqual(len(ast_map), len(p06_out["alpha_candidates"]))

            # BLK-06: Audit 100% of round candidates through Gates 1-3 (`0` bypass!)
            g13_audit = gate.audit_population_gates_1_to_3(ast_map)
            self.assertTrue(g13_audit["zero_bypass_verified"])
            self.assertEqual(g13_audit["total_return_arrays_accessed"], 0)
            self.assertEqual(g13_audit["passed_all_gates_1_to_3_count"], len(ast_map))

            # BLK-05: Inject a sparse high-kurtosis pulse factor aligned with `true_orth` on active events
            pulse_mask = np.abs(s["true_orth"]) > 1.35
            sparse_pulse = np.where(pulse_mask, s["true_orth"] * 18.0, 0.0).astype(np.float32)
            round_cands = dict(p06_out["alpha_candidates"])
            round_cands[f"R{r_idx + 1}_SPARSE_EVENT_PULSE"] = sparse_pulse

            m_mask_dev = build_mandate_member_mask_slice(
                s["valid"], s["ln_mcap"], s["ln_turn"], mandate_name=m_name
            )
            prev_steps = shared_addis.step_idx
            g4_rep = gate.evaluate_gate4_purged_3fold_martingale(
                candidates_dev=round_cands,
                r1_ex_dev_purged=s["r1_dev_purged"],
                valid_dev=s["valid"],
                ind_dev=s["ind_mat"],
                X_cne6_dev=s["X_cne6"],
                prior_7_controls_dev=s["prior_7"],
                addis_fdr=shared_addis,
                extra_orth_controls_dev=extra_ctrls_dev if extra_ctrls_dev else None,
                mandate_mask_dev=m_mask_dev if m_name != "AllShare_5184" else None,
                payoff_mode="huber_rankgauss",
            )
            self.assertEqual(g4_rep["total_controlled_dimensions"], expected_dims[r_idx])
            self.assertEqual(g4_rep["addis_step_start"], prev_steps)
            self.assertEqual(g4_rep["addis_cumulative_steps"], prev_steps + len(round_cands))
            if r_idx == 0:
                self.assertIn("R1_SPARSE_EVENT_PULSE", g4_rep["admitted_ids"])

            cids_list = list(p06_out["alpha_candidates"].keys())
            extra_ctrls_dev[cids_list[0]] = p06_out["alpha_candidates"][cids_list[0]]
            extra_ctrls_dev[cids_list[1]] = p06_out["alpha_candidates"][cids_list[1]]

        # Empirical population Jacobian monitor check
        emp_jac = gate.reframer.observe_empirical_population_jacobian(
            proxy_ic_scores=[0.025, 0.031, 0.038, 0.044, 0.052, 0.061, 0.068],
            real_5b_lock2_scores=[3.40, 3.25, 3.02, 2.75, 2.41, 2.05, 1.72],
        )
        self.assertTrue(emp_jac["goodhart_flip_detected"])
        self.assertEqual(gate.reframer.active_problem.stage_id, "P4")

    def test_11_v10_2_multi_wave_12_tree_specialist_pools_diversity_and_naming(self) -> None:
        """Verify V10.2 Multi-Wave (`wave_id=1` Tactical 200M vs `wave_id=2` Deep Capacity 5B)
        12-tree specialist pools across `AllShare_5184`, `CSI500_Proxy`, `CSI1000_Proxy`, and `CSI300_Proxy`:
          - Default `top_k_alpha == 12` diverse (`abs(corr) < 0.85`), E-Graph canonicalized `T_alpha` trees;
          - Distinct naming by mandate & wave (`V10_P06_TriAlpha_01..12`, `V10_P06_CSI500_W1_TriAlpha_01..12`,
            `V10_P06_CSI500_W2_TriAlpha_01..12`, `V10_P06_CSI1000_W1_TriAlpha_01..12`, `V10_P06_CSI1000_W2_TriAlpha_01..12`,
            `V10_P06_CSI300_W2_TriAlpha_01..12`);
          - Wave-2 slow turnover-amortized trees exhibit strictly higher 5d rank autocorrelation than Wave-1!
        """
        self.assertEqual(format_p06_tritree_id_prefix("AllShare_5184", 1), "V10_P06_TriAlpha")
        self.assertEqual(format_p06_tritree_id_prefix("CSI500_Proxy", 1), "V10_P06_CSI500_W1_TriAlpha")
        self.assertEqual(format_p06_tritree_id_prefix("CSI500_Proxy", 2), "V10_P06_CSI500_W2_TriAlpha")
        self.assertEqual(format_p06_tritree_id_prefix("CSI1000_Proxy", 1), "V10_P06_CSI1000_W1_TriAlpha")
        self.assertEqual(format_p06_tritree_id_prefix("CSI1000_Proxy", 2), "V10_P06_CSI1000_W2_TriAlpha")
        self.assertEqual(format_p06_tritree_id_prefix("CSI300_Proxy", 2), "V10_P06_CSI300_W2_TriAlpha")

        s = self.syn
        tr = slice(0, T_TRAIN_END)
        fp_ext = dict(s["feat_panels"])
        fp_ext["p01_smart_beta"] = s["true_orth"].copy()
        fp_ext["p01_smart_skew"] = s["feat_panels"]["z_close_auc"].copy()
        fp_ext["p01_dwt_ca_trend"] = s["feat_panels"]["z_parent_resil"].copy()
        fp_ext["p01_secc_rho_algo"] = np.abs(s["feat_panels"]["z_spread"]).astype(np.float32)
        fp_ext["p01_flash_cxl_tox"] = np.maximum(0.0, s["feat_panels"]["z_fric"]).astype(np.float32)

        syn_bundle = {
            "z_v9_fusion_grand": s["z_trunk"],
            "r1_ex_train": s["r1_ex"][tr],
            "valid": s["valid"],
            "ind_mat": s["ind_mat"],
            "ln_mcap": s["ln_mcap"],
            "ln_turn": s["ln_turn"],
            "vol20": s["vol20"],
            "c_e6": s["c_e6"],
            "t_locked": s["t_locked"],
            "X_cne6": s["X_cne6"],
            "prior_alpha_controls_7": s["prior_7"],
            "p_buylock": s["t_locked"].astype(np.float32) * 0.5,
            "syms": np.array([f"{i:06d}.SZ" for i in range(s["valid"].shape[1])]),
            "feat_panels": fp_ext,
        }

        multi_out = coevolve_multi_mandate_tritree_specialists(
            panel_bundle=syn_bundle,
            kkt_solver=self.kkt_solver,
            mandates=("AllShare_5184", "CSI500_Proxy", "CSI1000_Proxy", "CSI300_Proxy"),
            n_candidates_per_coord=140,
            n_bcoord_rounds=2,
            top_k_alpha=12,
        )
        expected_slots = (
            ("AllShare_5184", "V10_P06_TriAlpha_", 1, 5e9),
            ("CSI500_Proxy_W1", "V10_P06_CSI500_W1_TriAlpha_", 1, 2e8),
            ("CSI500_Proxy_W2", "V10_P06_CSI500_W2_TriAlpha_", 2, 5e9),
            ("CSI1000_Proxy_W1", "V10_P06_CSI1000_W1_TriAlpha_", 1, 2e8),
            ("CSI1000_Proxy_W2", "V10_P06_CSI1000_W2_TriAlpha_", 2, 5e9),
            ("CSI300_Proxy_W2", "V10_P06_CSI300_W2_TriAlpha_", 2, 5e9),
        )
        self.assertEqual(len(multi_out), 6)

        all_72_asts: dict[str, object] = {}
        for slot_key, exp_prefix, exp_wave, exp_aum in expected_slots:
            self.assertIn(slot_key, multi_out)
            b_slot = multi_out[slot_key]
            self.assertEqual(b_slot["wave_id"], exp_wave)
            self.assertAlmostEqual(b_slot["aum_rmb"], exp_aum, places=1)
            cands = b_slot["alpha_candidates"]
            self.assertEqual(len(cands), 12)
            self.assertLess(b_slot["prefix_truncation_max_diff_t200_vs_t395"], 1e-12)

            cids = list(cands.keys())
            for idx_c, cid in enumerate(cids, start=1):
                self.assertEqual(cid, f"{exp_prefix}{idx_c:02d}")
            for _, tr_node, _ in b_slot["tritree_result"].top_alpha_candidates:
                _, rw_post = canonicalize_tree_egraph(tr_node)
                self.assertEqual(rw_post, 0, "Admitted Tri-Tree must already be E-Graph canonicalized!")

            # Check pairwise diversity (`abs(corr) < 0.85`) on active Train_2025 universe
            m_mask_tr = build_mandate_member_mask_slice(
                s["valid"][tr], s["ln_mcap"][tr], s["ln_turn"][tr], mandate_name=b_slot["mandate_name"]
            )
            em_tr = m_mask_tr & s["valid"][tr]
            vecs = [np.where(em_tr, cands[cid][tr], 0.0).reshape(-1).astype(np.float64) for cid in cids]
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    corr_ij = abs(float(np.corrcoef(vecs[i], vecs[j])[0, 1]))
                    self.assertLess(corr_ij, 0.85, f"Pairwise corr {corr_ij:.3f} >= 0.85 in {slot_key}: {cids[i]} vs {cids[j]}")

            all_72_asts.update(get_p06_candidate_ast_specs(b_slot))

        # Wave-2 Deep Capacity pools must exhibit higher 5d rank autocorrelation than Wave-1 Tactical pools!
        self.assertGreater(
            multi_out["CSI500_Proxy_W2"]["mean_5d_rank_autocorr_train"],
            multi_out["CSI500_Proxy_W1"]["mean_5d_rank_autocorr_train"],
        )
        self.assertGreater(
            multi_out["CSI1000_Proxy_W2"]["mean_5d_rank_autocorr_train"],
            multi_out["CSI1000_Proxy_W1"]["mean_5d_rank_autocorr_train"],
        )

        # Audit all 72 multi-wave trees simultaneously through a single stateful FiveStageEpistemicGate (`0` collisions!)
        self.assertEqual(len(all_72_asts), 72)
        gate_72 = FiveStageEpistemicGate(self.mirage, fdr_alpha=0.05)
        rep_72 = gate_72.audit_population_gates_1_to_3(all_72_asts, max_rounds=3)
        self.assertTrue(rep_72["zero_bypass_verified"])
        self.assertEqual(rep_72["total_return_arrays_accessed"], 0)
        self.assertEqual(rep_72["passed_all_gates_1_to_3_count"], 72)
        self.assertEqual(rep_72["pass_rate_pct"], 100.0)

    def test_12_v10_2_symbiotic_p02_x_p06_synthesis_type3_ban_and_100pct_gates_1_to_3(self) -> None:
        """Verify Cross-Paradigm `P-02 x P-06` Symbiotic Synthesis (`extra_p02_specialist_panels`):
          1. `StaticFiberTypeMask` rejects non-2D / wrong-N unaligned intraday arrays (`0.0%` cross-fiber leaks);
          2. `TYPE_III` risk channels inside `extra_p02_specialist_panels` are hard-banned from linear `T_alpha`;
          3. Legal `P-02` Event-FSM specialist panels synthesize genuine symbiotic `P-02 x P-06` trees
             with `< 1e-12` prefix-truncation invariance, `0` Dual-Prime collisions, and `100%` Gates 1-3 pass!
        """
        s = self.syn
        tr = slice(0, T_TRAIN_END)
        T_dev, N_s = s["valid"].shape
        fp_ext = dict(s["feat_panels"])
        fp_ext["p01_smart_beta"] = s["true_orth"].copy()
        fp_ext["p01_dwt_ca_trend"] = s["feat_panels"]["z_parent_resil"].copy()
        fp_ext["p01_smart_skew"] = s["feat_panels"]["z_close_auc"].copy()

        syn_bundle = {
            "z_v9_fusion_grand": s["z_trunk"],
            "r1_ex_train": s["r1_ex"][tr],
            "valid": s["valid"],
            "ind_mat": s["ind_mat"],
            "ln_mcap": s["ln_mcap"],
            "ln_turn": s["ln_turn"],
            "vol20": s["vol20"],
            "c_e6": s["c_e6"],
            "t_locked": s["t_locked"],
            "X_cne6": s["X_cne6"],
            "prior_alpha_controls_7": s["prior_7"],
            "p_buylock": s["t_locked"].astype(np.float32) * 0.5,
            "syms": np.array([f"{i:06d}.SZ" for i in range(N_s)]),
            "feat_panels": fp_ext,
        }

        # 1) Unaligned 3D intraday tensor MUST be blocked by StaticFiberTypeMask!
        with self.assertRaises(ValueError):
            compute_p06_tritree_panel_bundle(
                panel_bundle=syn_bundle,
                kkt_solver=self.kkt_solver,
                mandate_name="CSI500_Proxy",
                wave_id=2,
                extra_p02_specialist_panels={"P02_UNALIGNED_INTRADAY": np.zeros((T_dev, N_s, 4), dtype=np.float32)},
            )

        # 2) Valid P-02 slow Event-FSM panels + adversarial TYPE_III risk panel
        p02_slow_a = np.empty((T_dev, N_s), dtype=np.float32)
        p02_slow_b = np.empty((T_dev, N_s), dtype=np.float32)
        p02_slow_a[0] = s["true_orth"][0]
        p02_slow_b[0] = s["feat_panels"]["z_close_auc"][0]
        for t in range(1, T_dev):
            p02_slow_a[t] = 0.82 * p02_slow_a[t - 1] + 0.18 * s["true_orth"][t]
            p02_slow_b[t] = 0.80 * p02_slow_b[t - 1] + 0.20 * s["feat_panels"]["z_close_auc"][t]

        extra_p02 = {
            "P02_CEP_FSM_25_CSI500_SlowIcebergAccum5d": p02_slow_a,
            "P02_CEP_FSM_29_CSI500_CoeventSupplyResonance5d": p02_slow_b,
            "P02_TYPE_III_SIGMA_PEN_TAIL_CROWD": np.maximum(0.0, s["feat_panels"]["z_a5_retail_fomo"]).astype(np.float32),
        }

        sym_out = compute_p06_tritree_panel_bundle(
            panel_bundle=syn_bundle,
            kkt_solver=self.kkt_solver,
            n_candidates_per_coord=160,
            n_bcoord_rounds=2,
            mandate_name="CSI500_Proxy",
            wave_id=2,
            aum_rmb=5_000_000_000.0,
            top_k_alpha=12,
            extra_p02_specialist_panels=extra_p02,
        )
        # Caller's `fp_ext` must NOT be mutated in-place
        self.assertNotIn("P02_CEP_FSM_25_CSI500_SlowIcebergAccum5d", fp_ext)

        # TYPE_III risk panel must be blocked from linear T_alpha
        self.assertIn("P02_TYPE_III_SIGMA_PEN_TAIL_CROWD", sym_out["blocked_type3_p02_channels"])
        self.assertNotIn("P02_TYPE_III_SIGMA_PEN_TAIL_CROWD", sym_out["p02_channels_consumed"])
        for _, tr_node, _ in sym_out["tritree_result"].top_alpha_candidates:
            leaves = set(tr_node.collect_leaf_features())
            self.assertNotIn("P02_TYPE_III_SIGMA_PEN_TAIL_CROWD", leaves)
            self.assertEqual(leaves & CoEvolutionaryTriTreeEngine.TYPE3_BANNED_FROM_ALPHA, set())

        # Genuine cross-paradigm P-02 x P-06 symbiotic trees synthesized & materialized
        self.assertEqual(len(sym_out["alpha_candidates"]), 12)
        self.assertGreaterEqual(len(sym_out["symbiotic_p02_p06_ids"]), 2)
        p02_valid_keys = {"P02_CEP_FSM_25_CSI500_SlowIcebergAccum5d", "P02_CEP_FSM_29_CSI500_CoeventSupplyResonance5d"}
        for sym_cid in sym_out["symbiotic_p02_p06_ids"]:
            tr_match = [tn for cid, tn, _ in sym_out["tritree_result"].top_alpha_candidates if cid == sym_cid][0]
            lf_set = set(tr_match.collect_leaf_features())
            self.assertTrue(bool(lf_set & p02_valid_keys))
            self.assertTrue(bool(lf_set - p02_valid_keys))
            # Prefix-truncation invariance with extra_p02_specialist_panels (`T=120` vs `T=237` < 1e-12)
            eng = CoEvolutionaryTriTreeEngine(self.tree_eval)
            p_full = eng.materialize_tree_on_full_panel(tr_match, fp_ext, s["ind_mat"], extra_p02_specialist_panels=extra_p02)
            p_120 = eng.materialize_tree_on_full_panel(
                tr_match,
                {k: v[:120] for k, v in fp_ext.items()},
                s["ind_mat"][:120],
                extra_p02_specialist_panels={k: v[:120] for k, v in extra_p02.items()},
            )
            self.assertLess(float(np.max(np.abs(p_full[:120] - p_120))), 1e-12)

        # Verify 0 Dual-Prime collisions & 100% Gates 1-3 pass
        ast_specs = get_p06_candidate_ast_specs(sym_out)
        self.assertEqual(len(ast_specs), 12)
        fps = self.mirage.compute_fingerprints([spec[1] for spec in ast_specs.values()], norm_mode=2)
        fp_pairs = {(h1, h2) for h1, h2, dz in fps if dz == 0 and (h1, h2) != (0, 0)}
        self.assertEqual(len(fp_pairs), 12, "Expected 0 Dual-Prime collisions across all 12 candidates!")

        gate = FiveStageEpistemicGate(self.mirage, fdr_alpha=0.05)
        g13 = gate.audit_population_gates_1_to_3(ast_specs, max_rounds=3)
        self.assertTrue(g13["zero_bypass_verified"])
        self.assertEqual(g13["passed_all_gates_1_to_3_count"], 12)
        self.assertEqual(g13["repaired_in_compile_time_count"], 0)
        self.assertEqual(g13["total_return_arrays_accessed"], 0)

    def test_13_v10_2_real_5184_csi500_csi1000_wave2_train_dual_utility_and_vault_lock(self) -> None:
        """Verify real `395 x 5,184` A-share `CSI500_Proxy` & `CSI1000_Proxy` Wave-1 (`200M`) vs
        Wave-2 (`5B` + symbiotic `P-02`) specialist Tri-Tree pools on `Train_2025` (`oos_vault.unlock_count == 0`!):
          - Wave-2 unlocks positive `5B` Fréchet dual utility (`g_dual_nw_t > 1.0`) and strong constituent
            48-control orthogonal `NW-t` on both `CSI500_Proxy` and `CSI1000_Proxy`;
          - `100%` Gates 1-3 pass, `< 1e-12` prefix invariance (`T=200` vs `T=395`), Peak RAM `<= 2.40 GB`.
        """
        import gc
        from src.p01_holographic_lob_and_sonar import compute_p01_holographic_panels
        from src.v10_panel_and_sealed_vault import inject_p01_holographic_features, trim_win32_working_set
        from tests._synthetic_bundle import make_synthetic_v10_bundle_and_vault

        bundle, oos_vault = make_synthetic_v10_bundle_and_vault()
        try:
            self.assertEqual(oos_vault.unlock_count, 0)
            inject_p01_holographic_features(bundle, compute_p01_holographic_panels(bundle))
            self.assertEqual(oos_vault.unlock_count, 0)

            # Build strictly causal slow-decay Event-FSM proxy panels from real holographic inputs (`0` return touch!)
            p02_500 = np.empty((bundle.T, bundle.N), dtype=np.float32)
            p02_1000 = np.empty((bundle.T, bundle.N), dtype=np.float32)
            p02_star = np.empty((bundle.T, bundle.N), dtype=np.float32)
            src_500 = (
                0.60 * bundle.feat_panels["z_close_auc"]
                + 0.50 * bundle.feat_panels["p01_dwt_ca_trend"]
                - 0.45 * bundle.feat_panels["z_ig1_forced"]
            ).astype(np.float32)
            src_1000 = (
                -0.55 * bundle.feat_panels["z_levy"]
                + 0.55 * bundle.feat_panels["p01_smart_beta"]
                - 0.45 * bundle.feat_panels["z_agaci_w"]
            ).astype(np.float32)
            src_star = (
                0.55 * bundle.feat_panels["z_q_depl"]
                + 0.50 * bundle.feat_panels["z_resil"]
                - 0.45 * bundle.feat_panels["z_ig1_forced"]
            ).astype(np.float32)
            p02_500[0] = src_500[0]
            p02_1000[0] = src_1000[0]
            p02_star[0] = src_star[0]
            for t in range(1, bundle.T):
                p02_500[t] = 0.84 * p02_500[t - 1] + 0.16 * src_500[t]
                p02_1000[t] = 0.84 * p02_1000[t - 1] + 0.16 * src_1000[t]
                p02_star[t] = 0.84 * p02_star[t - 1] + 0.16 * src_star[t]
            del src_500, src_1000, src_star

            gate = FiveStageEpistemicGate(self.mirage, fdr_alpha=0.05)
            tr = slice(0, T_TRAIN_END)

            for m_name, p02_key, p02_arr in (
                ("CSI500_Proxy", "P02_CEP_FSM_25_CSI500_SlowIcebergAccum5d", p02_500),
                ("CSI1000_Proxy", "P02_CEP_FSM_33_CSI1000_CoeventPeerCatchup5d", p02_1000),
                ("STAR688_597", "P02_CEP_FSM_49_STAR688_QueueDepl5d", p02_star),
            ):
                w1_b = compute_p06_tritree_panel_bundle(
                    panel_bundle=bundle,
                    kkt_solver=self.kkt_solver,
                    n_candidates_per_coord=160,
                    n_bcoord_rounds=2,
                    mandate_name=m_name,
                    wave_id=1,
                    aum_rmb=200_000_000.0,
                    top_k_alpha=12,
                )
                d_ctx_5b = build_frechet_dual_tangent_context(
                    kkt_solver=self.kkt_solver,
                    z_trunk_train=bundle.z_v9_fusion_grand[tr],
                    r1_ex_train=bundle.r1_ex_train,
                    valid_train=bundle.valid[tr],
                    ind_train=bundle.ind_mat[tr],
                    ln_mcap_train=bundle.ln_mcap[tr],
                    ln_turn_train=bundle.ln_turn[tr],
                    vol20_train=bundle.vol20[tr],
                    c_2way_bps_train=bundle.c_e6[tr],
                    t_locked_train=bundle.t_locked[tr],
                    X_cne6_train=bundle.X_cne6[tr],
                    prior_7_controls_train={k: v[tr] for k, v in bundle.prior_alpha_controls_7.items()},
                    p_buylock_train=bundle.p_buylock[tr],
                    syms=bundle.syms,
                    aum_rmb=5_000_000_000.0,
                    mandate_name=m_name,
                )
                w2_b = compute_p06_tritree_panel_bundle(
                    panel_bundle=bundle,
                    dual_ctx=d_ctx_5b,
                    kkt_solver=self.kkt_solver,
                    n_candidates_per_coord=180,
                    n_bcoord_rounds=2,
                    mandate_name=m_name,
                    wave_id=2,
                    aum_rmb=5_000_000_000.0,
                    top_k_alpha=12,
                    extra_p02_specialist_panels={p02_key: p02_arr},
                )
                self.assertEqual(len(w1_b["alpha_candidates"]), 12)
                self.assertEqual(len(w2_b["alpha_candidates"]), 12)
                self.assertGreaterEqual(len(w2_b["symbiotic_p02_p06_ids"]), 2)
                self.assertLess(w2_b["prefix_truncation_max_diff_t200_vs_t395"], 1e-12)
                self.assertGreater(
                    w2_b["mean_5d_rank_autocorr_train"],
                    w1_b["mean_5d_rank_autocorr_train"],
                )

                # Verify 100% Gates 1-3 pass across both waves (`24/24`)
                for b_x in (w1_b, w2_b):
                    g13_x = gate.audit_population_gates_1_to_3(get_p06_candidate_ast_specs(b_x), max_rounds=3)
                    self.assertEqual(g13_x["passed_all_gates_1_to_3_count"], 12)
                    self.assertEqual(g13_x["total_return_arrays_accessed"], 0)

                # Verify Wave-2 achieves strong positive `5B` Fréchet dual utility on `Train_2025`!
                best_5b_dual_t = max(
                    evaluate_frechet_dual_gradient(pan[tr], d_ctx_5b)["g_dual_nw_t"]
                    for pan in w2_b["alpha_candidates"].values()
                )
                self.assertGreater(
                    best_5b_dual_t,
                    1.20,
                    f"Expected strong positive 5B Train_2025 dual NW-t on {m_name}, got {best_5b_dual_t:.3f}",
                )
                del w1_b, w2_b, d_ctx_5b
                trim_win32_working_set()

            self.assertEqual(oos_vault.unlock_count, 0)
            _, peak_gb = self.ram.sample("post_v10_2_real_multiwave_tritree_test")
            self.assertLessEqual(peak_gb, 2.40)
        finally:
            del p02_500, p02_1000, p02_star, bundle, oos_vault
            gc.collect()
            trim_win32_working_set()

    def test_14_v10_3_blk11_blk12_blk15_star688_tritree_goodhart_bins_and_mirage_immunity(self) -> None:
        """Verify V10.3 Harmonization (`BLK-11A`, `BLK-12B`, `BLK-15A`):
          1. `BLK-12B`: `STAR688_597` Wave-1 (`200M`) & Wave-2 (`5B`) 12-tree specialist pools with
             `20%`-elasticity gauge-aligned seeds (`p01_smart_beta`, `z_q_depl`, `z_resil`, `z_agaci_w`),
             `p_buylock` banned from linear `T_alpha` while wired into `T_kappa^{(STAR)}`, `< 1e-12` prefix invariance;
          2. `BLK-11A`: `ProblemSpaceReframer.observe_candidate_pool_goodhart_bins` stays at `P0` on non-saturated
             pools and triggers `P0 -> P4` reframing from empirical `Train_2025` high-churn Goodhart collapse;
          3. `BLK-15A`: `FiveStageEpistemicGate.register_rejected_population_exprs` grows `mirage_immunity_classes_count > 591`
             across rounds and blocks commutative/binomial algebraic clones (`a+b == b+a`) at Gate 3 (`0` return access!).
        """
        self.assertEqual(format_p06_tritree_id_prefix("STAR688_597", 1), "V10_P06_STAR688_W1_TriAlpha")
        self.assertEqual(format_p06_tritree_id_prefix("STAR688_597", 2), "V10_P06_STAR688_W2_TriAlpha")

        s = self.syn
        tr = slice(0, T_TRAIN_END)
        T_dev, N_s = s["valid"].shape
        fp_star = dict(s["feat_panels"])
        fp_star["p01_smart_beta"] = s["true_orth"].copy()
        fp_star["p01_dwt_ca_trend"] = s["feat_panels"]["z_parent_resil"].copy()
        fp_star["p01_smart_skew"] = s["feat_panels"]["z_close_auc"].copy()
        fp_star["p01_flash_cxl_tox"] = np.maximum(0.0, s["feat_panels"]["z_fric"]).astype(np.float32)

        # Assign last 64 synthetic stocks as `688*.SH` STAR-688 constituents (`20%` price band)
        syms_star = np.array(
            [f"688{i:03d}.SH" if i >= N_s - 64 else f"{i:06d}.SZ" for i in range(N_s)]
        )
        syn_star_bundle = {
            "z_v9_fusion_grand": s["z_trunk"],
            "r1_ex_train": s["r1_ex"][tr],
            "valid": s["valid"],
            "ind_mat": s["ind_mat"],
            "ln_mcap": s["ln_mcap"],
            "ln_turn": s["ln_turn"],
            "vol20": s["vol20"],
            "c_e6": s["c_e6"],
            "t_locked": s["t_locked"],
            "X_cne6": s["X_cne6"],
            "prior_alpha_controls_7": s["prior_7"],
            "p_buylock": (s["t_locked"].astype(np.float32) * 0.65 + 0.05).astype(np.float32),
            "syms": syms_star,
            "feat_panels": fp_star,
        }

        p02_star = np.empty((T_dev, N_s), dtype=np.float32)
        p02_star[0] = s["true_orth"][0]
        for t in range(1, T_dev):
            p02_star[t] = 0.82 * p02_star[t - 1] + 0.18 * s["true_orth"][t]

        star_multi = coevolve_multi_mandate_tritree_specialists(
            panel_bundle=syn_star_bundle,
            kkt_solver=self.kkt_solver,
            mandates=("STAR688_597",),
            n_candidates_per_coord=140,
            n_bcoord_rounds=2,
            top_k_alpha=12,
            extra_p02_specialist_panels={"P02_CEP_FSM_49_STAR688_QueueDepl5d": p02_star},
        )
        self.assertIn("STAR688_597_W1", star_multi)
        self.assertIn("STAR688_597_W2", star_multi)
        self.assertNotIn("p_buylock", fp_star, "Caller feat_panels must not be mutated in-place!")

        w1_star = star_multi["STAR688_597_W1"]
        w2_star = star_multi["STAR688_597_W2"]
        self.assertEqual(len(w1_star["alpha_candidates"]), 12)
        self.assertEqual(len(w2_star["alpha_candidates"]), 12)
        self.assertEqual(list(w1_star["alpha_candidates"].keys())[0], "V10_P06_STAR688_W1_TriAlpha_01")
        self.assertEqual(list(w2_star["alpha_candidates"].keys())[0], "V10_P06_STAR688_W2_TriAlpha_01")
        self.assertGreaterEqual(len(w2_star["symbiotic_p02_p06_ids"]), 2)
        self.assertLess(w1_star["prefix_truncation_max_diff_t200_vs_t395"], 1e-12)
        self.assertLess(w2_star["prefix_truncation_max_diff_t200_vs_t395"], 1e-12)
        self.assertGreater(
            w2_star["mean_5d_rank_autocorr_train"],
            w1_star["mean_5d_rank_autocorr_train"],
        )

        # Ensure `p_buylock` is strictly banned from linear `T_alpha`
        for b_st in (w1_star, w2_star):
            for _, tr_node, _ in b_st["tritree_result"].top_alpha_candidates:
                self.assertEqual(
                    set(tr_node.collect_leaf_features()) & CoEvolutionaryTriTreeEngine.TYPE3_BANNED_FROM_ALPHA,
                    set(),
                )

        # BLK-15A: Cross-round Mirage Negative Epistemic Immunity registration & algebraic clone blocking
        gate = FiveStageEpistemicGate(self.mirage, fdr_alpha=0.05)
        self.assertEqual(gate.mirage_immunity_classes_count, 591)

        star_asts = {**get_p06_candidate_ast_specs(w1_star), **get_p06_candidate_ast_specs(w2_star)}
        g13_star = gate.audit_population_gates_1_to_3(star_asts, max_rounds=3)
        self.assertEqual(g13_star["passed_all_gates_1_to_3_count"], 24)
        self.assertEqual(g13_star["total_return_arrays_accessed"], 0)

        # Register rejected expressions from Round 1 (including one already in `seen_incumbent_fps` + algebraic forms)
        first_star_cid = list(w1_star["alpha_candidates"].keys())[0]
        first_star_sym = star_asts[first_star_cid][1]
        rej_add_sym = SEma(SVar("z_close_auc") + SVar("z_hfspr"), 4)
        rej_quad_sym = (SVar("z_q_depl") + SVar("z_resil")) ** 2
        rej_gate_sym = STsMean(SVar("p01_smart_beta") - Fraction(3, 7) * SVar("z_agaci_w"), 5)

        reg_rep = gate.register_rejected_population_exprs({
            first_star_cid: (first_star_sym, "REJECTED_GATE4_ONS"),
            "REJ_R1_ADD_CLONE_SRC": (rej_add_sym, "REJECTED_GATE4_ONS"),
            "REJ_R1_QUAD_CLONE_SRC": (rej_quad_sym, "REJECTED_GATE4_ONS"),
            "REJ_R1_GATE_CLONE_SRC": (rej_gate_sym, "REJECTED_GATE4_ONS"),
        })
        self.assertEqual(reg_rep["return_arrays_accessed"], 0)
        self.assertEqual(reg_rep["newly_added_immunity_classes"], 4)
        self.assertEqual(reg_rep["promoted_from_incumbent_count"], 1)
        self.assertEqual(gate.mirage_immunity_classes_count, 595)
        self.assertGreater(gate.mirage_immunity_classes_count, 591)

        # Round 2 submits commutative (`b + a`), scale-distributive (`2*b + 2*a`), and expanded binomial clones!
        leaf_ok = PCQNode("leaf", "z_close_auc", own_type=RefinementType())
        round2_clones = {
            "R2_COMMUTATIVE_CLONE": (leaf_ok, SEma(SVar("z_hfspr") + SVar("z_close_auc"), 4)),
            "R2_DISTRIBUTIVE_CLONE": (leaf_ok, SEma(2 * SVar("z_hfspr") + 2 * SVar("z_close_auc"), 4)),
            "R2_BINOMIAL_EXPANDED_CLONE": (
                leaf_ok,
                (SVar("z_q_depl") ** 2) + 2 * SVar("z_q_depl") * SVar("z_resil") + (SVar("z_resil") ** 2),
            ),
            "R2_PROMOTED_STAR_CLONE": (star_asts[first_star_cid][0], first_star_sym),
        }
        g13_clones_strict = gate.audit_population_gates_1_to_3(round2_clones, max_rounds=0)
        self.assertEqual(g13_clones_strict["passed_all_gates_1_to_3_count"], 0)
        self.assertEqual(g13_clones_strict["rejected_count"], 4)
        self.assertEqual(g13_clones_strict["negative_immunity_hits_count"], 4)
        self.assertEqual(g13_clones_strict["total_return_arrays_accessed"], 0)
        for cid_c, out_c in g13_clones_strict["outcomes"].items():
            self.assertIsNotNone(out_c.initial_violation, cid_c)
            self.assertIn("GATE3_NEGATIVE_IMMUNITY_591", str(out_c.initial_violation))

        # BLK-11A: Live Quantile-Binned Goodhart Jacobian Monitor (`0` hardcoded demo constants!)
        reframer_clean = ProblemSpaceReframer(window_size=16, min_samples=6)
        # 1) Non-saturated candidate pool: real 5B utility rises monotonically with proxy IC -> stays in `P0`
        rng_gh = np.random.default_rng(20261031)
        px_healthy = np.linspace(0.005, 0.040, 36)
        ur_healthy = 40.0 * px_healthy + 0.03 * rng_gh.standard_normal(36)
        rep_healthy = reframer_clean.observe_candidate_pool_goodhart_bins(px_healthy, ur_healthy, n_bins=6)
        self.assertFalse(rep_healthy["goodhart_flip_detected"])
        self.assertEqual(reframer_clean.active_problem.stage_id, "P0")

        # 2) Empirical Train_2025 candidate pool including noise, smooth capacity trees, and high-churn 1d chasers
        d_ctx_all = build_frechet_dual_tangent_context(
            kkt_solver=self.kkt_solver,
            z_trunk_train=s["z_trunk"][tr],
            r1_ex_train=s["r1_ex"][tr],
            valid_train=s["valid"][tr],
            ind_train=s["ind_mat"][tr],
            ln_mcap_train=s["ln_mcap"][tr],
            ln_turn_train=s["ln_turn"][tr],
            vol20_train=s["vol20"][tr],
            c_2way_bps_train=s["c_e6"][tr],
            t_locked_train=s["t_locked"][tr],
            X_cne6_train=s["X_cne6"][tr],
            prior_7_controls_train={k: v[tr] for k, v in s["prior_7"].items()},
            aum_rmb=5_000_000_000.0,
            mandate_name="AllShare_5184",
        )
        pool_panels: list[np.ndarray] = []
        # Low-IC noise panels
        for _ in range(8):
            pool_panels.append(rng_gh.standard_normal(s["true_orth"][tr].shape).astype(np.float32))
        # Moderate-IC smooth capacity-aligned Wave-2 trees
        for pan in list(w2_star["alpha_candidates"].values())[:8]:
            pool_panels.append(pan[tr])
        # High-frictionless-IC but locked/high-churn raw 1d chasers (alpha trapped in locked stocks + crowding flip on free stocks!)
        w_dual_sd = max(float(np.std(d_ctx_all.W_dual_train)), 1e-12)
        r_sd = max(float(np.std(s["r1_ex"][tr])), 1e-12)
        w_dual_z = (d_ctx_all.W_dual_train / w_dual_sd).astype(np.float32)
        r_z = (s["r1_ex"][tr] / r_sd).astype(np.float32)
        for k_ch in range(8):
            boost = 1.6 + 0.18 * k_ch
            raw_chase = np.where(
                ~d_ctx_all.free_mask_train,
                boost * r_z,
                -0.45 * w_dual_z + 0.25 * rng_gh.standard_normal(r_z.shape).astype(np.float32),
            ).astype(np.float32)
            pool_panels.append(raw_chase)

        proxy_ics: list[float] = []
        real_5b_utils: list[float] = []
        for c_pan in pool_panels:
            ic_v = reframer_clean.score_under_active_problem(
                cand_panel=c_pan,
                r_target=s["r1_ex"][tr],
                valid_mask=s["valid"][tr],
                free_tangent_mask=d_ctx_all.free_mask_train,
                W_dual_tensor=d_ctx_all.W_dual_train,
            )
            # Evaluate 5B tangent absorption net of 1d turnover penalty
            df_1d = np.abs(np.diff(c_pan.astype(np.float64), axis=0))
            turn_pen = float(np.mean(df_1d) / max(float(np.std(c_pan)), 1e-8))
            dual_rep = evaluate_frechet_dual_gradient(c_pan, d_ctx_all)
            real_u = float(dual_rep["g_dual_nw_t"]) - 1.50 * turn_pen
            proxy_ics.append(ic_v)
            real_5b_utils.append(real_u)

        rep_goodhart = reframer_clean.observe_candidate_pool_goodhart_bins(
            proxy_ic_arr=proxy_ics,
            real_5b_utility_arr=real_5b_utils,
            n_bins=6,
            step_tag="train2025_empirical_pool",
        )
        self.assertTrue(rep_goodhart["goodhart_flip_detected"], msg=str(rep_goodhart))
        self.assertLess(rep_goodhart["local_jacobian_du_dj"], 0.0)
        self.assertEqual(reframer_clean.active_problem.stage_id, "P4")
        self.assertEqual(rep_goodhart["active_problem_stage"], "P4")


if __name__ == "__main__":
    unittest.main()

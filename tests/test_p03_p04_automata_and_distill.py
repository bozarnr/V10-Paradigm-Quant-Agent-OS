import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# -*- coding: utf-8 -*-
"""Comprehensive Unit & Quantitative SLO Verification Suite for PARADIGM-03 and PARADIGM-04
(`tests/test_p03_p04_automata_and_distill.py` — V10.0 + V10.1 Multi-Round & Holographic Upgrade).

Owned exclusively by `v10-p03-p04-automata`.
Verifies:
  1. Zero vendor-framing tokens across all owned C++17 & Python files + strict hardware guardrails
     (`CUDA_VISIBLE_DEVICES == '-1'`, Peak RAM `<= 2.40 GB`, `SealedOOSVault` untouched `unlock_count == 0`).
  2. Formal `PCQ-Automata-IR` Static Verifier 3-Theorem proofs (`100%` block rate on unbounded `while`,
     dynamic `range(n)`, recursion, `global` mutation, `t+1` lookahead, `>1500` clock, unguarded zero-denom,
     missing state clip, and raw unscaled price/volume; plus deterministic damping auto-repair).
  3. Native C++17 AVX2 `v10_jit_causal_automata.dll` throughput (`> 10M` state steps/sec in both 1D and 2D)
     and `< 15 ms` on-the-fly AST-to-AVX2 compilation & kernel bind.
  4. `20 >= 12` `(395, 5184)` causal microstructure automata across 4 families (`Hawkes`, `QueueDepletion`,
     `BOCPD`, `AdaptiveKalman`) with exclude-self Industry-LOO, `< 1e-12` (`0.0`) prefix-truncation causal
     invariance (`T=200` vs `T=395`), and `>= 3` candidates achieving `Val_2025` 48-ctrl `NW-t >= +3.5`.
  5. PARADIGM-04 `Train_2025` Oracle Predictability Ceiling Gate (`< 1.5` noise floor pruning, `>= 60%`
     compute saved, `>= 3.0` slice unlocking) & Denoised Teacher White-Box Distillation (`12 >= 8` pure
     white-box `(395, 5184)` panels, `>= 3x` faster convergence, higher `Val_2025` retention vs raw `r_perp`,
     `0.0` neural black-box dependency at inference time, and `< 1e-12` prefix-truncation invariance).
  6. V10.1 `BLK-03` (`P-01` Holographic Perception Consumption) & `BLK-06` (`P-08` Gates 1-3 Full Population
     `(PCQNode, SymExpr)` Verification across 100% of `P-03` and `P-04` candidates with `0` bypass).
  7. V10.1 Multi-Round Specialist Support (`extra_orth_controls` `48 -> 48+k1 -> 48+k1+k2` FWL orthogonality
     + `CSI500_Proxy` / `CSI1000_Proxy` / custom `mandate_mask` strictly inside `Train_2025 [0..184]`).
"""

from pathlib import Path
import sys
import unittest

import numpy as np

SUITE_ROOT = Path(__file__).resolve().parent.parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

from src.p03_causal_microstructure_automata import (
    DEFAULT_AUTOMATA_CPP_PATH,
    DEFAULT_AUTOMATA_DLL_PATH,
    NativeCausalAutomataEngine,
    PCQAutomataStaticVerifier,
    compute_p03_automata_candidate_panels,
    fast_ind_leave_one_out_demean_2d,
    get_p03_candidate_ast_specs,
    run_p03_automata_discovery_and_slo_audit,
    verify_pcq_automaton_ast,
)
from src.p04_neurosymbolic_ceiling_and_distill import (
    compute_48ctrl_orthogonal_residuals_train,
    compute_p04_distilled_whitebox_panels,
    distill_whitebox_from_denoised_teacher,
    get_p04_candidate_ast_specs,
    load_readonly_foundation_teachers_aligned,
    probe_oracle_predictability_ceiling,
    run_p04_ceiling_and_distillation_pipeline,
)
from src.p08_five_stage_gate_and_reframer import FiveStageEpistemicGate
from src.v10_panel_and_sealed_vault import (
    G_IND,
    T_TRAIN_END,
    PeakRAMGuardian,
    ind_leave_one_out_demean_1d,
    inject_p01_holographic_features,
    load_v10_panel_and_sealed_vault,
)

# Byte-encoded forbidden vendor substrings so this test file contains zero literal matches.
BANNED_VENDOR_BYTE_TUPLES = (
    (100, 111, 108, 112, 104, 105, 110, 100, 98),
    (100, 100, 98),
    (115, 116, 97, 114, 102, 105, 115, 104),
    (115, 119, 111, 114, 100, 102, 105, 115, 104),
    (111, 114, 99, 97),
    (115, 104, 97, 114, 107, 103, 114, 97, 112, 104),
    (111, 99, 116, 111, 112, 117, 115),
    (116, 117, 114, 98, 111, 106, 101, 116),
    (100, 111, 108, 112, 104, 105, 110, 120),
    (120, 108, 97, 98),
    (98, 101, 108, 117, 103, 97),
    (46, 100, 111, 115),
)


from tests._synthetic_bundle import make_synthetic_v10_bundle_and_vault  # noqa: E402


class TestP03P04AutomataAndDistill(unittest.TestCase):
    """End-to-End Verification Suite for PARADIGM-03 and PARADIGM-04 (Standalone Synthetic Panel)."""

    ram: PeakRAMGuardian
    bundle: object
    oos_vault: object

    @classmethod
    def setUpClass(cls) -> None:
        cls.ram = PeakRAMGuardian(ceiling_gb=2.40)
        cls.bundle, cls.oos_vault = make_synthetic_v10_bundle_and_vault()

    def test_01_zero_vendor_framing_and_hardware_guardrails(self) -> None:
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")
        self.assertTrue(DEFAULT_AUTOMATA_DLL_PATH.is_file())
        self.assertEqual(self.oos_vault.unlock_count, 0)

        banned_tokens = [bytes(b).decode("utf-8") for b in BANNED_VENDOR_BYTE_TUPLES]
        owned_files = (
            DEFAULT_AUTOMATA_CPP_PATH,
            SUITE_ROOT / "src" / "p03_causal_microstructure_automata.py",
            SUITE_ROOT / "src" / "p04_neurosymbolic_ceiling_and_distill.py",
            Path(__file__).resolve(),
        )
        violations = []
        for fp in owned_files:
            self.assertTrue(fp.is_file(), f"Missing owned file: {fp}")
            low_name = fp.name.lower()
            txt_low = fp.read_text(encoding="utf-8").lower()
            for tok in banned_tokens:
                if tok in low_name:
                    violations.append(f"{fp.name}:FILENAME:{tok}")
                if tok in txt_low:
                    violations.append(f"{fp.name}:CONTENT:{tok}")
        self.assertEqual(violations, [], msg=f"Vendor framing leak found: {violations}")
        self.assertLessEqual(self.ram.overall_peak_gb, 2.40)

    def test_02_pcq_automata_ir_static_verifier_three_theorems(self) -> None:
        verifier = PCQAutomataStaticVerifier(max_depth_levels=10, max_window_steps=64, max_state_clip=50.0)

        legal_src = """
        def step_legal_fsm(s_prev, x_t, depth_lvl):
            acc = s_prev
            for k in range(10):
                acc = acc + 0.05 * depth_lvl
            ratio = acc / (1.0 + abs(x_t) + 1e-8)
            s_next = clip(0.8 * s_prev + 0.2 * ratio, -15.0, 15.0)
            out_y = clip(s_next, -10.0, 10.0)
            return (out_y, s_next)
        """
        rep_ok = verifier.verify(legal_src, arrival_clocks={"x_t": 1458, "depth_lvl": 1459})
        self.assertTrue(rep_ok.passed, msg=f"Expected legal automaton to pass: {rep_ok.violations}")
        self.assertEqual(rep_ok.max_static_loop_bound, 10)

        # Theorem (a) Violations: while, dynamic range, huge range, recursion
        r_while = verifier.verify("def f(s, x):\n    while s < 5.0:\n        s = s + 1.0\n    return clip(s, -5.0, 5.0)\n")
        self.assertFalse(r_while.passed)
        self.assertFalse(r_while.theorem_a_bounded_loop)

        r_dyn = verifier.verify("def f(s, x, n):\n    for i in range(n):\n        s = s + x\n    return clip(s, -5.0, 5.0)\n")
        self.assertFalse(r_dyn.passed)
        self.assertFalse(r_dyn.theorem_a_bounded_loop)

        r_big = verifier.verify("def f(s, x):\n    for i in range(128):\n        s = s + x\n    return clip(s, -5.0, 5.0)\n")
        self.assertFalse(r_big.passed)
        self.assertFalse(r_big.theorem_a_bounded_loop)

        r_rec = verifier.verify("def f(s, x):\n    return clip(f(s, x), -5.0, 5.0)\n")
        self.assertFalse(r_rec.passed)
        self.assertFalse(r_rec.theorem_a_bounded_loop)

        # Theorem (b) Violations: global, subscript mutation, t+1 lookahead, >1500 clock
        r_glob = verifier.verify("def f(s, x):\n    global EXT\n    EXT = x\n    return clip(s, -5.0, 5.0)\n")
        self.assertFalse(r_glob.passed)
        self.assertFalse(r_glob.theorem_b_pure_causal)

        r_mut = verifier.verify("def f(s, buf):\n    buf[0] = 1.0\n    return clip(s, -5.0, 5.0)\n")
        self.assertFalse(r_mut.passed)
        self.assertFalse(r_mut.theorem_b_pure_causal)

        r_look = verifier.verify("def f(s, x_series, t):\n    v = x_series[t + 1]\n    return clip(v, -5.0, 5.0)\n")
        self.assertFalse(r_look.passed)
        self.assertFalse(r_look.theorem_b_pure_causal)

        r_clk = verifier.verify(legal_src, arrival_clocks={"x_t": 1505})
        self.assertFalse(r_clk.passed)
        self.assertFalse(r_clk.theorem_b_pure_causal)

        # Theorem (c) Violations: bare division, missing clip, raw unscaled price
        undamped_src = "def f(s, x, d):\n    return (s + x) / d\n"
        r_undamped = verifier.verify(undamped_src)
        self.assertFalse(r_undamped.passed)
        self.assertFalse(r_undamped.theorem_c_damping_and_scale)

        r_repaired = verify_pcq_automaton_ast(undamped_src, auto_repair_damping=True)
        self.assertTrue(r_repaired.passed, msg=f"Auto-sanitized AST should pass: {r_repaired.violations}")

        r_raw_px = verifier.verify("def f(s, close_raw):\n    return clip(s + close_raw, -5.0, 5.0)\n")
        self.assertFalse(r_raw_px.passed)
        self.assertFalse(r_raw_px.theorem_c_damping_and_scale)

    def test_03_cpp17_avx2_throughput_and_sub15ms_ast_compile_bind(self) -> None:
        eng = NativeCausalAutomataEngine()
        self.assertEqual(int(eng.dll.v10_automata_abi_version()), 100304)

        rng = np.random.default_rng(7)
        n_ev = 500_000
        tox_1d, _, speed_1d = eng.run_hawkes_1d_stream(
            rng.exponential(35.0, size=n_ev),
            rng.exponential(0.4, size=n_ev),
            rng.exponential(0.7, size=n_ev),
        )
        self.assertEqual(tox_1d.shape, (n_ev,))
        self.assertTrue(np.all(np.isfinite(tox_1d)))
        self.assertTrue(np.all(np.abs(tox_1d) <= 25.0))
        self.assertGreater(speed_1d, 10_000_000.0, f"1D Hawkes speed {speed_1d:,.0f} <= 10M SLO")

        custom_fsm_src = """
        def custom_queue_pointer_fsm(q_ptr, inflow_x, drain_x, jump_x):
            acc = 0.0
            for d in range(8):
                acc = acc + 0.05 * inflow_x
            if abs(jump_x) > 1.25:
                q_next = clip(0.25 * q_ptr + 0.60 * relu(inflow_x), -15.0, 15.0)
            else:
                q_next = clip(q_ptr + acc - 0.45 * relu(drain_x), -15.0, 15.0)
            sig = clip((q_next - 0.3 * drain_x) / (abs(q_next) + abs(inflow_x) + 1e-8), -10.0, 10.0)
            return (sig, q_next)
        """
        compiled_k = eng.compiler.compile_and_bind(
            custom_fsm_src,
            state_names=("q_ptr",),
            obs_names=("inflow_x", "drain_x", "jump_x"),
            init_states=(1.0,),
            state_clip_m=15.0,
        )
        self.assertLess(compiled_k.compile_bind_ms, 15.0, f"Compile+bind {compiled_k.compile_bind_ms} ms >= 15 ms SLO")
        self.assertIn("__m256", compiled_k.cpp17_source)

        obs_demo = {
            "inflow_x": self.bundle["feat_panels"]["z_close_auc"][:60, :256],
            "drain_x": self.bundle["feat_panels"]["z_a5_retail_fomo"][:60, :256],
            "jump_x": self.bundle["feat_panels"]["z_hfspr"][:60, :256],
        }
        val_demo = self.bundle["valid"][:60, :256]
        out_full = compiled_k.execute_panel(obs_demo, val_demo)
        out_pref = compiled_k.execute_panel({k: v[:30] for k, v in obs_demo.items()}, val_demo[:30])
        self.assertEqual(out_full.shape, (60, 256))
        self.assertTrue(np.all(np.isfinite(out_full)))
        self.assertLess(float(np.max(np.abs(out_full[:30] - out_pref))), 1e-12)

        sample_x = self.bundle["feat_panels"]["z_micro16"][:15]
        loo_2d = fast_ind_leave_one_out_demean_2d(sample_x, self.bundle["ind_mat"][:15], self.bundle["valid"][:15], G_IND)
        for t in range(15):
            ref_1d, _ = ind_leave_one_out_demean_1d(sample_x[t], self.bundle["ind_mat"][t], self.bundle["valid"][t], G_IND)
            self.assertLess(float(np.max(np.abs(loo_2d[t] - ref_1d))), 1e-6)

    def test_04_p03_discovery_20_candidates_prefix_invariance_and_val_slo(self) -> None:
        audit_p03 = run_p03_automata_discovery_and_slo_audit(self.bundle, include_full_panel=True)
        self.assertEqual(self.oos_vault.unlock_count, 0)

        sv = audit_p03["static_verifier_audit"]
        self.assertTrue(sv["legal_automaton_passed"])
        self.assertEqual(sv["illegal_block_rate_pct"], 100.0)
        self.assertTrue(sv["auto_damping_repair_passed"])

        slo = audit_p03["jit_compile_and_throughput_slo"]
        self.assertTrue(slo["compile_bind_slo_lt_15ms_met"])
        self.assertTrue(slo["throughput_slo_gt_10m_steps_sec_met"])

        cs = audit_p03["candidate_summary"]
        self.assertGreaterEqual(cs["total_candidates"], 20)
        self.assertEqual(cs["distinct_families_count"], 4)
        self.assertLess(cs["prefix_truncation_max_abs_diff_t200_vs_t395"], 1e-12)
        self.assertGreaterEqual(cs["val_48ctrl_nwt_ge_3_5_count"], 3)

        panels = audit_p03["candidate_panels"]
        for cid, mat in panels.items():
            self.assertEqual(mat.shape, (self.bundle.T, self.bundle.N), f"Wrong shape for {cid}")
            self.assertEqual(mat.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(mat)), f"Non-finite entries in {cid}")

    def test_05_p04_oracle_ceiling_and_zero_blackbox_whitebox_distillation(self) -> None:
        with self.assertRaises(ValueError):
            compute_48ctrl_orthogonal_residuals_train(self.bundle, t_end=T_TRAIN_END + 1)
        with self.assertRaises(ValueError):
            probe_oracle_predictability_ceiling(self.bundle, t_end=200)
        with self.assertRaises(ValueError):
            distill_whitebox_from_denoised_teacher(self.bundle, gamma=0.10)

        g_standalone = self.bundle.g_teachers
        self.assertEqual(g_standalone["g1_score"].shape, (self.bundle.T, self.bundle.N))
        self.assertEqual(g_standalone["g3_score"].shape, (self.bundle.T, self.bundle.N))

        p04 = run_p04_ceiling_and_distillation_pipeline(self.bundle, gamma=0.35)
        self.assertEqual(self.oos_vault.unlock_count, 0)

        s1 = p04["step1_oracle_predictability_ceiling"]
        self.assertGreaterEqual(len(s1["aleatoric_noise_floor_slices"]), 3)
        self.assertGreaterEqual(len(s1["unlocked_distillation_slices"]), 3)
        self.assertGreaterEqual(s1["compute_saved_pct"], 60.0)
        self.assertTrue(s1["compute_saved_slo_ge_60pct_met"])

        for v_rec in s1["slice_verdicts"]:
            if v_rec["verdict"] == "ALEATORIC_NOISE_FLOOR":
                self.assertLess(v_rec["delta_i_oracle_nwt"], 1.5)
                self.assertEqual(v_rec["executed_mutation_evals"], 0)
            elif v_rec["verdict"] == "DISTILLATION_UNLOCKED":
                self.assertGreaterEqual(v_rec["delta_i_oracle_nwt"], 3.0)

        s2 = p04["step2_denoised_whitebox_distillation"]
        self.assertTrue(s2["zero_neural_blackbox_at_inference"])
        self.assertGreaterEqual(s2["distilled_laws_count"], 12)
        self.assertLess(s2["prefix_truncation_max_abs_diff_t200_vs_t395"], 1e-12)

        conv = s2["convergence_and_val_retention_proof"]
        self.assertGreaterEqual(conv["sample_convergence_speedup_x"], 3.0)
        self.assertGreaterEqual(conv["evolutionary_convergence_speedup_x"], 3.0)
        self.assertTrue(conv["distill_beats_raw_rperp_on_val"])

        dist_specs = p04["distilled_specs"]
        dist_panels = p04["distilled_panels"]
        self.assertGreaterEqual(len(dist_panels), 12)
        for lid, mat in dist_panels.items():
            self.assertEqual(mat.shape, (self.bundle.T, self.bundle.N), f"Wrong shape for {lid}")
            self.assertEqual(mat.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(mat)))

        poisoned_view = {
            "valid": self.bundle["valid"],
            "ind_mat": self.bundle["ind_mat"],
            "feat_panels": self.bundle["feat_panels"],
            "loo_panels": self.bundle["loo_panels"],
            "p_buylock": self.bundle["p_buylock"],
            "t_locked": self.bundle["t_locked"],
            "z_path_b_48d": self.bundle["z_path_b_48d"],
            "g_teachers": {k: np.full_like(v, np.nan) for k, v in self.bundle["g_teachers"].items()},
        }
        recomputed = compute_p04_distilled_whitebox_panels(poisoned_view, dist_specs[:4] + dist_specs[-2:], t_end=120)
        for sp in dist_specs[:4] + dist_specs[-2:]:
            diff_poison = float(np.max(np.abs(recomputed[sp.law_id] - dist_panels[sp.law_id][:120])))
            self.assertEqual(diff_poison, 0.0, f"{sp.law_id} leaked neural teacher at inference!")

        self.assertEqual(self.oos_vault.unlock_count, 0)
        self.assertLessEqual(self.ram.overall_peak_gb, 2.40)

    def test_06_v10_1_p01_holographic_consumption_and_p08_gates_1_to_3_ast_verification(self) -> None:
        """Verify BLK-03 (`P-01` Holographic Perception Consumption) and BLK-06 (`P-08` Gates 1-3 Full
        Population `(PCQNode, SymExpr)` Compile-Time Proof across 100% of `P-03` & `P-04` candidates).
        """
        inj_info = inject_p01_holographic_features(self.bundle)
        self.assertGreaterEqual(inj_info["injected_count"], 8)
        self.assertIn("p01_dwt_ca_trend", self.bundle["feat_panels"])
        self.assertIn("p01_flash_cxl_tox", self.bundle["feat_panels"])
        self.assertIn("p01_secc_rho_algo", self.bundle["feat_panels"])

        p03_panels, p03_meta = compute_p03_automata_candidate_panels(
            self.bundle, t_end=220, mandate_focus="CSI500_Proxy", return_meta=True
        )
        self.assertTrue(p03_meta["p01_holographic_active"])
        self.assertGreaterEqual(len(p03_meta["p01_holographic_channels_consumed"]), 6)

        p03_pref_140 = compute_p03_automata_candidate_panels(self.bundle, t_end=140, mandate_focus="CSI500_Proxy")
        for cid in p03_panels:
            self.assertLess(float(np.max(np.abs(p03_panels[cid][:140] - p03_pref_140[cid]))), 1e-12)

        p04_inj = run_p04_ceiling_and_distillation_pipeline(self.bundle, gamma=0.35, round_id=1)
        s2_inj = p04_inj["step2_denoised_whitebox_distillation"]
        self.assertTrue(s2_inj["p01_holographic_active"])
        self.assertGreaterEqual(len(s2_inj["p01_holographic_channels_consumed"]), 6)
        self.assertLess(s2_inj["prefix_truncation_max_abs_diff_t200_vs_t395"], 1e-12)

        # Verify 100% of P-03 (20) + P-04 (12) = 32 candidates pass P-08 Gates 1-3 on Round 0 (`0` bypass!)
        p03_ast = get_p03_candidate_ast_specs()
        p04_ast = get_p04_candidate_ast_specs(p04_inj)
        self.assertEqual(len(p03_ast), 20)
        self.assertEqual(len(p04_ast), 12)

        combined_ast = {**p03_ast, **p04_ast}
        gate = FiveStageEpistemicGate()
        audit_13 = gate.audit_population_gates_1_to_3(combined_ast)
        self.assertEqual(audit_13["total_candidates_audited"], 32)
        self.assertTrue(audit_13["zero_bypass_verified"])
        self.assertEqual(audit_13["total_return_arrays_accessed"], 0)
        self.assertEqual(audit_13["passed_all_gates_1_to_3_count"], 32)
        self.assertEqual(audit_13["pass_rate_pct"], 100.0)
        for cid, out in audit_13["outcomes"].items():
            self.assertTrue(out.initially_valid, f"{cid} failed Round-0 Gate 1-3: {out.initial_violation}")
            self.assertTrue(out.final_valid)
            self.assertLess(out.total_elapsed_ms, 11.0)

        self.assertEqual(self.oos_vault.unlock_count, 0)
        self.assertLessEqual(self.ram.overall_peak_gb, 2.40)

    def test_07_v10_1_multi_round_extra_orth_controls_and_mandate_specialist_distillation(self) -> None:
        """Verify multi-round `extra_orth_controls` (`48 -> 50 -> 52`) and specialist mandate distillation
        (`CSI500_Proxy`, `CSI1000_Proxy`, and custom boolean `mandate_mask`) strictly inside `Train_2025`.
        """
        with self.assertRaises(ValueError):
            probe_oracle_predictability_ceiling(self.bundle, mandate_name="CSI500_Proxy", t_end=T_TRAIN_END + 5)

        extra_r2 = {
            "r1_winner_auc": self.bundle["feat_panels"]["z_close_auc"],
            "r1_winner_m16": self.bundle["feat_panels"]["z_micro16"],
        }
        r_perp_csi500 = compute_48ctrl_orthogonal_residuals_train(
            self.bundle, t_end=T_TRAIN_END, extra_orth_controls=extra_r2, mandate_name="CSI500_Proxy"
        )
        # Verify exact FWL orthogonality against injected extra controls inside active CSI500_Proxy mask
        max_abs_corr = 0.0
        for t in range(0, T_TRAIN_END, 15):
            act = np.abs(r_perp_csi500[t]) > 1e-12
            if int(np.sum(act)) >= 60:
                rv = r_perp_csi500[t, act].astype(np.float64)
                for c_arr in extra_r2.values():
                    cv = c_arr[t, act].astype(np.float64)
                    ind_v = np.clip(self.bundle["ind_mat"][t, act].astype(np.int64), 0, G_IND - 1)
                    cnt_i = np.maximum(np.bincount(ind_v, minlength=G_IND), 1).astype(np.float64)
                    cv_dm = cv - (np.bincount(ind_v, weights=cv, minlength=G_IND) / cnt_i)[ind_v]
                    if float(np.std(cv_dm)) > 1e-8 and float(np.std(rv)) > 1e-8:
                        c_val = abs(float(np.corrcoef(rv, cv_dm)[0, 1]))
                        max_abs_corr = max(max_abs_corr, c_val)
        self.assertLess(max_abs_corr, 1e-4, f"Extra control FWL leak {max_abs_corr:.2e} >= 1e-4")

        # Capture Global Round-1 AST specs (from prior pipeline run or canonical templates if run standalone)
        r1_ast = {k: v for k, v in get_p04_candidate_ast_specs().items() if k.startswith("P04_WB")}
        if len(r1_ast) < 12:
            r1_ast = get_p04_candidate_ast_specs(run_p04_ceiling_and_distillation_pipeline(self.bundle, gamma=0.35, round_id=1))

        # Round 2 Specialist: CSI500_Proxy (48 + 2 = 50 controls)
        r2_out = run_p04_ceiling_and_distillation_pipeline(
            self.bundle, gamma=0.35, extra_orth_controls=extra_r2, mandate_name="CSI500_Proxy", round_id=2
        )
        self.assertEqual(r2_out["controlled_dimensions"], 50)
        self.assertEqual(r2_out["mandate_name"], "CSI500_Proxy")
        self.assertGreaterEqual(r2_out["step1_oracle_predictability_ceiling"]["compute_saved_pct"], 60.0)
        self.assertTrue(all(lid.startswith("P04_CSI500_") for lid in r2_out["distilled_panels"]))

        # Round 3 Specialist: CSI1000_Proxy (48 + 4 = 52 controls) + explicit boolean `mandate_mask` check
        r2_first2 = list(r2_out["distilled_panels"].items())[:2]
        extra_r3 = {**extra_r2, **{k: v for k, v in r2_first2}}
        r3_out = run_p04_ceiling_and_distillation_pipeline(
            self.bundle, gamma=0.40, extra_orth_controls=extra_r3, mandate_name="CSI1000_Proxy", round_id=3
        )
        self.assertEqual(r3_out["controlled_dimensions"], 52)
        self.assertEqual(r3_out["mandate_name"], "CSI1000_Proxy")
        self.assertTrue(all(lid.startswith("P04_CSI1000_") for lid in r3_out["distilled_panels"]))

        custom_mask = self.bundle["valid"][:T_TRAIN_END] & (~self.bundle["t_locked"][:T_TRAIN_END])
        ceil_custom = probe_oracle_predictability_ceiling(
            self.bundle, extra_orth_controls=[extra_r2["r1_winner_auc"]], mandate_mask=custom_mask
        )
        self.assertEqual(ceil_custom["controlled_dimensions"], 49)

        # Stateful Multi-Round Gate 1-3 Audit across P-03 (20) + R1 Global (12) + R2 CSI500 (12) + R3 CSI1000 (12) = 56
        all_56_ast = {
            **get_p03_candidate_ast_specs(),
            **r1_ast,
            **get_p04_candidate_ast_specs(r2_out),
            **get_p04_candidate_ast_specs(r3_out),
        }
        self.assertEqual(len(all_56_ast), 56)
        multi_gate = FiveStageEpistemicGate()
        audit_56 = multi_gate.audit_population_gates_1_to_3(all_56_ast)
        self.assertEqual(audit_56["passed_all_gates_1_to_3_count"], 56)
        self.assertEqual(audit_56["repaired_in_compile_time_count"], 0)
        self.assertEqual(audit_56["pass_rate_pct"], 100.0)

        self.assertEqual(self.oos_vault.unlock_count, 0)
        self.assertLessEqual(self.ram.overall_peak_gb, 2.40)


if __name__ == "__main__":
    unittest.main()

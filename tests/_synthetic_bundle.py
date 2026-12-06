# -*- coding: utf-8 -*-
"""Deterministic synthetic `V10PanelBundle` & `SealedOOSVault` builder for standalone
pytest execution without any external market datasets.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from src.v10_panel_and_sealed_vault import (
    G_IND,
    N_TOTAL_EXPECTED,
    PRIOR_7_ALPHA_NAMES,
    SealedOOSVault,
    T_DEV_END,
    T_EMBARGO_START,
    T_TOTAL_EXPECTED,
    T_TRAIN_END,
    T_VAL_START,
    V10PanelBundle,
    V10SemanticDataGateway,
    cs_rank_gauss_2d,
    ind_leave_one_out_demean_1d,
)

_ALL_FEAT_NAMES = (
    "z_ret1", "z_ret5", "z_ret20", "z_mcap", "z_turn", "z_vol", "z_beta",
    "z_fric", "z_resil", "z_spread", "z_maker", "z_tick", "z_auc", "z_wall",
    "z_levy", "z_fut", "z_sc", "z_etf", "z_crowd", "z_blk", "z_hfspr",
    "z_news", "z_media", "z_epis_sig", "z_arch_disp", "z_close_auc", "z_q_depl",
    "z_lag_resp", "z_parent_resil", "z_l2_spoof32", "z_vpin_flip", "z_l2_sc_ice34",
    "z_fill_purity", "z_micro12", "z_micro14", "z_micro15", "z_micro16",
    "z_micro18", "z_micro21", "z_cm1_margin", "z_cm1_pass", "z_cm2_rev_vel",
    "z_cm2_cf_wedge", "z_cm2_silent_drift", "z_cm3_patent_hub", "z_cm3_global_resil",
    "z_ig1_forced", "z_a1_pod_crowd", "z_a2_etf_arb", "z_a3_t0_exhaust",
    "z_a4_distress_lock", "z_a5_retail_fomo", "z_sg2_h0", "z_sg2_curl",
    "z_sg3_holo", "z_agaci_w",
)

_SHARED_CACHE: Dict[Tuple[int, int, int], Tuple[V10PanelBundle, SealedOOSVault]] = {}


def make_synthetic_v10_bundle_and_vault(
    T: int = T_TOTAL_EXPECTED,
    N: int = N_TOTAL_EXPECTED,
    seed: int = 20261124,
) -> Tuple[V10PanelBundle, SealedOOSVault]:
    """Build a deterministic synthetic `V10PanelBundle` + untouched `SealedOOSVault`."""
    key = (int(T), int(N), int(seed))
    if key in _SHARED_CACHE:
        b_cached, v_cached = _SHARED_CACHE[key]
        if v_cached.unlock_count == 0:
            return b_cached, v_cached

    rng = np.random.default_rng(seed)
    n_base = 4587 if N == N_TOTAL_EXPECTED else int(N * 0.875)
    n_star = N - n_base
    days = np.array([20250102 + (t // 20) * 100 + (t % 20) + 1 for t in range(T)], dtype=np.int64)
    syms = np.array(
        [f"{600000 + i:06d}.SH" if i % 2 == 0 else f"{i + 1:06d}.SZ" for i in range(n_base)]
        + [f"{688001 + j:06d}.SH" for j in range(n_star)],
        dtype="<U12",
    )
    is_star688 = np.arange(N) >= n_base
    is_chinext = np.array([s.startswith("300") for s in syms], dtype=bool)
    is_sse = np.array([s.endswith(".SH") for s in syms], dtype=bool)

    valid = np.ones((T, N), dtype=bool)
    valid[:, :8] = False
    ind_id_1d = np.arange(N, dtype=np.int32) % G_IND
    ind_mat = np.broadcast_to(ind_id_1d[None, :], (T, N)).copy()

    ln_mcap = rng.uniform(21.2, 26.0, size=(T, N)).astype(np.float32)
    ln_turn = rng.uniform(-4.2, -1.4, size=(T, N)).astype(np.float32)
    adv20_rmb = np.exp(np.clip(ln_mcap + ln_turn, 14.0, 25.0)).astype(np.float32)
    vol20 = rng.uniform(0.015, 0.045, size=(T, N)).astype(np.float32)
    beta20 = rng.uniform(0.7, 1.4, size=(T, N)).astype(np.float32)
    close_raw = rng.uniform(8.0, 85.0, size=(T, N)).astype(np.float32)
    c_e6 = rng.uniform(7.0, 17.0, size=(T, N)).astype(np.float32)
    c_qr_e6 = (c_e6 * 1.15).astype(np.float32)
    spread_bps = rng.uniform(3.0, 16.0, size=(T, N)).astype(np.float32)
    fric = rng.uniform(0.5, 2.0, size=(T, N)).astype(np.float32)
    resil = rng.uniform(0.4, 1.8, size=(T, N)).astype(np.float32)
    maker_sh = rng.uniform(0.2, 0.7, size=(T, N)).astype(np.float32)
    past_1d = (0.012 * rng.standard_normal((T, N))).astype(np.float32)

    t_locked = np.zeros((T, N), dtype=bool)
    for t in range(T):
        t_locked[t, rng.choice(N, size=max(10, N // 30), replace=False)] = True
    p_buylock = np.where(t_locked, 0.85, 0.04).astype(np.float32)

    X_cne6 = rng.standard_normal((T, N, 10)).astype(np.float32)
    prior_controls = {nm: rng.standard_normal((T, N)).astype(np.float32) for nm in PRIOR_7_ALPHA_NAMES}

    # Generate AR(1) persistent features so slow-decay & autocorrelated laws pass cleanly
    feat_panels: Dict[str, np.ndarray] = {}
    rho_ar = 0.86
    noise_scale = math.sqrt(1.0 - rho_ar ** 2)
    for nm in _ALL_FEAT_NAMES:
        arr = np.empty((T, N), dtype=np.float32)
        st = rng.standard_normal(N)
        for t in range(T):
            st = rho_ar * st + noise_scale * rng.standard_normal(N)
            arr[t] = st.astype(np.float32)
        feat_panels[nm] = arr

    # Tie causal aliases cleanly to match physical microstructure relationships
    feat_panels["z_mcap"] = cs_rank_gauss_2d(ln_mcap, valid)
    feat_panels["z_turn"] = cs_rank_gauss_2d(ln_turn, valid)
    feat_panels["z_vol"] = cs_rank_gauss_2d(vol20, valid)

    loo_panels: Dict[str, np.ndarray] = {}
    for nm in _ALL_FEAT_NAMES:
        lp = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            lp[t], _ = ind_leave_one_out_demean_1d(feat_panels[nm][t], ind_mat[t], valid[t], G_IND)
        loo_panels[nm] = lp

    z_v9_gt4 = prior_controls["V9_GT4_04"]
    z_v9_gt3 = prior_controls["V9_GT3_05"]
    z_v9_comp = cs_rank_gauss_2d(0.5 * z_v9_gt4 + 0.5 * z_v9_gt3, valid)
    z_v9_fusion = cs_rank_gauss_2d(0.6 * z_v9_comp + 0.4 * prior_controls["V8_B03"], valid)

    # Plant strong orthogonal alpha on microstructure drivers (strictly zero-mean per day)
    driver = (
        0.30 * loo_panels["z_close_auc"]
        + 0.28 * loo_panels["z_micro16"]
        + 0.25 * loo_panels["z_q_depl"]
        + 0.25 * loo_panels["z_parent_resil"]
        + 0.22 * loo_panels["z_fill_purity"]
        + 0.22 * loo_panels["z_wall"]
        + 0.20 * loo_panels["z_resil"]
        + 0.20 * loo_panels["z_etf"]
        + 0.20 * loo_panels["z_blk"]
        + 0.20 * loo_panels["z_cm1_margin"]
        + 0.20 * loo_panels["z_cm2_cf_wedge"]
        + 0.18 * loo_panels["z_hfspr"]
        + 0.18 * loo_panels["z_micro15"]
        + 0.18 * loo_panels["z_micro14"]
        + 0.18 * loo_panels["z_micro12"]
        + 0.18 * loo_panels["z_micro21"]
        - 0.20 * loo_panels["z_levy"]
        - 0.20 * loo_panels["z_epis_sig"]
        - 0.20 * loo_panels["z_ig1_forced"]
        - 0.20 * loo_panels["z_a1_pod_crowd"]
        - 0.18 * loo_panels["z_micro18"]
    ).astype(np.float32)

    # Zero out synthetic alpha in physical aleatoric noise-floor regimes (locked, dormant, gridlock, quarantined)
    z_qwidth = np.abs(feat_panels["z_agaci_w"])
    noise_regime = (
        t_locked
        | (p_buylock >= 0.58)
        | (feat_panels["z_turn"] < -1.15)
        | (z_qwidth > 1.15)
        | ((feat_panels["z_tick"] > 1.05) & (feat_panels["z_vol"] < -0.75))
        | ((feat_panels["z_vol"] < -0.55) & (np.abs(feat_panels["z_close_auc"]) < 0.30))
    )
    driver_eff = np.where(noise_regime, np.float32(0.0), driver)

    fomo_tail = np.maximum(
        0.0,
        np.maximum(0.0, feat_panels["z_a5_retail_fomo"]) + 0.65 * np.maximum(0.0, feat_panels["z_a1_pod_crowd"]),
    ).astype(np.float32)
    fomo_tail_eff = np.where(noise_regime, np.float32(0.0), fomo_tail)

    r1_full = (
        0.0020 * z_v9_fusion
        + 0.0065 * driver_eff
        - 0.0055 * (fomo_tail_eff ** 1.4)
        + 0.0065 * rng.standard_normal((T, N)).astype(np.float32)
    ).astype(np.float32)
    for t in range(T):
        r1_full[t] -= float(np.mean(r1_full[t, valid[t]]))

    r1_ex_train = r1_full[:T_TRAIN_END].copy()
    r1_ex_val = r1_full[T_VAL_START:T_DEV_END].copy()
    r1_ex_dev_purged = r1_full[:T_DEV_END].copy()
    r1_ex_dev_purged[T_EMBARGO_START:T_VAL_START] = np.nan

    g_teachers = {
        "g1_score": cs_rank_gauss_2d(driver_eff + 0.2 * rng.standard_normal((T, N)).astype(np.float32), valid),
        "g1_sigma": cs_rank_gauss_2d(np.abs(feat_panels["z_arch_disp"]), valid),
        "g2_score": cs_rank_gauss_2d(driver_eff + 0.2 * rng.standard_normal((T, N)).astype(np.float32), valid),
        "g2_sigma": cs_rank_gauss_2d(np.abs(feat_panels["z_vol"]), valid),
        "g3_score": cs_rank_gauss_2d(driver_eff + 0.2 * rng.standard_normal((T, N)).astype(np.float32), valid),
        "g3_sigma": cs_rank_gauss_2d(np.abs(feat_panels["z_epis_sig"]), valid),
    }

    z_path_b_48d = rng.standard_normal((T, N)).astype(np.float32)
    atlas_chart_id = (np.arange(N, dtype=np.int32)[None, :] % 5).repeat(T, axis=0)
    sc_src = np.arange(0, N - 1, 2, dtype=np.int32)
    sc_dst = (sc_src + 1).astype(np.int32)
    sc_wgt = np.ones(sc_src.size, dtype=np.float32)

    bundle = V10PanelBundle(
        days=days,
        syms=syms,
        T=T,
        N=N,
        n_base_4587=n_base,
        star688_count=n_star,
        is_star688=is_star688,
        is_chinext=is_chinext,
        is_sse=is_sse,
        kkt_params=(0.0001, 15.0, 0.001, 0.012),
        valid=valid,
        ind_mat=ind_mat,
        close_raw=close_raw,
        t_locked=t_locked,
        p_buylock=p_buylock,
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
        cne6_meta={"synthetic": True},
        r1_ex_train=r1_ex_train,
        r1_ex_val=r1_ex_val,
        r1_ex_dev_purged=r1_ex_dev_purged,
        z_v3_d0=feat_panels["z_wall"].copy(),
        z_v4_d3=prior_controls["V4_D3"],
        z_v7_sheaf_curl=prior_controls["V7_Sheaf"],
        z_v7_mfg_nash=prior_controls["V7_MFG"],
        z_v7_sae_composite=prior_controls["V7_SAE"],
        z_v7_grand_composite=cs_rank_gauss_2d(prior_controls["V7_Sheaf"] + prior_controls["V7_MFG"], valid),
        z_v7_exec=cs_rank_gauss_2d(prior_controls["V7_SAE"], valid),
        z_v8_b03=prior_controls["V8_B03"],
        z_v8_grand_rsi=cs_rank_gauss_2d(prior_controls["V8_B03"], valid),
        z_v9_gt4_04=z_v9_gt4,
        z_v9_gt3_05=z_v9_gt3,
        z_v9_new_composite=z_v9_comp,
        z_v9_fusion_grand=z_v9_fusion,
        prior_alpha_controls_7=prior_controls,
        feat_panels=feat_panels,
        loo_panels=loo_panels,
        g_teachers=g_teachers,
        z_quarantine_width=np.abs(feat_panels["z_agaci_w"]),
        z_path_b_48d=z_path_b_48d,
        s_fail_surprise=rng.uniform(0.0, 0.2, size=(T, N)).astype(np.float32),
        atlas_chart_id=atlas_chart_id,
        sc_edges=(sc_src, sc_dst, sc_wgt),
        alignment_audit={
            "max_abs_err_v9_gt4_04_vs_v9_parquet": 0.0,
            "max_abs_err_v9_gt3_05_vs_v9_parquet": 0.0,
            "max_abs_err_v9_fusion_grand_vs_v9_parquet": 0.0,
        },
        datasource_registry=V10SemanticDataGateway(),
    )

    oos_vault = SealedOOSVault(
        np.zeros((T - T_DEV_END, N_TOTAL_EXPECTED), dtype=np.float32),
        days[T_DEV_END:],
        np.ones((T - T_DEV_END, N_TOTAL_EXPECTED), dtype=bool),
    )
    _SHARED_CACHE[key] = (bundle, oos_vault)
    return bundle, oos_vault

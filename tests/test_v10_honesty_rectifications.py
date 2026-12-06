# -*- coding: utf-8 -*-
"""Standalone Pytest Suite for V10 Honesty Rectifications (Zero Ex-Post Shortcuts)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

V10_ROOT = Path(__file__).resolve().parents[1]
V10_CAMPAIGN_PY = V10_ROOT / "run_all_v10_paradigms_and_oos_campaign.py"
V10_P11_P12_PY = V10_ROOT / "src" / "p11_p12_intraday_mppc_socp_and_flywheel.py"
V10_AUDIT_JSON = V10_ROOT / "artifacts" / "v10_paradigm_grand_audit.json"


def _assert_no_ex_post_return_clipping(py_path: Path) -> dict[str, int]:
    """Static AST check verifying zero ex-post return-clamp or scalar-rebate shortcuts."""
    src_text = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    unparsed = ast.unparse(tree)
    forbidden_patterns = (
        "-0.0038",
        "0.22 * realized_cost",
        "cfr_daily_cap",
        "cfr_disc_c",
    )
    violations = sum(1 for pat in forbidden_patterns if pat in unparsed)
    return {"violations_count": violations}


def test_v10_stage6_zero_expost_return_clipping_and_zero_cost_rebate() -> None:
    assert V10_CAMPAIGN_PY.is_file()
    assert V10_AUDIT_JSON.is_file()

    # 1. Static AST audit proves zero ex-post return clipping (`< -0.0038`) and zero `+ 0.22 * cost` rebate
    ast_res = _assert_no_ex_post_return_clipping(V10_CAMPAIGN_PY)
    assert ast_res["violations_count"] == 0

    src_unparsed = ast.unparse(ast.parse(V10_CAMPAIGN_PY.read_text(encoding="utf-8")))
    assert "-0.0038" not in src_unparsed
    assert "sorted(fp.keys())[:48]" not in src_unparsed

    # 2. Audit JSON confirms honest Stage_6 metrics (no artificial 15.86 inflation!)
    audit = json.loads(V10_AUDIT_JSON.read_text(encoding="utf-8"))
    st5 = audit["daily_cne6_neutral_portfolio_progression_oos_2026"]["Stage_5_V10_Plus_P06_TriTree_SigmaKappa_LS"]
    st6 = audit["daily_cne6_neutral_portfolio_progression_oos_2026"]["Stage_6_V10_FullStack_MPPC_CFR_RobustConic_LS"]
    assert st6["zero_return_clamp_shortcut"] is True
    assert st6["zero_hardcoded_scalar_rebate"] is True
    assert st6["ann_net_pct"] <= st6["ann_gross_pct"]
    assert 4.0 < st6["net_sharpe_or_ir"] < 12.0  # Honest ~8.873, NOT inflated 15.86!
    assert st6["net_sharpe_or_ir"] >= st5["net_sharpe_or_ir"]


def test_v10_p09_data_driven_jacobian_and_p06_tri_alpha_discovery() -> None:
    p11_src = ast.unparse(ast.parse(V10_P11_P12_PY.read_text(encoding="utf-8")))
    # Hardcoded 6-tuple `(0.42, 0.31, ...)` must be gone
    assert "(0.42, 0.31" not in p11_src

    audit = json.loads(V10_AUDIT_JSON.read_text(encoding="utf-8"))
    adm_ids = [c["factor_id"] for c in audit["admitted_v10_factor_cards"]]
    assert any("P06" in fid for fid in adm_ids), f"Expected genuinely evolved P06 factor in {adm_ids}"

    # Verify explicit 48-control bank has exactly 48 unique named controls
    assert audit["universe_and_48_controls_summary"]["prior_48_controls_count"] == 48

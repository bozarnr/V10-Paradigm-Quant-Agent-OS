#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Initialize `artifacts/v10_semantic_ontology.sqlite` from `artifacts/v10_paradigm_grand_audit.json`
using two-phase SQLite `SAVEPOINT` commits via `V10SemanticOntologyEngine`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.p11_p12_intraday_mppc_socp_and_flywheel import V10SemanticOntologyEngine  # noqa: E402


def materialize_ontology_sqlite(out_path: Optional[Path] = None) -> Path:
    target = Path(out_path) if out_path is not None else (REPO_ROOT / "artifacts" / "v10_semantic_ontology.sqlite")
    audit_j = json.loads((REPO_ROOT / "artifacts" / "v10_paradigm_grand_audit.json").read_text(encoding="utf-8"))
    cards = audit_j["admitted_v10_factor_cards"]

    eng = V10SemanticOntologyEngine(":memory:")
    try:
        for idx, card in enumerate(cards, start=1):
            fid = str(card["factor_id"])
            obj = {
                "obj_id": fid,
                "layer": "L4_StockAlphaFactorSpec",
                "props": {
                    "canonical_expr": str(card.get("canonical_expr", fid)),
                    "decision_date_int": 20251010 + idx,
                    "disclose_date_int": 20251003 + (idx % 5),
                    "double_count_grp": f"v10_grp_{fid}",
                    "fwl_48ctrl_nw_t": float(card.get("dev_val_fwl_48ctrl_nw_t", 3.0)),
                    "m_crit_billion_rmb": float(card.get("p07_crowding_certificate", {}).get("m_crit_billion_rmb", 20.0)),
                    "stream_batch_diff": 0.0,
                },
            }
            prev = eng.preview_proposal_savepoint(obj)
            if not prev["preview_ok"]:
                raise RuntimeError(f"SAVEPOINT preview rejected {fid}: {prev}")
            eng.commit_confirmed_action(prev["approval_token"])
        eng.export_to_sqlite_file(target)
    finally:
        eng.conn.close()
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Build persisted SQLite SAVEPOINT ontology.")
    parser.add_argument("--out", type=Path, default=None, help="Output SQLite path (default: artifacts/v10_semantic_ontology.sqlite)")
    args = parser.parse_args()
    out = materialize_ontology_sqlite(args.out)
    print(f"[init_ontology] Materialized {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# V10-Paradigm-Quant-Agent-OS

[![test](https://github.com/bozarnr/V10-Paradigm-Quant-Agent-OS/actions/workflows/test.yml/badge.svg)](https://github.com/bozarnr/V10-Paradigm-Quant-Agent-OS/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](requirements.txt)
[![C++17 AVX2+FMA](https://img.shields.io/badge/C%2B%2B17-AVX2%20%2B%20FMA%20(-O3)-00599C.svg)](cpp/)

A CPU-only quantitative research and execution framework combining Python orchestration with four native C++17 (`-O3 -mavx2 -mfma`) shared libraries, temporal anti-leakage enforcement, and SQLite `SAVEPOINT` state/ontology checks.

Everything needed to compile the kernels and verify the core pipeline runs locally without private market data via [`demo_synthetic.py`](demo_synthetic.py) and `pytest`.

---

## Architecture Overview (`P-01` ~ `P-12`)

`V10-Paradigm-Quant-Agent-OS` splits compute-heavy kernels into four standalone C++17 AVX2+FMA shared libraries loaded over `ctypes`, paired with Python paradigm modules (`src/p01`–`p12`), a single-shot `SealedOOSVault` temporal boundary (`Train_2025` / 5-day embargo / `Val_2025` / blind OOS), and a two-phase SQLite `SAVEPOINT` ontology (`scripts/init_ontology.py`).

### The Four Native C++17 (`-O3 -mavx2 -mfma`) Engines

| Shared Library | Source | Core Kernels |
| :--- | :--- | :--- |
| `v10_holographic_lob_and_cep` | [`cpp/v10_holographic_lob_and_cep.cpp`](cpp/v10_holographic_lob_and_cep.cpp) | Holographic LOB parent-order merger (`recon_flag=2`), TopN smart-money moments, SECC algo sonar, 7-slot CEP sub-monitors |
| `v10_jit_causal_automata` | [`cpp/v10_jit_causal_automata.cpp`](cpp/v10_jit_causal_automata.cpp) | Register-bounded causal Hawkes / BOCPD / Kalman / Queue-depletion automata & multi-scale state-space heads |
| `v10_kkt_and_mirage_fp` | [`cpp/v10_kkt_and_mirage_fp.cpp`](cpp/v10_kkt_and_mirage_fp.cpp) | 5,184-stock 10-CNE6 + 31-industry `3/2`-IRLS KKT solver, RPN multi-tree evaluator, dual-Mersenne Mirage prime fingerprints |
| `v10_mutable_exchange_and_mppc` | [`cpp/v10_mutable_exchange_and_mppc.cpp`](cpp/v10_mutable_exchange_and_mppc.cpp) | Mutable continuous double-auction LOB, dual-ownership single-pass stream, CSR hypergraph cascade, 48d MPPC KKT rerouter |

```mermaid
flowchart TD
    subgraph L0["L0: Perception & Unified Streaming Base (C++17 AVX2+FMA + Python)"]
        P01["P-01 Holographic LOB & Sonar<br/>SSE/SZSE symmetric parent recon<br/>8 dimensionless p01_* channels + SECC sonar"]
        P02["P-02 Event-Triggered CEP FSM<br/>56 7-slot sub-monitors across 5 mandates"]
        P09["P-09 Dual-Ownership Single-Pass Stream<br/>Batch / Replay / LiveStream parity < 1e-10"]
        P10["P-10 Sparse 48d Atlas & CSR Hypergraph<br/>29,045-edge shock cascade"]
    end

    subgraph FW["Multi-Mandate Discovery Loop (Dev_2025)"]
        Q["Questioner (P-04 + P-05 + P-08)<br/>Train_2025 Jacobian probe & ceiling gate"]
        S["Solver (P-02 + P-03 + P-04 + P-06 + P-09/P-10)<br/>Bounded PCQ-IR prover + AVX2 causal automata"]
        J["Judger (P-05 + P-07 + P-08)<br/>5-stage epistemic gate, Mirage FP & ADDIS FDR"]
        D["Distiller (P-09 + P-12)<br/>12 admitted laws + SQLite SAVEPOINT ontology"]
    end

    subgraph EXEC["Portfolio Construction & Execution (C++17 + Exact SOCP)"]
        P06["P-06 Regime-Stratified Penalties<br/>5-mandate risk/buffer trees (T_Sigma, T_kappa)"]
        P11["P-11 Intraday MPPC Peer Rerouter<br/>Causal 48d twin retrieval & 31-industry neutrality"]
        P07["P-07 Mutable LOB & CFR+ Stealth Slicer<br/>20-level LOB <-> KKT closed-loop feedback"]
        P12["P-12 Exact Rotated-SOCP & Farkas Cert<br/>3/2 impact + ellipsoidal cone + ontology guardrails"]
    end

    L0 --> Q --> S --> J --> D --> EXEC
```

---

## Quickstart & Reproducibility (Zero Private Data Required)

### 1. Prerequisites

- Python 3.11+ with `numpy`, `scipy`, `pandas`, `pyarrow`, `pytest`:
  ```bash
  pip install -r requirements.txt
  ```
- A C++17 compiler (`g++` with AVX2+FMA support — e.g., `build-essential` on Linux or MSYS2 UCRT64 on Windows).

### 2. Build the 4 C++17 AVX2+FMA Shared Libraries (and Optional Local SQLite Ontology)

```bash
python scripts/build_cpp.py
python scripts/init_ontology.py   # optional: materializes artifacts/v10_semantic_ontology.sqlite
```
This compiles `cpp/*.cpp` with `-std=c++17 -O3 -mavx2 -mfma -shared` into `artifacts/bin/` (gitignored; set `V10_CXX_BIN_DIR` if `g++` is outside `PATH`). Note that `demo_synthetic.py` and `pytest` automatically build the C++17 kernels in a temporary directory if you skip this step.

### 3. Run the Self-Contained Synthetic End-to-End Demo

```bash
python demo_synthetic.py
```
Exercises P-01 LOB parent reconstruction, P-03 C++17 AVX2 causal automata & prefix invariance, P-05 5,184-stock 10-CNE6 IRLS-KKT solver, P-07 mutable LOB CFR+ stealth execution, and P-12 SQLite `SAVEPOINT` formal ontology inspection on synthetic fixtures (zero private data required).

### 4. Run Core Unit Tests & Governance Checks

```bash
# Fast core & honesty-audit checks (run in CI)
pytest -q tests/test_v10_honesty_rectifications.py tests/test_p01_p02_lob_and_cep.py

# Inspect governance CLI, RBAC SAVEPOINT commits, and 30/30 adversarial ontology guardrails
python src/v10_cli_and_governance.py status
python src/v10_cli_and_governance.py rbac-tools
python src/v10_cli_and_governance.py ontology-30check
```

---

## Archived 2026 Research Backtest (Claim-Bounded)

During a 44-question internal audit, earlier ex-post return-clamp (`< -0.0038`) and hardcoded scalar cost-rebate shortcuts were identified and removed from the campaign code (enforced statically via AST checks in [`tests/test_v10_honesty_rectifications.py`](tests/test_v10_honesty_rectifications.py)).

The table below preserves the **post-rectification** archived 2026 offline research backtest recorded in [`artifacts/v10_paradigm_grand_audit.json`](artifacts/v10_paradigm_grand_audit.json) (`158` blind OOS trading days × `5,184` A-shares, `760,662` valid stock-days, `oos_vault_unlock_count == 1`, frozen spec SHA-256 `a52299928e6c37b492f95c0b31dfdc575ba1e62a79f88cfbdce55a93d59f55e6`, CPU-only `1.98 GB` peak RAM):

| Stage | Net Ann. Return | Ann. Vol | Net Sharpe | Max Drawdown | 1-Way Turnover | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `V10_New_Composite_Standalone_LS` | `17.66%` | `3.27%` | `5.393` | `-0.80%` | `8.03%` | Standalone V10 12-law composite (31-ind + 10-CNE6 neutral) |
| Stage 1–5 (`V7_Grand_LS` .. `V10 + P06 Tri-Tree`) | `44.00%`–`44.54%` | `5.40%`–`5.45%` | `8.077`–`8.243` | `-1.96%`–`-1.99%` | `9.23%`–`9.31%` | Prior baseline trunk + Tri-Tree `T_Sigma`, `T_kappa` |
| `Stage_6_V10_FullStack_MPPC_CFR_RobustConic_LS` | `31.02%` | `3.50%` | `8.873` | `-0.99%` | `9.27%` | Post-audit rerun (5m CEP corridor + CFR+ LOB + exact rotated SOCP, zero shortcuts) |

- **Index-Enhancement Track (`50M`–`5B RMB`, 5 mandates × 6 AUM tiers)**: `30/30` tiers showed positive Net IR delta over V9.1 (`CSI300_Proxy @ 50M RMB`: `2.338` vs `2.061` Net IR, `9.74%` excess return, `-1.82%` max drawdown).
- **Systems Microbenchmarks (from audit JSON)**: P-03 JIT causal automata `488.1M` state steps/sec (`0.0` prefix-truncation error), P-05 5,184-stock KKT `0.2635 ms/day` median, P-09 single-pass stream `33.52x` speedup (`0.00e+00` Batch/Replay/LiveStream parity), `30/30` SQLite `SAVEPOINT` ontology attacks blocked.

---

## Repository Layout

- [`cpp/`](cpp/) — 4 standalone C++17 AVX2+FMA kernel sources (`v10_holographic_lob_and_cep.cpp`, `v10_jit_causal_automata.cpp`, `v10_kkt_and_mirage_fp.cpp`, `v10_mutable_exchange_and_mppc.cpp`)
- [`src/`](src/) — Python paradigm engines (`p01`–`p12`), `v10_panel_and_sealed_vault.py`, `v10_cli_and_governance.py`, `_native_lib.py`
- [`scripts/build_cpp.py`](scripts/build_cpp.py) — Cross-platform C++17 AVX2+FMA shared library builder
- [`scripts/init_ontology.py`](scripts/init_ontology.py) — Materializes `v10_semantic_ontology.sqlite` via real SQLite `SAVEPOINT` two-phase commits
- [`demo_synthetic.py`](demo_synthetic.py) — Fast self-contained synthetic multi-paradigm verification script
- [`run_all_v10_paradigms_and_oos_campaign.py`](run_all_v10_paradigms_and_oos_campaign.py) — Full 7-round discovery flywheel & blind OOS campaign orchestrator (requires external historical panel via `V10_DATA_ROOT`)
- [`tests/`](tests/) — Standalone unit, honesty-rectification, and red-team audit test suites
- [`artifacts/`](artifacts/) — Frozen discovery spec JSON, grand audit JSON, 72-skill progressive catalog, and `bin/` target directory (`v10_semantic_ontology.sqlite` generated on demand)
- [`docs/`](docs/) — Detailed Chinese technical architecture & walkthrough audit reports ([`README_V10_PARADIGM_AGENT_OS_ZH.md`](docs/README_V10_PARADIGM_AGENT_OS_ZH.md), [`V10_1_SYSTEM_WALKTHROUGH_AND_BLOCKAGE_AUDIT_ZH.md`](docs/V10_1_SYSTEM_WALKTHROUGH_AND_BLOCKAGE_AUDIT_ZH.md))

---

## Disclosure & Claim Boundary

- **Research Backtest vs. Public Synthetic Fixture**: The 2026 out-of-sample metrics (`5,184` A-shares × `158` trading days) reported in the archived section are offline historical backtest results recorded in [`artifacts/v10_paradigm_grand_audit.json`](artifacts/v10_paradigm_grand_audit.json) after removing earlier ex-post shortcuts. They are **not** live trading performance guarantees and cannot be re-run here without external market data.
- **No Private Data or Employer Code**: All proprietary market panels, raw L2 tick feeds, compiled binaries (`.dll`/`.so`), and external `.parquet` outputs are excluded from this repository. `demo_synthetic.py` and the CI test suite execute entirely on deterministic synthetic fixtures and public code/JSON/SQLite ontology artifacts.
- **Optional External Data Hook**: `run_all_v10_paradigms_and_oos_campaign.py` and `src/v10_panel_and_sealed_vault.py` resolve optional local data directories via `V10_DATA_ROOT` and related environment variables rather than any hardcoded local paths.

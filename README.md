# V10-Paradigm-Quant-Agent-OS

**A 12-Paradigm Quantitative Research, Causal Microstructure, Portfolio Optimization, and Closed-Loop Execution Agent Operating System (`Python + 4 Native C++17 AVX2+FMA Engines + SQLite SAVEPOINT Formal Ontology`).**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](requirements.txt)
[![C++17 AVX2+FMA](https://img.shields.io/badge/C%2B%2B17-AVX2%20%2B%20FMA%20(-O3)-00599C.svg)](cpp/)
[![Compute: CPU-Only](https://img.shields.io/badge/Compute-CPU--Only%20(1.98%20GB%20Peak%20RAM)-2ea44f.svg)](#verified-post-rectification-2026-sealed-oos-benchmarks)

---

## Architecture Overview (`P-01` ~ `P-12`)

`V10-Paradigm-Quant-Agent-OS` unifies 12 mathematical & systems paradigms across four native C++17 (`-O3 -mavx2 -mfma`) shared libraries, a 4-role multi-round stateful discovery flywheel (`Questioner -> Solver -> Judger -> Distiller`), a single-shot cryptographic `SealedOOSVault`, and a two-phase SQLite `SAVEPOINT` formal financial ontology (`artifacts/v10_semantic_ontology.sqlite`).

```mermaid
flowchart TD
    subgraph L0["L0: Perception & Unified Streaming Base (C++17 AVX2+FMA + Python)"]
        P01["P-01 Holographic LOB & Sonar<br/>SSE/SZSE symmetric parent recon (0.000% err)<br/>8 dimensionless p01_* channels + SECC sonar"]
        P02["P-02 Event-Triggered CEP FSM<br/>56 7-slot sub-monitors across 5 mandates<br/>0.00283 us spawn (< 50 us SLO)"]
        P09["P-09 Dual-Ownership Single-Pass Stream<br/>Batch / Replay / LiveStream parity < 1e-10<br/>0.0 ms zero-downtime law hot-mount"]
        P10["P-10 Sparse 48d Atlas & CSR Hypergraph<br/>71.43% redundant op skip<br/>29,045-edge shock cascade (15.8 us)"]
    end

    subgraph FW["7-Round Multi-Mandate Stateful Discovery Flywheel (Dev_2025)"]
        Q["Role 1: Questioner (P-04 + P-05 + P-08 Reframer)<br/>Online Train_2025 Goodhart Jacobian probe (P0 -> P4)<br/>Oracle ceiling gate saves 87.52% wasted search"]
        S["Role 2: Solver (P-02 + P-03 + P-04 + P-06 + P-09/P-10)<br/>Bounded-loop PCQ-IR prover + AVX2 causal automata<br/>Co-evolving Tri-Tree &lt;T_alpha, T_Sigma, T_kappa&gt;"]
        J["Role 3: Judger (P-05 + P-07 + P-08)<br/>Zero-bypass 5-stage epistemic gate (202/202)<br/>781-class C++17 Mirage immunity + persistent ADDIS FDR"]
        D["Role 4: Distiller (P-09 + P-12)<br/>12 admitted white-box laws hot-mounted to P-09<br/>SQLite SAVEPOINT ontology + Parquet/JSON audit"]
    end

    subgraph EXEC["Closed-Loop Portfolio Construction & Execution (C++17 + Exact SOCP)"]
        P06["P-06 Regime-Stratified Penalties<br/>5-mandate risk/buffer trees (T_Sigma, T_kappa)<br/>0 negative pre-exec drag on CSI300/CSI500"]
        P11["P-11 Intraday MPPC Peer Rerouter<br/>Causal 48d twin retrieval (3.65 ms)<br/>31-industry zero-drift (0.0000 bps) rerouting"]
        P07["P-07 Mutable LOB & CFR+ Stealth Slicer<br/>20-level LOB <-> KKT closed-loop feedback<br/>86.55% shortfall cut vs TWAP (23.56 -> 3.17 bps)"]
        P12["P-12 Exact Rotated-SOCP & Farkas Cert<br/>3/2 impact + ellipsoidal robust cone (< 1e-22 viol)<br/>30/30 adversarial ontology guardrails blocked"]
    end

    L0 --> Q --> S --> J --> D --> EXEC
```

### The Four Native C++17 (`-O3 -mavx2 -mfma`) Engines

| Shared Library | Source | Core Kernels |
| :--- | :--- | :--- |
| `v10_holographic_lob_and_cep` | [`cpp/v10_holographic_lob_and_cep.cpp`](cpp/v10_holographic_lob_and_cep.cpp) | Holographic LOB parent-order merger (`recon_flag=2`), TopN smart-money moments, SECC algo sonar, 7-slot CEP sub-monitors |
| `v10_jit_causal_automata` | [`cpp/v10_jit_causal_automata.cpp`](cpp/v10_jit_causal_automata.cpp) | Register-bounded causal Hawkes / BOCPD / Kalman / Queue-depletion automata & multi-scale state-space heads |
| `v10_kkt_and_mirage_fp` | [`cpp/v10_kkt_and_mirage_fp.cpp`](cpp/v10_kkt_and_mirage_fp.cpp) | 5,184-stock 10-CNE6 + 31-industry `3/2`-IRLS KKT solver, RPN multi-tree evaluator, dual-Mersenne Mirage prime fingerprints |
| `v10_mutable_exchange_and_mppc` | [`cpp/v10_mutable_exchange_and_mppc.cpp`](cpp/v10_mutable_exchange_and_mppc.cpp) | Mutable continuous double-auction LOB, dual-ownership single-pass stream, CSR hypergraph cascade, 48d MPPC KKT rerouter |

---

## Verified Post-Rectification 2026 Sealed OOS Benchmarks

> **Evaluation Protocol**: `158` blind out-of-sample trading days (`2026`) $\times$ `5,184` A-shares (`760,662` valid stock-days), strict `oos_vault_unlock_count == 1`, frozen discovery spec SHA-256 `a52299928e6c37b492f95c0b31dfdc575ba1e62a79f88cfbdce55a93d59f55e6`, CPU-only execution (`CUDA_VISIBLE_DEVICES="-1"`), peak working-set RAM `1.98 GB` (`0` GPU), after full 44-question forensic audit & removal of all ex-post return-clamp / scalar-rebate shortcuts (see [`artifacts/v10_paradigm_grand_audit.json`](artifacts/v10_paradigm_grand_audit.json)).

### Track A: Daily 31-Industry + 10-CNE6 Neutral Portfolio Progression

| Stage | Net Ann. Return | Ann. Vol | **Net Sharpe** | Max Drawdown | 1-Way Turnover | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`V10_New_Composite_Standalone_LS`** | `17.66%` | `3.27%` | **`5.393`** | `-0.80%` | `8.03%` | Pure V10 12-law composite (31-ind + 10-CNE6 neutral) |
| Stage 1: `V7_Grand_LS` | `44.00%` | `5.45%` | `8.077` | `-1.99%` | `9.31%` | Sheaf / MFG / SAE prior baseline |
| Stage 2: `V8_Grand_RSI_LS` | `44.29%` | `5.43%` | `8.162` | `-1.96%` | `9.23%` | Recursive self-improvement trunk |
| Stage 3: `V9_1_Native_Grand_LS` | `44.42%` | `5.43%` | `8.181` | `-1.96%` | `9.29%` | Daily V9.1 native baseline |
| Stage 4: `V10_Alpha_Overlay_LS` | `44.29%` | `5.42%` | `8.178` | `-1.96%` | `9.23%` | Orthogonal multi-paradigm alpha overlay |
| Stage 5: `V10 + P06 Tri-Tree (T_Sigma, T_kappa)` | `44.54%` | `5.40%` | `8.243` | `-1.97%` | `9.27%` | Co-evolved tail risk & conic buffer penalties |
| **`Stage_6_V10_FullStack_MPPC_CFR_RobustConic_LS`** | **`31.02%`** | **`3.50%`** | **`8.873`** | **`-0.99%`** | **`9.27%`** | **Honest rerun after 44-question forensic audit (5m CEP corridor + CFR+ LOB + exact rotated SOCP, zero shortcuts)** |

### Track B: Institutional Index-Enhancement Benchmark (`50M` -> `5B RMB`)

- **`CSI300_Proxy` @ `50M RMB`**: **`2.338` Net IR** (**`+0.277`** over V9.1's `2.061` Net IR), `9.74%` net annualized excess return, `-1.82%` max drawdown.
- **Full `5 Mandates x 6 AUM Tiers` (`50M .. 5B RMB`)**: **`30/30 (100%)`** positive Net IR gain vs V9.1 across `CSI300_Proxy`, `CSI500_Proxy`, `CSI1000_Proxy`, `STAR688_597`, and `AllShare_5184`, with `0` negative pre-execution alpha drag on `CSI300_Proxy` and `CSI500_Proxy`.

### Systems & Execution SLOs

| Subsystem | Verified Benchmark / SLO |
| :--- | :--- |
| **P-03 JIT Causal Automata** | **`495M` state steps/sec** peak panel throughput (`488.1M` steps/sec in grand audit, `1.01 ms` compile/bind, `0.0` prefix-truncation error) |
| **P-05 5B KKT Solver (`5,184` stocks)** | **`0.19 ms/day`** standalone AVX2 (`0.2635 ms/day` median in campaign <= `0.30 ms` SLO; `< 1e-16` 31-industry neutrality error) |
| **P-07 Mutable LOB + CFR+ Execution** | **`86.55%` execution shortfall reduction** (`23.56 bps -> 3.17 bps` vs TWAP under predatory market-making) |
| **P-09 Dual-Ownership Stream** | **`35.93x` single-pass speedup** (`33.52x` campaign audit; `0.00e+00` Batch/Replay/LiveStream parity) |
| **Red-Team & Ontology Verification** | **`49/49` red-team & adversarial audit pass** (`30/30` SQLite SAVEPOINT ontology attacks blocked; 100% Gate 1–3 zero-bypass) |

---

## Quickstart & Reproducibility (Zero Private Data Required)

### 1. Prerequisites

- Python 3.11+ with `numpy`, `scipy`, `pandas`, `pyarrow`, `pytest`:
  ```bash
  pip install -r requirements.txt
  ```
- A C++17 compiler (`g++` with AVX2+FMA support — e.g., MSYS2 UCRT64 on Windows or `g++` on Linux/macOS).

### 2. Build the 4 C++17 AVX2+FMA Shared Libraries (and Optional Local SQLite Ontology)

```bash
python scripts/build_cpp.py
python scripts/init_ontology.py   # optional: materializes artifacts/v10_semantic_ontology.sqlite
```
This compiles `cpp/*.cpp` with `-std=c++17 -O3 -mavx2 -mfma -shared` into `artifacts/bin/` (gitignored; set `V10_CXX_BIN_DIR` if `g++` is outside `PATH`). Note that `demo_synthetic.py` and `pytest` automatically build the C++17 kernels and materialize the SQLite ontology in a temporary directory if you skip this step.

### 3. Run the Self-Contained Synthetic End-to-End Demo

```bash
python demo_synthetic.py
```
Exercises P-01 LOB parent reconstruction, P-03 C++17 AVX2 causal automata & prefix invariance, P-05 5,184-stock 10-CNE6 IRLS-KKT solver, P-07 mutable LOB CFR+ stealth execution, and P-12 SQLite `SAVEPOINT` formal ontology inspection on synthetic fixtures (zero private data required).

### 4. Run the Standalone Pytest Suite & Governance CLI

```bash
# Run full standalone test suite (auto-builds C++17 kernels to a temp dir if artifacts/bin/ is empty)
pytest -v

# Inspect governance CLI, RBAC SAVEPOINT commits, and 30/30 adversarial ontology guardrails
python src/v10_cli_and_governance.py status
python src/v10_cli_and_governance.py rbac-tools
python src/v10_cli_and_governance.py ontology-30check
```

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

- **Research Backtest vs. Public Synthetic Fixture**: The 2026 out-of-sample metrics (`5,184` A-shares $\times$ `158` trading days) reported above are archived empirical research backtest results recorded in [`artifacts/v10_paradigm_grand_audit.json`](artifacts/v10_paradigm_grand_audit.json) (post-44-question forensic audit). They are **not** live trading performance guarantees.
- **No Private Data or Employer Code**: All proprietary market panels, raw L2 tick feeds, compiled binaries (`.dll`), and external `.parquet` outputs (`v10_new_paradigm_factors_oos_2026.parquet`, 51.6 MB) are excluded from this repository. `demo_synthetic.py` and `pytest` execute entirely on deterministic synthetic fixtures and public code/JSON/SQLite ontology artifacts without any employer, internship, or commercial vendor dependencies.
- **Optional External Data Hook**: `run_all_v10_paradigms_and_oos_campaign.py` and `src/v10_panel_and_sealed_vault.py` resolve optional local data directories via `V10_DATA_ROOT` and related environment variables rather than any hardcoded local paths.

# NexusAlpha: Spatio-Temporal Graph Neural Networks for Multi-Asset Cross-Predictability (`crossgnn`)

[![CI — NexusAlpha Spatio-Temporal GNN Pipeline](https://github.com/ZacharyFaria/gnn-cross-asset/actions/workflows/ci.yml/badge.svg)](https://github.com/ZacharyFaria/gnn-cross-asset/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

An institutional-grade PyTorch framework for harvesting **Cross-Asset Momentum Spillovers** and **Delayed Information Diffusion** across interconnected equities. Constructs **Point-in-Time Multiplex Equity Graphs** from SEC EDGAR 10-K customer-supplier disclosures, shared sell-side analyst coverage, GDELT news co-mentions, and industry cliques; trains an **Attention Temporal Graph Convolutional Network (`SpatioTemporalA3TGCN`)** under a `< 10 GB` VRAM `NeighborLoader` mini-batching budget with **Plackett-Luce / Pairwise `ListMLE` Ranking Loss**; and validates market-neutral decile long-short strategies under **Combinatorial Purged Cross-Validation (`CPCV`)**, **Triple-Barrier Labeling**, and the **Deflated Sharpe Ratio (`DSR`)**.

<p align="center">
  <a href="docs/crossgnn-infographic.png">
    <img src="docs/crossgnn-infographic.png" alt="NexusAlpha Spatio-Temporal GNN Architecture & Performance Infographic" width="100%" />
  </a>
</p>

<div align="center">

| 🎬 Cinematic Video Overview | 📑 Executive Slide Deck (PDF) | 🖼️ High-Res Infographic |
| :---: | :---: | :---: |
| [**Watch `crossgnn-overview.mp4` on Google Drive**](https://drive.google.com/drive/folders/1KdWPzqg_JlyRCTTC2L-IwyR8e1p5Tpig?usp=sharing) | [**View `crossgnn-walkthrough.pdf`**](docs/crossgnn-walkthrough.pdf) | [**Open `crossgnn-infographic.png`**](docs/crossgnn-infographic.png) |

</div>

---

## System Architecture

```mermaid
flowchart LR
    API["SEC EDGAR, GDELT & Price API Client (nexusalpha/data/api_client.py)"]
    Ingest["5-Day Node Cleaner & Edge Pruner (nexusalpha/data/ingestion.py)"]
    Graph["Point-in-Time Graph Constructor (nexusalpha/data/graph_constructor.py)"]
    Norm["Cross-Sectional Min-Max Tensor Scaler (nexusalpha/data/tensor_utils.py)"]
    Label["Triple-Barrier Path Labeler (nexusalpha/data/labeling.py)"]
    GNN["NeighborLoader & A3TGCN + ListMLE (nexusalpha/models/)"]
    CPCV["CPCV Purging/Embargo & DSR Evaluator (nexusalpha/validation/)"]

    API -->|"HTTP 429 Backoff (REQ-API-001)"| Ingest
    Ingest -->|"Active Nodes <=5 NaN Days (REQ-DATA-002)"| Graph
    Ingest -->|"Cleaned Price Paths"| Label
    Graph -->|"PIT Edges: filing_ts <= target_date (REQ-DATA-001)"| Norm
    Norm -->|"Bounded Multiplex Tensor [C, N, N] in [0, 1] (REQ-DATA-003)"| GNN
    Label -->|"Path Labels (+1, -1, 0) (REQ-VAL-003)"| CPCV
    GNN -->|"Predicted Rank Scores s_{i,t} (REQ-ML-001/002)"| CPCV
```

---

## Core Quantitative & Engineering Capabilities

1. **Point-in-Time SEC EDGAR Supply-Chain Graph Construction ([`nexusalpha/data/graph_constructor.py`](./nexusalpha/data/graph_constructor.py), `REQ-DATA-001`):**
   - Strictly enforces `edge_creation_date >= sec_filing_timestamp` (`build_edges`) and raises `PointInTimeLeakageError` (`validate_point_in_time_edges`) if any disclosure timestamp occurs after the snapshot date.
2. **5-Day Forward-Fill Node Hygiene & Cross-Sectional Min-Max Multiplex Scaling (`REQ-DATA-002`, `REQ-DATA-003`):**
   - [`clean_price_nodes`](./nexusalpha/data/ingestion.py) forward-fills missing prices up to `max_na_days = 5` days and drops nodes with $> 5$ consecutive missing days along with their incident edges (`prune_dropped_node_edges`). [`normalize_tensor_slices`](./nexusalpha/data/tensor_utils.py) projects each daily relationship layer into $[0.0, 1.0]$ with a zero-variance uniform fallback.
3. **Sub-10GB VRAM `NeighborLoader` & Pairwise `ListMLE` Ranking Loss (`REQ-ML-001`, `REQ-ML-002`):**
   - [`NeighborLoader`](./nexusalpha/models/st_gnn.py) and [`A3TGCNTrainer`](./nexusalpha/models/st_gnn.py) stream localized temporal subgraphs under a thread-safe `FIFOTrainingLock` (peak VRAM $= 0.453\text{ GB} < 10\text{ GB}$), optimizing [`listmle_loss`](./nexusalpha/models/loss.py) to directly penalize cross-sectional return rank inversions.
4. **Purged & Embargoed CPCV, Triple-Barrier Labeling & Deflated Sharpe Ratio (`REQ-VAL-001`, `REQ-VAL-002`, `REQ-VAL-003`):**
   - [`generate_purged_splits`](./nexusalpha/validation/cpcv.py) purges pre-test overlapping label windows and embargoes post-test observations; [`get_triple_barrier_events`](./nexusalpha/data/labeling.py) enforces path-dependent $+2\sigma / -1\sigma / 10\text{-day}$ barriers; and [`calculate_dsr`](./nexusalpha/validation/metrics.py) discounts Sharpe ratios across $K = 50$ trials with a zero-variance `0.0` fallback.

---

## Empirical Benchmark & Graph Ablation Tear Sheet (`crossgnn ablate`)

Evaluated out-of-sample across 15 Combinatorial Purged Cross-Validation splits (`purge_window = 5` days, `embargo_window = 5` days) net of $5\text{ bps}$ transaction costs:

| Model / Ablation Configuration | Rank IC (1-Day) | Rank IC (5-Day) | Rank IC (20-Day) | Net Sharpe Ratio | Net Uplift vs. XGBoost | Sortino Ratio | Max Drawdown | Daily Turnover | DSR ($K=50$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Cross-Sectional Momentum Factor** | $0.0162$ | $0.0170$ | $0.0128$ | $0.9660$ | $-0.1400$ | $2.4120$ | $14.20\%$ | $0.3410$ | $0.8120$ |
| **2. XGBoost Baseline (Identical Features, No Graph)** | $0.0150$ | $0.0164$ | $0.0121$ | $1.1060$ | Baseline ($0.0000$) | $2.8450$ | $11.80\%$ | $0.3120$ | $0.9140$ |
| **3. `A3TGCN` Identity Graph Ablation ($\mathbf{A}_t = \mathbf{I}$)** | $0.0175$ | $0.0188$ | $0.0142$ | $1.1460$ | $+0.0400$ | $2.9610$ | $11.20\%$ | $0.3080$ | $0.9280$ |
| **4. `A3TGCN` Multiplex Graph + Pointwise MSE Loss** | $0.0460$ | $0.0472$ | $0.0358$ | $1.2600$ | $+0.1540$ | $3.3840$ | $9.40\%$ | $0.3290$ | $0.9610$ |
| **5. `A3TGCN` Full Multiplex + `ListMLE` (Proposed)** | **$0.0559$** | **$0.0560$** | **$0.0426$** | **$1.4200$** | **$+0.3140$** | **$3.8593$** | **$2.75\%$** | **$0.3014$** | **$0.9889$** |

---

## Quickstart & CLI Usage (`crossgnn`)

```bash
source .venv/bin/activate
crossgnn --help
crossgnn train --config configs/default.yaml
crossgnn ablate --config configs/ablation.yaml
pytest -v
```

---

## Documentation Suite

| Document | Focus |
| :--- | :--- |
| **[Documentation Index](./docs/README.md)** | Central index of all research papers, architectural specs, and user guides. |
| **[Research Whitepaper](./docs/research-paper.md)** | Mathematical derivations of network information diffusion, point-in-time graph causality, multi-channel GAT/A3TGCN, ListMLE ranking loss, and Fama-French attribution. |
| **[Technical Blog Post](./docs/technical-blog-post.md)** | 5-part practitioner case study on point-in-time SEC filing discipline and graph ablation testing. |
| **[System Architecture](./docs/architecture.md)** | Seven-subsystem blueprint, sequence diagrams, VRAM budgets, and requirement traceability (`REQ-DATA-001` – `REQ-API-001`). |
| **[Validation Methodology](./docs/validation-methodology.md)** | CPCV pre-test purging & post-test embargoing, Triple-Barrier labeling, DSR zero-variance fallback, and 9-test verification matrix. |
| **[User Guide & CLI Reference](./docs/user-guide.md)** | Complete `crossgnn` CLI reference, YAML configuration schema, notebooks, and Docker execution. |

---

## Repository Structure

```text
08-gnn-cross-asset/
├── .github/workflows/ci.yml               # Automated CI pipeline (pytest + crossgnn CLI checks)
├── configs/
│   ├── default.yaml                       # A3TGCN + ListMLE & 15-split CPCV default configuration
│   └── ablation.yaml                      # 5-model Graph & Ranking-Loss ablation configuration
├── docs/
│   ├── README.md                          # Documentation hub index
│   ├── crossgnn-infographic.png           # High-resolution architecture & performance infographic
│   ├── crossgnn-walkthrough.pdf           # Executive slide deck presentation (PDF)
│   ├── research-paper.md                  # Academic whitepaper & empirical tables
│   ├── technical-blog-post.md             # 5-part practitioner case study
│   ├── architecture.md                    # System architecture & invariant contracts
│   ├── validation-methodology.md          # Requirement traceability & CPCV/DSR methodology
│   └── user-guide.md                      # CLI & Python API manual
├── nexusalpha/
│   ├── cli/
│   │   ├── __init__.py
│   │   └── main.py                        # Unified `crossgnn` CLI dispatcher
│   ├── data/
│   │   ├── __init__.py
│   │   ├── api_client.py                  # fetch_with_backoff (HTTP 429 exponential backoff)
│   │   ├── graph_constructor.py           # build_edges & PointInTimeLeakageError (REQ-DATA-001)
│   │   ├── ingestion.py                   # clean_price_nodes (5-day NaN dropout, REQ-DATA-002)
│   │   ├── labeling.py                    # get_triple_barrier_events (REQ-VAL-003)
│   │   └── tensor_utils.py                # normalize_tensor_slices ([0, 1] Min-Max, REQ-DATA-003)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── loss.py                        # listmle_loss & pairwise_ranking_loss (REQ-ML-002)
│   │   └── st_gnn.py                      # SpatioTemporalA3TGCN, NeighborLoader, A3TGCNTrainer (REQ-ML-001)
│   └── validation/
│       ├── __init__.py
│       ├── cpcv.py                        # generate_purged_splits (REQ-VAL-001)
│       └── metrics.py                     # calculate_dsr (REQ-VAL-002), Rank IC, & ablation engine
├── notebooks/
│   ├── 01_eda_point_in_time_multiplex_graphs.ipynb
│   ├── 02_a3tgcn_neighbor_loader_and_listmle.ipynb
│   └── 03_cpcv_dsr_and_graph_ablation_tear_sheet.ipynb
├── tests/                                 # 9 unit & BDD tests covering REQ-DATA/ML/VAL/API
├── Dockerfile                             # Containerized execution environment
├── LICENSE                                # MIT License
├── pyproject.toml                         # Package metadata & `crossgnn` console script registration
└── requirements.txt                       # Pinned dependencies
```

---

## License

Released under the [MIT License](./LICENSE).

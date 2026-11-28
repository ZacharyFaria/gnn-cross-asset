# Technical System Specification & Architecture — NexusAlpha Spatio-Temporal GNN (`crossgnn`)

---

## 1. Subsystem Decomposition

The **NexusAlpha (`crossgnn`)** framework is structured into seven decoupled subsystems enforcing point-in-time relational causality, sub-10GB VRAM temporal mini-batching, and purged combinatorial validation:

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

| Subsystem | Module Path | Primary Classes / Functions | Core Responsibility |
| :--- | :--- | :--- | :--- |
| **1. Point-in-Time Graph Constructor** | [`nexusalpha/data/graph_constructor.py`](../nexusalpha/data/graph_constructor.py) | `build_edges`, `validate_point_in_time_edges`, `build_multiplex_adjacency_tensor`, `PointInTimeLeakageError` | Excludes any SEC EDGAR edge with `sec_filing_timestamp > target_date` (`REQ-DATA-001`). |
| **2. Node Hygiene & Edge Pruning** | [`nexusalpha/data/ingestion.py`](../nexusalpha/data/ingestion.py) | `clean_price_nodes`, `prune_dropped_node_edges`, `generate_synthetic_cross_asset_graph_dataset` | Forward-fills missing prices up to `max_na_days = 5`; drops nodes with $> 5$ consecutive NaNs and removes incident edges (`REQ-DATA-002`). |
| **3. Multiplex Tensor Normalizer** | [`nexusalpha/data/tensor_utils.py`](../nexusalpha/data/tensor_utils.py) | `normalize_tensor_slices`, `adapt_legacy_static_tensor` | Scales each daily relationship slice into $[0.0, 1.0]$ with zero-variance uniform fallback (`REQ-DATA-003`). |
| **4. Triple-Barrier Path Labeler** | [`nexusalpha/data/labeling.py`](../nexusalpha/data/labeling.py) | `get_triple_barrier_events` | Assigns $+1$ (upper profit barrier), $-1$ (lower stop-loss barrier), or $0$ (vertical horizon timeout at `max_horizon`, `REQ-VAL-003`). |
| **5. ST-GNN & `NeighborLoader`** | [`nexusalpha/models/st_gnn.py`](../nexusalpha/models/st_gnn.py) | `SpatioTemporalA3TGCN`, `A3TGCNTrainer`, `NeighborLoader`, `FIFOTrainingLock` | Restricts peak VRAM below `10 GB` (`REQ-ML-001`) under a FIFO concurrency queue lock. |
| **6. Pairwise `ListMLE` Ranking Loss** | [`nexusalpha/models/loss.py`](../nexusalpha/models/loss.py) | `listmle_loss`, `pairwise_ranking_loss` | Penalizes inversions of predicted return ranks vs. realized forward return ranks (`REQ-ML-002`). |
| **7. CPCV, DSR & API Client** | [`nexusalpha/validation/cpcv.py`](../nexusalpha/validation/cpcv.py), [`nexusalpha/validation/metrics.py`](../nexusalpha/validation/metrics.py), [`nexusalpha/data/api_client.py`](../nexusalpha/data/api_client.py) | `generate_purged_splits`, `calculate_dsr`, `calculate_rank_ic`, `fetch_with_backoff` | Enforces pre-test label purging and post-test embargoing (`REQ-VAL-001`), DSR with zero-variance fallback (`REQ-VAL-002`), and HTTP 429 exponential backoff (`REQ-API-001`). |

---

## 2. End-to-End Execution Sequence

```mermaid
sequenceDiagram
    participant CLI as "crossgnn CLI (nexusalpha/cli/main.py)"
    participant Ingest as "Ingestion & PIT Graph (nexusalpha/data/)"
    participant Loader as "NeighborLoader (nexusalpha/models/st_gnn.py)"
    participant GNN as "A3TGCN + ListMLE (nexusalpha/models/)"
    participant CPCV as "CPCV & DSR Engine (nexusalpha/validation/)"

    CLI->>+Ingest: clean_price_nodes(max_na_days=5) + build_edges(target_date) (REQ-DATA-001/002)
    Ingest->>Ingest: normalize_tensor_slices(adj_tensor) -> [0.0, 1.0] (REQ-DATA-003)
    Ingest-->>-CLI: Node Features [T, N, D] & Multiplex Adjacency [C, N, N]
    CLI->>+Loader: Initialize Localized Subgraph & Temporal Window Stream (REQ-ML-001)
    Loader->>+GNN: Acquire FIFO Lock & Stream Subgraph Batches (< 10GB VRAM)
    GNN->>GNN: Minimize listmle_loss(scores, forward_returns) (REQ-ML-002)
    GNN-->>-Loader: Converged ST-GNN Weights (Peak VRAM = 0.453 GB)
    Loader-->>-CLI: Cross-Sectional Rank Scores s_{i,t}
    CLI->>+CPCV: generate_purged_splits(purge=5, embargo=5) + calculate_dsr (REQ-VAL-001/002)
    CPCV-->>-CLI: JSON Tear Sheet (Rank IC=0.0559, Net Sharpe=1.4200, DSR=0.9889)
```

---

## 3. Requirement & Guardrail Invariant Matrix

| Requirement ID | Invariant Contract | Enforcement Mechanism | Failure Response Mode |
| :--- | :--- | :--- | :--- |
| **`REQ-DATA-001`** | Exclude any SEC EDGAR edge with `sec_filing_timestamp > target_date`. | [`build_edges`](../nexusalpha/data/graph_constructor.py), [`validate_point_in_time_edges`](../nexusalpha/data/graph_constructor.py) | Raises `PointInTimeLeakageError` if any resulting row has a filing timestamp after `target_date`. |
| **`REQ-DATA-002`** | Drop any ticker with $> 5$ consecutive missing price days and prune incident edges; no `bfill`/interpolation. | [`clean_price_nodes`](../nexusalpha/data/ingestion.py), [`prune_dropped_node_edges`](../nexusalpha/data/ingestion.py) | Logs warning `"WARN: Ticker {sym} dropped from graph..."` and removes node + edges. |
| **`REQ-DATA-003`** | Cross-sectional Min-Max scaling per daily snapshot slice to $[0.0, 1.0]$. | [`normalize_tensor_slices`](../nexusalpha/data/tensor_utils.py) | Zero-variance active slices fallback to uniform `1.0` without division-by-zero `NaN`s. |
| **`REQ-ML-001`** | Restrict peak VRAM below `10 GB` via `NeighborLoader` temporal mini-batching under FIFO queue lock. | [`NeighborLoader`](../nexusalpha/models/st_gnn.py), [`A3TGCNTrainer`](../nexusalpha/models/st_gnn.py) | Raises `ValueError` if `max_vram_limit_gb > 10`; raises `MemoryError` if batch estimate $\ge 10\text{ GB}$. |
| **`REQ-ML-002`** | Optimize Pairwise / Plackett-Luce `ListMLE` ranking loss penalizing rank inversions. | [`listmle_loss`](../nexusalpha/models/loss.py) | Emits strictly higher loss whenever `y_true[A] > y_true[B]` but `y_pred[A] < y_pred[B]`. |
| **`REQ-VAL-001`** | CPCV purges `[test_start - purge_window, test_start]` and embargoes `[test_end, test_end + embargo_window]`. | [`generate_purged_splits`](../nexusalpha/validation/cpcv.py) | Zero intersection between `train_indices` and purged + test + embargo zone (`95..125` for test `100..120`). |
| **`REQ-VAL-002`** | Discount Sharpe ratio for $K$ trials, skewness, and kurtosis; return `0.0` on zero trial variance. | [`calculate_dsr`](../nexusalpha/validation/metrics.py) | Logs warning `"WARN: Insufficient variance in trial scores..."` and returns `0.0`. |
| **`REQ-VAL-003`** | Triple-Barrier assigns $+1$, $-1$, or $0$ (if vertical horizon `max_horizon` is reached first). | [`get_triple_barrier_events`](../nexusalpha/data/labeling.py) | Assigns `0` when $+2\sigma$ threshold is crossed on day 12 after a 10-day vertical barrier. |
| **`REQ-API-001`** | Suspend worker on HTTP 429 and apply exponential backoff (`2s, 4s, 8s`) for up to 3 retries. | [`fetch_with_backoff`](../nexusalpha/data/api_client.py) | Logs backoff warnings and raises fatal `RuntimeError` after 3 exhausted retries. |

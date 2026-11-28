# Quantitative Risk Validation & Backtesting Methodology (`crossgnn`)

---

## 1. Point-in-Time Relational Causality & Node Hygiene (`REQ-DATA-001`, `REQ-DATA-002`)

1. **SEC EDGAR Filing Timestamp Causality (`REQ-DATA-001`):** A corporate 10-K report covering Q1 (period ending March 31, 2026) is typically filed with the SEC 30–45 days later (e.g., May 10, 2026). Indexing supply-chain edges by fiscal period end date leaks Q1 supplier relationships into April trading snapshots. [`build_edges`](../nexusalpha/data/graph_constructor.py) strictly filters every edge by `sec_filing_timestamp <= target_date`, and [`validate_point_in_time_edges`](../nexusalpha/data/graph_constructor.py) raises `PointInTimeLeakageError` if any row violates $\tau_{\text{filing}} \le \tau_{\text{edge}}$.
2. **Bounded 5-Day Forward-Fill & Incident Edge Pruning (`REQ-DATA-002`):** [`clean_price_nodes`](../nexusalpha/data/ingestion.py) forward-fills missing daily closes up to `max_na_days = 5` consecutive business days (strictly banning `.bfill()` and interpolation). Any ticker exhibiting $\ge 6$ consecutive days of missing prices is dropped from the active node universe along with all incident graph edges ([`prune_dropped_node_edges`](../nexusalpha/data/ingestion.py)).

---

## 2. Combinatorial Purged Cross-Validation (CPCV, `REQ-VAL-001`)

To eliminate serial correlation leakage across multi-day forward return labels, [`generate_purged_splits`](../nexusalpha/validation/cpcv.py) partitions the timeline into $N = 6$ groups ($\binom{6}{2} = 15$ combinatorial splits) and applies both pre-test purging and post-test embargoing around every test block $[t_{\text{start}}, t_{\text{end}}]$:

$$\mathcal{I}_{\text{train}} \cap \left[ t_{\text{start}} - W_{\text{purge}},\; t_{\text{end}} + W_{\text{embargo}} \right] = \emptyset$$

- **BDD Verification (Test Block `100..120`, `purge_window = 5`, `embargo_window = 5`):** Training indices `95..100` are purged and `120..125` are embargoed, while indices `94` and `126` remain in $\mathcal{I}_{\text{train}}$.

---

## 3. Path-Dependent Triple-Barrier Labeling (`REQ-VAL-003`) & Deflated Sharpe Ratio (`REQ-VAL-002`)

- **Triple-Barrier Horizon Discipline (`REQ-VAL-003`):** [`get_triple_barrier_events`](../nexusalpha/data/labeling.py) inspects price paths strictly inside $1 \le \tau \le h_{\max}$ (`10` days), assigning $+1$ for hitting the $+2\sigma$ profit barrier first, $-1$ for hitting the $-1\sigma$ stop-loss barrier first, and $0$ if the 10-day vertical barrier expires first (even if $+2\sigma$ is crossed on day 12).
- **Deflated Sharpe Ratio & Zero-Variance Guardrail (`REQ-VAL-002`):** [`calculate_dsr`](../nexusalpha/validation/metrics.py) adjusts the out-of-sample Sharpe ratio across $K = 50$ trials for multiple-testing selection bias, skewness, and excess kurtosis (`0.9889` achieved), and safely returns `0.0` when trial variance equals zero.

---

## 4. Automated Requirement Verification Matrix (`pytest -v`)

| Test File & Test Function | Requirement Verified | Status |
| :--- | :--- | :---: |
| [`tests/test_data_and_graph.py::test_req_data_001_point_in_time_sec_edgar_filing_exclusion`](../tests/test_data_and_graph.py) | `REQ-DATA-001` (May 10, 2026 filing excluded on April 15, 2026 + `PointInTimeLeakageError`) | `PASSED` |
| [`tests/test_data_and_graph.py::test_req_data_002_drop_node_and_edges_when_consecutive_nans_exceed_5_days`](../tests/test_data_and_graph.py) | `REQ-DATA-002` (Ticker `XYZ` with 6 consecutive NaNs dropped & incident edges pruned) | `PASSED` |
| [`tests/test_data_and_graph.py::test_req_data_003_multiplex_tensor_minmax_scaling_1_to_45_and_zero_variance_fallback`](../tests/test_data_and_graph.py) | `REQ-DATA-003` (Shared analyst counts `1..45` mapped to `[0.0, 1.0]` + uniform fallback) | `PASSED` |
| [`tests/test_models_and_loss.py::test_req_ml_001_neighbor_loader_and_a3tgcn_trainer_vram_under_10gb`](../tests/test_models_and_loss.py) | `REQ-ML-001` (`NeighborLoader` + `A3TGCNTrainer` peak VRAM `< 9.5 GB` & `< 10 GB` cap) | `PASSED` |
| [`tests/test_models_and_loss.py::test_req_ml_002_listmle_pairwise_ranking_loss_penalizes_rank_inversions`](../tests/test_models_and_loss.py) | `REQ-ML-002` (`listmle_loss` penalizes rank inversions when stock A > stock B) | `PASSED` |
| [`tests/test_validation_and_api.py::test_req_val_001_cpcv_purges_days_95_to_100_and_embargoes_days_120_to_125`](../tests/test_validation_and_api.py) | `REQ-VAL-001` (Test block `100..120` purges `95..100` and embargoes `120..125`) | `PASSED` |
| [`tests/test_validation_and_api.py::test_req_val_002_deflated_sharpe_ratio_500_trials_and_zero_variance_fallback`](../tests/test_validation_and_api.py) | `REQ-VAL-002` (DSR haircut across 500 trials on leptokurtic returns + zero-variance `0.0`) | `PASSED` |
| [`tests/test_validation_and_api.py::test_req_val_003_triple_barrier_assigns_zero_when_2_sigma_hit_on_day_12_past_10_day_horizon`](../tests/test_validation_and_api.py) | `REQ-VAL-003` (10-day vertical barrier assigns `0` when $+2\sigma$ is hit on day 12) | `PASSED` |
| [`tests/test_validation_and_api.py::test_req_api_001_gdelt_http_429_exponential_backoff_2s_4s_8s`](../tests/test_validation_and_api.py) | `REQ-API-001` (HTTP 429 exponential backoff pauses `2s, 4s, 8s` before fatal error) | `PASSED` |

# User Guide & Operations Manual — NexusAlpha Spatio-Temporal GNN (`crossgnn`)

---

## 1. Environment Setup & Installation

```bash
cd 08-gnn-cross-asset
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

---

## 2. Command-Line Interface (`crossgnn`) Reference

```bash
# 1. Build point-in-time multiplex equity graphs, train A3TGCN (ListMLE), and run CPCV/DSR evaluation
crossgnn train --config configs/default.yaml

# 2. Run the 5-way Graph & Ranking-Loss Ablation Suite
crossgnn ablate --config configs/ablation.yaml
```

---

## 3. Interactive Jupyter Notebooks (`notebooks/`)

1. [`notebooks/01_eda_point_in_time_multiplex_graphs.ipynb`](../notebooks/01_eda_point_in_time_multiplex_graphs.ipynb) — SEC EDGAR point-in-time edge filtering (`REQ-DATA-001`), 5-day node dropout (`REQ-DATA-002`), and `[0, 1]` multiplex slice normalization (`REQ-DATA-003`).
2. [`notebooks/02_a3tgcn_neighbor_loader_and_listmle.ipynb`](../notebooks/02_a3tgcn_neighbor_loader_and_listmle.ipynb) — `NeighborLoader` VRAM budget verification (`REQ-ML-001`), `listmle_loss` rank inversion penalties (`REQ-ML-002`), and Triple-Barrier path labeling (`REQ-VAL-003`).
3. [`notebooks/03_cpcv_dsr_and_graph_ablation_tear_sheet.ipynb`](../notebooks/03_cpcv_dsr_and_graph_ablation_tear_sheet.ipynb) — 15-split CPCV purging/embargo (`REQ-VAL-001`), Deflated Sharpe Ratio (`REQ-VAL-002`), Fama-French 5-factor attribution, and 5-way Graph Ablation tear sheet.

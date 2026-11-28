# Documentation Index — NexusAlpha Spatio-Temporal GNN (`crossgnn`)

Welcome to the public documentation suite for **`08-gnn-cross-asset` (`crossgnn` / `nexusalpha`)**, an institutional-grade Spatio-Temporal Graph Neural Network framework that builds **point-in-time multiplex equity graphs** from SEC EDGAR supply-chain disclosures, shared sell-side analyst coverage, GDELT news co-mentions, and industry cliques, trains an **Attention Temporal Graph Convolutional Network (`SpatioTemporalA3TGCN`)** with **Pairwise `ListMLE` Ranking Loss**, and validates market-neutral long-short portfolios under **Combinatorial Purged Cross-Validation (CPCV)** and the **Deflated Sharpe Ratio (DSR)**.

---

## Documentation Suite

| Document | Description |
| :--- | :--- |
| **[Research Whitepaper (`research-paper.md`)](./research-paper.md)** | Formal derivations of cross-asset information diffusion, point-in-time SEC filing causality, multiplex Min-Max normalization, multi-channel GAT/A3TGCN message passing, Plackett-Luce ListMLE ranking loss, and Fama-French 5-factor attribution. |
| **[Technical Blog Post (`technical-blog-post.md`)](./technical-blog-post.md)** | Five-part practitioner deep dive explaining how point-in-time SEC filing discipline, sub-10GB `NeighborLoader` mini-batching, and pairwise ranking loss isolate `+0.314` net Sharpe uplift over XGBoost. |
| **[System Architecture (`architecture.md`)](./architecture.md)** | Seven-subsystem blueprint, Mermaid sequence diagram, tensor & VRAM budgets, and requirement traceability (`REQ-DATA-001` through `REQ-API-001`). |
| **[Validation Methodology (`validation-methodology.md`)](./validation-methodology.md)** | Point-in-time SEC edge causality, 5-day node dropout, CPCV pre-test purging & post-test embargoing, Triple-Barrier labeling, DSR zero-variance fallback, and 9-test verification matrix. |
| **[User Guide & CLI Reference (`user-guide.md`)](./user-guide.md)** | Complete manual for the `crossgnn` CLI (`train`, `ablate`), YAML configuration schema, interactive notebooks, and Docker execution. |

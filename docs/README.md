# Documentation Index — NexusAlpha Spatio-Temporal GNN (`crossgnn`)

Welcome to the public documentation suite for **`08-gnn-cross-asset` (`crossgnn` / `nexusalpha`)**, an institutional-grade Spatio-Temporal Graph Neural Network framework that builds **point-in-time multiplex equity graphs** from SEC EDGAR supply-chain disclosures, shared sell-side analyst coverage, GDELT news co-mentions, and industry cliques, trains an **Attention Temporal Graph Convolutional Network (`SpatioTemporalA3TGCN`)** with **Pairwise `ListMLE` Ranking Loss**, and validates market-neutral long-short portfolios under **Combinatorial Purged Cross-Validation (CPCV)** and the **Deflated Sharpe Ratio (DSR)**.

---

## Executive Multimedia & Visual Presentations

<p align="center">
  <a href="crossgnn-infographic.png">
    <img src="crossgnn-infographic.png" alt="NexusAlpha Spatio-Temporal GNN Infographic" width="100%" />
  </a>
</p>

| Asset | Format | Description |
| :--- | :---: | :--- |
| **[Architecture & Benchmarks Infographic](./crossgnn-infographic.png)** | `PNG` | Single-pane visual summary of the Point-in-Time Multiplex Graph constructor, Sub-10GB `NeighborLoader`, `A3TGCN` + `ListMLE` ranking loss, and 5-way Graph Ablation tear sheet. |
| **[Cinematic Project Overview (`crossgnn-overview.mp4`)](https://drive.google.com/drive/folders/1KdWPzqg_JlyRCTTC2L-IwyR8e1p5Tpig?usp=sharing)** | `MP4 (Google Drive)` | Narrated end-to-end video walkthrough of cross-asset momentum spillovers, SEC filing timestamp causality, and purged CPCV/DSR validation. |
| **[Executive Slide Presentation (`crossgnn-walkthrough.pdf`)](./crossgnn-walkthrough.pdf)** | `PDF` | Complete slide deck detailing mathematical derivations, multiplex tensor normalization, Triple-Barrier path labeling, and Fama-French 5-factor attribution. |

---

## Documentation Suite

| Document | Description |
| :--- | :--- |
| **[Research Whitepaper (`research-paper.md`)](./research-paper.md)** | Formal derivations of cross-asset information diffusion, point-in-time SEC filing causality, multiplex Min-Max normalization, multi-channel GAT/A3TGCN message passing, Plackett-Luce ListMLE ranking loss, and Fama-French 5-factor attribution. |
| **[Technical Blog Post (`technical-blog-post.md`)](./technical-blog-post.md)** | Five-part practitioner deep dive explaining how point-in-time SEC filing discipline, sub-10GB `NeighborLoader` mini-batching, and pairwise ranking loss isolate `+0.314` net Sharpe uplift over XGBoost. |
| **[System Architecture (`architecture.md`)](./architecture.md)** | Seven-subsystem blueprint, Mermaid sequence diagram, tensor & VRAM budgets, and requirement traceability (`REQ-DATA-001` through `REQ-API-001`). |
| **[Validation Methodology (`validation-methodology.md`)](./validation-methodology.md)** | Point-in-time SEC edge causality, 5-day node dropout, CPCV pre-test purging & post-test embargoing, Triple-Barrier labeling, DSR zero-variance fallback, and 9-test verification matrix. |
| **[User Guide & CLI Reference (`user-guide.md`)](./user-guide.md)** | Complete manual for the `crossgnn` CLI (`train`, `ablate`), YAML configuration schema, interactive notebooks, and Docker execution. |

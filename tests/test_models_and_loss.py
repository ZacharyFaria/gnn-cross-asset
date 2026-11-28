"""Unit and BDD tests for `nexusalpha/models/` covering:
- REQ-ML-001: NeighborLoader temporal mini-batching restricts peak VRAM strictly under 10GB.
- REQ-ML-002: ListMLE pairwise ranking loss penalizes predicted rank inversions against true forward ranks.
"""

from __future__ import annotations

import torch
import pytest

from nexusalpha.models.loss import listmle_loss
from nexusalpha.models.st_gnn import A3TGCNTrainer, NeighborLoader


def test_req_ml_001_neighbor_loader_and_a3tgcn_trainer_vram_under_10gb() -> None:
    """BDD (REQ-ML-001): Given a daily adjacency tensor and node feature stream,
    When the A3TGCN training pipeline is initialized and executes the first epoch,
    Then the peak VRAM allocation remains continuously below 10GB.
    """
    node_features = torch.randn(60, 120, 6)
    multiplex_adj = torch.rand(4, 120, 120)
    target_returns = torch.randn(60, 120) * 0.015

    loader = NeighborLoader(
        node_features=node_features,
        multiplex_adj=multiplex_adj,
        target_returns=target_returns,
        batch_size=20,
        subgraph_num_nodes=64,
    )
    trainer = A3TGCNTrainer(loader=loader, max_vram_limit_gb=10, hidden_dim=16)
    loss_ep1 = trainer.train_epoch()

    assert torch.isfinite(torch.tensor(loss_ep1))
    assert 0.0 < trainer.peak_vram_gb < 9.5  # Strictly under 10GB limit & 9.5GB SLO

    with pytest.raises(ValueError, match="must not exceed 10GB"):
        A3TGCNTrainer(loader=loader, max_vram_limit_gb=12)


def test_req_ml_002_listmle_pairwise_ranking_loss_penalizes_rank_inversions() -> None:
    """BDD (REQ-ML-002): Given an array of actual cross-sectional returns where stock A > stock B,
    When the model outputs a scalar score where score A < score B, Then the ListMLE loss
    function records a strictly higher pairwise inversion penalty than aligned scores.
    """
    # Ground truth: Stock A (+5%) > Stock B (+1%) > Stock C (-3%)
    y_true = torch.tensor([[0.05, 0.01, -0.03]], dtype=torch.float32)

    # Aligned scores: Score A (2.0) > Score B (0.5) > Score C (-1.5)
    scores_aligned = torch.tensor([[2.0, 0.5, -1.5]], dtype=torch.float32)
    # Inverted scores: Score A (-1.5) < Score B (2.0)
    scores_inverted = torch.tensor([[-1.5, 2.0, -0.5]], dtype=torch.float32)

    loss_aligned = listmle_loss(scores_aligned, y_true)
    loss_inverted = listmle_loss(scores_inverted, y_true)

    assert float(loss_inverted.item()) > float(loss_aligned.item())

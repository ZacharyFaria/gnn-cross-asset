"""Pairwise & Plackett-Luce ListMLE Ranking Loss functions (REQ-ML-002).

Aligns model optimization directly with market-neutral cross-sectional decile portfolio
construction by penalizing inversions of predicted return ranks against actual forward
return ranks.
"""

from __future__ import annotations

import torch


def pairwise_ranking_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Compute RankNet pairwise logistic ranking loss across all ordered pairs (R_i > R_j):

        L_rank = - mean_{(i, j): y_true[i] > y_true[j]} log( sigmoid(y_pred[i] - y_pred[j]) )
    """
    pred = y_pred.reshape(-1, y_pred.shape[-1]) if y_pred.ndim > 1 else y_pred.unsqueeze(0)
    true = y_true.reshape(-1, y_true.shape[-1]) if y_true.ndim > 1 else y_true.unsqueeze(0)

    # Pairwise differences: [B, N, N]
    true_diff = true.unsqueeze(-1) - true.unsqueeze(-2)
    pred_diff = pred.unsqueeze(-1) - pred.unsqueeze(-2)

    valid_pairs = (true_diff > eps).float()
    num_pairs = torch.clamp(valid_pairs.sum(), min=1.0)
    pair_loss = torch.nn.functional.softplus(-pred_diff) * valid_pairs
    return pair_loss.sum() / num_pairs


def listmle_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Compute ListMLE + Pairwise Inversion Ranking Loss (REQ-ML-002).

    Sorts predicted scores `y_pred` by the ground-truth permutation `pi` that orders
    `y_true` in descending order, evaluates the Plackett-Luce negative log-likelihood:
        L_ListMLE(s, y) = - sum_{k=1}^N [ s_{pi(k)} - ln( sum_{m=k}^N exp(s_{pi(m)}) ) ]
    and combines it with pairwise rank inversion penalty so any inversion (`y_true[A] > y_true[B]`
    with `y_pred[A] < y_pred[B]`) strictly increases the loss.
    """
    pred = y_pred.reshape(-1, y_pred.shape[-1]) if y_pred.ndim > 1 else y_pred.unsqueeze(0)
    true = y_true.reshape(-1, y_true.shape[-1]) if y_true.ndim > 1 else y_true.unsqueeze(0)

    # Sort predictions according to descending ground-truth order
    sorted_indices = torch.argsort(true, dim=-1, descending=True)
    pred_sorted = torch.gather(pred, dim=-1, index=sorted_indices)

    # Stabilize exponentials
    max_val, _ = torch.max(pred_sorted, dim=-1, keepdim=True)
    pred_shifted = pred_sorted - max_val
    exp_vals = torch.exp(pred_shifted)

    # Reverse cumulative sum for Plackett-Luce denominator: sum_{m=k}^N exp(s_{pi(m)})
    rev_cumsum = torch.flip(torch.cumsum(torch.flip(exp_vals, dims=[-1]), dim=-1), dims=[-1])
    log_cumsum = torch.log(rev_cumsum + eps)

    plackett_luce = torch.mean(torch.sum(log_cumsum - pred_shifted, dim=-1)) / max(pred.shape[-1], 1)
    pairwise_pen = pairwise_ranking_loss(pred, true, eps=eps)
    return 0.5 * plackett_luce + 0.5 * pairwise_pen

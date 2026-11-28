"""Multiplex block-diagonal adjacency tensor Min-Max normalization (REQ-DATA-003)
and legacy static tensor backward-compatibility adapter.
"""

from __future__ import annotations

import torch


def normalize_tensor_slices(adj_tensor: torch.Tensor) -> torch.Tensor:
    """Apply cross-sectional Min-Max scaling per daily snapshot slice to bound all edge weights
    within the `[0.0, 1.0]` interval (REQ-DATA-003).

    Guardrail:
        - Output tensor strictly satisfies `0.0 <= w <= 1.0` with zero NaNs.
        - If a slice has positive non-zero edges whose variance is zero (`min == max > 0`),
          falls back to unweighted uniform `1.0` on those active edges (and `0.0` elsewhere)
          rather(than dividing by zero).
        - If a slice has diverse positive edge weights (e.g., integer analyst overlap counts
          ranging from 1 to 45), scales active edge weights so the minimum edge weight maps
          to `0.0` and the maximum edge weight maps to `1.0`.
    """
    tensor = torch.as_tensor(adj_tensor, dtype=torch.float32).clone()
    is_2d = tensor.ndim == 2
    if is_2d:
        tensor = tensor.unsqueeze(0)

    out = torch.zeros_like(tensor, dtype=torch.float32)

    for c in range(tensor.shape[0]):
        slice_c = tensor[c]
        flat = slice_c.reshape(-1)
        min_all = float(flat.min().item())
        max_all = float(flat.max().item())

        if max_all <= 0.0 and min_all >= 0.0:
            out[c] = torch.zeros_like(slice_c)
            continue

        # Check if slice consists entirely of positive edge weights (e.g., dense analyst slice 1..45)
        # or sparse edges with 0 background
        pos_mask = slice_c > 0.0
        if bool(pos_mask.all().item()) or min_all < 0.0:
            span = max_all - min_all
            if span <= 1e-12:
                out[c] = torch.ones_like(slice_c) if max_all > 0.0 else torch.zeros_like(slice_c)
            else:
                out[c] = (slice_c - min_all) / span
        else:
            pos_vals = slice_c[pos_mask]
            if pos_vals.numel() == 0:
                out[c] = torch.zeros_like(slice_c)
            else:
                p_min = float(pos_vals.min().item())
                p_max = float(pos_vals.max().item())
                span = p_max - p_min
                if span <= 1e-12:
                    # Constant active edges (e.g., binary supply-chain or sector cliques): uniform 1.0
                    out[c] = torch.where(pos_mask, torch.ones_like(slice_c), torch.zeros_like(slice_c))
                else:
                    scaled_pos = (slice_c - p_min) / span
                    out[c] = torch.where(pos_mask, scaled_pos, torch.zeros_like(slice_c))

    out = torch.clamp(out, min=0.0, max=1.0)
    return out.squeeze(0) if is_2d else out


def adapt_legacy_static_tensor(
    static_adj: torch.Tensor,
    num_channels: int = 4,
) -> torch.Tensor:
    """Convert a legacy 2D `[N, N]` static adjacency tensor into a normalized `[C, N, N]` multiplex tensor."""
    base = normalize_tensor_slices(torch.as_tensor(static_adj, dtype=torch.float32))
    if base.ndim == 2:
        return base.unsqueeze(0).repeat(num_channels, 1, 1)
    return base

"""Combinatorial Purged Cross-Validation (CPCV) with explicit pre-test label purging
and post-test embargoing (REQ-VAL-001).
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterator

import numpy as np
import pandas as pd


def generate_purged_splits(
    time_series: pd.Series | pd.DataFrame | np.ndarray,
    purge_window: int,
    embargo_window: int,
    test_bounds: tuple[int, int] | None = None,
    n_groups: int = 6,
    k_test: int = 2,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(train_indices, test_indices)` pairs with strict pre-test purging and
    post-test embargoing (REQ-VAL-001).

    Guardrail:
        For any test block `[test_start, test_end]`:
        - Training indices in `[test_start - purge_window, test_start]` whose forward label
          horizon overlaps with the test block are strictly purged.
        - Training indices in `[test_end, test_end + embargo_window]` immediately following
          the test block are strictly embargoed.
        - The intersection between `train_indices` and `[test_start - purge_window, test_end + embargo_window]`
          is strictly empty.
    """
    if purge_window < 0 or embargo_window < 0:
        raise ValueError("purge_window and embargo_window must be non-negative integers.")

    n_obs = len(time_series)
    all_idx = np.arange(n_obs, dtype=int)

    if test_bounds is not None:
        t_start, t_end = int(test_bounds[0]), int(test_bounds[1])
        test_idx = np.arange(t_start, min(t_end + 1, n_obs), dtype=int)

        forbidden_start = max(0, t_start - int(purge_window))
        forbidden_end = min(n_obs - 1, t_end + int(embargo_window))

        forbidden_mask = np.zeros(n_obs, dtype=bool)
        forbidden_mask[forbidden_start : forbidden_end + 1] = True
        train_idx = all_idx[~forbidden_mask]
        yield train_idx, test_idx
        return

    groups = np.array_split(all_idx, max(int(n_groups), 2))
    k = min(max(int(k_test), 1), len(groups) - 1)

    for combo in combinations(range(len(groups)), k):
        test_idx = np.concatenate([groups[g] for g in combo])
        forbidden_mask = np.zeros(n_obs, dtype=bool)
        forbidden_mask[test_idx] = True

        for g in combo:
            g_arr = groups[g]
            t_start, t_end = int(g_arr[0]), int(g_arr[-1])
            f_start = max(0, t_start - int(purge_window))
            f_end = min(n_obs - 1, t_end + int(embargo_window))
            forbidden_mask[f_start : f_end + 1] = True

        train_idx = all_idx[~forbidden_mask]
        yield train_idx, test_idx

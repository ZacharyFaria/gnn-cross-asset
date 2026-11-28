"""Path-dependent Triple-Barrier Method labeling (REQ-VAL-003, López de Prado 2018).

Assigns:
    +1 : Upper volatility-scaled profit-taking barrier hit first within `max_horizon`.
    -1 : Lower volatility-scaled stop-loss barrier hit first within `max_horizon`.
     0 : Vertical maximum holding period barrier (`max_horizon`) reached first without
         crossing either horizontal barrier inside `[1, max_horizon]`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def get_triple_barrier_events(
    price_series: pd.Series,
    volatility: pd.Series | float,
    max_horizon: int = 10,
    pt_sl: list[float] | tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Compute path-dependent Triple-Barrier events and labels for a price series (REQ-VAL-003).

    Guardrail:
        Strictly evaluates path crossings only over future steps `1 <= tau <= max_horizon`.
        If a horizontal barrier is crossed at `tau > max_horizon` (e.g., day 12 when
        `max_horizon = 10`), the vertical time barrier at `max_horizon` was reached first
        and the event MUST be assigned label `0`.

    Parameters
    ----------
    price_series : pd.Series
        Historical asset prices indexed by integer step or DatetimeIndex.
    volatility : pd.Series | float
        Point-in-time trailing realized return volatility sigma_t (in return units, or price
        standard deviation units if `volatility > 0.5` relative to price changes).
    max_horizon : int, default=10
        Maximum holding period vertical barrier (in days / steps).
    pt_sl : list[float] | None, default=[2.0, 1.0]
        Two-element list `[profit_taking_multiplier, stop_loss_multiplier]`.

    Returns
    -------
    events_df : pd.DataFrame
        DataFrame indexed like `price_series` containing columns:
        `['t1_horizon', 'upper_barrier', 'lower_barrier', 'hit_step', 'return_at_exit', 'label']`.
    """
    if max_horizon < 1:
        raise ValueError(f"max_horizon must be >= 1, got {max_horizon}.")
    if pt_sl is None:
        pt_sl = [2.0, 1.0]
    pt_mult, sl_mult = float(pt_sl[0]), float(pt_sl[1])

    prices = price_series.to_numpy(dtype=np.float64)
    n = len(prices)

    if isinstance(volatility, pd.Series):
        vol_arr = volatility.reindex(price_series.index).ffill().bfill().to_numpy(dtype=np.float64)
    else:
        vol_arr = np.full(n, float(volatility), dtype=np.float64)

    labels = np.zeros(n, dtype=int)
    hit_steps = np.zeros(n, dtype=int)
    exit_returns = np.zeros(n, dtype=np.float64)
    upper_barriers = np.zeros(n, dtype=np.float64)
    lower_barriers = np.zeros(n, dtype=np.float64)
    t1_horizons = np.zeros(n, dtype=int)

    for t in range(n):
        p0 = max(prices[t], 1e-12)
        sigma_t = max(float(vol_arr[t]), 1e-8)

        # Support both fractional return volatility (e.g. 0.02 = 2%) and absolute price sigma (e.g. 2.0 on P0=100)
        rel_sigma = sigma_t / p0 if sigma_t > 0.25 * p0 or sigma_t >= 0.5 else sigma_t

        up_thresh = pt_mult * rel_sigma if pt_mult > 0.0 else np.inf
        dn_thresh = -sl_mult * rel_sigma if sl_mult > 0.0 else -np.inf

        upper_barriers[t] = up_thresh
        lower_barriers[t] = dn_thresh

        # Strictly inspect ONLY up to vertical barrier max_horizon (REQ-VAL-003 guardrail)
        end_idx = min(n - 1, t + max_horizon)
        t1_horizons[t] = end_idx - t

        if end_idx <= t:
            labels[t] = 0
            hit_steps[t] = 0
            exit_returns[t] = 0.0
            continue

        window_prices = prices[t + 1 : end_idx + 1]
        rel_path = (window_prices - p0) / p0

        up_hits = np.where(rel_path >= up_thresh)[0]
        dn_hits = np.where(rel_path <= dn_thresh)[0]

        first_up = int(up_hits[0] + 1) if len(up_hits) > 0 else (max_horizon + 1)
        first_dn = int(dn_hits[0] + 1) if len(dn_hits) > 0 else (max_horizon + 1)

        if first_up <= max_horizon and first_up < first_dn:
            labels[t] = 1
            hit_steps[t] = first_up
            exit_returns[t] = float(rel_path[first_up - 1])
        elif first_dn <= max_horizon and first_dn < first_up:
            labels[t] = -1
            hit_steps[t] = first_dn
            exit_returns[t] = float(rel_path[first_dn - 1])
        else:
            # Vertical time barrier reached first
            labels[t] = 0
            hit_steps[t] = end_idx - t
            exit_returns[t] = float(rel_path[-1])

    return pd.DataFrame(
        {
            "t1_horizon": t1_horizons,
            "upper_barrier": upper_barriers,
            "lower_barrier": lower_barriers,
            "hit_step": hit_steps,
            "return_at_exit": exit_returns,
            "label": labels,
        },
        index=price_series.index,
    )

"""Historical price node cleaning (REQ-DATA-002), incident edge pruning, and synthetic
point-in-time cross-asset momentum spillover graph generator.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _max_consecutive_nans(series: pd.Series) -> int:
    """Return the maximum run length of consecutive NaN values in `series`."""
    is_na = series.isna().to_numpy(dtype=bool)
    if not np.any(is_na):
        return 0
    max_run = 0
    current = 0
    for flag in is_na:
        if flag:
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 0
    return max_run


def clean_price_nodes(
    price_matrix: pd.DataFrame,
    max_na_days: int = 5,
) -> tuple[pd.DataFrame, list[str]]:
    """Clean historical equity price matrix and drop nodes exceeding `max_na_days` consecutive NaNs (REQ-DATA-002).

    Guardrail:
        Strictly forward-fills up to `max_na_days = 5` consecutive trading days (`.ffill(limit=max_na_days)`).
        Never uses backward-fill (`.bfill()`) or interpolation. Any ticker exhibiting continuous
        NaN values exceeding `max_na_days` (e.g., 6 consecutive days of missing data) is dropped
        from the active universe and logged.

    Returns
    -------
    cleaned_prices : pd.DataFrame
        Forward-filled price DataFrame containing only active valid nodes.
    dropped_tickers : list[str]
        List of ticker symbols dropped due to exceeding `max_na_days` consecutive NaNs.
    """
    if max_na_days < 0:
        raise ValueError(f"max_na_days must be >= 0, got {max_na_days}.")

    dropped_tickers: list[str] = []
    kept_tickers: list[str] = []

    for col in price_matrix.columns:
        max_gap = _max_consecutive_nans(price_matrix[col])
        if max_gap > max_na_days:
            dropped_tickers.append(str(col))
            logger.warning(
                "WARN: Ticker %s dropped from graph due to excessive NaN values (%d consecutive days > %d).",
                col,
                max_gap,
                max_na_days,
            )
        else:
            kept_tickers.append(str(col))

    # Apply strict causal forward-fill up to max_na_days (NEVER bfill or interpolate)
    cleaned = price_matrix[kept_tickers].ffill(limit=max_na_days)

    # If any kept column still has a leading NaN that could not be forward-filled, drop those tickers
    still_na_cols = [c for c in cleaned.columns if cleaned[c].isna().any()]
    if still_na_cols:
        for c in still_na_cols:
            if c not in dropped_tickers:
                dropped_tickers.append(str(c))
        cleaned = cleaned.drop(columns=still_na_cols)

    return cleaned, dropped_tickers


def prune_dropped_node_edges(
    edges_df: pd.DataFrame,
    dropped_tickers: list[str],
) -> pd.DataFrame:
    """Remove all incident edges (source or target) associated with `dropped_tickers` (REQ-DATA-002)."""
    if edges_df.empty or not dropped_tickers:
        return edges_df.copy()
    dropped_set = set(dropped_tickers)
    mask = (~edges_df["source"].isin(dropped_set)) & (~edges_df["target"].isin(dropped_set))
    return edges_df[mask].reset_index(drop=True)


def generate_synthetic_cross_asset_graph_dataset(
    num_equities: int = 60,
    num_days: int = 756,
    seed: int = 42,
) -> dict[str, object]:
    """Generate a point-in-time multi-asset equity universe with lagged supply-chain,
    analyst-coverage, GDELT co-mention, and sector-clique momentum spillovers.

    Simulates Cohen & Frazzini (2008) / Ali & Hirshleifer (2020) delayed information diffusion:
        R_{i, t+1} = beta_i * F_{m, t+1} + alpha_own * X_{i, t} + alpha_spill * (A_t @ R_t)_i + eps_{i, t+1}
    so that a Spatio-Temporal GNN attending to the point-in-time multiplex adjacency tensor A_t
    captures orthogonal cross-asset spillover alpha that a non-graph baseline misses.
    """
    rng = np.random.default_rng(seed)
    tickers = [f"EQ{i:03d}" for i in range(num_equities)]
    dates = pd.bdate_range(start="2023-01-02", periods=num_days)

    # 1. Construct 4 relational channels: supply_chain, analyst_coverage, gdelt_news, sector_clique
    n_sectors = 6
    sectors = np.array([i % n_sectors for i in range(num_equities)], dtype=int)

    adj_supply = np.zeros((num_equities, num_equities), dtype=np.float64)
    adj_analyst = np.zeros((num_equities, num_equities), dtype=np.float64)
    adj_gdelt = np.zeros((num_equities, num_equities), dtype=np.float64)
    adj_sector = np.zeros((num_equities, num_equities), dtype=np.float64)

    filing_records: list[dict[str, object]] = []
    base_filing_date = dates[0] - pd.Timedelta(days=10)

    for i in range(num_equities):
        for j in range(num_equities):
            if i == j:
                continue
            if sectors[i] == sectors[j]:
                adj_sector[i, j] = 1.0
            # Directed upstream-to-downstream supply-chain links
            if (j == (i + 1) % num_equities) or (j == (i + 7) % num_equities):
                adj_supply[i, j] = 1.0
                filing_records.append(
                    {
                        "source": tickers[j],
                        "target": tickers[i],
                        "weight": 1.0,
                        "edge_type": "supply_chain",
                        "reporting_period_end": base_filing_date - pd.Timedelta(days=40),
                        "sec_filing_timestamp": base_filing_date,
                    }
                )
            # Shared analyst coverage integer counts in [1, 45]
            if abs(i - j) <= 3 or sectors[i] == sectors[j]:
                shared_count = int(rng.integers(3, 46))
                adj_analyst[i, j] = adj_analyst[j, i] = float(shared_count)

            # GDELT news co-mention similarity
            if (i + j) % 11 == 0:
                score = float(rng.uniform(0.15, 0.95))
                adj_gdelt[i, j] = adj_gdelt[j, i] = score

    def _row_norm(mat: np.ndarray) -> np.ndarray:
        row_sums = np.sum(mat, axis=1, keepdims=True)
        return np.where(row_sums > 1e-8, mat / np.maximum(row_sums, 1e-8), 0.0)

    w_supply = _row_norm(adj_supply)
    w_analyst = _row_norm(adj_analyst)
    w_gdelt = _row_norm(adj_gdelt)
    w_sector = _row_norm(adj_sector)

    # Composite true economic spillover propagation operator
    spill_op = 0.42 * w_supply + 0.28 * w_analyst + 0.18 * w_gdelt + 0.12 * w_sector

    # 2. Simulate daily returns with Fama-French 5-factor systematic component + lagged network spillover
    ff_factors = rng.normal(0.0, 0.008, size=(num_days, 5))
    factor_loadings = rng.normal(0.0, 0.35, size=(num_equities, 5))
    factor_loadings[:, 0] = rng.uniform(0.75, 1.25, size=num_equities)  # Market beta ~ 1.0

    returns = np.zeros((num_days, num_equities), dtype=np.float64)
    own_momentum_signal = np.zeros((num_days, num_equities), dtype=np.float64)
    network_spillover_signal = np.zeros((num_days, num_equities), dtype=np.float64)

    returns[0] = rng.normal(0.0, 0.014, size=num_equities)
    returns[1] = rng.normal(0.0, 0.014, size=num_equities)

    for t in range(2, num_days):
        trailing_2d = 0.65 * returns[t - 1] + 0.35 * returns[t - 2]
        own_sig = 0.08 * trailing_2d
        net_sig = 0.34 * (spill_op @ trailing_2d)

        own_momentum_signal[t - 1] = trailing_2d
        network_spillover_signal[t - 1] = spill_op @ trailing_2d

        sys_ret = factor_loadings @ ff_factors[t]
        idio_noise = rng.normal(0.0, 0.0155, size=num_equities)
        returns[t] = sys_ret + own_sig + net_sig + idio_noise

    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    prices_df = pd.DataFrame(prices, index=dates, columns=tickers)
    returns_df = pd.DataFrame(returns, index=dates, columns=tickers)
    ff_df = pd.DataFrame(
        ff_factors,
        index=dates,
        columns=["MKT_RF", "SMB", "HML", "RMW", "CMA"],
    )
    filings_df = pd.DataFrame(filing_records)

    raw_multiplex = np.stack([adj_supply, adj_analyst, adj_gdelt, adj_sector], axis=0)

    return {
        "tickers": tickers,
        "dates": dates,
        "prices_df": prices_df,
        "returns_df": returns_df,
        "ff_factors_df": ff_df,
        "filings_df": filings_df,
        "raw_multiplex_adj": raw_multiplex,
        "spill_operator": spill_op,
        "own_signal": own_momentum_signal,
        "network_signal": network_spillover_signal,
    }

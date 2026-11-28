"""Point-in-time SEC EDGAR supply-chain & multiplex graph construction (REQ-DATA-001).

Enforces the strict point-in-time invariant:
    edge_creation_date >= sec_filing_timestamp
so quarterly/annual supply-chain disclosures (e.g., Q1 period ending March 31 but filed on
May 10) never leak into graph snapshots generated prior to the SEC filing timestamp (e.g., April 15).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch

from nexusalpha.data.tensor_utils import normalize_tensor_slices

logger = logging.getLogger(__name__)


class PointInTimeLeakageError(Exception):
    """Raised when an edge dataset contains SEC filing timestamps after the target snapshot date."""


def validate_point_in_time_edges(
    edges_df: pd.DataFrame,
    target_date: pd.Timestamp | str,
) -> pd.DataFrame:
    """Verify every row in `edges_df` satisfies `sec_filing_timestamp <= target_date`.

    Raises `PointInTimeLeakageError` if any row violates point-in-time causality.
    """
    target_ts = pd.Timestamp(target_date)
    if "sec_filing_timestamp" not in edges_df.columns:
        return edges_df

    filing_ts = pd.to_datetime(edges_df["sec_filing_timestamp"])
    leaked = edges_df[filing_ts > target_ts]
    if not leaked.empty:
        bad_ts = pd.to_datetime(leaked["sec_filing_timestamp"].iloc[0])
        raise PointInTimeLeakageError(
            f"Point-in-time leakage detected: filing timestamp {bad_ts.isoformat()} "
            f"exceeds snapshot target_date {target_ts.isoformat()}."
        )
    return edges_df


def build_edges(
    filing_df: pd.DataFrame,
    target_date: pd.Timestamp | str,
    strict_raise_on_future: bool = False,
) -> pd.DataFrame:
    """Filter SEC EDGAR supply-chain & relational disclosures strictly up to `target_date` (REQ-DATA-001).

    Parameters
    ----------
    filing_df : pd.DataFrame
        DataFrame with columns `['source', 'target', 'weight', 'sec_filing_timestamp']`
        (and optional `'reporting_period_end'`, `'edge_type'`).
    target_date : pd.Timestamp | str
        The snapshot `edge_creation_date`. Any row with `sec_filing_timestamp > target_date`
        is strictly excluded regardless of `reporting_period_end`.
    strict_raise_on_future : bool, default=False
        If True, raises `PointInTimeLeakageError` immediately if any future filings were
        passed without pre-filtering.

    Returns
    -------
    valid_edges : pd.DataFrame
        Point-in-time filtered DataFrame where every row satisfies
        `sec_filing_timestamp <= target_date` and sets `edge_creation_date = target_date`.
    """
    target_ts = pd.Timestamp(target_date)
    if filing_df.empty:
        logger.warning("Warning: No relational edges detected for subset. Proceeding with isolated nodes (Identity Matrix).")
        return filing_df.copy()

    df = filing_df.copy()
    df["sec_filing_timestamp"] = pd.to_datetime(df["sec_filing_timestamp"])

    if strict_raise_on_future:
        validate_point_in_time_edges(df, target_ts)

    # REQ-DATA-001: Exclude any edge where sec_filing_timestamp > target_date
    valid = df[df["sec_filing_timestamp"] <= target_ts].copy()
    valid["edge_creation_date"] = target_ts

    # Guardrail verification: confirm zero rows violate sec_filing_timestamp <= target_ts
    validate_point_in_time_edges(valid, target_ts)

    if valid.empty:
        logger.warning("Warning: No relational edges detected for subset. Proceeding with isolated nodes (Identity Matrix).")

    return valid.reset_index(drop=True)


def build_multiplex_adjacency_tensor(
    filing_df: pd.DataFrame,
    active_tickers: list[str],
    target_date: pd.Timestamp | str,
    edge_channels: list[str] | None = None,
) -> torch.Tensor:
    """Construct a point-in-time normalized multiplex adjacency tensor [C, N, N] for `target_date`.

    Slices `filing_df` via `build_edges(filing_df, target_date)`, excludes any node not in
    `active_tickers`, populates each relationship channel `c in 0..C-1`, and normalizes
    every channel into `[0.0, 1.0]` via `normalize_tensor_slices` (`REQ-DATA-003`).
    """
    if edge_channels is None:
        edge_channels = ["supply_chain", "analyst_coverage", "gdelt_news", "sector_clique"]

    n_nodes = len(active_tickers)
    n_channels = len(edge_channels)
    ticker_to_idx = {t: i for i, t in enumerate(active_tickers)}

    pit_edges = build_edges(filing_df, target_date=target_date)
    raw_adj = torch.zeros((n_channels, n_nodes, n_nodes), dtype=torch.float32)

    if not pit_edges.empty:
        has_type = "edge_type" in pit_edges.columns
        for _, row in pit_edges.iterrows():
            src = str(row["source"])
            dst = str(row["target"])
            if src not in ticker_to_idx or dst not in ticker_to_idx:
                continue
            i, j = ticker_to_idx[src], ticker_to_idx[dst]
            w = float(row.get("weight", 1.0))
            etype = str(row["edge_type"]) if has_type else edge_channels[0]
            c_idx = edge_channels.index(etype) if etype in edge_channels else 0
            raw_adj[c_idx, i, j] = w
            if etype != "supply_chain":
                raw_adj[c_idx, j, i] = w

    return normalize_tensor_slices(raw_adj)

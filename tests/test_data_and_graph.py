"""Unit and BDD tests for `nexusalpha/data/` covering:
- REQ-DATA-001: Point-in-time SEC EDGAR edge filtering (May 10, 2026 filing excluded on April 15, 2026).
- REQ-DATA-002: Node dropout & edge pruning when ticker XYZ has 6 consecutive NaN days (> 5-day limit).
- REQ-DATA-003: Cross-sectional Min-Max slice normalization (shared analyst coverage 1..45 -> [0.0, 1.0]).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from nexusalpha.data.graph_constructor import (
    PointInTimeLeakageError,
    build_edges,
    build_multiplex_adjacency_tensor,
    validate_point_in_time_edges,
)
from nexusalpha.data.ingestion import clean_price_nodes, prune_dropped_node_edges
from nexusalpha.data.tensor_utils import normalize_tensor_slices


def test_req_data_001_point_in_time_sec_edgar_filing_exclusion() -> None:
    """BDD (REQ-DATA-001): Given an SEC EDGAR dataset with a filing timestamp of May 10, 2026
    for a Q1 report ending March 31, 2026, When the graph snapshot is generated for the
    target date of April 15, 2026, Then the system strictly excludes the supply chain edge
    from the April 15 adjacency tensor.
    """
    filings_df = pd.DataFrame(
        [
            {
                "source": "AAPL",
                "target": "TSM",
                "weight": 1.0,
                "edge_type": "supply_chain",
                "reporting_period_end": pd.Timestamp("2026-03-31"),
                "sec_filing_timestamp": pd.Timestamp("2026-05-10"),
            },
            {
                "source": "MSFT",
                "target": "NVDA",
                "weight": 1.0,
                "edge_type": "supply_chain",
                "reporting_period_end": pd.Timestamp("2025-12-31"),
                "sec_filing_timestamp": pd.Timestamp("2026-02-15"),
            },
        ]
    )

    april_15_edges = build_edges(filings_df, target_date=pd.Timestamp("2026-04-15"))
    assert len(april_15_edges) == 1
    assert april_15_edges.iloc[0]["source"] == "MSFT"
    assert "AAPL" not in april_15_edges["source"].tolist()

    adj_april = build_multiplex_adjacency_tensor(
        filings_df,
        active_tickers=["AAPL", "TSM", "MSFT", "NVDA"],
        target_date=pd.Timestamp("2026-04-15"),
    )
    # Channel 0 is supply_chain: AAPL (0) -> TSM (1) must be 0.0 on April 15, 2026
    assert float(adj_april[0, 0, 1].item()) == 0.0
    # MSFT (2) -> NVDA (3) filed Feb 15, 2026 is active (1.0)
    assert float(adj_april[0, 2, 3].item()) == 1.0

    # Verify validate_point_in_time_edges raises PointInTimeLeakageError on unfiltered future filings
    with pytest.raises(PointInTimeLeakageError, match="Point-in-time leakage detected"):
        validate_point_in_time_edges(filings_df, target_date=pd.Timestamp("2026-04-15"))


def test_req_data_002_drop_node_and_edges_when_consecutive_nans_exceed_5_days() -> None:
    """BDD (REQ-DATA-002): Given a historical price matrix where ticker XYZ has 6 consecutive
    days of missing price data, When clean_price_nodes processes the snapshot, Then ticker XYZ
    is dropped from the active universe and its associated edges are removed.
    """
    dates = pd.bdate_range("2026-01-02", periods=12)
    # AAA has 0 NaNs; BBB has 4 consecutive NaNs (<= 5 limit, should be forward-filled);
    # XYZ has 6 consecutive NaNs (> 5 limit, MUST be dropped!)
    prices_df = pd.DataFrame(
        {
            "AAA": np.linspace(100.0, 111.0, 12),
            "BBB": [50.0, 51.0, np.nan, np.nan, np.nan, np.nan, 55.0, 56.0, 57.0, 58.0, 59.0, 60.0],
            "XYZ": [80.0, 81.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 90.0, 91.0, 92.0, 93.0],
        },
        index=dates,
    )

    cleaned_df, dropped_tickers = clean_price_nodes(prices_df, max_na_days=5)

    assert dropped_tickers == ["XYZ"]
    assert "XYZ" not in cleaned_df.columns
    assert list(cleaned_df.columns) == ["AAA", "BBB"]
    assert int(cleaned_df.isna().sum().sum()) == 0
    # Verify BBB was forward-filled strictly with 51.0 (not interpolated toward 55.0)
    assert float(cleaned_df.loc[dates[4], "BBB"]) == pytest.approx(51.0)

    edges_df = pd.DataFrame(
        [
            {"source": "AAA", "target": "BBB", "weight": 1.0},
            {"source": "AAA", "target": "XYZ", "weight": 1.0},
            {"source": "XYZ", "target": "BBB", "weight": 1.0},
        ]
    )
    pruned_edges = prune_dropped_node_edges(edges_df, dropped_tickers)
    assert len(pruned_edges) == 1
    assert "XYZ" not in set(pruned_edges["source"]).union(set(pruned_edges["target"]))


def test_req_data_003_multiplex_tensor_minmax_scaling_1_to_45_and_zero_variance_fallback() -> None:
    """BDD (REQ-DATA-003): Given an adjacency tensor slice representing shared analyst
    coverage with integer weights ranging from 1 to 45, When the daily snapshot is normalized,
    Then the minimum edge weight is mapped to 0.0 and the maximum edge weight is mapped to 1.0.
    """
    analyst_slice = torch.tensor(
        [
            [1.0, 12.0, 23.0],
            [12.0, 45.0, 34.0],
            [23.0, 34.0, 1.0],
        ],
        dtype=torch.float32,
    )
    constant_slice = torch.tensor(
        [
            [0.0, 5.0, 0.0],
            [5.0, 0.0, 5.0],
            [0.0, 5.0, 0.0],
        ],
        dtype=torch.float32,
    )
    multiplex = torch.stack([analyst_slice, constant_slice], dim=0)
    normed = normalize_tensor_slices(multiplex)

    assert normed.shape == (2, 3, 3)
    assert float(normed.min().item()) >= 0.0
    assert float(normed.max().item()) <= 1.0
    assert not torch.isnan(normed).any()

    # In slice 0 (1..45), 1.0 -> 0.0 and 45.0 -> 1.0
    assert float(normed[0, 0, 0].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(normed[0, 1, 1].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(normed[0, 0, 2].item()) == pytest.approx((23.0 - 1.0) / 44.0, abs=1e-6)

    # In slice 1 (constant active weights == 5.0), zero-variance active edges fallback to uniform 1.0
    assert float(normed[1, 0, 1].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(normed[1, 0, 0].item()) == pytest.approx(0.0, abs=1e-6)

"""Point-in-time graph construction, node/edge cleaning, multiplex tensor normalization,
Triple-Barrier labeling, and rate-limited API client utilities.
"""

from nexusalpha.data.api_client import HTTPRateLimitError, fetch_with_backoff
from nexusalpha.data.graph_constructor import (
    PointInTimeLeakageError,
    build_edges,
    build_multiplex_adjacency_tensor,
    validate_point_in_time_edges,
)
from nexusalpha.data.ingestion import (
    clean_price_nodes,
    generate_synthetic_cross_asset_graph_dataset,
    prune_dropped_node_edges,
)
from nexusalpha.data.labeling import get_triple_barrier_events
from nexusalpha.data.tensor_utils import adapt_legacy_static_tensor, normalize_tensor_slices

__all__ = [
    "PointInTimeLeakageError",
    "build_edges",
    "validate_point_in_time_edges",
    "build_multiplex_adjacency_tensor",
    "clean_price_nodes",
    "prune_dropped_node_edges",
    "generate_synthetic_cross_asset_graph_dataset",
    "normalize_tensor_slices",
    "adapt_legacy_static_tensor",
    "get_triple_barrier_events",
    "HTTPRateLimitError",
    "fetch_with_backoff",
]

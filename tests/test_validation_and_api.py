"""Unit and BDD tests for `nexusalpha/validation/` and `nexusalpha/data/` covering:
- REQ-VAL-001: CPCV purging (days 95..100) and embargoing (days 120..125) around test block 100..120.
- REQ-VAL-002: Deflated Sharpe Ratio across 500 trials on leptokurtic returns + zero-variance 0.0 fallback.
- REQ-VAL-003: Triple-Barrier 10-day vertical horizon assigns label 0 when +2 sigma is hit on day 12.
- REQ-API-001: GDELT HTTP 429 pauses 2s, retries, pauses 4s, retries, pauses 8s before fatal error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nexusalpha.data.api_client import HTTPRateLimitError, MockHTTPResponse, fetch_with_backoff
from nexusalpha.data.labeling import get_triple_barrier_events
from nexusalpha.validation.cpcv import generate_purged_splits
from nexusalpha.validation.metrics import calculate_dsr


def test_req_val_001_cpcv_purges_days_95_to_100_and_embargoes_days_120_to_125() -> None:
    """BDD (REQ-VAL-001): Given a continuous time series partitioned for a test block from
    day 100 to 120, with a label window of 5 days, When the CPCV training folds are generated,
    Then training indices from day 95 to 100 are purged and days 120 to 125 are embargoed.
    """
    ts = pd.Series(np.linspace(0.0, 1.0, 200))
    splits = list(
        generate_purged_splits(
            ts,
            purge_window=5,
            embargo_window=5,
            test_bounds=(100, 120),
        )
    )
    assert len(splits) == 1
    train_idx, test_idx = splits[0]
    train_set = set(train_idx.tolist())

    # Days 95..100 must be purged, days 100..120 are in test, days 120..125 must be embargoed
    purged_zone = set(range(95, 101))
    embargo_zone = set(range(120, 126))
    test_zone = set(range(100, 121))

    assert train_set.isdisjoint(purged_zone)
    assert train_set.isdisjoint(test_zone)
    assert train_set.isdisjoint(embargo_zone)
    assert 94 in train_set
    assert 126 in train_set


def test_req_val_002_deflated_sharpe_ratio_500_trials_and_zero_variance_fallback() -> None:
    """BDD (REQ-VAL-002): Given an out-of-sample Sharpe Ratio of 1.2 across 500 hyperparameter
    trials on leptokurtic returns, When calculate_dsr executes, Then it applies the non-normality
    and multiple-testing haircuts, and safely returns 0.0 when trial variance is zero.
    """
    rng = np.random.default_rng(42)
    trial_sharpes = rng.uniform(0.3, 1.2, size=500)
    trial_sharpes[-1] = 1.2

    dsr_normal_10_trials = calculate_dsr(
        sharpe_ratios=trial_sharpes[:10],
        skew=0.0,
        kurtosis=3.0,
        num_trials=10,
        returns_len=756,
    )
    dsr_lepto_500_trials = calculate_dsr(
        sharpe_ratios=trial_sharpes,
        skew=-0.85,
        kurtosis=7.5,
        num_trials=500,
        returns_len=756,
    )
    assert 0.0 <= dsr_lepto_500_trials < dsr_normal_10_trials <= 1.0

    # Zero-variance guardrail check: must return 0.0 without ZeroDivisionError
    identical_trials = np.full(20, 1.2)
    assert calculate_dsr(identical_trials, skew=0.0, kurtosis=3.0, num_trials=20, returns_len=500) == 0.0


def test_req_val_003_triple_barrier_assigns_zero_when_2_sigma_hit_on_day_12_past_10_day_horizon() -> None:
    """BDD (REQ-VAL-003): Given a holding period limit of 10 days and a profit-taking barrier
    at +2 standard deviations, When the stock price hits +2 standard deviations on day 12,
    Then the system assigns a label of 0 because the 10-day vertical barrier was hit first.
    """
    # P0 = 100.0, sigma = 0.02 (2%), so +2 sigma barrier is at +4% (P = 104.0).
    # For days 1..10, price stays at 101.0 (+1% < +4% barrier).
    # On day 12 (2 days AFTER the 10-day vertical barrier), price jumps to 105.0 (+5% > +4%).
    prices = [100.0] + [101.0] * 11 + [105.5, 106.0, 107.0]
    price_series = pd.Series(prices, index=pd.bdate_range("2026-01-02", periods=len(prices)))
    vol_series = pd.Series(0.02, index=price_series.index)

    events = get_triple_barrier_events(
        price_series=price_series,
        volatility=vol_series,
        max_horizon=10,
        pt_sl=[2.0, 1.0],
    )

    # At t=0, day 12 is outside the 10-day vertical barrier -> label MUST be 0!
    assert int(events.iloc[0]["label"]) == 0
    # At t=2, day 12 is step 10 (inside [1, 10]) -> label is +1!
    assert int(events.iloc[2]["label"]) == 1


def test_req_api_001_gdelt_http_429_exponential_backoff_2s_4s_8s() -> None:
    """BDD (REQ-API-001): Given a query to the GDELT API that returns a 429 status code,
    When the ingestion worker catches the exception, Then the worker pauses for 2 seconds,
    retries, and if it receives another 429, pauses for 4 seconds.
    """
    delays: list[float] = []
    attempts = 0

    def mock_gdelt_endpoint(url: str) -> MockHTTPResponse:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise HTTPRateLimitError(429, "GDELT Rate Limit Exceeded")
        return MockHTTPResponse(status_code=200, url=url, payload={"articles": 42})

    resp = fetch_with_backoff(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        retries=3,
        base_delay_sec=2.0,
        request_fn=mock_gdelt_endpoint,
        sleep_fn=lambda d: delays.append(d),
    )
    assert resp.status_code == 200
    assert delays == [2.0, 4.0]

    # Also verify exhausting all 3 retries (delays [2.0, 4.0, 8.0]) raises fatal RuntimeError
    fail_delays: list[float] = []
    with pytest.raises(RuntimeError, match="Fatal State Error"):
        fetch_with_backoff(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            retries=3,
            base_delay_sec=2.0,
            request_fn=lambda u: (_ for _ in ()).throw(HTTPRateLimitError(429)),
            sleep_fn=lambda d: fail_delays.append(d),
        )
    assert fail_delays == [2.0, 4.0, 8.0]

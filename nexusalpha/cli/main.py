"""Unified CLI dispatcher (`crossgnn`) for the NexusAlpha Spatio-Temporal GNN Framework."""

from __future__ import annotations

import argparse
import json
import sys
import yaml

from nexusalpha.validation.metrics import run_graph_ablation_suite, run_nexusalpha_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crossgnn",
        description=(
            "NexusAlpha Spatio-Temporal GNN Framework (crossgnn) — Point-in-Time Multiplex "
            "Equity Graphs, A3TGCN with Pairwise ListMLE Ranking Loss, and CPCV/DSR Validation."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser(
        "train",
        help="Build point-in-time multiplex equity graphs, train A3TGCN (ListMLE), and run CPCV/DSR backtest.",
    )
    train_p.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML pipeline configuration.",
    )

    ablate_p = subparsers.add_parser(
        "ablate",
        help="Run Graph & Loss Ablation Suite (Full Multiplex ListMLE vs Identity Graph, MSE Loss, and XGBoost).",
    )
    ablate_p.add_argument(
        "--config",
        type=str,
        default="configs/ablation.yaml",
        help="Path to YAML ablation configuration.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    with open(args.config, "r") as fp:
        cfg = yaml.safe_load(fp)

    seed = int(cfg.get("seed", 42))
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    val_cfg = cfg.get("validation", {})

    if args.command == "train":
        res = run_nexusalpha_pipeline(
            num_equities=int(data_cfg.get("num_equities", 60)),
            num_days=int(data_cfg.get("num_days", 756)),
            epochs=int(model_cfg.get("epochs", 20)),
            cost_bps=float(val_cfg.get("transaction_cost_bps", 5.0)),
            num_trials=int(val_cfg.get("num_trials", 50)),
            seed=seed,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "ablate":
        res = run_graph_ablation_suite(
            num_equities=int(data_cfg.get("num_equities", 60)),
            num_days=int(data_cfg.get("num_days", 756)),
            cost_bps=float(val_cfg.get("transaction_cost_bps", 5.0)),
            num_trials=int(val_cfg.get("num_trials", 50)),
            seed=seed,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

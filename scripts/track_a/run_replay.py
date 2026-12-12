"""Historical replay simulator CLI (A2.7)."""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from src.adaptation.replay_simulator import REPLAY_END, REPLAY_START, run_replay
from src.contracts.forecasting import HORIZON
from src.forecasting.base import resolve_uri
from src.forecasting.factory import KNOWN_FORECASTERS, build_forecaster, load_forecaster


def main() -> None:
    parser = argparse.ArgumentParser(description="Run historical replay simulator (static vs adaptive).")
    parser.add_argument("--model", default="lgbm_quantile", help="Initial model name, 'champion', or version.")
    parser.add_argument("--panel-version", default="v1", help="Panel version (default: v1).")
    parser.add_argument("--start", default=REPLAY_START.isoformat(), help="Replay start date YYYY-MM-DD.")
    parser.add_argument("--end", default=REPLAY_END.isoformat(), help="Replay end date YYYY-MM-DD.")
    parser.add_argument("--step-days", type=int, default=7, help="Days between replay cutoffs.")
    parser.add_argument("--horizon", type=int, default=HORIZON, help="Forecast horizon.")
    parser.add_argument("--run-id", default=None, help="Optional explicit run_id.")
    parser.add_argument(
        "--preserve-champion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restore pre-existing registry champion after replay finishes (default: True).",
    )
    args = parser.parse_args()

    panel = pd.read_parquet(resolve_uri(f"f12://processed/panel/{args.panel_version}/panel.parquet"))

    if args.model in KNOWN_FORECASTERS:
        initial_model = build_forecaster(args.model)
        initial_model.fit(panel, train_end=date.fromisoformat(args.start))
    elif args.model == "champion":
        from src.registry.registry import get_champion

        rec = get_champion()
        initial_model = load_forecaster(rec.artifact_uri)
    else:
        from src.registry.registry import get_model

        rec = get_model(args.model)
        initial_model = load_forecaster(rec.artifact_uri)

    run_replay(
        panel=panel,
        initial_model=initial_model,
        start=date.fromisoformat(args.start),
        end=date.fromisoformat(args.end),
        step_days=args.step_days,
        horizon=args.horizon,
        run_id=args.run_id,
        preserve_champion=args.preserve_champion,
    )


if __name__ == "__main__":
    main()

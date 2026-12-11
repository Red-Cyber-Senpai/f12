import argparse
import json
import pandas as pd

from src.evaluation.backtest import rolling_origin_backtest
from src.evaluation.baselines import seasonal_naive_forecast


def main():
    parser = argparse.ArgumentParser(description="F12 Evaluation CLI")
    parser.add_argument("--panel", required=True, help="Path to panel parquet")
    parser.add_argument("--cutoffs", nargs="+", required=True, help="Cutoff dates YYYY-MM-DD")
    parser.add_argument("--horizon", type=int, default=16)
    args = parser.parse_args()

    panel_df = pd.read_parquet(args.panel)
    res = rolling_origin_backtest(panel_df, seasonal_naive_forecast, args.cutoffs, horizon=args.horizon)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

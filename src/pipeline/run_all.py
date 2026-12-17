"""Run the whole project end to end.

    python -m src.pipeline.run_all            # every stage
    python -m src.pipeline.run_all --from train

Stages
  data        minute streams + NHANES clinical files -> cohort, labels, features, 80/20 split
  train       E1: 8 classifiers x Set 0 / A / B, grid search, F1 thresholds, test predictions
  experiments E2-E6 + feature importance
  evaluate    bootstrap CIs, DeLong tests, tables and figures in reports/
"""

from __future__ import annotations

import argparse
import time
import warnings

from src.pipeline import data_stage, evaluate_stage, experiments, train_stage

STAGES = {"data": data_stage.run, "train": train_stage.run, "experiments": experiments.run,
          "evaluate": evaluate_stage.run}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=list(STAGES), default="data")
    ap.add_argument("--only", choices=list(STAGES))
    args = ap.parse_args()
    names = [args.only] if args.only else list(STAGES)[list(STAGES).index(args.start):]
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    for name in names:
        t = time.time()
        print(f"\n===== stage: {name} =====", flush=True)
        STAGES[name]()
        print(f"===== {name} done in {time.time() - t:.0f}s =====", flush=True)


if __name__ == "__main__":
    main()

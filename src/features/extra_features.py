"""New features (Set C = Set B + these), built from the same PAXMIN minute data.

Run once:  python -m src.features.extra_features
Output:    data/processed/extra_features.parquet

Same rules as minute_features.py: days 2-8 only, valid day = 600+ wake-wear
minutes, each feature is computed per valid day and then averaged.
No label information and no clinical measurement is used.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.features import minute_features as mf
from src.features.feature_sets import EXTRA_COLS

PROCESSED = mf.Path(__file__).resolve().parents[2] / "data" / "processed"
STREAMS = [PROCESSED / "minute_streams_cycle_g.parquet", PROCESSED / "minute_streams_cycle_h.parquet"]
OUT = PROCESSED / "extra_features.parquet"


def day_extra(M: np.ndarray, P: np.ndarray, F: np.ndarray) -> dict:
    """New features of one valid day. M = MIMS, P = wake/sleep code, F = quality OK (1,440 values each)."""
    wake = (P == 1) & F & (M >= 0)
    sleep = (P == 2) & F & (M >= 0)
    wear = wake | sleep
    total = M[wear].sum()
    share = lambda a, b: M[a * 60:b * 60][wear[a * 60:b * 60]].sum() / total if total > 0 else np.nan
    best = lambda x: np.nanmax(x) if np.isfinite(x).any() else np.nan

    l5 = mf._rolling_partial_mean(M, wear, 300)
    active_runs = mf._runs(wake & (M >= mf.SEDENTARY_MIMS))
    wakeups = int((sleep[:-1] & wake[1:]).sum())
    return {
        # sustained effort
        "peak_10min_mims": best(mf._rolling_full_mean(M, wake, 10)),
        "peak_60min_mims": best(mf._rolling_partial_mean(M, wake, 60)),
        "longest_active_bout_min": float(active_runs.max()) if len(active_runs) else 0.0,
        # when the activity happens
        "morning_share": share(6, 12),
        "evening_share": share(18, 24),
        "night_share": share(0, 5),
        # sleep and rest
        "l5_mims": np.nanmin(l5) if np.isfinite(l5).any() else np.nan,
        "sleep_wakeups_per_hour": wakeups / (sleep.sum() / 60) if sleep.sum() >= 60 else np.nan,
        "_sleep_min": float(sleep.sum()),
        "_peak_1min": float(M[wake].max()),
    }


def participant_extra(c: dict) -> dict:
    """Average the per-day values over the valid days of one participant."""
    rows = []
    for d in mf.FULL_DAYS:
        sel = c["day"] == d
        if not sel.any():
            continue
        s = c["ssn"][sel]
        minute = np.rint((s - s.min()) / mf.SAMPLES_PER_MIN).astype(int)
        ok = (minute >= 0) & (minute < mf.MIN_PER_DAY)
        M, P, F = np.full(1440, -1.0), np.zeros(1440, int), np.zeros(1440, bool)
        M[minute[ok]], P[minute[ok]], F[minute[ok]] = c["mims"][sel][ok], c["pred"][sel][ok], c["flag_ok"][sel][ok]
        if ((P == 1) & F & (M >= 0)).sum() >= mf.MIN_WAKE_MINUTES:
            rows.append(day_extra(M, P, F))
    D = pd.DataFrame(rows)
    out = D.drop(columns=["_sleep_min", "_peak_1min"]).mean().to_dict()
    out["sleep_min_sd"] = float(D["_sleep_min"].std(ddof=0))          # irregular sleep length
    out["best_day_peak_1min"] = float(D["_peak_1min"].max())          # best effort of the whole week
    return out


def run() -> pd.DataFrame:
    base = pd.read_parquet(PROCESSED / "analysis_dataset.parquet", columns=["age", "female", "peak_1min_mims"])
    cohort, rows = set(base.index), {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for path in STREAMS:
            for seqn, c in mf._iter_participants(path):
                if seqn in cohort:
                    rows[seqn] = participant_extra(c)
            print(f"{path.name}: {len(rows):,} participants done", flush=True)
    X = pd.DataFrame.from_dict(rows, orient="index").reindex(base.index)
    # interactions: let a linear model bend the age effect
    X["age_squared"] = (base["age"] - 50) ** 2
    X["age_x_female"] = (base["age"] - 50) * base["female"]
    X["age_x_peak_1min"] = (base["age"] - 50) * base["peak_1min_mims"]
    X = X[EXTRA_COLS]
    X.to_parquet(OUT)
    print(X.describe().T.round(3).to_string())
    return X


if __name__ == "__main__":
    run()

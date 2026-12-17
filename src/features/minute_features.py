"""Per-day wear validation and activity features from NHANES PAXMIN minute data.

This module follows proposal section 4.2 and equation (4) exactly:

* Days 1 and 9 are partial recording days and are dropped.
* For every remaining day j of participant i the valid wake-wear minutes are
      W_ij = sum_m 1[PAXPREDM_ijm = 1] * 1[PAXFLGSM_ijm is empty] * 1[PAXMTSM_ijm >= 0]
  (wake-wear prediction, no quality flag, MIMS computable).
* A day is valid when W_ij >= 600; participants need >= 3 valid days.
* Every feature is computed on each valid day from that day's minutes and then
  averaged over the valid days:  x_if = mean_{j in V_i} phi_f(s_ij).

Intensity features use wake-wear minutes only. Rhythm features (relative
amplitude, interdaily stability, intradaily variability, hourly profile) use
all valid wear minutes (wake + sleep), because they describe the 24-h cycle.

The two minute-stream parquet files (52.5 M rows) are read one row group at a
time, so memory stays well under 1 GB.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

MIN_PER_DAY = 1440
SAMPLES_PER_MIN = 4800          # 80 Hz x 60 s; PAXSSNMP is an 80 Hz sample index
FULL_DAYS = range(2, 9)         # days 1 and 9 are partial (NHANES protocol)
MIN_WAKE_MINUTES = 600          # valid day: >= 10 h wake wear
MIN_VALID_DAYS = 3

# No consensus MIMS cut-points exist for wrist NHANES data. 10 MIMS/min is the
# sedentary/light boundary from the MIMS-ActiGraph count equating literature and
# is used as an approximation (documented in the report). Activity at or above
# it is treated as "active".
SEDENTARY_MIMS = 10.0
SED_BOUT_MIN = 30               # proposal: sedentary bouts >= 30 min
ACTIVE_BOUT_MIN = 10            # proposal: active bouts >= 10 min

# Fine histogram of wake-minute MIMS. The training-fold tertile cut-points
# (proposal features 18-20) are learned from these inside the model pipeline.
HIST_EDGES = np.concatenate([np.arange(0, 40, 0.25), np.arange(40, 100, 2.0), [100.0, np.inf]])
HIST_COLS = [f"hist_{i:03d}" for i in range(len(HIST_EDGES) - 1)]
PROFILE_COLS = [f"profile_h{h:02d}" for h in range(24)]

# Intensity gradient bins (Rowlands et al. 2018 style, adapted to MIMS units)
IG_EDGES = np.arange(0, 104, 4.0)
IG_MIDS = (IG_EDGES[:-1] + IG_EDGES[1:]) / 2

STREAM_COLUMNS = ["SEQN", "PAXDAYM", "PAXDAYWM", "PAXSSNMP", "PAXMTSM", "PAXPREDM", "PAXFLGSM"]


# ------------------------------------------------------------------ helpers ----
def _bytes_to_int(col: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """NHANES codes stored as binary strings (b'7') -> int array (empty -> -1)."""
    s = pc.cast(col, pa.string())
    s = pc.if_else(pc.equal(pc.utf8_length(s), 0), pa.scalar("-1"), s)
    return pc.cast(s, pa.int16()).to_numpy(zero_copy_only=False)


def _runs(mask: np.ndarray) -> np.ndarray:
    """Lengths of consecutive True runs in a 1-D boolean array."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _rolling_full_mean(x: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Mean over windows in which every minute is valid (NaN otherwise)."""
    xs = np.where(valid, x, 0.0)
    c = np.concatenate(([0.0], np.cumsum(xs)))
    n = np.concatenate(([0], np.cumsum(valid.astype(np.int32))))
    s = c[window:] - c[:-window]
    k = n[window:] - n[:-window]
    out = np.full(len(s), np.nan)
    ok = k == window
    out[ok] = s[ok] / window
    return out


def _rolling_partial_mean(x: np.ndarray, valid: np.ndarray, window: int,
                          min_frac: float = 0.8) -> np.ndarray:
    """Mean over windows with at least min_frac valid minutes (NaN otherwise)."""
    xs = np.where(valid, x, 0.0)
    c = np.concatenate(([0.0], np.cumsum(xs)))
    n = np.concatenate(([0], np.cumsum(valid.astype(np.int32))))
    s = c[window:] - c[:-window]
    k = n[window:] - n[:-window]
    out = np.full(len(s), np.nan)
    ok = k >= min_frac * window
    out[ok] = s[ok] / k[ok]
    return out


def _intensity_gradient(wake_mims: np.ndarray) -> float:
    counts = np.histogram(wake_mims, bins=IG_EDGES)[0]
    keep = counts > 0
    if keep.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(IG_MIDS[keep]), np.log(counts[keep]), 1)[0])


# ----------------------------------------------------------- one day ----
def day_features(mims: np.ndarray, pred: np.ndarray, flag_ok: np.ndarray) -> dict:
    """phi_f(s_ij) for one 1,440-minute day (arrays aligned to clock minute)."""
    computable = mims >= 0
    wake = (pred == 1) & flag_ok & computable
    wear = ((pred == 1) | (pred == 2)) & flag_ok & computable
    w = int(wake.sum())
    out = {
        "wake_wear_min": w,
        "sleep_wear_min": int(((pred == 2) & flag_ok).sum()),
    }
    if w < MIN_WAKE_MINUTES:
        return out

    wm = mims[wake]
    total = float(wm.sum())
    out["total_mims"] = total
    out["mean_wake_mims"] = total / w
    out["mims_p50"] = float(np.median(wm))
    out["mims_p90"] = float(np.percentile(wm, 90))
    out["peak_1min_mims"] = float(wm.max())
    r30 = _rolling_full_mean(mims, wake, 30)
    out["peak_30min_mims"] = float(np.nanmax(r30)) if np.isfinite(r30).any() else np.nan
    out["intensity_gradient"] = _intensity_gradient(wm)

    # Sedentary / active patterns: non-wake minutes break bouts
    sed = wake & (mims < SEDENTARY_MIMS)
    act = wake & (mims >= SEDENTARY_MIMS)
    sed_runs = _runs(sed)
    n_sed = int(sed.sum())
    out["sedentary_fraction"] = n_sed / w
    out["sedentary_bouts_30min"] = int((sed_runs >= SED_BOUT_MIN).sum())
    out["mean_sedentary_bout_min"] = float(sed_runs.mean()) if len(sed_runs) else 0.0
    breaks = int((sed[:-1] & act[1:]).sum())          # sedentary -> active transitions
    out["sedentary_breaks_per_hour"] = breaks / (n_sed / 60) if n_sed else np.nan
    out["active_bouts_10min"] = int((_runs(act) >= ACTIVE_BOUT_MIN).sum())

    # Relative amplitude over the whole day (wake + sleep wear)
    m10 = _rolling_partial_mean(mims, wear, 600)
    l5 = _rolling_partial_mean(mims, wear, 300)
    if np.isfinite(m10).any() and np.isfinite(l5).any():
        M10, L5 = np.nanmax(m10), np.nanmin(l5)
        out["relative_amplitude"] = (M10 - L5) / (M10 + L5) if (M10 + L5) > 0 else np.nan
    else:
        out["relative_amplitude"] = np.nan
    return out


# --------------------------------------------------------- one participant ----
def participant_features(seqn: int, day: np.ndarray, dow: np.ndarray, ssn: np.ndarray,
                         mims: np.ndarray, pred: np.ndarray, flag_ok: np.ndarray) -> tuple[dict, list]:
    """All rows of one participant -> (participant-level features, per-day QC rows)."""
    day_rows, per_day, hourly, hists = [], [], [], []
    for d in FULL_DAYS:
        sel = day == d
        if not sel.any():
            continue
        s = ssn[sel]
        minute = np.rint((s - s.min()) / SAMPLES_PER_MIN).astype(int)
        keep = (minute >= 0) & (minute < MIN_PER_DAY)
        M = np.full(MIN_PER_DAY, -1.0)
        P = np.zeros(MIN_PER_DAY, dtype=np.int16)
        F = np.zeros(MIN_PER_DAY, dtype=bool)
        M[minute[keep]] = mims[sel][keep]
        P[minute[keep]] = pred[sel][keep]
        F[minute[keep]] = flag_ok[sel][keep]
        f = day_features(M, P, F)
        valid = f["wake_wear_min"] >= MIN_WAKE_MINUTES
        day_rows.append({"SEQN": seqn, "day": d, "dow": int(dow[sel][0]),
                         "wake_wear_min": f["wake_wear_min"], "sleep_wear_min": f["sleep_wear_min"],
                         "n_minutes": int(sel.sum()), "valid": valid})
        if not valid:
            continue
        f["weekend"] = int(dow[sel][0]) in (1, 7)          # 1 = Sunday, 7 = Saturday
        per_day.append(f)
        wear = ((P == 1) | (P == 2)) & F & (M >= 0)
        hm = np.where(wear, M, np.nan).reshape(24, 60)
        cnt = np.isfinite(hm).sum(axis=1)
        hourly.append(np.where(cnt >= 30, np.nansum(hm, axis=1) / np.maximum(cnt, 1), np.nan))
        wake = (P == 1) & F & (M >= 0)
        hists.append(np.histogram(M[wake], bins=HIST_EDGES)[0])

    out = {"SEQN": seqn, "n_valid_days": len(per_day)}
    if len(per_day) < MIN_VALID_DAYS:
        return out, day_rows

    D = pd.DataFrame(per_day)
    means = D.drop(columns="weekend").mean(numeric_only=True)
    out.update({k: float(v) for k, v in means.items()})

    tot = D["total_mims"]
    out["day_to_day_cv_mims"] = float(tot.std(ddof=0) / tot.mean()) if tot.mean() > 0 else np.nan
    we, wd = tot[D["weekend"]], tot[~D["weekend"]]
    out["weekend_minus_weekday_mims"] = (float((we.mean() - wd.mean()) / tot.mean())
                                         if len(we) and len(wd) and tot.mean() > 0 else np.nan)

    # Interdaily stability / intradaily variability on hourly data (van Someren 1999)
    H = np.vstack(hourly)                       # valid days x 24
    x = H.ravel()
    ok = np.isfinite(x)
    if ok.sum() > 24:
        xbar = np.nanmean(x)
        denom = np.nansum((x - xbar) ** 2)
        hour_means = np.nanmean(H, axis=0)
        n_h = np.isfinite(H).sum(axis=0)
        # Between-hour share of total variance: equals the classic IS formula when no
        # hour is missing, and stays in [0, 1] when some hours are missing.
        between = np.nansum(n_h * (hour_means - xbar) ** 2)
        out["interdaily_stability"] = float(between / denom) if denom > 0 else np.nan
        dx = np.diff(x)
        dok = np.isfinite(dx)
        out["intradaily_variability"] = float(
            (ok.sum() * np.sum(dx[dok] ** 2)) / (dok.sum() * denom)) if denom > 0 and dok.any() else np.nan
    else:
        out["interdaily_stability"] = out["intradaily_variability"] = np.nan

    # Average 24-h profile, log10(MIMS + 1), used by PCA / k-means inside the model pipeline
    prof = np.log10(np.nanmean(H, axis=0) + 1)
    if np.isnan(prof).any():
        prof = np.where(np.isnan(prof), np.nanmean(prof), prof)
    out.update(dict(zip(PROFILE_COLS, prof.astype(float))))
    peak_hour = int(np.nanargmax(np.nanmean(H, axis=0)))
    out["peak_hour_sin"] = float(np.sin(2 * np.pi * peak_hour / 24))
    out["peak_hour_cos"] = float(np.cos(2 * np.pi * peak_hour / 24))

    # Mean wake minutes per day in each fine MIMS bin (for training-fold tertiles)
    out.update(dict(zip(HIST_COLS, np.vstack(hists).mean(axis=0).astype(float))))
    return out, day_rows


# --------------------------------------------------------------- streaming ----
def _iter_participants(path: Path):
    """Yield (seqn, column arrays) for each participant, reading row group by row group."""
    pf = pq.ParquetFile(path)
    carry = None
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=STREAM_COLUMNS)
        cols = {
            "seqn": t.column("SEQN").to_numpy().astype(np.int64),
            "day": _bytes_to_int(t.column("PAXDAYM")),
            "dow": _bytes_to_int(t.column("PAXDAYWM")),
            "ssn": t.column("PAXSSNMP").to_numpy(),
            "mims": t.column("PAXMTSM").to_numpy().astype(float),
            "pred": _bytes_to_int(t.column("PAXPREDM")),
            "flag_ok": pc.equal(pc.binary_length(t.column("PAXFLGSM")), 0).to_numpy(zero_copy_only=False),
        }
        if carry is not None:
            cols = {k: np.concatenate([carry[k], v]) for k, v in cols.items()}
        seq = cols["seqn"]
        bounds = np.flatnonzero(np.diff(seq)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(seq)]))
        last = rg == pf.num_row_groups - 1
        for a, b in zip(starts[:-1] if not last else starts, ends[:-1] if not last else ends):
            yield int(seq[a]), {k: v[a:b] for k, v in cols.items()}
        carry = None if last else {k: v[starts[-1]:] for k, v in cols.items()}


def extract_features(stream_files: list[Path], progress: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream every minute file -> (participant features, per-day wear QC table)."""
    feats, days = [], []
    n = 0
    for path in stream_files:
        for seqn, c in _iter_participants(Path(path)):
            f, d = participant_features(seqn, c["day"], c["dow"], c["ssn"], c["mims"],
                                        c["pred"], c["flag_ok"])
            feats.append(f)
            days.extend(d)
            n += 1
            if progress and n % 500 == 0:
                print(f"  {n:,} participants processed")
    F = pd.DataFrame(feats).set_index("SEQN").sort_index()
    return F, pd.DataFrame(days)

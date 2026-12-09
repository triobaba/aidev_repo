"""Competing-risks helpers for RQ3: time from PR creation to merge or to close-without-merge.

Used by analysis.py and checks/extra_checks.py. checks/verify_manuscript.py deliberately keeps its own
copy of the estimator so that it stays a separate recomputation.
"""
import numpy as np
import pandas as pd

OPEN, MERGED, CLOSED_UNMERGED = 0, 1, 2
CUTOFF = pd.Timestamp("2025-08-02", tz="UTC")  # administrative censoring date for open PRs
HORIZONS_H = (1, 24, 168, 720)                 # 1 hour, 1 day, 7 days, 30 days


def event_times(d, cutoff=CUTOFF, censor_events_after_cutoff=True):
    """Return (hours from creation to event or censoring, event code) for each PR in `d`.

    Open PRs are censored at `cutoff`. With `censor_events_after_cutoff`, a PR merged or
    closed after the cutoff is also treated as still open at the cutoff.
    """
    created = pd.to_datetime(d["created_at"], utc=True, errors="coerce")
    merged = pd.to_datetime(d["merged_at"], utc=True, errors="coerce")
    closed = pd.to_datetime(d["closed_at"], utc=True, errors="coerce")

    event = np.where(merged.notna(), MERGED, np.where(closed.notna(), CLOSED_UNMERGED, OPEN))
    end = pd.to_datetime(
        np.where(event == MERGED, merged, np.where(event == CLOSED_UNMERGED, closed, cutoff)), utc=True)
    if censor_events_after_cutoff:
        after = end > cutoff
        event = np.where(after, OPEN, event)
        end = end.where(~after, cutoff)
    hours = (end - created).dt.total_seconds().to_numpy() / 3600.0
    return hours, event


def aalen_johansen(hours, event):
    """Aalen-Johansen estimate. Rows: (time, still open, cumulative merged, cumulative closed unmerged)."""
    still_open, f_merged, f_closed = 1.0, 0.0, 0.0
    rows = []
    for u in np.unique(hours):
        at_risk = (hours >= u).sum()
        n_merged = ((hours == u) & (event == MERGED)).sum()
        n_closed = ((hours == u) & (event == CLOSED_UNMERGED)).sum()
        f_merged += still_open * n_merged / at_risk
        f_closed += still_open * n_closed / at_risk
        still_open *= 1 - (n_merged + n_closed) / at_risk
        rows.append((u, still_open, f_merged, f_closed))
    return np.array(rows)


def at(table, hour):
    """Row of an Aalen-Johansen table in force at `hour`."""
    i = np.searchsorted(table[:, 0], hour, side="right") - 1
    return table[i] if i >= 0 else np.array([hour, 1, 0, 0])


def merge_incidence(hours, event, mask, horizons=HORIZONS_H):
    """Cumulative merge incidence (in percent) at each horizon for the PRs selected by `mask`."""
    table = aalen_johansen(hours[mask], event[mask])
    return [at(table, h)[2] * 100 for h in horizons]


def cluster_bootstrap_gap(hours, event, flag, clusters, n_boot=2000, seed=20261127, horizons=HORIZONS_H):
    """Percentile 95% CI for the merge-incidence gap (flag minus no flag), resampling whole clusters.

    `flag` and `clusters` are arrays aligned with `hours`. Returns one [low, high] pair per horizon.
    """
    flag = np.asarray(flag).astype(bool)
    clusters = np.asarray(clusters)
    rng = np.random.default_rng(seed)
    ids = pd.unique(clusters)
    rows_of = {c: np.flatnonzero(clusters == c) for c in ids}
    gaps = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[c] for c in rng.choice(ids, len(ids))])
        h, e, f = hours[idx], event[idx], flag[idx]
        with_flag = merge_incidence(h, e, f, horizons)
        without = merge_incidence(h, e, ~f, horizons)
        gaps.append([a - b for a, b in zip(with_flag, without)])
    return np.percentile(np.array(gaps), [2.5, 97.5], axis=0).T.tolist()

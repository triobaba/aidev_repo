"""RQ3 robustness: does the merge-incidence estimate depend on the censoring cutoff or on tied event times?

Reads outputs/perf_prs_coded.csv. Moves the cutoff one day earlier and reports the largest change in
any horizon estimate, then counts how many events share an identical time.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # cif.py lives at the package root
from cif import CUTOFF, event_times, merge_incidence  # noqa: E402

CODED = os.path.join(ROOT, "outputs", "perf_prs_coded.csv")
ONE_DAY_EARLIER = CUTOFF - pd.Timedelta(days=1)
CUTOFFS = [("main", CUTOFF), ("minus1day", ONE_DAY_EARLIER)]

d = pd.read_csv(CODED)
for col in ("created_at", "closed_at", "merged_at"):
    d[col] = pd.to_datetime(d[col], utc=True, errors="coerce")
has_measure = (d.ev_measure == 1).to_numpy()


def incidence_by_group(cutoff, censor_events_after_cutoff):
    """Merge incidence at each horizon, keyed 1 (measurement evidence) and 0 (none)."""
    hours, event = event_times(d, cutoff, censor_events_after_cutoff)
    return {1: merge_incidence(hours, event, has_measure), 0: merge_incidence(hours, event, ~has_measure)}


def max_change(a, b):
    return np.max(np.abs(np.array([a[g] for g in (1, 0)]) - np.array([b[g] for g in (1, 0)])))


# --- cutoff moved one day earlier; PRs resolved after the cutoff count as still open at it
res = {}
for label, cutoff in CUTOFFS:
    res[label] = incidence_by_group(cutoff, censor_events_after_cutoff=True)
    print(label, {g: [round(x, 3) for x in v] for g, v in res[label].items()},
          "PRs created after cut:", int((d.created_at > cutoff).sum()))
print("max change in any horizon estimate (points): %.4f" % max_change(res["main"], res["minus1day"]))

hours, event = event_times(d, CUTOFF)
event_hours = hours[event > 0]
distinct, counts = np.unique(event_hours, return_counts=True)
print("event times:", len(event_hours), "distinct:", len(distinct),
      "tied groups:", int((counts > 1).sum()), "events in tied groups:", int(counts[counts > 1].sum()))
print("time resolution check, min positive t (s):", np.min(hours[hours > 0]) * 3600)

print("--- alt cutoff: only open PRs' censoring time moves")
for label, cutoff in CUTOFFS:
    res[label + "_alt"] = incidence_by_group(cutoff, censor_events_after_cutoff=False)
print("max change alt: %.4f" % max_change(res["main_alt"], res["minus1day_alt"]))
print("events after 2025-08-01:", int(((d.merged_at > ONE_DAY_EARLIER) | (d.closed_at > ONE_DAY_EARLIER)).sum()))
print("largest tied groups (hours,count):", sorted(zip(counts, distinct))[-5:])

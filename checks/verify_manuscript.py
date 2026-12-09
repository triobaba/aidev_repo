"""Recompute the manuscript's tables from outputs/perf_prs_coded.csv, without importing analysis.py or cif.py.

This is a second implementation of the statistics (intervals, complete-case models,
Aalen-Johansen estimator, repository-cluster bootstrap). It is not independent of the
evidence rules: it reads the flags that analysis.py wrote to that file.
Rule-independent re-implementations are in independent_reproductions/.
"""
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODED = os.path.join(ROOT, "outputs", "perf_prs_coded.csv")
CUTOFF = pd.Timestamp("2025-08-02", tz="UTC")
HORIZONS_H = (1, 24, 168, 720)
FLAGS = ("ev_measure", "ev_text", "ev_test", "ev_any")
FORMULA = "merged ~ ev + C(agent_g, Treatment('OpenAI_Codex')) + log_stars + log_size"

d = pd.read_csv(CODED)
for col in ("created_at", "closed_at", "merged_at"):
    d[col] = pd.to_datetime(d[col], utc=True, errors="coerce")


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def newcombe(k1, n1, k2, n2):
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    diff = p1 - p2
    return diff, diff - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), diff + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def aalen_johansen(t, ev):
    """Rows: (time, still open, cumulative merged, cumulative closed unmerged)."""
    surv, f1, f2, out = 1.0, 0.0, 0.0, []
    for u in np.unique(t):
        n = (t >= u).sum()
        d1 = ((t == u) & (ev == 1)).sum()
        d2 = ((t == u) & (ev == 2)).sum()
        f1 += surv * d1 / n
        f2 += surv * d2 / n
        surv *= 1 - (d1 + d2) / n
        out.append((u, surv, f1, f2))
    return np.array(out)


def at(table, hour):
    i = np.searchsorted(table[:, 0], hour, side="right") - 1
    return table[i] if i >= 0 else np.array([hour, 1, 0, 0])


def group_table(flag, value):
    g = d[d[flag] == value]
    return g, aalen_johansen(g.t.to_numpy(), g.ev.to_numpy())


# ---------------------------------------------------------------- Table 1: merge rates among closed PRs
closed = d[d.closed == 1].copy()
print("closed", len(closed), "merged", int(closed.merged.sum()))

for flag in FLAGS:
    w, wo = closed[closed[flag] == 1], closed[closed[flag] == 0]
    k1, n1, k2, n2 = int(w.merged.sum()), len(w), int(wo.merged.sum()), len(wo)
    dd, lo, hi = newcombe(k1, n1, k2, n2)
    p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
    print(f"{flag}: {k1}/{n1}={k1/n1:.3f} vs {k2}/{n2}={k2/n2:.3f} "
          f"RD {dd*100:.1f} [{lo*100:.1f},{hi*100:.1f}] fisher {p:.4f}")

# ---------------------------------------------------------------- Table 2: complete-case adjusted models
cc = closed[closed.has_file_data.astype(bool)].copy()
cc["merged"] = cc.merged.astype(int)
print("complete cases", len(cc), "repos", cc.repo_id.nunique())
for flag in FLAGS:
    cc["ev"] = cc[flag].astype(int)
    m = smf.logit(FORMULA, cc).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(cc.repo_id)[0]})
    ci = np.exp(m.conf_int().loc["ev"])
    print(f"CC logit {flag}: OR {np.exp(m.params['ev']):.2f} [{ci[0]:.2f},{ci[1]:.2f}] p {m.pvalues['ev']:.3f}")

# ---------------------------------------------------------------- Table 3: merge incidence over time, all 340 PRs
# event: 1 = merged, 2 = closed without merge, 0 = still open (censored at the cutoff)
ev = np.where(d.merged_at.notna(), 1, np.where(d.closed_at.notna(), 2, 0))
end = np.where(ev == 1, d.merged_at, np.where(ev == 2, d.closed_at, CUTOFF))
t = (pd.to_datetime(end, utc=True) - d.created_at).dt.total_seconds().to_numpy() / 3600.0
d["t"], d["ev"] = t, ev
assert (t >= 0).all()

overall = aalen_johansen(d.t.to_numpy(), d.ev.to_numpy())
print("overall end: merge %.2f closed %.2f free %.2f" % (overall[-1, 2] * 100, overall[-1, 3] * 100, overall[-1, 1] * 100))
for value in (1, 0):
    g, tab = group_table("ev_measure", value)
    print("measure", value, "n", len(g), ["%.2f" % (at(tab, h)[2] * 100) for h in HORIZONS_H],
          "30d closed %.2f free %.2f" % (at(tab, 720)[3] * 100, at(tab, 720)[1] * 100))
for value in (1, 0):
    g, tab = group_table("ev_text", value)
    print("text", value, "n", len(g), ["%.2f" % (at(tab, h)[2] * 100) for h in HORIZONS_H])
print("median censored follow-up days %.2f" % (np.median(d[d.ev == 0].t) / 24))

# ---------------------------------------------------------------- descriptive numbers quoted in the text
print(closed.agent.value_counts().to_dict())
print("bench touched closed", int(closed.bench_file_touched.astype(int).sum()),
      "mochi", int((closed.full_name == "mochilang/mochi").sum()))
merged_prs, unmerged_prs, resolved = d[d.ev == 1], d[d.ev == 2], d[d.ev > 0]
print("median merge min %.2f, median close-unmerged days %.3f"
      % (np.median(merged_prs.t) * 60, np.median(unmerged_prs.t) / 24))
for label, sub in [("merged", merged_prs), ("closed all", resolved), ("closed unmerged", unmerged_prs)]:
    a, b = sub[sub.ev_text == 1].t, sub[sub.ev_text == 0].t
    print(label, "med %.3f vs %.3f h, p=%.6f" % (np.median(a), np.median(b), mannwhitneyu(a, b).pvalue))

# ---------------------------------------------------------------- repository-cluster bootstrap of the gap
rng = np.random.default_rng(20261127)
repos = d.repo_id.unique()
rows_of = {r: d.index[d.repo_id == r].to_numpy() for r in repos}
gaps = []
for _ in range(2000):
    s = d.loc[np.concatenate([rows_of[r] for r in rng.choice(repos, len(repos))])]
    with_ev = aalen_johansen(s[s.ev_measure == 1].t.to_numpy(), s[s.ev_measure == 1].ev.to_numpy())
    without = aalen_johansen(s[s.ev_measure == 0].t.to_numpy(), s[s.ev_measure == 0].ev.to_numpy())
    gaps.append([(at(with_ev, h)[2] - at(without, h)[2]) * 100 for h in HORIZONS_H])
print("boot CI", np.percentile(np.array(gaps), [2.5, 97.5], axis=0).round(2).T.tolist())

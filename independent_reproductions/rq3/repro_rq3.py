import os
"""Independent reproduction of RQ3 (competing-risks merge incidence by measurement evidence)."""
import re, json
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', '')
pr = pd.read_parquet(D + "v3_pull_request.parquet")
tt = pd.read_parquet(D + "v3_pr_task_type.parquet")
cd = pd.read_parquet(D + "v3_pr_commit_details.parquet", columns=["sha", "pr_id", "message", "filename"])

perf_ids = set(tt.loc[tt["type"] == "perf", "id"])
df = pr[pr["id"].isin(perf_ids)].copy()
for c in ["created_at", "closed_at", "merged_at"]:
    df[c] = pd.to_datetime(df[c], utc=True)

# ---------------- measurement-evidence classifier ----------------
NUM = r"\d+(?:[.,]\d+)?"
UNIT = r"(?:ns|µs|μs|us|ms|s|sec|secs|seconds?|mins?|minutes?|h|hours?|kb|mb|gb|kib|mib|gib|bytes?|ops/s(?:ec)?|req/s|rps|qps|fps|it/s)"
RX = {
    # benchmarking / profiling vocabulary
    "vocab": re.compile(r"\b(?:benchmark\w*|bench\s+results?|profil(?:ing|er|ed)|flame\s?graphs?|hyperfine|pytest-benchmark|criterion|cprofile|py-spy|perf\s+stat|ns/op|ops/sec|microbenchmark\w*)\b", re.I),
    # explicit speed-up expressions: "2x faster", "3.5× speedup", "speedup of 2"
    "nx": re.compile(rf"\b{NUM}\s*[x×]\s*(?:faster|quicker|slower|speed-?ups?|improvement|reduction|less|fewer|smaller|throughput)|speed-?ups?\s+of\s+(?:~|about\s+)?{NUM}\s*[x×]?|\b{NUM}\s*[x×]\s+(?:the\s+)?(?:speed|performance)", re.I),
    # percentage performance changes: "40% faster", "reduced by 30%", "~25% reduction"
    "pct": re.compile(rf"{NUM}\s*%\s*(?:faster|slower|quicker|reduction|improvement|decrease|increase|less|fewer|lower|higher|smaller|speed-?up|drop|gain|better|cheaper)|(?:reduc\w*|improv\w*|decreas\w*|faster|speed\w*|cut|cuts|lower\w*|sav\w*|drop\w*)\s+(?:\w+\s+){{0,3}}?by\s+(?:~|about\s+|approximately\s+|roughly\s+|over\s+|up\s+to\s+)?{NUM}\s*%", re.I),
    # from/to measurements: "from 120ms to 40ms", "1.2s -> 0.3s"
    "fromto": re.compile(rf"\bfrom\s+~?{NUM}\s*{UNIT}\b\s*(?:down\s+|up\s+)?to\s+~?{NUM}\s*{UNIT}\b|{NUM}\s*{UNIT}\s*(?:->|→|=>|⟶)\s*{NUM}\s*{UNIT}\b", re.I),
    # Before/After labels
    "beforeafter": re.compile(r"^[ \t>*#|-]*(?:\*\*|__)?before(?:\*\*|__)?[ \t]*[:|]|\|[ \t]*before[ \t]*\|[^\n]*\|[ \t]*after[ \t]*\||(?:\*\*|__)before(?:[ \t]+\w+)?(?:\*\*|__)", re.I | re.M),
}
def text_flags(t):
    return {k: bool(r.search(t)) for k, r in RX.items()}
txt = (df["title"].fillna("") + "\n" + df["body"].fillna(""))
tf = pd.DataFrame([text_flags(t) for t in txt], index=df.index)
df["meas_text"] = tf.any(axis=1)

MERGE_MSG = re.compile(r"^\s*Merge (?:branch|pull request|remote-tracking|commit|.+ into )", re.I)
BENCH_FILE = re.compile(r"(?:^|/)(?:benches|benchmarks?|bench)(?:/|$)|bench(?:mark)?s?[_\-.]|[_\-.]bench(?:mark)?s?(?:\.|$)|benchmark", re.I)
c = cd[cd["pr_id"].isin(df["id"])].copy()
c = c[~c["message"].fillna("").str.match(MERGE_MSG)]
bench_prs = set(c.loc[c["filename"].fillna("").str.contains(BENCH_FILE), "pr_id"])
df["bench_file"] = df["id"].isin(bench_prs)
df["meas"] = df["meas_text"] | df["bench_file"]

# ---------------- competing-risks setup ----------------
def setup(cut):
    d = df.copy()
    d = d[d["created_at"] < cut]
    ev = np.where(d["merged_at"].notna() & (d["merged_at"] < cut), 1,
         np.where(d["closed_at"].notna() & (d["closed_at"] < cut), 2, 0))
    end = np.where(ev == 1, d["merged_at"], np.where(ev == 2, d["closed_at"], cut))
    t = (pd.to_datetime(end, utc=True) - d["created_at"]).dt.total_seconds().to_numpy() / 3600.0
    d = d.assign(ev=ev, t=t)
    return d

def aalen_johansen(t, ev, horizons):
    """CIF for cause 1 and 2; ties: all events at a time processed jointly, censorings after events."""
    t = np.asarray(t, float); ev = np.asarray(ev)
    ut = np.unique(t)
    n = len(t); S = 1.0; F1 = F2 = 0.0
    times, f1, f2 = [0.0], [0.0], [0.0]
    order = np.argsort(t); ts = t[order]; es = ev[order]
    at_risk = n; i = 0
    while i < n:
        j = i
        while j < n and ts[j] == ts[i]: j += 1
        d1 = np.sum(es[i:j] == 1); d2 = np.sum(es[i:j] == 2)
        if d1 + d2 > 0:
            F1 += S * d1 / at_risk; F2 += S * d2 / at_risk
            S *= 1 - (d1 + d2) / at_risk
            times.append(ts[i]); f1.append(F1); f2.append(F2)
        at_risk -= (j - i); i = j
    times = np.array(times); f1 = np.array(f1); f2 = np.array(f2)
    idx = np.searchsorted(times, horizons, side="right") - 1
    return f1[idx], f2[idx]

H = np.array([1, 24, 24 * 7, 24 * 30], float)
HN = ["1h", "24h", "7d", "30d"]
CUT = pd.Timestamp("2025-08-02 00:00", tz="UTC")
d = setup(CUT)

def group_est(d):
    out = {}
    for g, lab in [(True, "with"), (False, "without")]:
        s = d[d["meas"] == g]
        a, b = aalen_johansen(s["t"], s["ev"], H)
        out[lab] = {"merge": a, "closed": b, "open": 1 - a - b, "n": len(s)}
    return out

est = group_est(d)
res = {"n_cohort": int(len(df)), "n_analysis": int(len(d)), "n_repos": int(d["repo_id"].nunique()),
       "events": {"merged": int((d.ev == 1).sum()), "closed_unmerged": int((d.ev == 2).sum()), "open": int((d.ev == 0).sum())},
       "n_with": est["with"]["n"], "n_without": est["without"]["n"],
       "n_text_only": int(df["meas_text"].sum()), "n_bench_file": int(df["bench_file"].sum()),
       "rule_hits": {k: int(v) for k, v in tf.sum().items()},
       "closed_with_meas": int(((d.ev > 0) & d.meas).sum()),
       "closed_with_meas_merged": int(((d.ev == 1) & d.meas).sum()),
       "max_created": str(df["created_at"].max()), "max_closed": str(df["closed_at"].max())}
res["cif"] = {h: {"with_merge": 100 * est["with"]["merge"][k], "without_merge": 100 * est["without"]["merge"][k],
                  "diff": 100 * (est["with"]["merge"][k] - est["without"]["merge"][k])} for k, h in enumerate(HN)}
res["30d_closed"] = {"with": 100 * est["with"]["closed"][3], "without": 100 * est["without"]["closed"][3]}
res["30d_open"] = {"with": 100 * est["with"]["open"][3], "without": 100 * est["without"]["open"][3]}

# ---------------- repository-cluster bootstrap ----------------
rng = np.random.default_rng(20261127)
repos = d["repo_id"].unique()
grp = {r: g for r, g in d.groupby("repo_id")}
B = 2000; diffs = []
for b in range(B):
    samp = rng.choice(repos, size=len(repos), replace=True)
    bd = pd.concat([grp[r] for r in samp], ignore_index=True)
    if bd["meas"].sum() == 0 or (~bd["meas"]).sum() == 0:
        continue
    e = group_est(bd)
    diffs.append(100 * (e["with"]["merge"] - e["without"]["merge"]))
diffs = np.array(diffs)
lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
for k, h in enumerate(HN):
    res["cif"][h]["ci"] = [float(lo[k]), float(hi[k])]
res["bootstrap_valid_reps"] = int(len(diffs))

# ---------------- timing ----------------
m = d[d.ev == 1]
res["median_merge_min"] = float(np.median(m["t"]) * 60)
cl = d[d.ev > 0]; cu = d[d.ev == 2]
def timing(sub):
    a = sub.loc[sub["meas_text"], "t"]; b = sub.loc[~sub["meas_text"], "t"]
    return {"median_h_with": float(np.median(a)), "median_h_without": float(np.median(b)), "n_with": int(len(a)),
            "n_without": int(len(b)), "mw_p": float(mannwhitneyu(a, b, alternative="two-sided").pvalue)}
res["close_time_all_closed"] = timing(cl)
res["close_time_closed_unmerged"] = timing(cu)

# ---------------- cutoff sensitivity ----------------
d2 = setup(pd.Timestamp("2025-08-01 00:00", tz="UTC"))
e2 = group_est(d2)
chg = []
for g in ["with", "without"]:
    for q in ["merge", "closed", "open"]:
        chg.append(np.max(np.abs(e2[g][q] - est[g][q])) * 100)
res["cutoff_max_change_pp_merge_only"] = float(max(np.max(np.abs(e2[g]["merge"] - est[g]["merge"])) * 100 for g in ["with", "without"]))
res["cutoff_max_change_pp_any"] = float(max(chg))
res["cutoff_n_changed_status"] = int(((d2.set_index("id")["ev"] != d.set_index("id").loc[d2["id"], "ev"])).sum())
res["cutoff_n_dropped"] = int(len(d) - len(d2))

# ---------------- ties ----------------
evt = d.loc[d.ev > 0, "t"]
vc = evt.value_counts()
res["ties"] = {"tied_event_times": int((vc > 1).sum()), "events_in_ties": int(vc[vc > 1].sum()),
               "any_times_tied_incl_censor": int((d["t"].value_counts() > 1).sum())}

def conv(o):
    if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (np.ndarray, list)): return [conv(x) for x in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o
json.dump(conv(res), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=2)
print(json.dumps(conv(res), indent=2))

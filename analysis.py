#!/usr/bin/env python3
"""
Measurement evidence and merge outcomes in AI-generated performance pull requests.

Do agent-authored performance PRs that report measurements (benchmarks, timings,
speed-ups) or touch test files get merged more or less often than those that do not?

Data: AIDev (hao-li/AIDev on Hugging Face), pinned to the v3 release, which is the
AIDev-pop snapshot (33,596 PRs, repositories with >100 stars) used by the MSR 2026
performance papers (arXiv 2512.24630, 2512.21757). v3 is the last release that ships
`pr_task_type` (LLM Conventional-Commit labels, including "perf").

Run:   pip install -r requirements.txt
       python3 analysis.py           (downloads about 500 MB into ./data on first run)

This script is the source of record: every number in outputs/results.json comes from here.
Outputs: outputs/results.json, outputs/perf_prs_coded.csv, outputs/figure.png, and the
sample files in handcheck/ if they do not exist yet.
"""
import json, os, re, sys, math, warnings
warnings.filterwarnings("ignore", message="This pattern is interpreted")
import numpy as np
import pandas as pd

import cif

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "outputs")
HANDCHECK = os.path.join(HERE, "handcheck")
REV = "3ca0045773097b138b064550dfd6e72229f40bee"  # = tag v3 of hao-li/AIDev
BASE = f"https://huggingface.co/datasets/hao-li/AIDev/resolve/{REV}/"
FILES = ["pull_request", "repository", "pr_task_type", "pr_commit_details"]
SEED = 20261126        # hand-check sampling
BOOT_SEED = 20261127
N_BOOT = 2000


def download():
    import requests
    os.makedirs(DATA, exist_ok=True)
    for f in FILES:
        dst = os.path.join(DATA, f"v3_{f}.parquet")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            continue
        print("downloading", f, file=sys.stderr)
        with requests.get(BASE + f + ".parquet", stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(dst + ".part", "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        os.replace(dst + ".part", dst)


def P(f):
    return os.path.join(DATA, f"v3_{f}.parquet")


# ---------------------------------------------------------------- rules
# (1) keyword rule for "performance PR" (title only; used to cross-check the label)
PERF_TITLE = re.compile(
    r"\b(perf|performance|optimi[sz](?:e|es|ed|ing|ation|ations)|speed[\s-]?ups?|speeds? up|"
    r"faster|latency|throughput|memoi[sz]\w*|efficien(?:t|cy)|slow(?:ness|down)?)\b", re.I)

# (2) evidence-in-text rule (title + body). Any one component => text evidence.
UNIT_T = r"(?:ns|µs|μs|us|ms|s|sec|secs|seconds?|mins?|minutes?|hours?|h)"
UNIT_M = r"(?:b|kb|mb|gb|kib|mib|gib|bytes)"
NUM = r"~?\d+(?:[.,]\d+)?"
EVID_PATTERNS = {
    "bench_profile_vocab": re.compile(
        r"\b(benchmark\w*|bench(?:es|ed|ing)?|microbenchmark\w*|profil(?:ed|er|ers|ing)|cprofile|"
        r"flame\s?graphs?|timeit|hyperfine|pytest-benchmark|criterion|jmh|benchmarkdotnet|py-spy|"
        r"perf stat|lighthouse|tracemalloc|memory_profiler|valgrind|pprof)\b", re.I),
    # "2.5x faster", "3× speedup", "10x"
    "x_speedup": re.compile(r"\b" + NUM + r"\s?(?:x|×)(?=\W|$)(?!\d)", re.I),
    # "speedup of 30%", "30% faster", "reduced ... by 40%"
    "pct_change": re.compile(
        r"(" + NUM + r"\s?%\s?(?:faster|slower|quicker|speed\w*|reduction|decrease|improvement|less|fewer|"
        r"smaller|lower|drop|fewer|cut|gain|better))|"
        r"((?:reduc\w*|decreas\w*|improv\w*|faster|speed\w* up|cut\w*|drop\w*|lower\w*|sav\w*)\W+(?:\w+\W+){0,5}?"
        r"(?:by\s+)?" + NUM + r"\s?%)", re.I),
    # "3.2s -> 1.1s", "120 ms to 40 ms", "500MB → 200MB"
    "from_to_measure": re.compile(
        NUM + r"\s?(?:" + UNIT_T + "|" + UNIT_M + r")\b\s*(?:->|→|=>|to|vs\.?|down to)\s*" + NUM +
        r"\s?(?:" + UNIT_T + "|" + UNIT_M + r")\b", re.I),
    # before/after labels (tables or "Before: ... After: ...")
    "before_after_labels": re.compile(r"(\bbefore\b\s*[:|*].*\bafter\b\s*[:|*])|(\|\s*before\s*\|)", re.I | re.S),
}

# Test-code rule (v2, by FILE NAME). v1 also matched any file under tests/ etc.;
# the hand check showed v1 mostly picked up regenerated golden/expected-output files
# (one compiler repo), so v1 is kept only as a sensitivity check (ev_test_dir).
TEST_NAME = re.compile(
    r"(^|/)test_[^/]+$|(^|/)tests?\.[a-z0-9]+$|_tests?\.[a-z0-9]+$|\.(test|spec)\.[a-z0-9]+$|"
    r"(Test|Tests|Spec|IT)\.(java|kt|cs|swift|scala|php|groovy)$|_spec\.rb$|(^|/)conftest\.py$", re.I)
TEST_DIR = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs|testing|test_?data|e2e|cypress)/", re.I)
BENCH_PATH = re.compile(r"(^|/)(bench|benches|benchmarks?|perf)/|bench(mark)?[^/]*\.[a-z0-9]+$", re.I)


def text_evidence(title, body):
    t = f"{title or ''}\n{body or ''}"
    hits = {k: bool(p.search(t)) for k, p in EVID_PATTERNS.items()}
    return any(hits.values()), hits


# ---------------------------------------------------------------- stats helpers
def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def newcombe_diff(k1, n1, k2, n2):
    """Risk difference p1-p2 with Newcombe (Wilson-based) 95% CI."""
    p1, l1, u1 = wilson(k1, n1)
    p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def compare_groups(df, flag, label):
    from scipy import stats
    c = df[df.closed]
    e, ne = c[c[flag]], c[~c[flag]]
    k1, n1, k2, n2 = int(e.merged.sum()), len(e), int(ne.merged.sum()), len(ne)
    tab = np.array([[k1, n1 - k1], [k2, n2 - k2]])
    out = {"flag": flag, "label": label,
           "n_closed_with": n1, "n_closed_without": n2,
           "merged_with": k1, "merged_without": k2}
    p1 = wilson(k1, n1); p2 = wilson(k2, n2)
    out["merge_rate_with"] = {"p": p1[0], "ci95": [p1[1], p1[2]]}
    out["merge_rate_without"] = {"p": p2[0], "ci95": [p2[1], p2[2]]}
    d = newcombe_diff(k1, n1, k2, n2)
    out["risk_difference"] = {"d": d[0], "ci95": [d[1], d[2]]}
    if min(n1, n2) > 0:
        orr, fp = stats.fisher_exact(tab)
        chi2, cp, _, _ = stats.chi2_contingency(tab, correction=True)
        out["odds_ratio_unadjusted"] = orr
        out["fisher_p"] = fp
        out["chi2_yates"] = chi2
        out["chi2_p"] = cp
        out["phi"] = math.sqrt(stats.chi2_contingency(tab, correction=False)[0] / tab.sum())
    for name, sub, col in [("time_to_merge_h", c[c.merged], "ttm_h"),
                           ("time_to_close_h_all_closed", c, "ttc_h"),
                           ("time_to_close_h_unmerged", c[~c.merged], "ttc_h")]:
        a = sub[sub[flag]][col].dropna().values
        b = sub[~sub[flag]][col].dropna().values
        r = {"n_with": len(a), "n_without": len(b),
             "median_with": float(np.median(a)) if len(a) else None,
             "median_without": float(np.median(b)) if len(b) else None}
        if len(a) and len(b):
            u, mp = stats.mannwhitneyu(a, b, alternative="two-sided")
            r["mannwhitney_U"] = float(u); r["mannwhitney_p"] = float(mp)
            r["cliffs_delta"] = float(cliffs_delta(a, b))
        out[name] = r
    return out


def logit(df, flag, extra=(), complete_case=False):
    """Logistic regression of merge on an evidence flag among closed PRs, SEs clustered by repository.

    complete_case=True keeps only PRs that have file data. This is the model the paper reports.
    complete_case=False keeps every closed PR; the few without file data then enter with size 0
    (log_size = log10(0 + 1)), because `prepare` fills missing churn with zero.
    """
    import statsmodels.formula.api as smf
    c = df[df.closed].copy()
    if complete_case:
        c = c[c.has_file_data]
    c["ev"] = c[flag].astype(int)
    c["y"] = c.merged.astype(int)
    f = "y ~ ev + C(agent_g, Treatment('OpenAI_Codex')) + log_stars + log_size" + "".join(" + " + x for x in extra)
    c = c.dropna(subset=["log_stars"] + list(extra))   # log_size is never missing, see above
    m = smf.logit(f, data=c).fit(disp=0, cov_type="cluster", cov_kwds={"groups": c["repo_id"]})
    b, se = m.params["ev"], m.bse["ev"]
    return {"formula": f, "n": int(m.nobs), "n_repos": int(c.repo_id.nunique()),
            "sample": "closed PRs with file data" if complete_case else "all closed PRs (no file data => size 0)",
            "odds_ratio_evidence": float(np.exp(b)),
            "or_ci95": [float(np.exp(b - 1.959964 * se)), float(np.exp(b + 1.959964 * se))],
            "p_evidence": float(m.pvalues["ev"]),
            "all_odds_ratios": {k: float(np.exp(v)) for k, v in m.params.items()},
            "se": "cluster-robust by repository"}


# ---------------------------------------------------------------- build sample
def build():
    pr = pd.read_parquet(P("pull_request"))
    tt = pd.read_parquet(P("pr_task_type"), columns=["id", "type", "confidence"])
    repo = pd.read_parquet(P("repository"), columns=["id", "stars", "full_name"]).rename(columns={"id": "repo_id"})
    d = pr.merge(tt, on="id", how="left").merge(repo, on="repo_id", how="left")
    d["perf_label"] = d["type"].eq("perf")
    d["perf_kw_title"] = d["title"].fillna("").str.contains(PERF_TITLE)
    return d


def commit_features(ids):
    cd = pd.read_parquet(P("pr_commit_details"),
                         columns=["sha", "pr_id", "message", "filename", "status", "additions", "deletions"],
                         filters=[("pr_id", "in", list(ids))])
    n_raw = len(cd)
    # merge commits pull in unrelated upstream files -> drop them
    is_merge = cd["message"].fillna("").str.match(r"^Merge\b")
    cd = cd[~is_merge & cd["filename"].notna()].copy()
    live = cd["status"].isin(["added", "modified", "renamed"])
    cd["is_test"] = cd["filename"].str.contains(TEST_NAME) & live
    cd["is_test_dir"] = (cd["filename"].str.contains(TEST_DIR) | cd["filename"].str.contains(TEST_NAME)) & live
    cd["is_bench"] = cd["filename"].str.contains(BENCH_PATH) & cd["status"].isin(["added", "modified", "renamed"])
    g = cd.groupby("pr_id")
    feats = pd.DataFrame({
        "test_file_touched": g["is_test"].any(),
        "test_dir_touched": g["is_test_dir"].any(),
        "bench_file_touched": g["is_bench"].any(),
        "n_files": g["filename"].nunique(),
        "churn": g["additions"].sum() + g["deletions"].sum(),
    })
    info = {"commit_detail_rows_raw": int(n_raw), "rows_after_dropping_merge_commits": int(len(cd)),
            "prs_with_file_data": int(len(feats))}
    return feats, info


def prepare(d, mask):
    s = d[mask].copy()
    feats, info = commit_features(set(s.id))
    s = s.merge(feats, left_on="id", right_index=True, how="left")
    s["has_file_data"] = s["n_files"].notna()
    for c in ["test_file_touched", "test_dir_touched", "bench_file_touched"]:
        s[c] = s[c].astype("boolean").fillna(False).astype(bool)
    te = [text_evidence(t, b) for t, b in zip(s.title, s.body)]
    s["ev_text"] = [x[0] for x in te]
    for k in EVID_PATTERNS:
        s["ev_" + k] = [x[1][k] for x in te]
    s["ev_measure"] = s.ev_text | s.bench_file_touched
    s["ev_test"] = s.test_file_touched
    s["ev_any"] = s.ev_measure | s.ev_test
    s["ev_test_dir"] = s.test_dir_touched                       # sensitivity: v1 directory-based rule
    s["ev_any_dir"] = s.ev_measure | s.ev_test_dir
    s["closed"] = s["state"].eq("closed")
    s["merged"] = s["merged_at"].notna()
    ct = pd.to_datetime(s.created_at, utc=True)
    s["ttm_h"] = (pd.to_datetime(s.merged_at, utc=True) - ct).dt.total_seconds() / 3600
    s["ttc_h"] = (pd.to_datetime(s.closed_at, utc=True) - ct).dt.total_seconds() / 3600
    s["agent_g"] = s.agent.replace({"Claude_Code": "Cursor+Claude_Code", "Cursor": "Cursor+Claude_Code"})
    s["log_stars"] = np.log10(s.stars.clip(lower=1))
    s["log_size"] = np.log10(s.churn.fillna(0) + 1)
    s["log_body_len"] = np.log10(s.body.fillna("").str.len() + 1)
    return s, info


# ---------------------------------------------------------------- hand check
HAND_FILE = os.path.join(HANDCHECK, "handcheck_labels.csv")
HAND2_FILE = os.path.join(HANDCHECK, "handcheck2_labels.csv")


def handcheck_sample(s):
    """Stratified sample: 20 rule-positive, 20 rule-negative for ev_measure (text/bench rule)."""
    rng = np.random.RandomState(SEED)
    pos = s[s.ev_measure].sample(20, random_state=rng)
    neg = s[~s.ev_measure].sample(20, random_state=rng)
    return pd.concat([pos, neg])


def handcheck_sample2(s, exclude):
    """Fresh sample for the revised (v2) test rule: 10 rule-positive, 10 rule-negative."""
    rng = np.random.RandomState(SEED + 1)
    r = s[~s.id.isin(exclude)]
    return pd.concat([r[r.ev_test].sample(10, random_state=rng), r[~r.ev_test].sample(10, random_state=rng)])


def handcheck_eval(s):
    if not os.path.exists(HAND_FILE):
        return None
    h = pd.read_csv(HAND_FILE)
    m = h.merge(s[["id", "ev_measure", "ev_test", "ev_any"]], on="id", how="left")
    res = {"n": int(len(m)), "rater": "single rater (Claude, reading title+body+file list); not independent human coding"}
    # measurement evidence (stratified 20/20 on ev_measure)
    pos, neg = m[m.ev_measure], m[~m.ev_measure]
    tp = int(pos.llm_measure.sum()); fp = int(len(pos) - tp)
    fn_s = int(neg.llm_measure.sum()); tn_s = int(len(neg) - fn_s)
    prec = tp / len(pos)
    # weight negatives up to population to estimate recall
    N_pos, N_neg = int(s.ev_measure.sum()), int((~s.ev_measure).sum())
    est_tp = prec * N_pos
    est_fn = (fn_s / len(neg)) * N_neg
    res["measure"] = {"rule_pos_sampled": int(len(pos)), "true_pos": tp, "false_pos": fp,
                      "rule_neg_sampled": int(len(neg)), "false_neg": fn_s, "true_neg": tn_s,
                      "precision": prec, "precision_ci95": list(wilson(tp, len(pos))[1:]),
                      "npv": tn_s / len(neg),
                      "recall_est_population_weighted": est_tp / (est_tp + est_fn) if (est_tp + est_fn) else None,
                      "population_rule_pos": N_pos, "population_rule_neg": N_neg}
    # test-file rules on the same 40 (not stratified on the test rule)
    def agree(col):
        tt = m.copy(); tt["h"] = tt.llm_test.astype(bool); tt["r"] = tt[col].astype(bool)
        tp = int((tt.r & tt.h).sum()); fp = int((tt.r & ~tt.h).sum()); fn = int((~tt.r & tt.h).sum())
        return {"n": int(len(tt)), "rule_pos": tp + fp, "true_pos": tp, "false_pos": fp, "false_neg": fn,
                "agreement": float((tt.r == tt.h).mean()),
                "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}
    m = m.merge(s[["id", "ev_test_dir"]], on="id", how="left")
    res["test_v1_dir_rule_on_sample1"] = agree("ev_test_dir")
    res["test_v2_name_rule_on_sample1_in_sample"] = agree("ev_test")
    # fresh validation sample for the v2 test rule (drawn after the rule was revised)
    if os.path.exists(HAND2_FILE):
        h2 = pd.read_csv(HAND2_FILE).merge(s[["id", "ev_test"]], on="id", how="left")
        pos, neg = h2[h2.ev_test], h2[~h2.ev_test]
        tp = int(pos.llm_test.sum()); fn = int(neg.llm_test.sum())
        prec = tp / len(pos); fnr = fn / len(neg)
        Np, Nn = int(s.ev_test.sum()), int((~s.ev_test).sum())
        res["test_v2_name_rule_fresh_sample2"] = {
            "rule_pos_sampled": int(len(pos)), "true_pos": tp, "rule_neg_sampled": int(len(neg)), "false_neg": fn,
            "precision": prec, "precision_ci95": list(wilson(tp, len(pos))[1:]), "npv": 1 - fnr,
            "recall_est_population_weighted": (prec * Np) / (prec * Np + fnr * Nn) if (prec * Np + fnr * Nn) else None}
        # where do the false positives come from? split rule positives by top repo
        top = s[s.closed].full_name.value_counts().index[0]
        both = pd.concat([m[["id", "ev_test", "llm_test"]], h2[["id", "ev_test", "llm_test"]]])
        both = both.merge(s[["id", "full_name"]], on="id")
        rp = both[both.ev_test.astype(bool)]
        res["test_v2_rule_positives_both_samples_by_repo"] = {
            "top_repo": top,
            "in_top_repo": {"n": int((rp.full_name == top).sum()), "true": int(rp[rp.full_name == top].llm_test.sum())},
            "other_repos": {"n": int((rp.full_name != top).sum()), "true": int(rp[rp.full_name != top].llm_test.sum())}}
    return res


def figure(s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = s[s.closed]
    groups = ["All", "OpenAI_Codex", "Devin", "Copilot", "Cursor+Claude_Code"]
    panels = [("ev_any", "A. Any evidence (measurement, benchmark file, or test file)"),
              ("ev_measure", "B. Measurement/benchmark evidence only")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    w = 0.36
    cols = {True: "#2a6f97", False: "#c9ced6"}
    for ax, (flag, title) in zip(axes, panels):
        for i, g in enumerate(groups):
            sub = c if g == "All" else c[c.agent_g == g]
            for j, ev in enumerate([False, True]):
                x = sub[sub[flag] == ev]
                if len(x) == 0:
                    continue
                p, lo, hi = wilson(int(x.merged.sum()), len(x))
                xpos = i + (j - 0.5) * w
                ax.bar(xpos, p, w * 0.92, color=cols[ev], edgecolor="#333" if ev else "#888", linewidth=0.6,
                       label=("Evidence present" if ev else "No evidence") if i == 0 else None)
                ax.errorbar(xpos, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor="#222", capsize=3, lw=1)
                ax.text(xpos, 0.02, f"n={len(x)}", ha="center", va="bottom", fontsize=6.5,
                        color="white" if ev else "#333")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(["All", "Codex", "Devin", "Copilot", "Cursor +\nClaude Code"], fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#eee"); ax.set_axisbelow(True)
    axes[0].set_ylabel("Merge rate among closed PRs (95% Wilson CI)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.suptitle("Agent-authored 'perf' PRs in AIDev v3 (AIDev-pop): merge rate by evidence and agent", fontsize=10.5)
    fig.text(0.01, 0.005, "Rules in analysis.py. Claude Code has only 3 perf PRs, so it is pooled with Cursor. "
             "35% of closed PRs come from one repository (mochilang/mochi).", fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path)


# ---------------------------------------------------------------- result sections
MAIN_FLAGS = [
    ("ev_any", "any evidence (measurement OR benchmark file OR test file)"),
    ("ev_measure", "measurement/benchmark evidence (text rule OR benchmark file)"),
    ("ev_test", "test file added/modified (v2 file-name rule)"),
    ("ev_any_dir", "sensitivity: any evidence with v1 directory-based test rule"),
]


def cohort_summary(d, s, info):
    """Dataset, how the performance cohort is identified, and how common each kind of evidence is."""
    c = s[s.closed]
    n_lab, n_kw = int(d.perf_label.sum()), int(d.perf_kw_title.sum())
    both = int((d.perf_label & d.perf_kw_title).sum())
    return {
        "dataset": {"source": "hf://datasets/hao-li/AIDev", "revision": REV, "tag": "v3",
                    "n_prs_aidev_pop": int(len(d)), "created_range": [d.created_at.min(), d.created_at.max()]},
        "perf_identification": {
            "n_perf_label": n_lab, "n_title_keyword": n_kw, "n_both": both,
            "share_of_label_matched_by_keyword": both / n_lab,
            "share_of_keyword_that_is_labelled_perf": both / n_kw,
            "keyword_regex": PERF_TITLE.pattern,
            "label_type_of_keyword_only_prs": d[d.perf_kw_title & ~d.perf_label]["type"].value_counts().to_dict()},
        "commit_data": info,
        "sample": {"n_perf": int(len(s)), "n_open_excluded": int((~s.closed).sum()), "n_closed": int(len(c)),
                   "n_merged": int(c.merged.sum()), "n_closed_unmerged": int((~c.merged).sum()),
                   "n_repos": int(s.repo_id.nunique()),
                   "by_agent": s.groupby("agent").agg(n=("id", "size"), closed=("closed", "sum"),
                                                      merged=("merged", "sum")).astype(int).to_dict("index"),
                   "prs_without_file_data": int((~s.has_file_data).sum())},
        "evidence_prevalence_closed": {k: int(c[k].sum()) for k in
                                       ["ev_any", "ev_measure", "ev_text", "bench_file_touched", "ev_test"] +
                                       ["ev_" + k for k in EVID_PATTERNS]},
        "evidence_overlap_closed": pd.crosstab(c.ev_measure, c.ev_test).to_dict(),
        "overall_merge_rate_closed": dict(zip(["p", "lo", "hi"], wilson(int(c.merged.sum()), len(c)))),
    }


def merge_rates_by_agent(s, flag):
    by = {}
    for g, sub in s.groupby("agent_g"):
        cc = sub[sub.closed]
        row = {}
        for ev in [True, False]:
            x = cc[cc[flag] == ev]
            p = wilson(int(x.merged.sum()), len(x))
            row["with" if ev else "without"] = {"n": len(x), "merged": int(x.merged.sum()), "p": p[0], "ci95": [p[1], p[2]]}
        e, ne = row["with"], row["without"]
        row["risk_difference"] = list(newcombe_diff(e["merged"], e["n"], ne["merged"], ne["n"])) if min(e["n"], ne["n"]) else None
        by[g] = row
    return by


def rq1_rq2(s):
    """RQ1 (measurement evidence) and RQ2 (test-file evidence): merge rates and all-cases models."""
    c = s[s.closed]
    R = {"comparisons": {f: compare_groups(s, f, lab) for f, lab in MAIN_FLAGS}, "logit": {}}
    for f in ["ev_any", "ev_measure", "ev_test"]:
        R["logit"][f] = logit(s, f)
        R["logit"][f + "_plus_bodylen"] = logit(s, f, extra=("log_body_len",))
    R["by_agent_ev_any"] = merge_rates_by_agent(s, "ev_any")
    R["by_agent_ev_measure"] = merge_rates_by_agent(s, "ev_measure")
    R["by_agent_ev_test"] = merge_rates_by_agent(s, "ev_test")
    m_ = c[c.merged]
    R["merge_speed_context"] = {"median_time_to_merge_h": float(m_.ttm_h.median()),
                                "share_merged_within_10min": float((m_.ttm_h <= 1 / 6).mean()),
                                "share_merged_within_1h": float((m_.ttm_h <= 1).mean()),
                                "median_time_to_close_unmerged_h": float(c[~c.merged].ttc_h.median())}
    R["evidence_rate_by_agent_closed"] = c.groupby("agent_g")[["ev_any", "ev_measure", "ev_test"]].mean().to_dict("index")
    return R


def rq4_sensitivity(d, s):
    """RQ4: drop the dominant repository, leave one repository out, and widen the cohort."""
    c = s[s.closed]
    R = {}

    top = c.full_name.value_counts()
    in_top = s.closed & (s.full_name == top.index[0])
    s_x = s[s.full_name != top.index[0]]
    excl = {"repo": top.index[0], "n_closed_in_top_repo": int(top.iloc[0]),
            "top_repo_merge_rate": float(s[in_top].merged.mean()),
            "top_repo_ev_any_rate": float(s[in_top].ev_any.mean()),
            "n_closed_remaining": int(s_x.closed.sum())}
    for f in ["ev_any", "ev_measure", "ev_test"]:
        excl[f] = compare_groups(s_x, f, f)
        excl["logit_" + f] = logit(s_x, f)
    excl["logit_complete_case_ev_measure"] = logit(s_x, "ev_measure", complete_case=True)
    R["sensitivity_excluding_top_repo"] = excl

    rds = []
    for repo in c.full_name.dropna().unique():
        cc = c[c.full_name != repo]
        e, ne = cc[cc.ev_measure], cc[~cc.ev_measure]
        rds.append((newcombe_diff(int(e.merged.sum()), len(e), int(ne.merged.sum()), len(ne))[0], repo))
    rds.sort()
    R["sensitivity_leave_one_repo_out_ev_measure_rd"] = {"min": rds[0][0], "min_repo": rds[0][1],
                                                         "max": rds[-1][0], "max_repo": rds[-1][1]}
    R["top_repos_among_measure_positive_closed"] = c[c.ev_measure].full_name.value_counts().head(5).to_dict()

    s2, _ = prepare(d, d.perf_label | d.perf_kw_title)
    R["sensitivity_broader_sample"] = {"definition": "perf label OR title keyword (keyword-only PRs not validated)",
                                       "n": int(len(s2)), "n_closed": int(s2.closed.sum()),
                                       "ev_any": compare_groups(s2, "ev_any", "any"),
                                       "ev_measure": compare_groups(s2, "ev_measure", "measure"),
                                       "logit_ev_any": logit(s2, "ev_any"),
                                       "logit_ev_measure": logit(s2, "ev_measure"),
                                       "logit_complete_case_ev_measure": logit(s2, "ev_measure", complete_case=True)}
    return R


def complete_case_models(s):
    """The paper's adjusted models: closed PRs that have file data."""
    return {f: logit(s, f, complete_case=True) for f in ["ev_measure", "ev_text", "ev_test", "ev_any", "ev_test_dir"]}


def rq3_merge_incidence(s):
    """RQ3: cumulative merge incidence over time on all PRs, with closing unmerged as a competing event."""
    hours, event = cif.event_times(s)
    assert (hours >= 0).all()
    overall = cif.aalen_johansen(hours, event)[-1]
    R = {"estimator": "Aalen-Johansen; open PRs censored at the cutoff",
         "cutoff": cif.CUTOFF.isoformat(), "horizons_h": list(cif.HORIZONS_H), "n": int(len(s)),
         "events": {"merged": int((event == cif.MERGED).sum()),
                    "closed_unmerged": int((event == cif.CLOSED_UNMERGED).sum()),
                    "open": int((event == cif.OPEN).sum())},
         "median_followup_days_open": float(np.median(hours[event == cif.OPEN]) / 24),
         "overall_at_end_pct": {"merged": overall[2] * 100, "closed_unmerged": overall[3] * 100,
                                "open": overall[1] * 100}}
    for flag in ["ev_measure", "ev_text"]:
        m = s[flag].to_numpy(dtype=bool)
        with_ev, without = cif.merge_incidence(hours, event, m), cif.merge_incidence(hours, event, ~m)
        R[flag] = {"n_with": int(m.sum()), "n_without": int((~m).sum()),
                   "merge_incidence_pct_with": with_ev, "merge_incidence_pct_without": without,
                   "gap_points": [a - b for a, b in zip(with_ev, without)]}
        for name, mask in [("with", m), ("without", ~m)]:
            row = cif.at(cif.aalen_johansen(hours[mask], event[mask]), 720)
            R[flag]["at_30d_pct_" + name] = {"closed_unmerged": row[3] * 100, "open": row[1] * 100}
    R["ev_measure"]["gap_ci95_repo_cluster_bootstrap"] = cif.cluster_bootstrap_gap(
        hours, event, s.ev_measure.to_numpy(dtype=bool), s.repo_id.to_numpy(), N_BOOT, BOOT_SEED)
    R["ev_measure"]["bootstrap"] = {"replicates": N_BOOT, "seed": BOOT_SEED, "resampling_unit": "repository"}
    return R


def write_sample_once(sample, path):
    """Write a hand-check sample only if it does not exist yet.

    The label files are keyed to these samples. Redrawing after a rule change would silently
    replace the PRs that were labelled, so an existing sample is kept and any mismatch reported.
    """
    name = os.path.basename(path)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sample.to_csv(path, index=False)
        return "written"
    if set(pd.read_csv(path).id) == set(sample.id):
        return "kept; matches what the current rules would draw"
    print(f"WARNING: {name} was drawn under different rules and has been kept. "
          f"Delete it (and its labels) to redraw.", file=sys.stderr)
    return "kept; DIFFERS from what the current rules would draw"


def handcheck(s):
    hs = handcheck_sample(s)
    cols = ["id", "agent", "html_url", "title", "ev_measure", "ev_test", "ev_text", "bench_file_touched",
            "test_file_touched"] + ["ev_" + k for k in EVID_PATTERNS]
    hs2 = handcheck_sample2(s, set(hs.id))
    files = {"handcheck_sample.csv": write_sample_once(hs[cols], os.path.join(HANDCHECK, "handcheck_sample.csv")),
             "handcheck2_sample.csv": write_sample_once(
                 hs2[["id", "agent", "html_url", "title", "ev_test", "ev_test_dir"]],
                 os.path.join(HANDCHECK, "handcheck2_sample.csv"))}
    res = handcheck_eval(s)
    if res is not None:
        res["sample_files"] = files
    return res


def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (o != o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    download()
    d = build()
    s, info = prepare(d, d.perf_label)

    R = cohort_summary(d, s, info)
    R.update(rq1_rq2(s))
    R.update(rq4_sensitivity(d, s))
    R["handcheck"] = handcheck(s)
    R["logit_complete_case"] = complete_case_models(s)
    R["rq3_merge_incidence"] = rq3_merge_incidence(s)
    R = to_json(R)

    os.makedirs(OUT, exist_ok=True)
    figure(s, os.path.join(OUT, "figure.png"))
    s.drop(columns=["body"]).to_csv(os.path.join(OUT, "perf_prs_coded.csv"), index=False)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(R, fh, indent=2)
    print(json.dumps({k: R[k] for k in ["sample", "evidence_prevalence_closed", "overall_merge_rate_closed"]}, indent=1))


if __name__ == "__main__":
    main()

import os
"""Independent reproduction of RQ4 robustness checks (Table 4) from the AIDev v3 perf-PR paper.
Built only from the paper's method description and the raw AIDev v3 parquet files."""
import re, json
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import fisher_exact

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', '')
OUT = os.path.dirname(os.path.abspath(__file__)) + '/'

pr = pd.read_parquet(D + 'v3_pull_request.parquet')
tt = pd.read_parquet(D + 'v3_pr_task_type.parquet')[['id', 'type']]
repo = pd.read_parquet(D + 'v3_repository.parquet')[['id', 'full_name', 'stars']].rename(columns={'id': 'repo_id'})
pr = pr.merge(tt, on='id', how='left').merge(repo, on='repo_id', how='left')

KW = re.compile(r"\b(perf|performance|optimi[sz](?:e|es|ed|ing|ation|ations)|speed[\s-]?ups?|speeds? up|faster|latency|"
                r"throughput|memoi[sz]\w*|efficien(?:t|cy)|slow(?:ness|down)?)\b", re.I)
pr['perf'] = pr['type'].eq('perf')
pr['kw'] = pr['title'].fillna('').str.contains(KW)
pr['broad'] = pr['perf'] | pr['kw']
cohort = pr[pr['broad']].copy()

# ---------------- measurement-evidence text rules ----------------
UNIT = r"(?:ns|µs|μs|us|ms|s|sec|secs|seconds?|mins?|minutes?|h|hours?|[kmg]i?b|bytes?|ops/s|req/s|rps|qps|fps|it/s)"
NUM = r"\d+(?:[.,]\d+)?"
TEXT_RULES = {
    'vocab': re.compile(r"\b(benchmark(?:s|ed|ing)?|bench(?:es|marks?)?\b|profil(?:e|ed|ing|er)|flame ?graphs?|hyperfine|"
                        r"criterion|timeit|perf stat|cprofile|py-spy|pprof|valgrind|callgrind|ns/op|ops/sec|op/s)\b", re.I),
    'nx': re.compile(rf"\b{NUM}\s*(?:x|×|times)\s*(?:faster|speed-?ups?|quicker|improvement|fewer|less|smaller|reduction)\b|"
                     rf"\bspeed-?up\s+(?:of\s+)?(?:~|≈)?{NUM}\s*(?:x|×)", re.I),
    'pct': re.compile(rf"{NUM}\s*%\s*(?:faster|slower|quicker|speed-?ups?|improvement|reduction|decrease|increase|less|fewer|"
                      rf"lower|higher|smaller|of (?:the )?(?:time|runtime|memory|cpu))|"
                      rf"(?:reduc\w*|improv\w*|cut|decreas\w*|speed\w*|lower\w*|faster)\s+(?:\w+\s+){{0,4}}by\s+(?:~|≈|about\s+)?{NUM}\s*%",
                      re.I),
    'fromto': re.compile(rf"\bfrom\s+(?:~|≈|about\s+)?{NUM}\s*{UNIT}\b.{{0,40}}?\bto\s+(?:~|≈|about\s+)?{NUM}\s*{UNIT}\b|"
                         rf"{NUM}\s*{UNIT}\s*(?:→|->|=>)\s*{NUM}\s*{UNIT}", re.I | re.S),
    'beforeafter': re.compile(r"(?im)^\s*(?:[-*>|#]+\s*)?(?:\*\*|__)?\s*before\s*(?:\*\*|__)?\s*[:|]"
                              r"|\|\s*before\s*\|\s*after\s*\|"),
}
BENCH_FILE = re.compile(r"(^|/)(benches|benchmarks?|bench)(/|$)|bench(mark)?[^/]*\.\w+$|_bench(mark)?\.\w+$", re.I)


def text_evidence(t):
    return any(r.search(t) for r in TEXT_RULES.values())


cohort['text'] = (cohort['title'].fillna('') + '\n' + cohort['body'].fillna(''))
cohort['ev_text'] = cohort['text'].map(text_evidence)

# ---------------- commit details (non-merge commits) ----------------
ids = set(cohort['id'])
cd = pd.read_parquet(D + 'v3_pr_commit_details.parquet',
                     columns=['sha', 'pr_id', 'message', 'filename', 'additions', 'deletions'],
                     filters=[('pr_id', 'in', list(ids))])
MERGE_MSG = re.compile(r"^Merge (branch|pull request|remote-tracking branch|.* into )", re.I)
cd = cd[~cd['message'].fillna('').str.match(MERGE_MSG)]
has_files = set(cd.loc[cd['filename'].notna(), 'pr_id'])
cdf = cd[cd['filename'].notna()].drop_duplicates(['pr_id', 'sha', 'filename'])
size = cdf.groupby('pr_id')[['additions', 'deletions']].sum().sum(axis=1)
bench = cdf[cdf['filename'].str.contains(BENCH_FILE)].groupby('pr_id').size()
cohort['has_files'] = cohort['id'].isin(has_files)
cohort['churn'] = cohort['id'].map(size).fillna(0)
cohort['ev_bench'] = cohort['id'].isin(bench.index)
cohort['ev_meas'] = cohort['ev_text'] | cohort['ev_bench']

cohort['merged'] = cohort['merged_at'].notna().astype(int)
cohort['closed'] = cohort['state'].eq('closed')
cohort['agent_g'] = cohort['agent'].replace({'Claude_Code': 'ClaudeCursor', 'Cursor': 'ClaudeCursor'})
cohort['lstars'] = np.log10(cohort['stars'].fillna(0) + 1)  # stars >100 in POP; +1 is harmless
cohort['lsize'] = np.log10(cohort['churn'] + 1)


def rate_diff(d, ev):
    a = d[d[ev]]; b = d[~d[ev]]
    ra, rb = a['merged'].mean(), b['merged'].mean()
    p = fisher_exact([[a.merged.sum(), len(a) - a.merged.sum()], [b.merged.sum(), len(b) - b.merged.sum()]])[1]
    return dict(with_n=int(len(a)), with_merged=int(a.merged.sum()), without_n=int(len(b)),
                without_merged=int(b.merged.sum()), rate_with=round(100 * ra, 1), rate_without=round(100 * rb, 1),
                diff_pp=round(100 * (ra - rb), 1), fisher_p=float(p))


def logit(d, ev):
    d = d[d['closed'] & d['has_files']].copy()
    X = pd.DataFrame({'ev': d[ev].astype(float), 'lstars': d['lstars'], 'lsize': d['lsize']}, index=d.index)
    for g in ['Devin', 'Copilot', 'ClaudeCursor']:
        if (d['agent_g'] == g).sum() > 0:
            X['ag_' + g] = (d['agent_g'] == g).astype(float)
    X = sm.add_constant(X)
    grp = pd.factorize(d['repo_id'])[0]
    m = sm.Logit(d['merged'], X).fit(disp=0, cov_type='cluster', cov_kwds={'groups': grp})
    b, se = m.params['ev'], m.bse['ev']
    return dict(n=int(len(d)), repos=int(d['repo_id'].nunique()), OR=round(float(np.exp(b)), 3),
                ci=[round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)],
                p=round(float(m.pvalues['ev']), 4))


# Expanded variant (sensitivity of our own classifier): adds >=2 timed quantities, bare 'Nx' multipliers,
# 'before and after', and 'timing(s)' vocabulary.
EXTRA = [re.compile(rf"(?:{NUM}\s*(?:ns|µs|μs|us|ms|s|sec|seconds?)\b.*?){{2,}}", re.I | re.S),
         re.compile(rf"\b{NUM}\s*[x×]\b(?!\s*\d)", re.I),
         re.compile(r"before\s*(?:and|/|&)\s*after|\btimings?\b", re.I)]
cohort['ev_text_x'] = cohort['ev_text'] | cohort['text'].map(lambda t: any(r.search(t) for r in EXTRA))
cohort['ev_meas_x'] = cohort['ev_text_x'] | cohort['ev_bench']

res = {}
perf = cohort[cohort['perf']]
pc = perf[perf['closed']]
res['main_cohort'] = dict(n_prs=int(len(perf)), closed=int(len(pc)), closed_with_files=int((pc.has_files).sum()),
                          repos=int(perf.repo_id.nunique()))
res['main_measurement'] = dict(rates=rate_diff(pc, 'ev_meas'), model=logit(perf, 'ev_meas'))

# 1. text-only
res['check1_text_only'] = dict(rates=rate_diff(pc, 'ev_text'), model=logit(perf, 'ev_text'))

# 2. exclude mochi
nm = perf[perf['full_name'] != 'mochilang/mochi']
res['check2_excl_mochi'] = dict(mochi_closed=int((pc.full_name == 'mochilang/mochi').sum()),
                                rates=rate_diff(nm[nm.closed], 'ev_meas'), model=logit(nm, 'ev_meas'),
                                text_only_model=logit(nm, 'ev_text'))

# 3. leave one repo out
loo = []
for r in sorted(pc['repo_id'].unique()):
    d = pc[pc['repo_id'] != r]
    rd = rate_diff(d, 'ev_meas')
    loo.append(dict(repo=pc.loc[pc.repo_id == r, 'full_name'].iloc[0], diff_pp=rd['diff_pp']))
loo_df = pd.DataFrame(loo)
lo_or = []
for r in sorted(pc['repo_id'].unique()):
    try:
        lo_or.append(logit(perf[perf['repo_id'] != r], 'ev_meas')['OR'])
    except Exception:
        pass
res['check3_loo'] = dict(n_runs=int(len(loo_df)), diff_min=float(loo_df.diff_pp.min()),
                         diff_max=float(loo_df.diff_pp.max()),
                         repo_at_max=loo_df.loc[loo_df.diff_pp.idxmax(), 'repo'],
                         repo_at_min=loo_df.loc[loo_df.diff_pp.idxmin(), 'repo'],
                         ever_nonnegative=bool((loo_df.diff_pp >= 0).any()),
                         OR_min=float(min(lo_or)), OR_max=float(max(lo_or)), OR_ever_ge1=bool(max(lo_or) >= 1))

# 4. broader cohort
bc = cohort[cohort['closed']]
res['check4_broad'] = dict(cohort_size=int(len(cohort)), added_by_keyword=int((~cohort.perf).sum()),
                           closed=int(len(bc)), closed_with_files=int(bc.has_files.sum()),
                           repos=int(cohort.repo_id.nunique()),
                           rates=rate_diff(bc, 'ev_meas'), model=logit(cohort, 'ev_meas'),
                           text_only_model=logit(cohort, 'ev_text'))

res['expanded_classifier_variant'] = dict(
    main=dict(rates=rate_diff(pc, 'ev_meas_x'), model=logit(perf, 'ev_meas_x')),
    text_only=logit(perf, 'ev_text_x'),
    excl_mochi=logit(nm, 'ev_meas_x'),
    broad=dict(rates=rate_diff(bc, 'ev_meas_x'), model=logit(cohort, 'ev_meas_x')),
    loo_diff_range=[float(min(rate_diff(pc[pc.repo_id != r], 'ev_meas_x')['diff_pp'] for r in pc.repo_id.unique())),
                    float(max(rate_diff(pc[pc.repo_id != r], 'ev_meas_x')['diff_pp'] for r in pc.repo_id.unique()))])
_c = cohort.copy(); _c['has_files'] = True
res['check4_broad']['model_all_514_closed_incl_no_file_data'] = dict(main=logit(_c, 'ev_meas'), expanded=logit(_c, 'ev_meas_x'))
res['rule_hits_main_closed'] = {k: int(pc['text'].str.contains(v).sum()) for k, v in TEXT_RULES.items()}
res['rule_hits_main_closed']['bench_file'] = int(pc['ev_bench'].sum())

json.dump(res, open(OUT + 'results.json', 'w'), indent=2, default=str)
print(json.dumps(res, indent=2, default=str))

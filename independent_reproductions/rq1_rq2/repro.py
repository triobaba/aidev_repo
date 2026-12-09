import os
import warnings; warnings.filterwarnings('ignore')
"""Independent reproduction of RQ1/RQ2 (Tables 1-2) of Babalola, AIDev perf PRs.
Built from the paper's method text only."""
import json, re
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', '')
OUT = os.path.dirname(os.path.abspath(__file__)) + '/'

pr = pd.read_parquet(D + 'v3_pull_request.parquet')
tt = pd.read_parquet(D + 'v3_pr_task_type.parquet')
repo = pd.read_parquet(D + 'v3_repository.parquet')
c = pr[pr.id.isin(tt.loc[tt.type == 'perf', 'id'])].copy()
c['merged'] = c.merged_at.notna()
c['closed'] = c.state == 'closed'
c = c.merge(repo[['id', 'full_name', 'stars']].rename(columns={'id': 'repo_id'}), on='repo_id', how='left')

# Commit-detail rows for the 340 PRs. The original run read a local extract, cd_perf.parquet,
# which is not part of the package; without it the same rows are read from the full table.
if os.path.exists(OUT + 'cd_perf.parquet'):
    cd = pd.read_parquet(OUT + 'cd_perf.parquet')
else:
    cd = pd.read_parquet(D + 'v3_pr_commit_details.parquet', filters=[('pr_id', 'in', list(c.id))])
# non-merge commit: message does not start with "Merge " (no parent list in the data)
cd['is_merge'] = cd.message.fillna('').str.match(r'^Merge (branch|pull request|remote-tracking|commit|\S+ into|origin)', case=False) \
    | cd.message.fillna('').str.match(r'^Merge ', case=True)
nm = cd[~cd.is_merge & cd.filename.notna()].copy()

# ---------- text rules ----------
TEXT_RULES = {
    'bench_vocab': r'\b(benchmark\w*|bench(?:es)?\b|profil(?:e|ed|er|ing)\b|flame ?graph|perf(?:ormance)? (?:test|measurement)s?|hyperfine|pytest-benchmark|criterion|timeit|jmh|cProfile|pprof|py-spy|perf stat|microbenchmark\w*)',
    'speedup': r'(\b\d+(?:\.\d+)?\s?[x×]\s?(?:faster|speed-?up|improvement|quicker|slower|less|fewer|reduction)|\bspeed-?up of \d|\b\d+(?:\.\d+)?[x×] (?:speed|perf))',
    'percent': r'(\b\d+(?:\.\d+)?\s?%\s*(?:faster|slower|speed-?up|improvement|reduction|less|fewer|decrease|increase|lower|higher|quicker|of (?:the )?(?:time|runtime|latency|memory|cpu))|(?:reduc\w+|improv\w+|decreas\w+|cut\w*|speed\w*|lower\w*|sav\w+)\s+(?:\w+\s+){0,4}by\s+~?\d+(?:\.\d+)?\s?%)',
    'from_to': r'\bfrom\s+~?\d+(?:\.\d+)?\s?(?:ns|µs|us|ms|s|sec|secs|seconds|minutes|min|mins|kb|mb|gb|b|bytes|ops/s|req/s|%|x)\b\s*(?:to|->|→|down to)\s+~?\d+(?:\.\d+)?\s?(?:ns|µs|us|ms|s|sec|secs|seconds|minutes|min|mins|kb|mb|gb|b|bytes|ops/s|req/s|%|x)?\b|\d+(?:\.\d+)?\s?(?:ns|µs|us|ms|s|sec|seconds|mb|gb|kb)\s*(?:->|→)\s*\d+(?:\.\d+)?\s?(?:ns|µs|us|ms|s|sec|seconds|mb|gb|kb)\b',
    'before_after': r'(^|\n)\s*(?:[-*#>|]*\s*)?(?:\*\*|__)?before(?:\*\*|__)?\s*[:|]|(^|\n)\s*(?:[-*#>|]*\s*)?(?:\*\*|__)?after(?:\*\*|__)?\s*[:|]|\|\s*before\s*\|\s*after\s*\|',
}
TEXT_RX = {k: re.compile(v, re.I) for k, v in TEXT_RULES.items()}
BENCH_FILE = re.compile(r'(^|/)(benches?|benchmarks?|bench_\w*|perf)(/|$)|(^|/)[^/]*(bench(mark)?)[^/]*\.\w+$', re.I)
TEST_FILE = re.compile(  # primary: file-name conventions only (paper wording)
    r'(^|/)test_[^/]+\.(py|go|rs|c|cc|cpp)$|(^|/)[^/]+_test\.(py|go|rs|rb|exs|cc|cpp|c|dart)$|(^|/)[^/]+\.(test|spec)\.[cm]?[jt]sx?$'
    r'|(^|/)[^/]*Tests?\.(java|kt|cs|scala|swift|php)$|(^|/)[^/]+_spec\.rb$', re.I)
TEST_FILE_BROAD = re.compile(TEST_FILE.pattern + r'|(^|/)(tests?|__tests__|spec)/', re.I)  # sensitivity: any file under a test dir

text = (c.title.fillna('') + '\n' + c.body.fillna(''))
for k, rx in TEXT_RX.items():
    c['t_' + k] = text.apply(lambda s: bool(rx.search(s)))
c['meas_text'] = c[[f't_{k}' for k in TEXT_RULES]].any(axis=1)
bench_prs = set(nm.loc[nm.filename.str.contains(BENCH_FILE), 'pr_id'])
test_prs = set(nm.loc[nm.status.isin(['added', 'modified']) & nm.filename.str.contains(TEST_FILE), 'pr_id'])
c['bench_file'] = c.id.isin(bench_prs)
c['meas'] = c.meas_text | c.bench_file
c['test'] = c.id.isin(test_prs)
c['test_broad'] = c.id.isin(set(nm.loc[nm.status.isin(['added', 'modified']) & nm.filename.str.contains(TEST_FILE_BROAD), 'pr_id']))
c['any'] = c.meas | c.test
c['any_broad'] = c.meas | c.test_broad

# size: lines added+deleted across non-merge commits (file-level)
size = nm.groupby('pr_id')[['additions', 'deletions']].sum().sum(axis=1)
c['has_files'] = c.id.isin(nm.pr_id)
c['churn'] = c.id.map(size)

# ---------- cohort ----------
cl = c[c.closed].copy()
cohort = {
    'n_prs': len(c), 'merged': int(c.merged.sum()), 'closed_unmerged': int((c.closed & ~c.merged).sum()),
    'open': int((~c.closed).sum()), 'n_repos': int(c.repo_id.nunique()),
    'closed_by_agent': cl.agent.value_counts().to_dict(),
    'closed_from_mochi': int((cl.full_name == 'mochilang/mochi').sum()),
    'meas_all340': int(c.meas.sum()),
}

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - h, centre + h

def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)

table1 = {}
for ev in ['meas', 'meas_text', 'test', 'any', 'test_broad', 'any_broad']:
    w = cl[cl[ev]]; wo = cl[~cl[ev]]
    k1, n1, k2, n2 = int(w.merged.sum()), len(w), int(wo.merged.sum()), len(wo)
    d, lo, hi = newcombe(k1, n1, k2, n2)
    p = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
    table1[ev] = dict(with_=f'{k1}/{n1}', without=f'{k2}/{n2}', rate_with=round(100 * k1 / n1, 1),
                      rate_without=round(100 * k2 / n2, 1), diff=round(100 * d, 1), ci=[round(100 * lo, 1), round(100 * hi, 1)], p=float(p))

# ---------- Table 2 ----------
reg = cl[cl.has_files].copy()
reg['agent_g'] = reg.agent.replace({'Claude_Code': 'CC_Cursor', 'Cursor': 'CC_Cursor'})
reg['lstars'] = np.log10(reg.stars)
reg['lsize'] = np.log10(reg.churn + 1)
reg['y'] = reg.merged.astype(int)
table2 = {'n': len(reg), 'n_repos': int(reg.repo_id.nunique())}
for ev in ['meas', 'meas_text', 'test', 'any', 'test_broad', 'any_broad']:
    reg['ev'] = reg[ev].astype(int)
    m = smf.logit("y ~ ev + C(agent_g, Treatment('OpenAI_Codex')) + lstars + lsize", data=reg).fit(
        disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(reg.repo_id)[0]})
    b, se = m.params['ev'], m.bse['ev']
    table2[ev] = dict(OR=round(float(np.exp(b)), 2), ci=[round(float(np.exp(b - 1.959964 * se)), 2), round(float(np.exp(b + 1.959964 * se)), 2)], p=round(float(m.pvalues['ev']), 4))

# rule hit counts among closed PRs (documentation)
hits = {k: int(cl['t_' + k].sum()) for k in TEXT_RULES}
hits['bench_file'] = int(cl.bench_file.sum()); hits['bench_file_only'] = int((cl.bench_file & ~cl.meas_text).sum())
res = dict(cohort=cohort, table1=table1, table2=table2, rule_hits_closed=hits,
           regex=dict(text=TEXT_RULES, bench_file=BENCH_FILE.pattern, test_file=TEST_FILE.pattern, test_file_broad=TEST_FILE_BROAD.pattern),
           notes='non-merge = commit message not starting with "Merge "; file data = PR has >=1 non-merge commit-detail row with a filename; size = sum(file additions+deletions) over non-merge commits')
json.dump(res, open(OUT + 'results.json', 'w'), indent=1, default=str)
print(json.dumps({k: res[k] for k in ['cohort', 'table1', 'table2', 'rule_hits_closed']}, indent=1, default=str))
c[['id', 'full_name', 'agent', 'state', 'merged', 'meas', 'meas_text', 'bench_file', 'test', 'any']].to_csv(OUT + 'coded.csv', index=False)

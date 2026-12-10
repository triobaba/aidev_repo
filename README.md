# Measurement evidence and merge outcomes in AI-generated performance pull requests

Replication package for:

> Triumphant Babalola. *Measurement Evidence and Merge Outcomes in AI-Generated Performance Pull Requests: A Focused Reanalysis of AIDev v3.* Working paper, December 2026.

The paper is in [`paper/Babalola_AIDev_ACM.pdf`](paper/Babalola_AIDev_ACM.pdf).

The study asks whether agent-generated performance pull requests that report measurements (benchmarks, timings, speed-ups) are merged more or less often than those that do not. It uses the 340 `perf`-labelled pull requests in the AIDev-POP subset of AIDev v3.

## Layout

| Path | What it holds |
|---|---|
| `analysis.py` | Full pipeline and source of record |
| `cif.py` | Merge-incidence estimator and bootstrap used by the pipeline |
| `outputs/` | What `analysis.py` writes: `results.json`, `perf_prs_coded.csv`, `figure.png` |
| `handcheck/` | Classifier-check samples and their labels |
| `checks/` | Recomputation and sensitivity scripts that read `outputs/perf_prs_coded.csv` |
| `tests/` | Examples each evidence rule must and must not match |
| `independent_reproductions/` | Three re-implementations written from the paper's text, and the second rater's labels |
| `data/` | AIDev v3 tables, downloaded on first run (not included) |
| `paper/` | The paper (PDF) |

## Data

AIDev v3 from Hugging Face (`hao-li/AIDev`), pinned to revision `3ca0045773097b138b064550dfd6e72229f40bee`. `analysis.py` downloads the four tables it needs into `data/` on first run (about 500 MB, mostly `pr_commit_details`).

## Reproduce

Python 3 with the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
python3 analysis.py                 # everything in the paper -> outputs/
python3 checks/verify_manuscript.py # second implementation of Tables 1-3 and the bootstrap intervals
python3 checks/extra_checks.py      # censoring cutoff moved one day earlier; tied event times
python3 checks/folder_test_rule.py  # RQ2 with test files defined by directory instead of file name
python3 tests/test_rules.py         # examples each evidence rule must and must not match
```

`make` runs all of the above in order; `make reproductions` runs the three independent re-implementations.

`analysis.py` is the source of record for RQ1 to RQ4. The three check scripts read `outputs/perf_prs_coded.csv` and can be run from any directory without the download. The independent reproductions read the tables in `data/`, so run `analysis.py` once first.

Results reproduce to the last printed digit. Across library versions, fitted model values in `outputs/results.json` can differ in the 14th significant figure.

### Which model the paper reports

The adjusted odds ratios in the paper are complete-case: closed PRs that have file data (303 of 307). They are under `logit_complete_case` in `outputs/results.json`. The `logit` block keeps all 307 closed PRs, with the four that lack file data entered at size zero; for measurement evidence it gives 0.44 (0.24–0.83) instead of 0.45 (0.24–0.83).

The broader-cohort odds ratio, 0.59 (0.36–0.96), is the all-closed-PRs version (514 PRs). Its complete-case counterpart is 0.58 (0.36–0.94) on 506 PRs; both are in `outputs/results.json`.

## Evidence rules

All rules are regular expressions in `analysis.py`:

- **Measurement evidence (text):** `EVID_PATTERNS`, matched against PR title and body: benchmarking and profiling vocabulary, "Nx faster" speed-ups, percentage performance changes, from/to measurements, and Before/After labels.
- **Broader cohort keyword rule:** `PERF_TITLE`, matched against PR titles.
- **Benchmark file:** `BENCH_PATH`, matched against files changed in non-merge commits.
- **Test-file evidence:** `TEST_NAME`, by file-name convention. `TEST_DIR` (any file under a test directory) is the sensitivity variant reported in RQ2.

`tests/test_rules.py` gives examples for every rule, including known false positives such as "Retry the request 3x" and before/after code snippets. Two file rules are looser than intended (`TEST_NAME` matches `Audit.java`; `BENCH_PATH` matches `workbench.tsx`); in this cohort neither changes the flag of any PR.

## Classifier check

`handcheck/handcheck_sample.csv` (40 PRs) and `handcheck/handcheck2_sample.csv` (20 PRs) are random samples. **Their labels (`llm_measure`, `llm_test`) were produced by an LLM (Claude) reading each PR's title, body and changed files, not by a human.** A second LLM rater labelled the same 60 PRs blind; its labels and reasons are in `independent_reproductions/second_rater/`. Both raters gave the same counts: 15 of 20 measurement-rule positives correct with no false negatives in 20 negatives, and 4 of 10 test-rule positives correct. The second rater marked five of the 15 measurement positives as borderline.

## Independent reproductions

Three re-implementations in `independent_reproductions/` were written from the paper's text alone, without access to `analysis.py` or its outputs. Each wrote its own version of the evidence rules.

| Result | Paper (this code) | Independent rules |
|---|---|---|
| Measurement evidence, adjusted OR (RQ1) | 0.45 (0.24–0.83) | 0.51 (0.28–0.92) and 0.51 (0.28–0.94) |
| Merge incidence gap, 1 h to 30 days (RQ3) | −26 to −28 points | −24 to −27 points, all CIs exclude zero |
| Exclude `mochilang/mochi` (RQ4) | negative association remains | OR 0.43 (0.19–0.95) |
| Leave one repository out (RQ4) | negative association remains | gap between −25.5 and −19.7 points in all 115 runs |
| Broader keyword cohort, adjusted OR (RQ4) | 0.59 (0.36–0.96) | 0.69 (0.42–1.14), not significant |
| Test-file evidence (RQ2) | inconclusive by file name | significant and positive if test directories count, driven by `mochilang/mochi` |

The main result reproduces. The broader-cohort and test-file results depend on how the rules are written, and the paper says so.

## Files

| File | Contents |
|---|---|
| `analysis.py` | Full pipeline and source of record: download, rules, comparisons, regressions, merge incidence over time, sensitivity checks, figure |
| `cif.py` | Aalen–Johansen estimator and repository-cluster bootstrap used by `analysis.py` and `checks/extra_checks.py` |
| `outputs/results.json` | All numbers produced by `analysis.py` |
| `outputs/perf_prs_coded.csv` | One row per PR with every evidence flag and outcome |
| `outputs/figure.png` | Merge rate by evidence and agent |
| `tests/test_rules.py` | Examples each regular-expression rule must and must not match |
| `checks/verify_manuscript.py` | Second implementation of the paper's tables from `outputs/perf_prs_coded.csv`, with its own Aalen–Johansen estimator and bootstrap (2,000 replicates, seed 20261127). It reuses the evidence flags, so it checks the statistics, not the rules |
| `checks/extra_checks.py` | Cutoff sensitivity (maximum change 0.02 percentage points) and tied event times |
| `checks/folder_test_rule.py` | Test-file evidence by directory: OR 2.33 (1.31–4.13); excluding `mochilang/mochi`, OR 1.80 (0.79–4.06) |
| `handcheck/` | Classifier-check samples (`*_sample.csv`) and their LLM labels (`*_labels.csv`). `analysis.py` keeps existing samples and warns if the current rules would draw different ones |
| `independent_reproductions/` | The three independent re-implementations and the second rater's labels |
| `requirements.txt` | Package versions the results were last produced with |
| `Makefile` | `make` runs the pipeline, the checks and the rule tests |

# One-command reproduction. `make` runs everything; see README.md for what each step does.
PY ?= python3

.PHONY: all analysis checks test reproductions clean

all: analysis checks test

analysis:            ## full pipeline -> outputs/ (downloads about 500 MB into data/ on first run)
	$(PY) analysis.py

checks:              ## recomputation and sensitivity checks, from outputs/perf_prs_coded.csv
	$(PY) checks/verify_manuscript.py
	$(PY) checks/extra_checks.py
	$(PY) checks/folder_test_rule.py

test:                ## examples each evidence rule must and must not match
	$(PY) tests/test_rules.py

reproductions:       ## the three independent re-implementations (need data/, so run `make analysis` first)
	$(PY) independent_reproductions/rq1_rq2/repro.py
	$(PY) independent_reproductions/rq3/repro_rq3.py
	$(PY) independent_reproductions/rq4/repro_rq4.py

clean:               ## remove caches; keeps data/ and outputs/
	rm -rf __pycache__ */__pycache__ .pytest_cache

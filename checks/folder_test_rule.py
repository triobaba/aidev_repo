"""RQ2 sensitivity: test-file evidence defined by test DIRECTORY instead of file name (column ev_test_dir).

Reads outputs/perf_prs_coded.csv. Reports the raw merge rates and the complete-case adjusted model,
with and without the dominant repository.
"""
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODED = os.path.join(ROOT, "outputs", "perf_prs_coded.csv")
FORMULA = "merged ~ ev + C(agent_g, Treatment('OpenAI_Codex')) + log_stars + log_size"

d = pd.read_csv(CODED)
closed = d[d.closed == 1].copy()

w, wo = closed[closed.ev_test_dir == 1], closed[closed.ev_test_dir == 0]
k1, n1, k2, n2 = int(w.merged.sum()), len(w), int(wo.merged.sum()), len(wo)
p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
print(f"merged {k1}/{n1} = {k1/n1:.3f} vs {k2}/{n2} = {k2/n2:.3f}; Fisher p = {p:.4f}")

cc = closed[closed.has_file_data.astype(bool)].copy()
cc["ev"] = cc.ev_test_dir.astype(int)
cc["merged"] = cc.merged.astype(int)
for label, df in [("all", cc), ("excluding mochilang/mochi", cc[cc.full_name != "mochilang/mochi"])]:
    m = smf.logit(FORMULA, df).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(df.repo_id)[0]})
    lo, hi = np.exp(m.conf_int().loc["ev"])
    print(f"{label}: OR {np.exp(m.params['ev']):.2f} ({lo:.2f}-{hi:.2f}), p = {m.pvalues['ev']:.3f}, n = {len(df)}")

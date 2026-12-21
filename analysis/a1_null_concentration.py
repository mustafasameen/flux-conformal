# Share of the coverage deficit D carried by the worst 10% and 20% of towers under pure sampling noise (simulation).
# Each tower keeps its own day count and lag-1 miss autocorrelation (as in A0's two-state Markov floor); coverage is
# simulated at exact 90%; the share is computed per simulated population and averaged. Independent-days version beside it.
# Usage: python3 analysis/a1_null_concentration.py <project root>
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
N_SIM, SEED, A = 2000, 0, 0.1


def markov_cov(n, rho, rng, n_sim):
    # two-state chain with stationary miss rate A and lag-1 autocorrelation rho (clipped to keep probabilities valid)
    rho = float(np.clip(rho, 0.0, 0.99))
    p11 = A + rho * (1 - A)  # P(miss | miss)
    p01 = A * (1 - rho)      # P(miss | hit)
    x = rng.random(n_sim) < A
    m = x.astype(np.int64)
    for _ in range(n - 1):
        u = rng.random(n_sim)
        x = np.where(x, u < p11, u < p01)
        m += x
    return 1 - m / n


def shares(cov):  # cov: n_sim x towers
    d = np.maximum(0, 0.9 - cov)
    k10, k20 = max(1, round(0.1 * cov.shape[1])), max(1, round(0.2 * cov.shape[1]))
    s = np.sort(d, axis=1)[:, ::-1]
    tot = d.sum(axis=1)
    ok = tot > 0
    return float((s[ok, :k10].sum(1) / tot[ok]).mean()), float((s[ok, :k20].sum(1) / tot[ok]).mean())


out = {"n_sim": N_SIM, "seed": SEED, "note": "mean over simulated populations of the share of D from the worst 10%/20%"}
for cell, arm in [("spatial_GPP", "A9"), ("TA40_GPP", "A9"), ("spatial_ET", "A9"), ("TA40_ET", "A9"), ("cb_GPP", "G0")]:
    t = pd.read_csv(ROOT / f"runs/stage06/{cell}/a0_towers.csv")
    t = t[t.arm == arm]
    rng = np.random.default_rng(SEED)
    ind = np.column_stack([rng.binomial(n, 0.9, N_SIM) / n for n in t.n_days])
    mk = np.column_stack([markov_cov(int(n), r if np.isfinite(r) else 0.0, rng, N_SIM) for n, r in zip(t.n_days, t.rho)])
    obs = pd.read_csv(ROOT / f"runs/stage06/{cell}/a1_distribution.csv").set_index("arm").loc[arm]
    out[cell] = {"arm": arm, "n_towers": int(len(t)),
                 "null_ind_worst10": shares(ind)[0], "null_ind_worst20": shares(ind)[1],
                 "null_markov_worst10": shares(mk)[0], "null_markov_worst20": shares(mk)[1],
                 "obs_worst10": float(obs.D_share_worst10), "obs_worst20": float(obs.D_share_worst20)}
    print(cell, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[cell].items()})
p = ROOT / "runs/stage06/a1_null_concentration.json"
p.write_text(json.dumps(out, indent=1))
print("wrote", p)

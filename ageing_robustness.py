"""Cycle life of the main runs under other cycle-stress exponents, anchored at 50,000 cycles at 20 % depth.
Uses the state-of-charge traces stored by `experiments.py main`."""
import json
import numpy as np

import energy
R = 'results/main'
out = {}
for p, n in [('SP', 'SP'), ('ECS+WA', 'ECSpWA'), ('SatDorm', 'SatDorm'), ('EAPR', 'EAPR')]:
    D = {1.5: [], 2.03: [], 2.5: []}
    for d in [0, 61, 122, 183, 244, 305]:
        soc = np.load(f'{R}/{n}_day{d}.npz')['soc'].astype(float)
        cyc = [energy.rainflow(soc[:, s]) for s in range(soc.shape[1])]
        for chi in D:
            xi = 1.0 / (50000 * 0.2 ** chi)          # anchored at 50,000 cycles at 20 % depth
            D[chi].append([(c * xi * r ** chi).sum() for r, c in cyc])
    out[p] = {}
    for chi in D:
        dm = np.mean(D[chi], 0)
        out[p][str(chi)] = dict(mean=float(1 / (365 * dm.mean())), worst=float(1 / (365 * dm.max())))
    print(p, out[p], flush=True)
json.dump(out, open('results/ageing_robustness.json', 'w'), indent=1)

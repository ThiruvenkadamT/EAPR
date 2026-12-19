"""Packet-level replay of the busiest epoch of 1 January with the routes that EAPR, SP and ECS+WA use in the full
simulation, and the check of the finite-difference prices of EAPR (secant against a 1-W step)."""
import json
import numpy as np

import sim, run, routing, packet_check as pc
import experiments as X
cfg = X.cfg_of(day=0.0)
w = sim.World(cfg)
tot = np.array([w.rates(k).sum() for k in range(w.k0, w.K)])
k = w.k0 + int(np.argmax(tot))
out = {'epoch': int(k), 'time_h': float((w.times[k] - w.times[w.k0]) / 3600.0)}
for name, pol in [('EAPR', routing.EAPR()), ('SP', routing.SP()), ('ECS+WA', routing.ECS_WA())]:
    r = run.simulate(cfg, pol, w, capture=k, gap_every=60 if name == 'EAPR' else 0)
    c = r['_capture']
    E, rates, kind, load = c['E'], c['rates'], c['kind'], c['load']
    isl = kind == 0
    util = np.where(isl, load / cfg.isl_gbps, 0.0)
    hot = util >= 0.5
    sel = np.nonzero(np.where(E >= 0, hot[np.maximum(E, 0)], False).any(1))[0]
    hops = [E[f][(E[f] >= 0) & hot[np.maximum(E[f], 0)]] for f in sel]
    sent, recv, _ = pc.replay(hops, rates[sel], cfg, 500.0)
    ok = sent > 0
    keepp = np.ones(len(rates)); keepp[sel[ok]] = recv[ok] / sent[ok]
    tot_r = rates.sum()
    res = dict(congested=int((util > 1).sum()), max_util=float(util.max()),
               delivered_flow_model=float((rates * c['fkeep']).sum() / tot_r),
               delivered_packet=float((rates * keepp).sum() / tot_r))
    if name == 'EAPR':
        g = r['gaps']
        res['secant_diff_median'] = float(np.median([x['secant_diff'] for x in g]))
        res['secant_diff_max'] = float(np.max([x['secant_diff'] for x in g]))
        res['n_gap'] = len(g)
    out[name] = res
    print(name, res, flush=True)
json.dump(out, open('results/packet_routes.json', 'w'), indent=1)

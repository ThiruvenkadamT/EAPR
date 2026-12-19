"""Experiments. Usage: python3 experiments.py <name> [part]
Each run is stored as results/<name>/<tag>.json (and the state-of-charge trace of the main runs as
results/<name>/<tag>.npz) and skipped if the file already exists."""
import json
import os
import sys
import time
import numpy as np
import energy
import routing
import run
import sim

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
DAYS = (0.0, 61.0, 122.0, 183.0, 244.0, 305.0)     # six dates spread over the year
WARMUP_H = 3.0


def policies():
    return [routing.SP(), routing.SPS(), routing.ECS(), routing.RER(), routing.THR(), routing.ECS_WA(),
            routing.LB_ECS_WA(), routing.SATDORM(), routing.EAPR()]


def core():
    return [routing.SP(), routing.ECS_WA(), routing.SATDORM(), routing.EAPR()]


def ablations():
    E = routing.EAPR
    return [E('EAPR p=1', tail_p=1.0),
            E('EAPR held power', forecast='hold'),
            E('EAPR no forecast', forecast='none'),
            E('EAPR eclipse price', forecast='indicator'),
            E('EAPR linear stress', convex=False),
            E('EAPR no activation price', activation=False),
            E('EAPR no planning', wake=None, planned=False),
            E('EAPR no delay bound', bounded=False),
            E('EAPR routing only', sleep=None, wake=None, planned=False),
            routing.Policy('LB routing only', route='lb', sequential=True)]


def cfg_of(**kw):
    pw = {k[3:]: kw.pop(k) for k in list(kw) if k.startswith('pp_')}
    cfg = sim.Config(warmup_h=WARMUP_H, **kw)
    cfg.power = energy.PowerParams(**pw)
    return cfg


def tag(pol, **kw):
    s = pol.name.replace(' ', '_').replace('/', '').replace('+', 'p').replace('=', '')
    return s + ''.join(f'_{k}{v}' for k, v in sorted(kw.items()))


def go(name, cfg, pols, trace=False, gap_every=0, **kw):
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    w = None
    for pol in pols:
        path = os.path.join(OUT, name, tag(pol, **kw) + '.json')
        if os.path.exists(path):
            continue
        w = w or sim.World(cfg)
        t = time.time()
        r = run.simulate(cfg, pol, w, timeline=True, trace=trace,
                         gap_every=gap_every if isinstance(pol, routing.EAPR) else 0)
        r.update(kw)
        r['wall_s'] = time.time() - t
        if trace:
            np.savez_compressed(path[:-5] + '.npz', soc=r.pop('_soc_trace').astype(np.float16), nu=r.pop('_nu'))
        json.dump(r, open(path, 'w'))
        print(name, os.path.basename(path), f"{r['wall_s']:.0f}s", flush=True)


def main(name, part='all'):
    if name == 'main':
        days = DAYS if part == 'all' else [DAYS[int(i)] for i in part.split(',')]
        for d in days:
            go('main', cfg_of(day=d), policies(), trace=True, gap_every=60, day=int(d))
    elif name == 'kuiper':
        for d in (0.0, 183.0):
            go('kuiper', cfg_of(shell='kuiper630', day=d), policies(), trace=True, day=int(d))
    elif name == 'ablation':
        for d in (0.0, 183.0):
            go('ablation', cfg_of(day=d), ablations(), day=int(d))
    elif name == 'stretch':
        for d in (0.0, 183.0):
            for s in (0.05, 0.2, 0.3):
                go('stretch', cfg_of(day=d, stretch=s), [routing.EAPR()], day=int(d), eps=s)
    elif name == 'seeds':
        for sd in (1, 2, 3, 4, 5):
            go('seeds', cfg_of(day=0.0, seed=sd, demand_sigma=0.3), core(), seed=sd)
    elif name == 'acq':
        for t in (5.0, 60.0, 120.0, 300.0):
            go('acq', cfg_of(day=0.0, pp_t_acq_s=t), [routing.ECS()] + core()[1:], acq=int(t))
    elif name == 'power':
        for pl in (20.0, 120.0):
            go('power', cfg_of(day=0.0, pp_p_lct_w=pl), core(), plct=int(pl))
        for ps in (1.0,):
            go('power', cfg_of(day=0.0, pp_p_sleep_w=ps), core(), psl=int(ps))
    elif name == 'load':
        for tot in (75.0, 300.0):
            go('load', cfg_of(day=0.0, total_gbps=tot), core() + [routing.LB_ECS_WA()], tot=int(tot))
        go('load', cfg_of(day=0.0, total_gbps=300.0, isl_gbps=20.0), core() + [routing.LB_ECS_WA()], tot=300, isl=20)
    elif name == 'dod':
        for dod in (0.4, 0.5):
            go('dod', cfg_of(day=0.0, pp_dod_design=dod), core(), trace=True, dod=dod)
    elif name == 'array':
        for m in (1.0,):
            go('array', cfg_of(day=0.0, pp_array_margin=m), core() + [routing.ECS(),
               routing.EAPR('EAPR no forecast', forecast='none')], trace=True, margin=m)
    elif name == 'powerlim':
        E = routing.EAPR
        var = [E('EAPR p=1', tail_p=1.0), E('EAPR eclipse price', forecast='indicator'),
               E('EAPR no forecast', forecast='none'), E('EAPR held power', forecast='hold')]
        days = (0.0,) if part == 'all' else (float(part),)
        for d in days:
            for m in (0.75, 0.7):
                kw = dict(margin=m) if d == 0.0 else dict(margin=m, day=int(d))
                go('powerlim', cfg_of(day=d, pp_array_margin=m), core() + var, trace=True, **kw)
    elif name == 'dt15':
        go('dt15', cfg_of(day=0.0, dt_s=15.0, hold_steps=8, min_on_steps=20), [routing.ECS()] + core(), dt=15)
    elif name == 'isl100':
        go('isl100', cfg_of(day=0.0, isl_gbps=100.0), core() + [routing.LB_ECS_WA()], isl=100)
    elif name == 'seeds183':
        for sd in (1, 2, 3, 4, 5):
            go('seeds183', cfg_of(day=183.0, seed=sd, demand_sigma=0.3), core(), seed=sd)
    elif name == 'ton':
        go('ton', cfg_of(day=0.0, min_on_steps=15), [routing.ECS_WA(), routing.EAPR()], ton=15)
    elif name == 'failure':
        go('failure', cfg_of(day=0.0, isl_mtbf_h=6.0, sat_mtbf_h=42.0), core(), mtbf=6)
    elif name == 'timing':
        go('timing', cfg_of(day=0.0, hours=1.0), policies(), window='1h')
    else:
        raise SystemExit('unknown experiment ' + name)


if __name__ == '__main__':
    main(*sys.argv[1:])

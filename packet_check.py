"""Packet-level check of the flow-level forwarding model for one routing epoch.

The routes and offered rates of the busiest epoch of a day are replayed packet by packet. Every flow that
crosses an ISL direction loaded to at least `hot` of its capacity emits 1500-byte packets as a Poisson
process at its offered rate; these ISL directions are drop-tail FIFO queues served at the ISL capacity with a
buffer of buffer_ms of drain time (all other links of the paths carry less than `hot` of their capacity and
are treated as pure delay, as their flow-level queueing delay is below a few microseconds). Packets move
through the queues of their path in order; because a queue's arrivals depend on upstream departures, the
replay is iterated until the departure times no longer change. The delivered share and the queueing delay of
the packets generated in the second half of the replay are compared with the flow-level model.
Usage: python3 packet_check.py [day] [scheme] [interval_ms]
"""
import json
import os
import sys
import numpy as np
from numba import njit
import routing
import run
import sim

PKT_BITS = 12000.0


@njit(cache=True)
def fifo(t_arr, order, svc, buf):
    """Drop-tail FIFO: departure time of every arrival (in time order), or -1 if dropped."""
    n = len(order)
    dep = np.full(len(t_arr), -1.0)
    free = 0.0
    for i in range(n):
        j = order[i]
        t = t_arr[j]
        wait = free - t
        if wait < 0.0:
            wait = 0.0
        if wait > buf:
            continue
        free = t + wait + svc
        dep[j] = free
    return dep


def replay(hops, rates, cfg, horizon_ms, seed=0, iters=6):
    """hops[f]: array of hot ISL ids on the path of flow f. Returns per-flow sent, delivered and mean queueing."""
    rng = np.random.default_rng(seed)
    svc = PKT_BITS / (cfg.isl_gbps * 1e9) * 1e3
    pf, pt = [], []
    for f, r in enumerate(rates):
        n = rng.poisson(r * 1e9 / PKT_BITS / 1e3 * horizon_ms)
        pf.append(np.full(n, f, np.int64))
        pt.append(rng.uniform(0.0, horizon_ms, n))
    pf = np.concatenate(pf)
    t0 = np.concatenate(pt)
    H = max(len(h) for h in hops)
    link = np.full((len(pf), H), -1, np.int64)
    for f, h in enumerate(hops):
        link[pf == f, :len(h)] = h
    dep = np.repeat(t0[:, None], H + 1, axis=1)          # dep[:, h]: time the packet leaves hop h-1
    for _ in range(iters):
        prev = dep.copy()
        # every hot link serves the packets that reach it, in order of arrival, over all hop positions
        arr = dep[:, :H].copy()
        newdep = np.full(link.shape, -1.0)
        for L in np.unique(link[link >= 0]):
            pi, hi = np.nonzero(link == L)
            ta = arr[pi, hi]
            ok = ta >= 0
            pi, hi, ta = pi[ok], hi[ok], ta[ok]
            order = np.argsort(ta, kind='stable')
            d = fifo(ta, order, svc, cfg.buffer_ms)
            newdep[pi, hi] = d
        # propagate: a packet dropped at hop h stops; departure of hop h is the arrival at hop h+1
        for h in range(H):
            has = link[:, h] >= 0
            nd = np.where(has, newdep[:, h], dep[:, h])
            nd = np.where(dep[:, h] < 0, -1.0, nd)
            dep[:, h + 1] = nd
        if np.allclose(prev, dep):
            break
    last = dep[:, H]
    got = last >= 0
    qd = np.where(got, last - t0 - svc * (link >= 0).sum(1), 0.0)
    keep = t0 >= horizon_ms / 2
    F = len(rates)
    sent = np.bincount(pf[keep], minlength=F).astype(float)
    recv = np.bincount(pf[keep & got], minlength=F).astype(float)
    qsum = np.bincount(pf[keep & got], weights=qd[keep & got], minlength=F)
    return sent, recv, qsum


def main(day=0.0, pol='SP', horizon_ms=500.0, hot=0.5):
    cfg = sim.Config(day=float(day), warmup_h=0.0, hours=24.0)
    w = sim.World(cfg)
    k = int(np.argmax([w.rates(k).sum() for k in range(w.K)]))
    policy = dict(SP=routing.SP, LB=routing.LB_ECS_WA)[pol]()
    sat_ok, isl_up = np.ones(w.N, bool), np.ones(w.M, bool)
    gr = w.graph(k, sat_ok, isl_up)
    lut = sim.edge_index(gr, w.NN)
    rates = w.rates(k)
    flows_of = [np.nonzero(w.fs == g)[0] for g in range(w.G)]
    pl = run.route_epoch(w, cfg, policy, k, sat_ok, isl_up, np.ones(w.M, bool), np.ones(w.M, bool), {},
                         np.random.default_rng(0), cfg.power.rho(), flows_of, rates, gr=gr, lut=lut)
    E = sim.path_edges(pl['R'], lut)
    load = run.edge_load(E, rates, len(gr['src']))
    isl = gr['kind'] == 0
    util = np.where(isl, load / cfg.isl_gbps, 0.0)
    keep = np.where(util > 1.0, 1.0 / np.maximum(util, 1e-12), 1.0)
    q_ms = np.minimum(np.where(isl, np.where(util < 1.0, cfg.pkt_ms * util / np.maximum(1.0 - util, 1e-9),
                                             cfg.buffer_ms), 0.0), cfg.buffer_ms)
    fluid_keep = np.where(E >= 0, keep[np.maximum(E, 0)], 1.0).prod(1)
    fluid_q = np.where(E >= 0, q_ms[np.maximum(E, 0)], 0.0).sum(1)
    hotl = util >= hot
    sel = np.nonzero(np.where(E >= 0, hotl[np.maximum(E, 0)], False).any(1))[0]
    hops = [E[f][(E[f] >= 0) & hotl[np.maximum(E[f], 0)]] for f in sel]
    sent, recv, qsum = replay(hops, rates[sel], cfg, horizon_ms)
    ok = sent > 0
    r = rates[sel][ok]
    pk_keep = recv[ok] / sent[ok]
    pk_q = qsum[ok] / np.maximum(recv[ok], 1)
    fk, fq = fluid_keep[sel][ok], fluid_q[sel][ok]
    tot = rates.sum()
    lost_fluid = (r * (1 - fk)).sum() / tot
    lost_packet = (r * (1 - pk_keep)).sum() / tot
    out = dict(day=day, policy=pol, epoch=k, horizon_ms=horizon_ms, hot_util=hot, hot_links=int(hotl.sum()),
               congested_links=int((util > 1.0).sum()), max_util=float(util.max()), flows=int(ok.sum()),
               packets=int(sent.sum()), share_of_traffic=float(r.sum() / tot),
               loss_fluid=float(lost_fluid), loss_packet=float(lost_packet),
               flow_keep_mae=float(np.abs(pk_keep - fk).mean()),
               qdelay_fluid_ms=float((r * fq).sum() / r.sum()), qdelay_packet_ms=float((r * pk_q).sum() / r.sum()),
               qdelay_fluid_p95_ms=float(np.percentile(fq, 95)), qdelay_packet_p95_ms=float(np.percentile(pk_q, 95)))
    os.makedirs('results/packet', exist_ok=True)
    json.dump(out, open(f'results/packet/{pol}_day{int(float(day))}.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]
    main(*(a[:2]), *[float(x) for x in a[2:4]])

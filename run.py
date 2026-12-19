"""Simulation loop: routing, forwarding, terminal sleep and wake-up, power and battery update at every step."""
import time
import numpy as np
import energy
import routing
import sim

RTT_BINS = np.arange(0.0, 600.5, 0.5)
P_REF_W = 100.0               # power step used to estimate forecast sensitivities
GAP_MU = np.geomspace(0.25, 1024.0, 13)


def simulate(cfg, policy, world=None, timeline=False, trace=False, gap_every=0, capture=None):
    w = world or sim.World(cfg)
    pp = cfg.power
    rho = pp.rho()
    N, G, M = w.N, w.G, w.M
    du, dv = w.du[:M], w.dv[:M]
    rng = np.random.default_rng(cfg.seed)
    fails = sim.failure_schedule(cfg, M, N, rng)
    cap, arr = pp.sized(pp.eclipse_design_min * 60.0 / w.period_s)     # sized for the longest eclipse
    dt = cfg.dt_s
    L = max(1, int(np.ceil(pp.t_acq_s / dt - 1e-9)))      # wake-up lead in epochs
    T = len(w.times) - 1
    e = np.full(N, cap)
    peak = e.copy()
    prot = np.zeros(N, bool)
    on = np.ones(M, bool)                        # terminals of the ISL switched on
    ready_t = np.full(M, -np.inf)                # time from which the ISL can carry traffic
    on_since = np.full(M, -10 ** 6)
    idle = np.zeros(M, np.int64)
    dormant = np.zeros(N, bool)
    sat_ready = np.zeros(N, np.int64)
    gsl_prev = np.ones(N, bool)
    nbr = [[] for _ in range(N)]
    for i in range(M):
        nbr[du[i]].append(i)
        nbr[dv[i]].append(i)
    hold = cfg.hold_steps if policy.planned else 1
    min_on = cfg.min_on_steps if policy.planned else 0
    gpred = w.gsl_forecast(rho) if policy.priced() and policy.forecast == 'demand' else None
    p_isl_last = np.zeros(N)
    p_traf_last = np.zeros(N)
    plans = {}
    prev = None
    soc_trace = np.empty((w.K - w.k0, N), np.float32)
    traf_sum = np.zeros(N)
    on_ecl = np.zeros(N)
    ecl_steps = np.zeros(N)
    acc = dict(offered=0.0, delivered=0.0, drop_prot=0.0, drop_cong=0.0, drop_fail=0.0, drop_wake=0.0,
               changes=0, stretch_sum=0.0, energy_wh=0.0, prot_steps=0, prot_events=0, cpu=0.0, steps=0,
               wakeups=0, prewakes=0, on_links=0.0, switch_on=0, dormant=0.0)
    hist = np.zeros(len(RTT_BINS) - 1)
    tl, gaps = [], []
    flows_of = [np.nonzero(w.fs == g)[0] for g in range(G)]
    for k in range(w.K):
        t0, t1 = w.times[k], w.times[k + 1]
        c0 = time.process_time()
        if policy.sleep == 'satdorm':
            wake_now = dormant & (w.nu[min(k + L, T)] >= 1.0)
            dormant &= ~wake_now
            sat_ready[wake_now] = k + L
            cand = (w.nu[k] < 1.0) & (w.nu[min(k + L + 1, T)] < 1.0) & ~dormant & ~gsl_prev & ~prot
            cand &= sat_ready <= k
            nearest = np.argmin(np.linalg.norm(w.gxyz[:, None, :] - w.ecef[k][None, :, :], axis=2), axis=1)
            cand[nearest] = False
            act_sat = ~dormant & (sat_ready <= k)
            deg = np.bincount(du[act_sat[du] & act_sat[dv]], minlength=N) + \
                np.bincount(dv[act_sat[du] & act_sat[dv]], minlength=N)
            for s in np.nonzero(cand)[0][np.argsort(e[cand], kind='stable')]:
                nb = np.r_[du[nbr[s]], dv[nbr[s]]]
                nb = nb[nb != s]
                if (dormant[nb] | (sat_ready[nb] > k)).any() or (deg[nb] <= 2).any():
                    continue
                dormant[s] = True
                deg[nb] -= 1
            link_on = ~(dormant[du] | dormant[dv])
            newly = link_on & ~on
            on = link_on
            ready_t[newly] = t0 + pp.t_acq_s
            on_since[newly] = k
            if k >= w.k0:
                acc['switch_on'] += int(newly.sum())
        sat_ok = sim.up_mask(fails['sat'], N, t0, t0 + 1e-9) & ~prot & ~dormant & (sat_ready <= k)
        isl_up = sim.up_mask(fails['isl'], M, t0, t0 + 1e-9)
        gr = w.graph(k, sat_ok, isl_up)
        lut = sim.edge_index(gr, w.NN)
        isl = gr['kind'] == 0
        lid = np.where(isl, gr['isl'] % M, 0)
        usable = on & (ready_t <= t0 + 1e-9)
        off = isl & ~usable[lid]
        rates = w.rates(k)
        n_on = np.bincount(du[on], minlength=N) + np.bincount(dv[on], minlength=N)
        low = prot | dormant
        base = np.where(low, pp.p0_w + pp.n_lct * pp.p_sleep_w,
                        pp.p0_w + n_on * pp.p_lct_w + (pp.n_lct - n_on) * pp.p_sleep_w)
        st = dict(N=N, pp=pp, soc=e / cap, nu_now=w.nu[k])
        if policy.priced():
            nf = 0.5 * (w.nu[k:k + w.H] + w.nu[k + 1:k + 1 + w.H])
            if policy.forecast == 'demand':
                fut = gpred[k:k + w.H] + p_isl_last[None, :]
                fut[0] = 0.0
                p_seq = base[None, :] + np.where(low[None, :], 0.0, fut)
            else:
                p_seq = np.repeat((base + p_traf_last)[None, :], w.H, axis=0)
                p_seq[0] = base
            d0, m0 = energy.forecast(e, nf, p_seq, dt, cap, arr, pp, peak)
            d2, m2 = energy.forecast(e, nf, p_seq, dt, cap, arr, pp, peak, extra_now=P_REF_W)
            st['_fc'] = (e, nf, p_seq, peak, cap, arr, dt)
            st.update(d0=d0, m0=m0, bd=np.maximum(d2 - d0, 0) / P_REF_W, bm=np.maximum(m0 - m2, 0) / P_REF_W,
                      depth_now=(peak - e) / cap,
                      bd_now=(1.0 - w.nu[k]) * (dt / 3600.0) / (pp.eta_d * cap))
        if policy.wake == 'plan':
            if k + L < w.K:
                plans[k + L] = route_epoch(w, cfg, policy, k + L, sat_ok, isl_up, on, None, st, rng, rho,
                                           flows_of, w.profile(k + L), gap=gap_every and k + L >= w.k0
                                           and (k + L - w.k0) % gap_every == 0)
                if plans[k + L]['gap'] is not None:
                    gaps.append(plans[k + L]['gap'])
            if k in plans:
                pl = plans.pop(k)
                R, dstar = pl['R'], pl['dstar']
                R, dstar = repair(w, cfg, gr, lut, R, dstar, off, flows_of)
            else:
                pl = route_epoch(w, cfg, policy, k, sat_ok, isl_up, on, usable, st, rng, rho, flows_of, rates)
                R, dstar = pl['R'], pl['dstar']
        else:
            pl = route_epoch(w, cfg, policy, k, sat_ok, isl_up, on, usable, st, rng, rho, flows_of, rates,
                             gr=gr, lut=lut)
            R, dstar = pl['R'], pl['dstar']
        acc['cpu'] += time.process_time() - c0
        # ---- forwarding
        E = sim.path_edges(R, lut)
        valid = R[:, 0] >= 0
        load = edge_load(E, rates, len(gr['src']))
        used_l = np.zeros(M, bool)
        used_l[lid[isl & (load > 0)]] = True
        waking = used_l & ~on
        on |= waking
        ready_t[waking] = t0 + pp.t_acq_s
        on_since[waking] = k
        avail = np.clip((t1 - np.maximum(ready_t, t0)) / dt, 0.0, 1.0)
        a_e = np.where(isl, avail[lid], 1.0)
        util = np.where(isl, load / cfg.isl_gbps, 0.0)
        keepf = np.where(util > 1.0, 1.0 / np.maximum(util, 1e-12), 1.0)
        q_ms = np.where(isl, np.where(util < 1.0, cfg.pkt_ms * util / np.maximum(1.0 - util, 1e-9), cfg.buffer_ms), 0.0)
        q_ms = np.minimum(q_ms, cfg.buffer_ms)
        fkeep = np.where(E >= 0, keepf[np.maximum(E, 0)], 1.0).prod(1)
        f_wake = np.where(E >= 0, a_e[np.maximum(E, 0)], 1.0).min(1)
        sat_dn = ~sim.up_mask(fails['sat'], N, t0, t1)
        isl_dn = ~sim.up_mask(fails['isl'], M, t0, t1)
        edge_dn = isl & isl_dn[lid]
        edge_dn |= (gr['src'] < N) & sat_dn[np.minimum(gr['src'], N - 1)]
        edge_dn |= (gr['dst'] < N) & sat_dn[np.minimum(gr['dst'], N - 1)]
        hitf = np.where(E >= 0, edge_dn[np.maximum(E, 0)], False).any(1)
        f_fail = np.where(hitf, 0.5, 1.0)
        delivered = rates * valid * fkeep * f_wake * f_fail
        prop = np.where(E >= 0, gr['delay'][np.maximum(E, 0)], 0).sum(1)
        qd = np.where(E >= 0, q_ms[np.maximum(E, 0)], 0).sum(1)
        rtt = 2.0 * (prop + qd)
        lossy = used_l & (avail < 1.0)
        if capture is not None and k == capture:
            cap_out = dict(E=E, rates=rates, kind=gr['kind'], load=load, delivered=delivered, fkeep=fkeep)
        carried = np.minimum(load, np.where(isl, cfg.isl_gbps, np.inf))
        p_traf_now = sat_power(carried, gr, N, rho)
        # ---- terminal state
        idle = np.where(used_l, 0, idle + 1)
        c1 = time.process_time()
        keep = None
        if policy.wake == 'plan':
            S = np.zeros(M, bool)
            if k + L in plans:
                S = plans[k + L]['links']
            pre = S & ~on
            on |= pre
            ready_t[pre] = t0 + pp.t_acq_s
            on_since[pre] = k
            acc['prewakes'] += int(pre.sum())
            if k >= w.k0:
                acc['switch_on'] += int(pre.sum())
            keep = np.zeros(M, bool)
            for kk in range(k + 1, k + L + 1):
                if kk in plans:
                    keep |= plans[kk]['links']
        if policy.sleep in ('idle', 'eclipse', 'priced'):
            cand = on & (ready_t <= t1) & (idle >= hold) & ((k - on_since) >= min_on)
            if keep is not None:
                cand &= ~keep
            qs = policy.node_cost(st, p_traf_now) if policy.priced() else None
            s_idx = routing.choose_sleep(policy, cand, w.nu[k], qs, du, dv, on, N)
            on[s_idx] = False
        acc['cpu'] += time.process_time() - c1
        # ---- power and battery
        traffic_w = p_traf_now
        p_isl_last = sat_power(np.where(isl, carried, 0.0), gr, N, rho)
        p_traf_last = traffic_w
        gsl_prev = np.zeros(N, bool)
        gsl_prev[gr['dst'][(gr['kind'] == 1) & (load > 0)]] = True
        gsl_prev[gr['src'][(gr['kind'] == 2) & (load > 0)]] = True
        n_on = np.bincount(du[on], minlength=N) + np.bincount(dv[on], minlength=N)
        low = prot | dormant
        p_out = np.where(low, pp.p0_w + pp.n_lct * pp.p_sleep_w,
                         pp.p0_w + n_on * pp.p_lct_w + (pp.n_lct - n_on) * pp.p_sleep_w + traffic_w)
        e_new = energy.battery_step(e, 0.5 * (w.nu[k] + w.nu[k + 1]) * arr, p_out, dt, cap, pp)
        peak = np.where(e_new > e, e_new, np.maximum(peak, e_new))
        e = e_new
        soc = e / cap
        newly = (soc <= pp.soc_res) & ~prot
        prot = np.where(prot, soc < pp.soc_rec, soc <= pp.soc_res)
        if k >= w.k0:
            soc_trace[k - w.k0] = soc
            acc['steps'] += 1
            off_g = rates.sum()
            acc['offered'] += off_g * dt
            acc['delivered'] += delivered.sum() * dt
            acc['drop_cong'] += (rates * valid * (1 - fkeep)).sum() * dt
            acc['drop_prot'] += (rates * ~valid).sum() * dt
            acc['drop_wake'] += (rates * valid * fkeep * (1 - f_wake)).sum() * dt
            acc['drop_fail'] += (rates * valid * fkeep * f_wake * (1 - f_fail)).sum() * dt
            acc['energy_wh'] += p_out.sum() * dt / 3600.0
            acc['prot_steps'] += int(prot.sum())
            acc['prot_events'] += int(newly.sum())
            acc['wakeups'] += int(lossy.sum())
            acc['switch_on'] += int(waking.sum())
            acc['on_links'] += float(on.mean())
            acc['dormant'] += float(dormant.mean())
            traf_sum += traffic_w
            ecl = w.nu[k] < 1.0
            ecl_steps += ecl
            on_ecl += np.where(ecl, n_on, 0)
            ok = valid & np.isfinite(rtt)
            hist += np.histogram(rtt[ok], RTT_BINS, weights=delivered[ok])[0]
            acc['stretch_sum'] += (delivered[ok] * prop[ok] / np.maximum(dstar[ok], 1e-9)).sum() * dt
            if prev is not None:
                acc['changes'] += int(((R != prev).any(1) & valid).sum())
            if timeline:
                tl.append(dict(t=float(w.times[k]), soc_min=float(soc.min()), soc_mean=float(soc.mean()),
                               soc_p5=float(np.percentile(soc, 5)), prot=int(prot.sum()),
                               delivered=float(delivered.sum() / off_g), on=float(on.mean()),
                               offered=float(off_g), power_kw=float(p_out.sum() / 1000.0)))
        prev = R
    out = summarise(w, cfg, policy, acc, hist, soc_trace, cap, arr, tl)
    out.update(traffic_w_mean=(traf_sum / max(acc['steps'], 1)).tolist(),
               ecl_frac=(ecl_steps / max(acc['steps'], 1)).tolist(),
               on_in_eclipse=(on_ecl / np.maximum(ecl_steps, 1)).tolist(), lead_epochs=L, gaps=gaps)
    if capture is not None:
        out['_capture'] = cap_out
    if trace:
        out['_soc_trace'] = soc_trace
        out['_nu'] = w.nu[w.k0:w.K]
    return out


def edge_load(E, r, n_edges):
    load = np.zeros(n_edges)
    np.add.at(load, E[E >= 0], np.broadcast_to(r[:, None], E.shape)[E >= 0])
    return load


def accumulate_lb(ld, gr, x_isl, x_up, x_dn, N):
    k = gr['kind']
    i = k == 0
    np.add.at(x_isl, gr['isl'][i], ld[i])
    u = k == 1
    np.add.at(x_up, gr['dst'][u], ld[u])
    d = k == 2
    np.add.at(x_dn, gr['src'][d], ld[d])


def route_epoch(w, cfg, policy, kk, sat_ok, isl_up, on, usable, st, rng, rho, flows_of, rates, gr=None, lut=None,
                gap=False):
    """Routes of all flows for epoch kk with the prices st of the present epoch. When usable is None the
    routes are planned ahead and every sleeping ISL they use is woken in time; otherwise ISLs that cannot
    carry traffic yet are avoided whenever a delay-feasible alternative exists (planned policies)."""
    pp = cfg.power
    N, M, G, F = w.N, w.M, w.G, len(w.fs)
    if gr is None:
        gr = w.graph(kk, sat_ok, isl_up)
        lut = sim.edge_index(gr, w.NN)
    isl = gr['kind'] == 0
    lid = np.where(isl, gr['isl'] % M, 0)
    off = isl & ~(on if usable is None else usable)[lid]
    pen = np.where(off, 1e3, 0.0) if (usable is not None and policy.planned) else None
    r_ref = float(rates.mean())
    mu = routing.MU if policy.route != 'sp' else routing.MU[:1]
    ptr = np.zeros(N)
    x_isl, x_up, x_dn = np.zeros(2 * M), np.zeros(N), np.zeros(N)
    fc = isl.copy() if policy.charge == 'unused' else off.copy()
    R = np.full((F, sim.HMAX), -1, np.int64)
    R0 = np.full((F, sim.HMAX), -1, np.int64)
    dstar = np.full(F, np.inf)
    dbar = float(gr['delay'][isl].mean())
    q = None
    batches = np.array_split(rng.permutation(G), routing.BATCHES if policy.sequential else 1)
    for b in batches:
        if policy.priced():
            q = policy.node_cost(st, ptr)
            c = routing.edge_cost(q, gr, rho, fc if policy.activation else None, pp.p_lct_w - pp.p_sleep_w, r_ref)
        elif policy.route == 'lb':
            c = routing.lb_cost(gr, x_isl, x_up, x_dn, cfg) + 1e-3
        else:
            c = np.zeros(len(gr['src']))
        pos = c[c > 0]
        cbar = pos.mean() if len(pos) else 1.0
        fl = np.concatenate([flows_of[g] for g in b])
        rows = np.concatenate([np.full(len(flows_of[g]), i) for i, g in enumerate(b)])
        best = None
        for j, m_ in enumerate(mu):
            wgt = gr['delay'] + m_ * dbar * c / cbar
            if pen is not None and j > 0:
                wgt = wgt + pen
            P = w.paths(w.trees(gr, wgt, b), rows, fl)
            Ej = sim.path_edges(P, lut)
            ok = P[:, 0] >= 0
            dl = np.where(ok, np.where(Ej >= 0, gr['delay'][np.maximum(Ej, 0)], 0).sum(1), np.inf)
            if j == 0:
                dstar[fl] = dl
                best = P.copy()
                R0[fl] = P
                if pen is not None:
                    Pr = w.paths(w.trees(gr, wgt + pen, b), rows, fl)
                    Er = sim.path_edges(Pr, lut)
                    okr = Pr[:, 0] >= 0
                    dr = np.where(okr, np.where(Er >= 0, gr['delay'][np.maximum(Er, 0)], 0).sum(1), np.inf)
                    take = okr & (dr <= (1.0 + cfg.stretch) * dl + 1e-9)
                    best[take] = Pr[take]
                continue
            take = ok & (dl <= (1.0 + cfg.stretch) * dstar[fl] + 1e-9) if policy.bounded else ok
            best[take] = P[take]
        R[fl] = best
        if policy.sequential:
            Eb = sim.path_edges(best, lut)
            ld = edge_load(Eb, rates[fl], len(gr['src']))
            ptr += sat_power(ld, gr, N, rho)
            accumulate_lb(ld, gr, x_isl, x_up, x_dn, N)
            ue = np.unique(Eb[Eb >= 0])
            fc[ue] = False
            if policy.charge == 'unused':                 # both directions of a used ISL are switched on
                ub = np.zeros(M, bool)
                ub[lid[ue][isl[ue]]] = True
                fc &= ~(isl & ub[lid])
    E = sim.path_edges(R, lut)
    e = np.unique(E[E >= 0])
    e = e[isl[e]]
    links = np.zeros(M, bool)
    links[lid[e]] = True
    if policy.priced() and q is not None:
        q = policy.node_cost(st, ptr)
    g = None
    if gap and hasattr(policy, 'objective'):
        g = gap_certificate(w, gr, st, policy, ptr, R, R0, E, rates, dstar, cfg, rho, links | on, lut, N, M)
    return dict(R=R, dstar=dstar, q=q, ptr=ptr, links=links, gap=g)


def repair(w, cfg, gr, lut, R, dstar, off, flows_of):
    """Flows whose planned path is no longer available (a failure or a protected satellite) are rerouted
    on the shortest path, avoiding ISLs that cannot carry traffic yet when the delay bound allows it."""
    u, v = R[:, 1:], R[:, :-1]
    E = sim.path_edges(R, lut)
    broken = ((u >= 0) & (v >= 0) & (E < 0)).any(1) | (R[:, 0] < 0)
    if not broken.any():
        return R, dstar
    R = R.copy()
    dstar = dstar.copy()
    fl = np.nonzero(broken)[0]
    srcs = np.unique(w.fs[fl])
    row = np.full(w.G, -1)
    row[srcs] = np.arange(len(srcs))
    rows = row[w.fs[fl]]
    P = w.paths(w.trees(gr, gr['delay'], srcs), rows, fl)
    Pr = w.paths(w.trees(gr, gr['delay'] + np.where(off, 1e3, 0.0), srcs), rows, fl)
    d0 = path_delay(P, gr, lut)
    dr = path_delay(Pr, gr, lut)
    take = dr <= (1.0 + cfg.stretch) * d0 + 1e-9
    R[fl] = np.where(take[:, None], Pr, P)
    dstar[fl] = d0
    return R, dstar


def path_delay(P, gr, lut):
    E = sim.path_edges(P, lut)
    return np.where(P[:, 0] >= 0, np.where(E >= 0, gr['delay'][np.maximum(E, 0)], 0).sum(1), np.inf)


def gap_certificate(w, gr, st, policy, ptr, R, R0, E, rates, dstar, cfg, rho, z, lut, N, M):
    """Optimality certificate of the routing of one epoch for fixed terminal states z.

    With arc prices omega at the assigned flows x, convexity gives Psi(x) - Psi* <= Gap, where
    Gap = sum_f lambda_f [omega(p_f) - LB_f] and LB_f is a Lagrangian lower bound on the cheapest
    delay-feasible path: for every mu > 0, min_{tau(p) <= tau_f} omega(p) >= (min_p [tau(p) + mu omega(p)]
    - tau_f) / mu, and the unconstrained minimum of omega is also a lower bound."""
    from scipy.sparse.csgraph import dijkstra
    q = policy.node_cost(st, ptr)
    c = routing.edge_cost(q, gr, rho)
    isl = gr['kind'] == 0
    lid = np.where(isl, gr['isl'] % M, 0)
    bad = isl & ~z[lid]
    cp = np.where(E >= 0, c[np.maximum(E, 0)], 0).sum(1)
    tau = (1.0 + cfg.stretch) * dstar
    src = np.arange(w.G)
    dst = (w.N + w.G + w.fd).astype(np.int64)
    srow = w.fs
    A = gr['A'].copy()

    def dist(wgt):
        A.data = np.where(bad, np.inf, wgt)[gr['perm']].astype(float)
        A.data[~np.isfinite(A.data)] = 0.0
        B = A.copy()
        B.eliminate_zeros()
        return dijkstra(B, directed=True, indices=w.N + src)[srow, dst]

    lb = dist(c + 1e-15)
    dbar = float(gr['delay'][isl].mean())
    cbar = c[c > 0].mean() if (c > 0).any() else 1.0
    for m in GAP_MU:
        mt = m * dbar / cbar
        W = dist(gr['delay'] + mt * c)
        lb = np.maximum(lb, (W - tau) / mt)
    ok = (R[:, 0] >= 0) & np.isfinite(lb)
    gap = float((rates[ok] * np.maximum(cp[ok] - lb[ok], 0.0)).sum())
    E0 = sim.path_edges(R0, lut)
    p_sp = sat_power(edge_load(E0, rates, len(gr['src'])), gr, N, rho)
    # secant (P_REF) against small-step (1 W) sensitivities of the forecast depth
    sec = None
    if '_fc' in st:
        e_, nf_, pseq_, peak_, cap_, arr_, dt_ = st['_fc']
        d1, _ = energy.forecast(e_, nf_, pseq_, dt_, cap_, arr_, st['pp'], peak_, extra_now=1.0)
        b1 = np.maximum(d1 - st['d0'], 0) / 1.0
        b = st['bd']
        act = (b > 0) | (b1 > 0)
        sec = float((np.abs(b - b1) > 0.01 * np.maximum(b, b1))[act].mean()) if act.any() else 0.0
    return dict(obj=policy.objective(st, ptr), obj_sp=policy.objective(st, p_sp), gap=gap, secant_diff=sec,
                viol=int((cp[ok] < lb[ok] - 1e-12 * np.maximum(cp[ok], 1)).sum()))


def sat_power(load, gr, N, rho):
    """Traffic-dependent power (W) of every satellite for edge loads in Gbit/s."""
    k, s, d = gr['kind'], gr['src'], gr['dst']
    p = np.zeros(N)
    i = k == 0
    np.add.at(p, s[i], load[i] * rho['isl_tx'])
    np.add.at(p, d[i], load[i] * rho['isl_rx'])
    u = k == 1
    np.add.at(p, d[u], load[u] * rho['gsl_rx'])
    dn = k == 2
    np.add.at(p, s[dn], load[dn] * rho['gsl_tx'])
    return p


def percentile_hist(h, q):
    c = np.cumsum(h)
    if c[-1] <= 0:
        return float('nan')
    return float(RTT_BINS[1:][np.searchsorted(c, q * c[-1])])


def summarise(w, cfg, policy, acc, hist, soc, cap, arr, tl):
    pp = cfg.power
    days = cfg.hours / 24.0
    dmg = np.array([energy.cycle_damage(soc[:, s], pp) for s in range(w.N)]) / days
    life_y = 1.0 / np.maximum(dmg * 365.0, 1e-12)
    life_c = 1.0 / (dmg * 365.0 + 1.0 / pp.cal_life_y)
    dod = np.array([energy.rainflow(soc[:, s])[0].max() if np.ptp(soc[:, s]) > 0 else 0.0 for s in range(w.N)])
    centre = 0.5 * (RTT_BINS[1:] + RTT_BINS[:-1])
    off = acc['offered']
    hours = acc['steps'] * cfg.dt_s / 3600.0
    return dict(
        policy=policy.name, shell=cfg.shell, day=cfg.day, total_gbps=cfg.total_gbps, diurnal_amp=cfg.diurnal_amp,
        stretch=cfg.stretch, battery_wh=cap, array_w=arr, dod_design=pp.dod_design, t_acq_s=pp.t_acq_s,
        p_lct_w=pp.p_lct_w, p_sleep_w=pp.p_sleep_w, seed=cfg.seed, demand_sigma=cfg.demand_sigma,
        delivered=acc['delivered'] / off, drop_cong=acc['drop_cong'] / off, drop_prot=acc['drop_prot'] / off,
        drop_wake=acc['drop_wake'] / off, drop_fail=acc['drop_fail'] / off,
        rtt_mean=float((hist * centre).sum() / max(hist.sum(), 1e-12)),
        rtt_p95=percentile_hist(hist, 0.95), stretch_mean=acc['stretch_sum'] / max(acc['delivered'], 1e-12),
        changes_per_flow_h=acc['changes'] / len(w.fs) / hours,
        energy_kwh=acc['energy_wh'] / 1000.0, on_frac=acc['on_links'] / max(acc['steps'], 1),
        dormant_frac=acc['dormant'] / max(acc['steps'], 1),
        wakeups_per_h=acc['wakeups'] / hours, prewakes_per_h=acc['prewakes'] / hours,
        switch_on_per_link_orbit=acc['switch_on'] / w.M / (hours * 3600.0 / w.period_s),
        soc_min=float(soc.min()), dod_max=float(dod.max()), dod_p95=float(np.percentile(dod, 95)),
        dod_mean=float(dod.mean()), damage_mean=float(dmg.mean()), damage_max=float(dmg.max()),
        damage_p95=float(np.percentile(dmg, 95)), life_min_y=float(life_y.min()),
        life_p5_y=float(np.percentile(life_y, 5)), life_of_mean_y=float(1.0 / max(dmg.mean() * 365.0, 1e-12)),
        lifec_min_y=float(life_c.min()), lifec_p5_y=float(np.percentile(life_c, 5)),
        prot_sat_hours=acc['prot_steps'] * cfg.dt_s / 3600.0, prot_events=acc['prot_events'],
        cpu_ms_per_step=1000.0 * acc['cpu'] / max(w.K, 1),
        damage=dmg.tolist(), dod=dod.tolist(), timeline=tl)

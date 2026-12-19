"""Routing, terminal-sleep and wake-up policies.

Every policy is described by three choices:
  route  how paths are chosen: 'sp' (shortest delay), 'price' (delay-bounded paths under satellite
         prices q_s) or 'lb' (delay-bounded paths under link and ground-link utilisation);
  sleep  which idle laser terminals are switched off: None, 'idle', 'eclipse', 'priced' or
         'satdorm' (whole eclipsed satellites are made dormant);
  wake   how sleeping links are woken: None (on demand, when a route needs them) or 'plan' (the routes
         of epoch k + L are computed in epoch k from the known geometry and the demand profile, and the
         sleeping ISLs they use are switched on in epoch k), where L = ceil(T_acq / Delta).

For priced routing the energy cost of a directed edge (u -> v) per Gbit/s is
c_e = q_u * rho_tx(e) + q_v * rho_rx(e). An ISL whose terminals are asleep also carries the cost
(q_u + q_v) * (P_L - P_sl) / r_ref of switching them on, with r_ref the mean flow rate. Paths are
chosen by the delay-bounded Lagrangian rule: for multipliers mu_0 = 0 < ... < mu_J, the shortest path
under d_e + mu_j * dbar * c_e / cbar is computed and each flow takes the path with the largest mu_j
whose delay is at most (1 + stretch) times its shortest-path delay.
"""
import numpy as np

MU = np.array([0.0, 2.0, 8.0, 32.0])
BATCHES = 5                   # source batches between cost updates in sequential assignment


class Policy:
    name = 'base'
    route = 'sp'
    sequential = False
    bounded = True
    activation = False            # charge the terminal power of ISLs (priced routing)
    charge = 'asleep'             # which ISLs are charged: 'asleep' or 'unused' in the present epoch
    sleep = None
    wake = None
    d_min = 0                     # minimum number of active ISLs kept per satellite
    planned = False               # sleep after hold_steps idle epochs and keep links on min_on_steps
    tail_p = 1.0                  # p of the p-norm of predicted cycle ageing (1: sum, large: worst)
    forecast = 'demand'           # 'demand': predicted traffic power, 'hold': present power held,
                                  # 'none': present state of charge only
    convex = True
    barrier = True
    guard = 0.40
    kappa = 1.0

    def __init__(self, name=None, **kw):
        if name:
            self.name = name
        for k, v in kw.items():
            if not hasattr(self, k):
                raise AttributeError(k)
            setattr(self, k, v)

    def priced(self):
        return self.route == 'price'

    def node_cost(self, st, ptr):
        return np.zeros(st['N'])


def SP():
    """Shortest propagation delay, all terminals always on."""
    return Policy('SP')


def SPS():
    """Shortest path; every idle ISL sleeps and is woken on demand (minimum-power sleeping in the style
    of Chiaraviglio et al., IEEE/ACM ToN 2012)."""
    return Policy('SP-Sleep', sleep='idle')


def ECS():
    """Shortest path; idle ISLs at eclipsed satellites sleep and are woken on demand (eclipse-driven
    pruning in the style of Hussein et al.)."""
    return Policy('Eclipse-Sleep', sleep='eclipse')


def ECS_WA():
    """Eclipse-Sleep with the same planned sleeping and wake-ahead rule as EAPR: links of the shortest
    paths predicted L epochs ahead are woken in advance and never put to sleep."""
    return Policy('ECS+WA', sleep='eclipse', wake='plan', planned=True)


def LB_ECS_WA():
    """Load-balanced delay-bounded routing with Eclipse-Sleep and wake-ahead of its own predicted routes."""
    return Policy('LB+ECS+WA', route='lb', sequential=True, sleep='eclipse', wake='plan', planned=True)


def SATDORM():
    """Dormancy of whole eclipsed satellites that serve no city, with satellites woken ahead of eclipse
    exit; a greedy version of the satellite-level dormancy of GreenRP and SA-HSO."""
    return Policy('SatDorm', sleep='satdorm', planned=True)


class RER(Policy):
    """Residual-energy routing: battery cost 1/sigma - 1 (Singh et al., MobiCom 1998)."""
    name = 'RER'
    route = 'price'

    def node_cost(self, st, ptr):
        soc = np.clip(st['soc'], 1e-3, 1.0)
        return 1.0 / soc - 1.0


class THR(Policy):
    """State-of-charge threshold routing (Yang et al., JSAC 2016; Macambira et al., 2022)."""
    name = 'THR'
    route = 'price'
    theta = 0.8

    def node_cost(self, st, ptr):
        return (st['soc'] < self.theta).astype(float) * 10.0


class EAPR(Policy):
    """Eclipse- and ageing-aware predictive routing (proposed).

    The predicted depth of the next discharge of satellite s is delta_s = d0_s + beta_s * P_s, where d0_s
    is the forecast over one orbit with the predicted traffic of the later epochs and P_s the traffic
    power assigned in the present epoch. The price is the gradient of the p-norm of predicted cycle
    ageing, F = (sum_s Phi(delta_s)^p)^(1/p), plus a reserve barrier:
        q_s = F^(1-p) Phi(delta_s)^(p-1) Phi'(delta_s) beta_s + barrier term.
    """
    name = 'EAPR'
    route = 'price'
    sequential = True
    activation = True
    charge = 'asleep'
    sleep = 'priced'
    wake = 'plan'
    planned = True
    d_min = 0
    tail_p = 4.0

    def node_cost(self, st, ptr):
        pp = st['pp']
        if self.forecast == 'indicator':                # 1 for satellites in shadow now, else 0
            return (st['nu_now'] < 1.0).astype(float)
        if self.forecast == 'none':
            bd = bm = st['bd_now']
            d = np.clip(st['depth_now'] + bd * ptr, 1e-4, 1.0)
            m = st['soc'] - bd * ptr
        else:
            bd, bm = st['bd'], st['bm']
            d = np.clip(st['d0'] + bd * ptr, 1e-4, 1.0)
            m = st['m0'] - bm * ptr
        b = pp.age_b if self.convex else 1.0
        phi = pp.age_a * d ** b
        q = pp.age_a * b * d ** (b - 1.0) * bd
        if self.tail_p != 1.0:
            F = (phi ** self.tail_p).sum() ** (1.0 / self.tail_p)
            q = q * (phi / max(F, 1e-30)) ** (self.tail_p - 1.0)
        if self.barrier:
            slope = pp.age_a * pp.age_b * 0.3 ** (pp.age_b - 1.0)      # stress slope at a 30 % cycle
            q = q + 2.0 * self.kappa * slope * np.maximum(self.guard - m, 0.0) / 0.1 * bm
        return q

    def objective(self, st, ptr):
        """Predicted ageing F of the present epoch for traffic power ptr (used by the gap certificate)."""
        pp = st['pp']
        d = np.clip(st['d0'] + st['bd'] * ptr, 1e-4, 1.0)
        b = pp.age_b if self.convex else 1.0
        phi = pp.age_a * d ** b
        out = float((phi ** self.tail_p).sum() ** (1.0 / self.tail_p))
        if self.barrier:
            m = st['m0'] - st['bm'] * ptr
            slope = pp.age_a * pp.age_b * 0.3 ** (pp.age_b - 1.0)
            out += float((self.kappa * slope * np.maximum(self.guard - m, 0.0) ** 2 / 0.1).sum())
        return out


def edge_cost(q, gr, rho, off=None, p_act=0.0, r_ref=1.0):
    """Energy cost per Gbit/s of every edge for satellite prices q."""
    k, s, d = gr['kind'], gr['src'], gr['dst']
    c = np.zeros(len(s))
    i = k == 0
    c[i] = q[s[i]] * rho['isl_tx'] + q[d[i]] * rho['isl_rx']
    if off is not None:
        j = i & off
        c[j] += (q[s[j]] + q[d[j]]) * p_act / r_ref
    u = k == 1
    c[u] = q[d[u]] * rho['gsl_rx']
    w = k == 2
    c[w] = q[s[w]] * rho['gsl_tx']
    return c


def lb_cost(gr, x_isl, x_up, x_dn, cfg):
    """Utilisation cost per Gbit/s: present load of the ISL direction over its capacity, and present
    uplink or downlink load of the satellite over the ground-link normaliser."""
    k, s, d = gr['kind'], gr['src'], gr['dst']
    c = np.zeros(len(s))
    i = k == 0
    c[i] = x_isl[gr['isl'][i]] / cfg.isl_gbps
    u = k == 1
    c[u] = x_up[d[u]] / cfg.gsl_ref_gbps
    w = k == 2
    c[w] = x_dn[s[w]] / cfg.gsl_ref_gbps
    return c


def choose_sleep(policy, cand, nu, q, du, dv, on, N):
    """Undirected ISLs to switch off among the candidates."""
    if policy.sleep == 'eclipse':
        cand = cand & ((nu[du] < 1.0) | (nu[dv] < 1.0))
    elif policy.sleep == 'priced':
        cand = cand & ((q[du] + q[dv]) > 0)
    idx = np.nonzero(cand)[0]
    if policy.d_min <= 0 or not len(idx):
        return idx
    deg = np.bincount(du[on], minlength=N) + np.bincount(dv[on], minlength=N)
    benefit = q[du[idx]] + q[dv[idx]] if q is not None else np.zeros(len(idx))
    out = []
    for i in idx[np.argsort(-benefit, kind='stable')]:
        a, b = du[i], dv[i]
        if deg[a] > policy.d_min and deg[b] > policy.d_min:
            deg[a] -= 1
            deg[b] -= 1
            out.append(i)
    return np.array(out, dtype=np.int64)

"""Time-stepped, flow-level simulation of energy-aware routing in a LEO mega-constellation.

Every DT seconds the controller recomputes the routes of all city-to-city flows, the traffic is
forwarded over the inter-satellite links (ISLs) and ground links (GSLs), and every satellite updates
its battery from the solar input and the power drawn by its terminals and forwarding. A satellite
whose battery falls to the reserve switches its forwarding off until it has recharged.
"""
import os
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import orbit
import energy

HERE = os.path.dirname(os.path.abspath(__file__))
HMAX = 64                     # maximum stored path length (nodes)


@dataclass
class Config:
    shell: str = 'starlink550'
    day: float = 0.0          # start day after 2000-01-01 00:00 UTC
    warmup_h: float = 6.0
    hours: float = 24.0
    dt_s: float = 60.0
    n_cities: int = 100
    total_gbps: float = 150.0           # daily-mean offered traffic of all flows
    diurnal_amp: float = 0.5            # amplitude A of the diurnal profile g(h)
    peak_hour: float = 21.0             # local hour of the daily maximum
    low_hour: float = 5.0               # local hour of the daily minimum
    isl_gbps: float = 10.0              # capacity of one ISL direction
    buffer_ms: float = 10.0             # drain time of a full ISL queue
    pkt_ms: float = 0.0012              # 1500-byte packet at 10 Gb/s
    stretch: float = 0.10               # delay bound: path delay <= (1 + stretch) * shortest
    seed: int = 0
    demand_sigma: float = 0.0           # log-normal noise of every flow rate around the daily profile
    demand_block_min: float = 15.0      # the noise is redrawn every block
    gsl_ref_gbps: float = 10.0          # normaliser of ground-link load in load-balanced routing
    hold_steps: int = 2                 # idle steps before a link may sleep (planned sleeping)
    min_on_steps: int = 5               # a link stays on at least this long after a switch-on
    isl_mtbf_h: float = 0.0             # 0 disables random failures
    isl_mttr_s: float = 60.0
    sat_mtbf_h: float = 0.0
    sat_mttr_s: float = 600.0
    power: energy.PowerParams = field(default_factory=energy.PowerParams)


def diurnal(hour, amp, low, peak):
    """Daily demand profile with mean one: a half-cosine rise from the minimum at `low` to the maximum
    at `peak`, and a half-cosine fall back to the minimum."""
    rise = (peak - low) % 24.0
    x = (hour - low) % 24.0
    return np.where(x <= rise, 1.0 - amp * np.cos(np.pi * x / rise),
                    1.0 + amp * np.cos(np.pi * (x - rise) / (24.0 - rise)))


class World:
    """Geometry, illumination and traffic demand for one simulated period."""

    def __init__(self, cfg):
        self.cfg = cfg
        c = orbit.SHELLS[cfg.shell]
        self.N = c['planes'] * c['per_plane']
        self.period_s = 86400.0 / c['mean_motion']
        self.H = int(np.ceil(self.period_s / cfg.dt_s))              # forecast horizon (steps)
        self.K = int(round((cfg.warmup_h + cfg.hours) * 3600 / cfg.dt_s))
        self.k0 = int(round(cfg.warmup_h * 3600 / cfg.dt_s))         # first measured step
        t0 = cfg.day * 86400.0
        self.times = t0 + cfg.dt_s * np.arange(self.K + self.H + 1)
        teme, self.ecef = orbit.propagate(cfg.shell, self.times)
        self.nu = orbit.illumination(teme, orbit.sun_position(self.times)).astype(np.float32)
        isl = orbit.plus_grid(cfg.shell)
        self.M = len(isl)
        self.du = np.r_[isl[:, 0], isl[:, 1]].astype(np.int32)
        self.dv = np.r_[isl[:, 1], isl[:, 0]].astype(np.int32)
        self.isl_ms = (np.linalg.norm(self.ecef[:, self.du] - self.ecef[:, self.dv], axis=2)
                       / orbit.C_KM_PER_MS).astype(np.float32)
        self.names, self.lon, self.gxyz = orbit.ground_stations(os.path.join(HERE, 'data', 'ground_stations_top100.txt'),
                                                                cfg.n_cities)
        self.G = G = len(self.names)
        self.gsl_max = orbit.max_gsl_km(cfg.shell)
        pop = 1.0 / np.arange(1, G + 1)                               # Zipf city sizes by rank
        s, d = np.meshgrid(np.arange(G), np.arange(G), indexing='ij')
        m = s != d
        self.fs, self.fd = s[m].astype(np.int32), d[m].astype(np.int32)
        dem = pop[self.fs] * pop[self.fd]
        self.dem = dem / dem.sum()
        self.NN = self.N + 2 * G                                      # satellites, GS-out, GS-in
        self.noise = None
        if cfg.demand_sigma > 0:
            nb = int(np.ceil(len(self.times) * cfg.dt_s / (cfg.demand_block_min * 60.0))) + 1
            z = np.random.default_rng(1000 + cfg.seed).standard_normal((nb, len(self.fs)))
            self.noise = np.exp(cfg.demand_sigma * z - 0.5 * cfg.demand_sigma ** 2).astype(np.float32)
        self._gsl_pred = None

    def profile(self, k):
        """Expected rate of every flow at step k (Gbit/s): the diurnal profile by local solar time at both ends."""
        cfg = self.cfg
        hour = ((self.times[k] / 3600.0) % 24.0 + self.lon / 15.0) % 24.0
        g = diurnal(hour, cfg.diurnal_amp, cfg.low_hour, cfg.peak_hour)
        return cfg.total_gbps * self.dem * 0.5 * (g[self.fs] + g[self.fd])

    def rates(self, k):
        """Offered rate of every flow at step k (Gbit/s): the profile times the random fluctuation."""
        r = self.profile(k)
        if self.noise is not None:
            b = int(k * self.cfg.dt_s // (self.cfg.demand_block_min * 60.0))
            r = r * self.noise[b]
        return r

    def gsl_forecast(self, rho):
        """Predicted ground-link power (W) of every satellite at every step, from the demand profile and the
        known geometry: the traffic sent and received by each city is shared equally by the satellites in
        its view."""
        if self._gsl_pred is not None:
            return self._gsl_pred
        T = len(self.times) - 1
        out = np.zeros((T, self.N), np.float32)
        for k in range(T):
            r = self.profile(k)
            snd = np.bincount(self.fs, r, self.G)
            rcv = np.bincount(self.fd, r, self.G)
            dist = np.linalg.norm(self.gxyz[:, None, :] - self.ecef[k][None, :, :], axis=2)
            vis = dist <= self.gsl_max
            n = np.maximum(vis.sum(1), 1)
            w = (snd * rho['gsl_rx'] + rcv * rho['gsl_tx']) / n
            out[k] = w @ vis
        self._gsl_pred = out
        return out

    def graph(self, k, sat_ok, isl_ok):
        """Directed edge list at step k: ISLs, uplinks (GS-out -> sat) and downlinks (sat -> GS-in)."""
        N, G = self.N, self.G
        ok = isl_ok[np.arange(2 * self.M) % self.M] & sat_ok[self.du] & sat_ok[self.dv]
        ei = np.nonzero(ok)[0]
        dist = np.linalg.norm(self.gxyz[:, None, :] - self.ecef[k][None, :, :], axis=2)
        g, s = np.nonzero((dist <= self.gsl_max) & sat_ok[None, :])
        gms = (dist[g, s] / orbit.C_KM_PER_MS).astype(np.float32)
        src = np.r_[self.du[ei], N + g, s]
        dst = np.r_[self.dv[ei], s, N + G + g]
        delay = np.r_[self.isl_ms[k][ei], gms, gms]
        kind = np.r_[np.zeros(len(ei), np.int8), np.ones(len(g), np.int8), np.full(len(g), 2, np.int8)]
        A = coo_matrix((np.arange(len(src), dtype=float) + 1, (src, dst)), shape=(self.NN, self.NN)).tocsr()
        perm = (A.data - 1).astype(np.int64)
        eid = np.full(len(src), -1, np.int64)
        eid[:len(ei)] = ei
        return dict(A=A, perm=perm, src=src, dst=dst, delay=delay, kind=kind, isl=eid)

    def trees(self, gr, w, sources):
        A = gr['A'].copy()
        A.data = w[gr['perm']].astype(float)
        return dijkstra(A, directed=True, indices=self.N + sources, return_predecessors=True)[1]

    def paths(self, pred, rows, flows):
        """Node paths (destination first, -1 padded) of the given flows; rows[i] is the row of pred
        holding the tree of flow i's source."""
        N, G = self.N, self.G
        F = len(flows)
        R = np.full((F, HMAX), -1, np.int64)
        cur = (N + G + self.fd[flows]).astype(np.int64)
        R[:, 0] = cur
        act = np.ones(F, bool)
        for h in range(1, HMAX):
            idx = np.nonzero(act)[0]
            if not len(idx):
                break
            nxt = pred[rows[idx], cur[idx]]
            bad = nxt < 0
            R[idx[bad]] = -1
            act[idx[bad]] = False
            good = idx[~bad]
            R[good, h] = nxt[~bad]
            cur[good] = nxt[~bad]
            act[good[nxt[~bad] == N + self.fs[flows[good]]]] = False
        return R


def edge_index(gr, NN):
    """Sparse lookup from (u, v) to edge-list position."""
    return coo_matrix((np.arange(len(gr['src'])) + 1, (gr['src'], gr['dst'])), shape=(NN, NN)).tocsr()


def path_edges(R, lut):
    """Edge-list positions along each path (-1 padded)."""
    u, v = R[:, 1:], R[:, :-1]
    m = (u >= 0) & (v >= 0)
    E = np.full(u.shape, -1, np.int64)
    if m.any():
        E[m] = np.asarray(lut[u[m], v[m]]).ravel() - 1
    return E


def failure_schedule(cfg, M, N, rng):
    """Random ISL and satellite outages: list of (start, end) times per element."""
    T = (cfg.warmup_h + cfg.hours) * 3600.0
    out = {}
    for kind, n, mtbf, mttr in (('isl', M, cfg.isl_mtbf_h, cfg.isl_mttr_s), ('sat', N, cfg.sat_mtbf_h, cfg.sat_mttr_s)):
        ev = []
        if mtbf > 0:
            for i in range(n):
                t = rng.exponential(mtbf * 3600.0)
                while t < T:
                    d = rng.exponential(mttr)
                    ev.append((i, t, t + d))
                    t += d + rng.exponential(mtbf * 3600.0)
        out[kind] = np.array(ev).reshape(-1, 3)
    return out


def up_mask(ev, n, t0, t1):
    """Elements that are up during the whole interval [t0, t1)."""
    ok = np.ones(n, bool)
    if len(ev):
        hit = (ev[:, 1] < t1) & (ev[:, 2] > t0)
        ok[ev[hit, 0].astype(int)] = False
    return ok

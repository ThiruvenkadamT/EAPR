"""Satellite power, battery and battery-ageing models.

Power drawn by satellite s:  P_s = P0 + n_lct * P_lct + sum over roles of rho_role * traffic_role.
Power generated:             P_in = nu * P_arr (sun-tracking array, nu = illuminated fraction).
Battery energy:              E <- min(E_max, E + dt * [eta_c (P_in - P_s)^+ - (P_s - P_in)^+ / eta_d]),
                             protection mode below the reserve E_res (forwarding switched off).
Cycle ageing:                rainflow counting of the state-of-charge trace and the stress function
                             Phi(delta) = a * delta^b per full cycle (Xu et al., IEEE TPWRS 2018).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class PowerParams:
    p0_w: float = 300.0          # platform and payload base load (W)
    n_lct: int = 4               # laser communication terminals per satellite
    p_lct_w: float = 70.0        # electrical power per active terminal (W)
    p_sleep_w: float = 5.0       # power per terminal in sleep mode (W)
    t_acq_s: float = 20.0        # pointing, acquisition and tracking time to restore a sleeping ISL (s)
    rho_gsl_tx: float = 0.05     # W per Mbit/s sent on the ground link
    rho_gsl_rx: float = 0.01     # W per Mbit/s received on the ground link
    zeta_isl: float = 0.1        # per-bit cost of an optical ISL relative to the ground link
    eta_c: float = 0.95          # charge efficiency
    eta_d: float = 0.95          # discharge efficiency
    dod_design: float = 0.30     # design depth of discharge used to size the battery
    design_traffic_w: float = 150.0   # traffic power added to the base load for battery sizing
    eclipse_design_min: float = 35.8   # longest eclipse at the shell altitude (min)
    array_margin: float = 1.15   # solar array margin over the orbit-average design load
    soc_res: float = 0.20        # reserve state of charge; below it forwarding is switched off
    soc_rec: float = 0.30        # state of charge at which forwarding is restored
    age_a: float = 5.24e-4       # cycle-stress coefficient
    age_b: float = 2.03          # cycle-stress exponent
    cal_life_y: float = 15.3     # calendar life at the reference state (k_t = 4.14e-10 /s to 20 % fade)

    @property
    def base_w(self):
        return self.p0_w + self.n_lct * self.p_lct_w

    def rho(self):
        """W per Gbit/s for ISL transmit, ISL receive, GSL transmit (downlink), GSL receive (uplink)."""
        k = 1000.0
        return dict(isl_tx=self.zeta_isl * self.rho_gsl_tx * k, isl_rx=self.zeta_isl * self.rho_gsl_rx * k,
                    gsl_tx=self.rho_gsl_tx * k, gsl_rx=self.rho_gsl_rx * k)

    def sized(self, shadow_fraction):
        """Battery capacity (Wh) and array power (W) for the design load (sizing rule of LEO power systems)."""
        load = self.base_w + self.design_traffic_w
        cap_wh = load * self.eclipse_design_min / 60.0 / (self.dod_design * self.eta_d)
        f = shadow_fraction
        arr = self.array_margin * load * (1.0 + f / (1.0 - f) / (self.eta_c * self.eta_d))
        return cap_wh, arr


def battery_step(e_wh, p_in, p_out, dt_s, cap_wh, pp):
    """One time step of the battery energy balance (all arrays per satellite)."""
    net = p_in - p_out
    de = np.where(net >= 0, pp.eta_c * net, net / pp.eta_d) * dt_s / 3600.0
    return np.clip(e_wh + de, 0.0, cap_wh)


def forecast(e_wh, nu_future, p_out, dt_s, cap_wh, arr_w, pp, run_max, extra_now=0.0):
    """Predicted state-of-charge trajectory over the horizon. The first step is the current epoch,
    in which the power is p_out + extra_now; the later steps use p_out. p_out is either one value per
    satellite (held over the horizon) or an array (horizon, satellites) of predicted powers.
    Returns the predicted depth of the current discharge (largest drawdown from the running maximum,
    including the past maximum run_max) and the minimum predicted state of charge."""
    e = e_wh.copy()
    peak = np.maximum(run_max, e)
    depth = (peak - e) / cap_wh
    lo = e.copy()
    p_out = np.asarray(p_out)
    for k in range(nu_future.shape[0]):
        p = p_out[k] if p_out.ndim == 2 else p_out
        e = battery_step(e, nu_future[k] * arr_w, p + (extra_now if k == 0 else 0.0), dt_s, cap_wh, pp)
        peak = np.maximum(peak, e)
        depth = np.maximum(depth, (peak - e) / cap_wh)
        lo = np.minimum(lo, e)
    return depth, lo / cap_wh


def turning_points(x):
    """Reversal points of a series (plateaus removed, end points kept)."""
    x = np.asarray(x, dtype=float)
    d = np.diff(x)
    keep = d != 0
    if not keep.any():
        return x[:1]
    idx = np.r_[0, np.nonzero(keep)[0] + 1]
    y = x[idx]
    s = np.sign(np.diff(y))
    rev = np.nonzero(s[1:] != s[:-1])[0] + 1
    return y[np.r_[0, rev, len(y) - 1]]


def rainflow(x):
    """Rainflow cycle counting (ASTM E1049-85, three-point method).
    Returns arrays (range, count) with count 1.0 for full cycles and 0.5 for half cycles."""
    stack, rng, cnt = [], [], []
    for p in turning_points(x):
        stack.append(p)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                rng.append(Y); cnt.append(0.5)
                stack.pop(0)
            else:
                rng.append(Y); cnt.append(1.0)
                last = stack.pop()
                stack.pop(); stack.pop()
                stack.append(last)
    for i in range(len(stack) - 1):
        rng.append(abs(stack[i + 1] - stack[i])); cnt.append(0.5)
    return np.array(rng), np.array(cnt)


def cycle_damage(soc, pp):
    """Cycle-ageing damage (fraction of battery life) of a state-of-charge trace."""
    r, c = rainflow(soc)
    return float((c * pp.age_a * r ** pp.age_b).sum())

"""Constellation geometry: Walker-delta shells propagated with SGP4, +Grid inter-satellite links,
ground stations, the Sun position and the illuminated fraction of each satellite.

Orbits follow the conventions of the Hypatia framework (Kassing et al., IMC 2020): circular orbits,
epoch 2000-01-01 00:00 UTC, adjacent planes offset by half a slot. The Sun position uses the
low-precision solar coordinates and the conical Earth-shadow model of Montenbruck and Gill,
Satellite Orbits (Springer, 2000), Sections 3.3.2 and 3.4.2.
"""
import numpy as np
from sgp4.api import Satrec, SatrecArray, WGS72
from sgp4.propagation import gstime

C_KM_PER_MS = 299.792458              # speed of light (km/ms)
R_EARTH_KM = 6378.137
R_SUN_KM = 696000.0
EPOCH_JD = 2451544.5                  # 2000-01-01 00:00 UTC
EPOCH_SGP4 = 18263.0                  # same instant in days since 1949-12-31 00:00 UT

SHELLS = {
    'starlink550': dict(label='Starlink shell 1', planes=72, per_plane=22, inc_deg=53.0, mean_motion=15.19,
                        alt_km=550.0, gsl_cone_km=940.7),
    'kuiper630': dict(label='Kuiper shell 1', planes=34, per_plane=34, inc_deg=51.9, mean_motion=14.80,
                      alt_km=630.0, gsl_cone_km=630.0 / np.tan(np.radians(30.0))),
}


def satrecs(shell):
    c = SHELLS[shell]
    recs = []
    for p in range(c['planes']):
        raan = p * 360.0 / c['planes']
        shift = 180.0 / c['per_plane'] if p % 2 else 0.0
        for s in range(c['per_plane']):
            ma = shift + s * 360.0 / c['per_plane']
            r = Satrec()
            r.sgp4init(WGS72, 'i', len(recs) + 1, EPOCH_SGP4, 0.0, 0.0, 0.0, 1e-7, 0.0,
                       np.radians(c['inc_deg']), np.radians(ma), c['mean_motion'] * 2 * np.pi / 1440.0,
                       np.radians(raan))
            recs.append(r)
    return SatrecArray(recs)


def propagate(shell, times_s):
    """Satellite positions in km at times_s (seconds after the epoch).
    Returns (teme, ecef), each of shape (T, N, 3)."""
    times_s = np.asarray(times_s, dtype=float)
    jd = np.full(len(times_s), EPOCH_JD) + np.floor(times_s / 86400.0)
    fr = (times_s % 86400.0) / 86400.0
    err, r, _ = satrecs(shell).sgp4(jd, fr)
    if err.any():
        raise RuntimeError('SGP4 propagation error')
    teme = np.transpose(r, (1, 0, 2))
    th = np.array([gstime(a + b) for a, b in zip(jd, fr)])
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    ecef = np.empty_like(teme)
    ecef[..., 0] = c * teme[..., 0] + s * teme[..., 1]
    ecef[..., 1] = -s * teme[..., 0] + c * teme[..., 1]
    ecef[..., 2] = teme[..., 2]
    return teme, ecef


def plus_grid(shell):
    """Undirected +Grid ISLs: next satellite in the same plane and the same slot in the next plane."""
    c = SHELLS[shell]
    idx = np.arange(c['planes'] * c['per_plane']).reshape(c['planes'], c['per_plane'])
    intra = np.stack([idx.ravel(), np.roll(idx, -1, axis=1).ravel()], 1)
    inter = np.stack([idx.ravel(), np.roll(idx, -1, axis=0).ravel()], 1)
    return np.vstack([intra, inter])


def max_gsl_km(shell):
    c = SHELLS[shell]
    return float(np.hypot(c['gsl_cone_km'], c['alt_km']))


def ground_stations(path, n=100):
    """Cities on the WGS72 ellipsoid: names, longitudes (deg) and Earth-fixed positions (km)."""
    names, lat, lon = [], [], []
    with open(path) as f:
        for line in f:
            p = line.strip().split(',')
            names.append(p[1])
            lat.append(float(p[2]))
            lon.append(float(p[3]))
    names, lat, lon = names[:n], np.array(lat[:n]), np.array(lon[:n])
    a, fl = 6378.135, 1.0 / 298.26
    e2 = 2 * fl - fl * fl
    la, lo = np.radians(lat), np.radians(lon)
    nn = a / np.sqrt(1 - e2 * np.sin(la) ** 2)
    xyz = np.stack([nn * np.cos(la) * np.cos(lo), nn * np.cos(la) * np.sin(lo), nn * (1 - e2) * np.sin(la)], 1)
    return names, lon, xyz


def sun_position(times_s):
    """Geocentric Sun position (km) in the equatorial frame, low-precision solar coordinates."""
    T = (EPOCH_JD + np.asarray(times_s, dtype=float) / 86400.0 - 2451545.0) / 36525.0
    M = np.radians(357.5256 + 35999.049 * T)
    lam = np.radians(282.9400) + M + np.radians((6892.0 * np.sin(M) + 72.0 * np.sin(2 * M)) / 3600.0)
    r = (149.619 - 2.499 * np.cos(M) - 0.021 * np.cos(2 * M)) * 1e6
    eps = np.radians(23.43929111)
    return np.stack([r * np.cos(lam), r * np.sin(lam) * np.cos(eps), r * np.sin(lam) * np.sin(eps)], -1)


def illumination(teme, sun):
    """Illuminated fraction nu in [0, 1] of each satellite (conical shadow with penumbra).
    teme: (T, N, 3) km; sun: (T, 3) km."""
    d = sun[:, None, :] - teme
    rn = np.linalg.norm(teme, axis=-1)
    dn = np.linalg.norm(d, axis=-1)
    a = np.arcsin(np.clip(R_SUN_KM / dn, -1, 1))                 # apparent Sun radius
    b = np.arcsin(np.clip(R_EARTH_KM / rn, -1, 1))               # apparent Earth radius
    c = np.arccos(np.clip(-(teme * d).sum(-1) / (rn * dn), -1, 1))  # Sun-Earth apparent separation
    nu = np.ones_like(c)
    umbra = c < b - a
    part = (c < a + b) & ~umbra
    cc, aa, bb = c[part], a[part], b[part]
    x = (cc ** 2 + aa ** 2 - bb ** 2) / (2 * cc)
    y = np.sqrt(np.clip(aa ** 2 - x ** 2, 0, None))
    A = aa ** 2 * np.arccos(np.clip(x / aa, -1, 1)) + bb ** 2 * np.arccos(np.clip((cc - x) / bb, -1, 1)) - cc * y
    nu[part] = 1.0 - A / (np.pi * aa ** 2)
    nu[umbra] = 0.0
    return np.clip(nu, 0.0, 1.0)


def beta_angle(teme, vel_dir, sun):
    """Angle (deg) between the orbit plane and the Sun direction for each satellite."""
    h = np.cross(teme, vel_dir)
    h /= np.linalg.norm(h, axis=-1, keepdims=True)
    s = sun / np.linalg.norm(sun, axis=-1, keepdims=True)
    return np.degrees(np.arcsin(np.clip((h * s[:, None, :]).sum(-1), -1, 1)))

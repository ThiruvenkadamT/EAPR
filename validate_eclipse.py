"""Eclipse duration per orbit from the conical shadow model against the closed-form cylindrical-shadow
duration T_e = (T / pi) * arccos( sqrt(h^2 + 2 R h) / ((R + h) cos beta) ), for every plane of the shell."""
import json
import os
import numpy as np
import orbit

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'validation_eclipse.json')


def main(shell='starlink550', days=(0.0, 79.0, 172.0), dt=5.0):
    c = orbit.SHELLS[shell]
    period = 86400.0 / c['mean_motion']
    R, h = orbit.R_EARTH_KM, c['alt_km']
    rows = []
    for day in days:
        t = day * 86400.0 + np.arange(0.0, period, dt)
        teme, _ = orbit.propagate(shell, t)
        sun = orbit.sun_position(t)
        nu = orbit.illumination(teme, sun)
        vel = np.gradient(teme, axis=0)
        beta = orbit.beta_angle(teme, vel, sun).mean(0)
        idx = np.arange(0, c['planes'] * c['per_plane'], c['per_plane'])
        umbra = (nu[:, idx] == 0).sum(0) * dt / 60.0
        shadow = (nu[:, idx] < 1).sum(0) * dt / 60.0
        x = np.sqrt(h * h + 2 * R * h) / ((R + h) * np.cos(np.radians(beta[idx])))
        cyl = np.where(x < 1, period / np.pi * np.arccos(np.minimum(x, 1.0)) / 60.0, 0.0)
        for p in range(len(idx)):
            rows.append(dict(day=day, plane=p, beta=float(beta[idx][p]), umbra_min=float(umbra[p]),
                             shadow_min=float(shadow[p]), cyl_min=float(cyl[p])))
    err = np.array([r['umbra_min'] - r['cyl_min'] for r in rows if r['cyl_min'] > 0])
    summary = dict(period_min=period / 60.0, max_shadow_min=max(r['shadow_min'] for r in rows),
                   mean_abs_diff_min=float(np.abs(err).mean()), max_abs_diff_min=float(np.abs(err).max()),
                   penumbra_mean_min=float(np.mean([r['shadow_min'] - r['umbra_min'] for r in rows if r['shadow_min'] > 0])),
                   step_s=dt)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dict(rows=rows, summary=summary), open(OUT, 'w'), indent=1)
    print(summary)


if __name__ == '__main__':
    main()

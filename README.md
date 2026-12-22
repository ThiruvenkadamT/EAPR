# EAPR: eclipse- and ageing-aware predictive routing for LEO mega-constellations

Flow-level simulator and experiments for joint routing and laser-link sleep in LEO mega-constellations
(Starlink shell 1 and Kuiper shell 1). It models SGP4 orbits with a conical Earth shadow, +Grid laser
inter-satellite links (ISLs) with a sleep state and an acquisition time, diurnal city-to-city traffic, a
terminal-level power model, the battery energy balance, and rainflow cycle ageing with calendar ageing.

## Requirements
Python 3.10 or newer.
```
pip install -r requirements.txt
```

## Files
| File | Content |
|---|---|
| `orbit.py` | Walker-delta shells (SGP4), +Grid ISLs, cities, Sun position and conical Earth shadow |
| `energy.py` | Power parameters, battery sizing and energy balance, state-of-charge forecast, rainflow counting, cycle ageing |
| `sim.py` | Configuration, geometry, diurnal traffic with optional noise, ground-link demand forecast, routing graph, failures |
| `routing.py` | EAPR and the baselines SP, RER, THR, SP-Sleep, Eclipse-Sleep, ECS+WA, LB+ECS+WA and SatDorm |
| `run.py` | Simulation loop: planned or immediate routing, forwarding, wake-up and sleep, battery update, metrics, optimality certificate |
| `experiments.py` | All experiments (main comparison over six dates, Kuiper, ablation, delay bound, seeds, acquisition time, terminal power, load, battery size, array margin, power-limited arrays, 15-s epochs, 100 Gbit/s links, seeds on two dates, minimum on-time, failures, timing) |
| `packet_check.py` | Packet-level replay of the busiest epoch against the flow-level forwarding model |
| `packet_check_routes.py` | Packet-level replay with the routes of EAPR, SP and ECS+WA from the full simulation, and the check of the finite-difference prices |
| `ageing_robustness.py` | Cycle life of the main runs under other cycle-stress exponents |
| `validate_eclipse.py` | Shadow time per orbit against the closed-form cylindrical-shadow duration |
| `summary.py` | Prints the main metrics of an experiment |
| `data/` | City list of the Hypatia project (MIT licence, see `data/HYPATIA_LICENSE.txt`) |

## Reproducing the results
All runs are deterministic for a given seed. Every run of `experiments.py` is stored as
`results/<experiment>/<run>.json` (with the state-of-charge traces of the main runs as `.npz`) and is skipped
if its file already exists. The complete set of experiments takes about 28 h of CPU time;
`run_all.sh` uses two parallel queues.
```
bash run_all.sh
python3 summary.py main
```
Single experiments:
```
python3 experiments.py main          # all schemes, Starlink shell 1, six dates
python3 experiments.py main 0        # first date only
python3 experiments.py ablation
python3 packet_check.py 0 SP 500     # day, scheme, replayed interval in ms
```
A single run of EAPR on one day (about 7 min):
```
python3 -c "import sim, run, routing; r = run.simulate(sim.Config(warmup_h=3), routing.EAPR()); print(r['delivered'], r['life_min_y'])"
```

## Main settings
Route update every 60 s; 3 h warm-up and 24 h measured from 00:00 UTC of each date (days 0, 61, 122, 183,
244 and 305 of 2000); 100 cities and 9,900 flows with a daily mean of 150 Gbit/s; ISL capacity 10 Gbit/s;
laser terminal 70 W on and 5 W asleep, acquisition 20 s; battery and solar array sized for a 30 % depth of
discharge at the design load in the longest eclipse. All parameters are defined in `sim.Config`,
`energy.PowerParams` and the policy definitions in `routing.py`.

## Output metrics
Each result file holds the delivered traffic and its losses (congestion, acquisition, failure), the RTT,
route changes, active ISLs, lossy wake-ups, switch-ons per link and orbit, the per-satellite daily cycle
ageing (`damage`), the cycle life of the constellation, of the worst satellite and the 5th percentile, the
service life with calendar ageing, and the CPU time per epoch. EAPR runs of the main experiment also store
the optimality certificate of sampled epochs (`gaps`).

## Licence

This repository is released under the Creative Commons Attribution 4.0
International licence (CC BY 4.0). See the LICENSE file. The files in data/
keep their original Hypatia licence.

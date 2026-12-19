"""Print the main metrics of every run of one experiment: python3 summary.py <experiment>."""
import glob
import json
import sys

KEYS = ['delivered', 'drop_cong', 'drop_wake', 'rtt_mean', 'wakeups_per_h', 'switch_on_per_link_orbit', 'on_frac',
        'life_of_mean_y', 'life_min_y', 'life_p5_y', 'lifec_min_y', 'dod_max', 'cpu_ms_per_step']
for f in sorted(glob.glob(f'results/{sys.argv[1]}/*.json')):
    r = json.load(open(f))
    print(f.split('/')[-1][:-5].ljust(40), ' '.join(f'{k}={float(r[k]):.4g}' for k in KEYS if k in r))

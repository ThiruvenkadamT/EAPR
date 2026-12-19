#!/bin/bash
# Runs every experiment in two parallel queues. Finished runs are skipped, so the script can be restarted.
cd "$(dirname "$0")"
mkdir -p results
export OMP_NUM_THREADS=1
python3 validate_eclipse.py
( for e in main ablation seeds seeds183 power load powerlim; do python3 experiments.py $e; done; python3 experiments.py powerlim 183 ) > results/log_queue1.txt 2>&1 &
( for e in kuiper stretch acq dod array dt15 isl100 ton failure timing; do python3 experiments.py $e; done
  python3 packet_check.py 0 SP 500
  python3 packet_check_routes.py
  python3 ageing_robustness.py ) > results/log_queue2.txt 2>&1 &
wait

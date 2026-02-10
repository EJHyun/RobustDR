#!/bin/bash
set -euo pipefail

: '
Drop CL sweep (swap_cl_weight=0)
Usage:
  ./run_drop_sweep.sh <dataset> <drop_rate>
Example:
  ./run_drop_sweep.sh amazon_video 0.1
'

dataset="${1:?dataset required}"
drop_rate="${2:?drop_rate required (float)}"

weights=(10 0.1 0.01 0.001 0.0001)

for drop_cl_weight in "${weights[@]}"; do
  echo "=== Running drop_cl_weight=${drop_cl_weight}, swap_cl_weight=0 ==="
  ./run.sh "$dataset" "$drop_rate" "$drop_cl_weight" 0
  echo "=== Done drop_cl_weight=${drop_cl_weight} ==="
  echo
  sleep 1
done

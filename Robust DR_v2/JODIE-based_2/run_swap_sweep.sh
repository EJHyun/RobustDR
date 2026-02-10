#!/bin/bash
set -euo pipefail

: '
Swap CL sweep (drop_cl_weight=0)
Usage:
  ./run_swap_sweep.sh <dataset> <drop_rate>
Example:
  ./run_swap_sweep.sh amazon_video 0.1
'

dataset="${1:?dataset required}"
drop_rate="${2:?drop_rate required (float)}"

weights=(10 0.1 0.01 0.001 0.0001)

for swap_cl_weight in "${weights[@]}"; do
  echo "=== Running drop_cl_weight=0, swap_cl_weight=${swap_cl_weight} ==="
  ./run.sh "$dataset" "$drop_rate" 0 "$swap_cl_weight"
  echo "=== Done swap_cl_weight=${swap_cl_weight} ==="
  echo
  sleep 1
done

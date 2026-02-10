#!/bin/bash
set -euo pipefail

: '
Robust DR - 여러 데이터셋과 CL weight 조합 실험 자동 실행 스크립트

Usage:
$ ./run_experiments.sh <drop_rate>

Example:
$ ./run_experiments.sh 0.1
'

drop_rate="${1:?drop_rate required (float)}"

# 데이터셋 리스트
datasets=(
    "wikipedia"
    "lastfm"
    "douban_movie"
    "yoochoose"
)

# CL weight 조합 리스트
# (drop_cl_weight, swap_cl_weight)
experiments=(
    "1 1"
    "0 1"
    "1 0"
    "0 0"
)

echo "=========================================="
echo "Starting experiments"
echo "Drop rate: $drop_rate"
echo "Datasets: ${datasets[@]}"
echo "Total experiments per dataset: ${#experiments[@]}"
echo "Total experiments: $((${#datasets[@]} * ${#experiments[@]}))"
echo "=========================================="
echo ""

# 각 데이터셋에 대해 순차 실행
for dataset in "${datasets[@]}"; do
    echo "=========================================="
    echo "DATASET: $dataset"
    echo "=========================================="
    echo ""
    
    # 각 실험 조합 순차 실행
    for exp in "${experiments[@]}"; do
        read -r drop_cl_weight swap_cl_weight <<< "$exp"
        
        echo "=========================================="
        echo "Dataset: $dataset"
        echo "Experiment: drop_cl_weight=$drop_cl_weight, swap_cl_weight=$swap_cl_weight"
        echo "=========================================="
        
        ./run.sh "$dataset" "$drop_rate" "$drop_cl_weight" "$swap_cl_weight"
        
        echo ""
        echo "Completed: $dataset - drop_cl_weight=$drop_cl_weight, swap_cl_weight=$swap_cl_weight"
        echo ""
    done
    
    echo "=========================================="
    echo "All experiments for $dataset completed!"
    echo "=========================================="
    echo ""
done

echo "=========================================="
echo "All experiments for all datasets completed!"
echo "=========================================="

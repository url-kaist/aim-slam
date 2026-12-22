#!/bin/bash
# EuRoC MAV: camera pose accuracy (ATE RMSE) on the 11 sequences.
dataset_path="datasets/euroc/"
datasets=(
    V1_01_easy
    V1_02_medium
    V1_03_difficult
    V2_01_easy
    V2_02_medium
    V2_03_difficult
    MH_01_easy
    MH_02_easy
    MH_03_medium
    MH_04_difficult
    MH_05_difficult
)

task="eval"
ver="vnew"
exp_name="exp_main"
config_file="config/eval_est_calib_euroc.yaml"


## RUN
for dataset in ${datasets[@]}; do
    dataset_name="$dataset_path""$dataset"/

    python main.py \
        --dataset $dataset_name --config $config_file \
        --save-as euroc/$exp_name/$ver/$dataset/$task --no-viz
done


## EVAL
for dataset in ${datasets[@]}; do
    echo ${dataset}
    out_dir=logs/euroc/$exp_name/$ver/$dataset/$task
    evo_ape tum groundtruths/euroc/$dataset.txt $out_dir/$dataset.txt -as | tee $out_dir/evo_ape.txt
done

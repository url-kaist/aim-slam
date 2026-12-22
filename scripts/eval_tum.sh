#!/bin/bash
# TUM RGB-D: camera pose accuracy (ATE RMSE) on the 9 freiburg1 sequences.
dataset_path="datasets/tum/"
datasets=(
    rgbd_dataset_freiburg1_360
    rgbd_dataset_freiburg1_desk
    rgbd_dataset_freiburg1_desk2
    rgbd_dataset_freiburg1_floor
    rgbd_dataset_freiburg1_plant
    rgbd_dataset_freiburg1_room
    rgbd_dataset_freiburg1_rpy
    rgbd_dataset_freiburg1_teddy
    rgbd_dataset_freiburg1_xyz
)

task="eval"
ver="vnew"
exp_name="exp_main"
config_file="config/eval_est_calib_tum.yaml"


## RUN
for dataset in ${datasets[@]}; do
    dataset_name="$dataset_path""$dataset"/

    python main.py \
        --dataset $dataset_name --config $config_file \
        --save-as tum/$exp_name/$ver/$dataset/$task --no-viz
done


## EVAL
for dataset in ${datasets[@]}; do
    echo ${dataset}
    out_dir=logs/tum/$exp_name/$ver/$dataset/$task
    evo_ape tum groundtruths/tum/$dataset.txt $out_dir/$dataset.txt -as | tee $out_dir/evo_ape.txt
done

#!/bin/bash
# EuRoC MAV over ROS 2: play each sequence's bag into main_ros.py (view: rviz2 -d scripts/ros2_rviz.rviz).
dataset_path="datasets/euroc/"
bag_path="datasets/euroc_ros2/"
datasets=(
    V1_01_easy
)

config_file="config/ros.yaml"
image_topic="/cam0/image_raw"


## RUN
for dataset in ${datasets[@]}; do
    python main_ros.py \
        --yaml_path "$dataset_path""$dataset"/mav0/cam0/sensor.yaml --config $config_file \
        --image_topic $image_topic --no-viz &
    node=$!

    # wait until the model is loaded and the node has subscribed
    while kill -0 $node 2>/dev/null && ! ros2 topic info $image_topic 2>/dev/null | grep -q "Subscription count: [1-9]"; do
        sleep 1
    done
    ros2 bag play "$bag_path""$dataset" --topics $image_topic

    kill -INT $node
    wait $node
done

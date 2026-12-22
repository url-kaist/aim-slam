# AIM-SLAM
AIM-SLAM: Dense Monocular SLAM via Adaptive and Informative Multi-View Keyframe Prioritization with Foundation Model (ICRA 2026)

## Installation
- Tested on Ubuntu 20.04, Python 3.10, PyTorch 2.5.1, CUDA 11.8 and an RTX 3090.
- Building the CUDA kernels requires the CUDA Toolkit (`nvcc`) matching `pytorch-cuda`. 
    - The kernels are built for `sm_86` (RTX 3090); for other GPUs, change `-gencode` in `setup.py`.
```bash
# Anaconda
conda create -n aim-slam python=3.10
conda activate aim-slam
conda install pytorch==2.5.1 torchvision==0.20.1 pytorch-cuda=11.8 -c pytorch -c nvidia

# This project
git clone --recursive https://github.com/url-kaist/aim-slam.git
cd aim-slam
pip install -e thirdparty/in3d
pip install --no-build-isolation -e .
pip install -r requirements.txt nvidia-ml-py

# VGGT checkpoint (saved to the Hugging Face cache): 
# The same pretrained VGGT-1B backbone parameters for all settings
python -c "from vggt.models.vggt import VGGT; VGGT.from_pretrained('facebook/VGGT-1B')"
```



## Running
```bash
python main.py --dataset datasets/tum/rgbd_dataset_freiburg1_desk --config config/eval_est_calib_tum.yaml
python main.py --dataset datasets/euroc/V1_01_easy --config config/eval_est_calib_euroc.yaml
```

## Evaluation
```bash
bash scripts/eval_tum.sh
bash scripts/eval_euroc.sh
```

## ROS 2
- Tested with ROS 2 Humble. `scripts/ros2_euroc.sh` plays the ROS 2 bag in `datasets/euroc_ros2/V1_01_easy`.
- To view the result, run `rviz2 -d scripts/ros2_rviz.rviz` in another terminal.
```bash
source /opt/ros/humble/setup.bash
bash scripts/ros2_euroc.sh
```

## License
AIM-SLAM is built upon [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) and, like MASt3R-SLAM, is licensed under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license (see [LICENSE](LICENSE)).
Code from other projects is listed in [Dependencies.md](Dependencies.md).
The license for the VGGT checkpoint is written [here](https://huggingface.co/facebook/VGGT-1B).

## Acknowledgement
We sincerely thank the developers and contributors of the many open-source projects that our code is built upon.
- [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM)
- [VGGT](https://github.com/facebookresearch/vggt)
- [vggt-pytorch-inference](https://github.com/ibaiGorordo/vggt-pytorch-inference)
- [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM)
- [lietorch](https://github.com/princeton-vl/lietorch)
- [ModernGL](https://github.com/moderngl/moderngl)

## Citation
```bibtex
@inproceedings{jeon2026aimslam,
  title={{AIM-SLAM}: Dense Monocular {SLAM} via Adaptive and Informative Multi-View Keyframe Prioritization with Foundation Model},
  author={Jeon, Jinwoo and Seo, Dong-Uk and Lee, Eungchang Mason and Myung, Hyun},
  booktitle={Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)},
  pages={18514-18521},
  year={2026},
}
```

# List of Known Dependencies
## AIM-SLAM
Here, we list the pieces of code included by AIM-SLAM.


### MASt3R-SLAM
AIM-SLAM is built upon MASt3R-SLAM. `main.py`, `setup.py`, `config/`, `mast3r_slam/` and `resources/` include code from MASt3R-SLAM's codebase, modified for AIM-SLAM, and `main_ros.py` reuses parts of `main.py` (e.g., `run_backend`).
Please follow license of MASt3R-SLAM for these parts.

License URL: https://github.com/rmurai0610/MASt3R-SLAM/blob/main/LICENSE.md


### DROID-SLAM
Code in `mast3r_slam/backend/src/gn_kernels.cu` includes parts from DROID-SLAM's codebase (through MASt3R-SLAM).
Please follow license of DROID-SLAM for these parts.

License URL: https://github.com/princeton-vl/DROID-SLAM/blob/main/LICENSE


### vggt-pytorch-inference
`vggt_model/` includes code from vggt-pytorch-inference's codebase, modified for AIM-SLAM.
Its README states that the code is taken from VGGT, which is distributed under the CC BY-NC 4.0 license.
Please follow this license for these parts.

License URL: https://github.com/ibaiGorordo/vggt-pytorch-inference/blob/45e623e48b945afcdec818626cf5014dd3a44f28/README.md#license


### VGGT
`vggt_model/model.py` and `vggt_model/preprocess.py` include parts from VGGT's codebase (through vggt-pytorch-inference), and AIM-SLAM uses the `vggt` package pinned in `requirements.txt` and the VGGT-1B checkpoint.
Please follow license of VGGT for these parts.

License URL: https://github.com/facebookresearch/vggt/blob/7260ede3ff25d3dd29cc7dc3cbe6780a504dc848/LICENSE.txt

Checkpoint: https://huggingface.co/facebook/VGGT-1B


### DeDoDe
`get_best_device` in `vggt_model/utils.py` is originally from DeDoDe's codebase (through vggt-pytorch-inference).
Please follow license of DeDoDe for this part (see `licenses/DeDoDe.txt`).

License URL: https://github.com/Parskatt/DeDoDe/blob/main/LICENSE


### Other dependencies
Please follow the licenses of each repository (e.g., lietorch, in3d, Eigen).

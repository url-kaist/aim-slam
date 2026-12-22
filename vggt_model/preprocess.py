# This source code is derived from vggt-pytorch-inference (https://github.com/ibaiGorordo/vggt-pytorch-inference),
# which is based on VGGT (https://github.com/facebookresearch/vggt)
# Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the CC BY-NC 4.0 License
# (https://creativecommons.org/licenses/by-nc/4.0/)
#
# Any modifications made are licensed under the CC BY-NC-SA 4.0 License.

import cv2
import torch


def preprocess_single_image(img):
    """
    Preprocess one image for model input: BGR -> RGB, resize to width 518 (height rounded to a
    multiple of 14) and center-crop the height to 518 if needed.
    """
    target_size = 518

    # convert BGR (OpenCV format) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    height, width, _ = img.shape

    new_width = target_size
    new_height = round(height * (new_width / width) / 14) * 14

    # resize image
    img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    img = torch.as_tensor(img).permute(2, 0, 1).float() / 255.0  # convert to tensor and normalize to (0, 1)

    # center crop the height
    if new_height > target_size:
        start_y = (new_height - target_size) // 2
        img = img[:, start_y:start_y + target_size, :]

    return img

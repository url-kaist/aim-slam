# Part of this source code is derived from vggt-pytorch-inference (https://github.com/ibaiGorordo/vggt-pytorch-inference),
# which is based on VGGT (https://github.com/facebookresearch/vggt)
# Copyright (c) Meta Platforms, Inc. and affiliates, licensed under the CC BY-NC 4.0 License
# (https://creativecommons.org/licenses/by-nc/4.0/)
#
# Any modifications made are licensed under the CC BY-NC-SA 4.0 License.

import os
from dataclasses import dataclass

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn as nn
import numpy as np

from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

from vggt_model.utils import get_best_device


@dataclass
class InferenceResult:
    image: np.ndarray
    extrinsic: torch.Tensor
    intrinsic: torch.Tensor
    depth_map: torch.Tensor
    depth_conf: torch.Tensor
    point_map_by_unprojection: torch.Tensor


class VGGTInference(nn.Module):
    def __init__(self, device=get_best_device()):

        super().__init__()
        self.device = device

        self.dtype = torch.float16
        if self.device.type == 'cuda':
            self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

        # initialize the model and load the pretrained weights
        print("Loading model, downloading weights if necessary...")
        self.model = VGGT.from_pretrained("facebook/VGGT-1B").to(self.device)
        self.model.eval()

    @torch.inference_mode
    def forward(self, input_frames):
        input_images = []
        
        for frame in input_frames:
            image = frame.img # c x h x w
            input_images.append(image.to(self.device, non_blocking=True)) # c x h x w
        
        # to torch tensor
        images = torch.stack(input_images, dim=0) # b x c x h x w
  
            
        with torch.amp.autocast('cuda', dtype=self.dtype):
            batch_images = images[None]
            aggregated_tokens_list, ps_idx = self.model.aggregator(batch_images)


        # first aggregator layer (frame-attention half): per-frame descriptor for loop closure
        ps_token = aggregated_tokens_list[0]
        ps_token = ps_token.squeeze(0)
        
        S, P, CC = ps_token.shape
        ps_token = ps_token[..., :CC//2]
            
        ps_token_query = ps_token[0]

        # predict depth maps
        depth_map, depth_conf = self.model.depth_head(aggregated_tokens_list, batch_images, ps_idx)
        
        extrinsic, intrinsic = None, None
        
        # predict cameras
        pose_enc = self.model.camera_head(aggregated_tokens_list)[-1]
        # extrinsic and intrinsic matrices, following OpenCV convention (camera from world)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, batch_images.shape[-2:])
            

        # construct 3D points from depth maps and cameras
        point_map_by_unprojection = unproject_depth_map_to_point_map(depth_map.squeeze(0),
                                                                    extrinsic.squeeze(0),
                                                                    intrinsic.squeeze(0))

        # pack results
        results = []
        for i in range(batch_images.shape[1]):
            # convert images back to numpy format
            image = (batch_images.squeeze(0)[i].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

            result = InferenceResult(
                image=image,
                extrinsic=extrinsic.squeeze(0)[i],
                intrinsic=intrinsic.squeeze(0)[i],
                depth_map=depth_map.squeeze(0)[i],
                depth_conf=depth_conf.squeeze(0)[i],
                point_map_by_unprojection=point_map_by_unprojection[i]
            )
            results.append(result)

        return results, ps_token_query

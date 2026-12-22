#!/usr/bin/env python3
import time
import lietorch
import torch

import numpy as np
import logging as log
import argparse

## mast3r
from mast3r_slam.global_opt import FactorGraph
from mast3r_slam.lietorch_utils import as_SE3_matrix

from mast3r_slam.config import load_config, config, set_global_config
from mast3r_slam.dataloader import load_dataset
import mast3r_slam.evaluate as eval
from mast3r_slam.frame import Mode, SharedKeyframes, SharedStates, create_frame

from mast3r_slam.multiprocess_utils import new_queue, try_get_msg
from mast3r_slam.tracker import FrameTracker
from mast3r_slam.visualization import WindowMsg, run_visualization

from mast3r_slam.lietorch_utils import (
    as_Sim3
)
import torch.multiprocessing as mp

from mast3r_slam.utils import (
    TicToc,
    printc,
    get_gpu_usage
)


# from file
from vggt_model.model import VGGTInference



def apply_runtime_optimizations(model):
    channels_last = True
    torch_compile = True

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    if torch.cuda.is_available():
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        try:
            from torch.backends.cuda import sdp_kernel
            sdp_kernel.enable_flash(True)
            sdp_kernel.enable_mem_efficient(True)
            sdp_kernel.enable_math(False)
        except Exception:
            pass

    if channels_last:
        try:
            model.to(memory_format=torch.channels_last)
        except Exception:
            pass

    if torch_compile:
        try:
            if hasattr(model, "model") and isinstance(model.model, torch.nn.Module):
                model.model = torch.compile(model.model, mode="max-autotune", fullgraph=False)
        except Exception:
            pass
    return model





def run_backend(cfg, factor_graph, states):
    set_global_config(cfg)
    torch.backends.cuda.matmul.allow_tf32 = True

    mode = states.get_mode()
    while mode is not Mode.TERMINATED:
        
        mode = states.get_mode()
        
        if mode == Mode.INIT or states.is_paused():
            time.sleep(0.01)
            continue
        
        ## 0) get the index of the keyframe for loop closure
        idx = -1
        feat_cand = []
        with states.lock:
            if len(states.global_optimizer_tasks) > 0:
                idx  = states.global_optimizer_tasks[0]
                feat_cand  = states.global_optimizer_tasks_feat_cand[0]
        if idx == -1:
            time.sleep(0.01)
            continue

        ## 1) graph construction: smooth edge
        n = min(1, idx)
        kf_idx = [idx - 1 - j for j in range(n)]

        ## 2) graph construction: loop edge
        if len(feat_cand) > 0:
            k = 2
            retrieval_inds = [
                factor_graph.frames.get_storage_index_from_frame_id(fid)
                for fid in feat_cand[:k]
            ]

            kf_idx += retrieval_inds


        ## 3) add edges
        kf_idx = set(kf_idx)
        kf_idx.discard(idx)
        kf_idx = list(kf_idx)
        frame_idx = [idx] * len(kf_idx)
        if kf_idx:
            factor_graph.add_factors(
                frame_idx, kf_idx, config["local_opt"]["min_match_frac"]
            )   
            
        with states.lock:
            states.edges_ii[:] = factor_graph.ii.cpu().tolist()
            states.edges_jj[:] = factor_graph.jj.cpu().tolist()

        ## 4) optimize
        factor_graph.solve_GN_calib()

        with states.lock:
            if len(states.global_optimizer_tasks) > 0:
                idx = states.global_optimizer_tasks.pop(0)
                _ = states.global_optimizer_tasks_feat_cand.pop(0)
                _ = states.global_optimizer_tasks_vox_cand.pop(0)
                
            if config['tracking']['use_mvs']:
                ## 0) update the existing voxel map
                #   - apply the optimized 3D points
                for idx in kf_idx:
                    factor_graph.voxel.change_voxel(factor_graph.frames[idx])
                factor_graph.refresh_Qreproj_full()

           
                

# MAIN
if __name__ == "__main__":
    
    
    printc("-" * 30)
    printc("main) Running AIM-SLAM ...")
    printc("-" * 30)
    
    mp.set_start_method("spawn")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"

    log.basicConfig(level=log.INFO)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    
    parser.add_argument('--noise_var_scale', default=None, type=float)
    parser.add_argument('--match_thresh', default=-1., type=float)
    parser.add_argument("--dataset", default="datasets/tum/rgbd_dataset_freiburg1_desk")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--save-as", default="default")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--no-ply", action="store_true")

    args = parser.parse_args()
        
    load_config(args.config)
    printc("main) config loaded!")
    
    if args.noise_var_scale is not None:
        config['tracking']['noise_var_scale'] = args.noise_var_scale
    
    if args.match_thresh > 0:
        config['tracking']['match_frac_thresh'] = args.match_thresh

    
    manager = mp.Manager()
    main2viz = new_queue(manager, args.no_viz)
    viz2main = new_queue(manager, args.no_viz)

    dataset = load_dataset(args.dataset)
    dataset.subsample(config["dataset"]["subsample"])
    h, w = dataset.get_img_shape()[0]
    printc(f"main) Dataset loaded with {len(dataset)} frames, image size: {h}x{w}")
    
    

    
    feat_dim = 1024
    if 'tum' in args.dataset.lower():
        num_patches = 1041
    else:
        num_patches = 893

    keyframes = SharedKeyframes(manager, h, w, feat_dim=feat_dim, num_patches=num_patches)
    states = SharedStates(manager, h, w, feat_dim=feat_dim, num_patches=num_patches)

    if not args.no_viz:
        viz = mp.Process(
            target=run_visualization,
            args=(config, states, keyframes, main2viz, viz2main),
        )
        viz.start()

    
    # prepare model
    model = VGGTInference()
    model.share_memory()
    printc("main) model loaded!")
    
    if config['fast_mode']['model_compile']:
        model = apply_runtime_optimizations(model)
    

    
    # remove the trajectory from the previous run
    if dataset.save_results:
        save_dir, seq_name = eval.prepare_savedir(args, dataset)
        traj_file = save_dir / f"{seq_name}.txt"
        recon_file = save_dir / f"{seq_name}.ply"
        if traj_file.exists():
            traj_file.unlink()
        if recon_file.exists():
            recon_file.unlink()

                
    # create the factor graph
    #   - used for mvs and loop closure
    factor_graph = FactorGraph(model, keyframes, device)
    printc('backend) FactorGraph created!')
            

    tracker = FrameTracker(model, keyframes, device)
    last_msg = WindowMsg()
    

    if config['local_opt']['do_loop_closure']:
        printc("main) Loop closure enabled, initializing backend process...")
        backend = mp.Process(target=run_backend, args=(config, factor_graph, states))
        backend.start()
        printc("main) backend process launched!")



    i = 0

    gpu_stats = []

    dyn_prev_fps = None
    frames_after_kf = 0

    
    while True:

        mode = states.get_mode()
        msg = try_get_msg(viz2main)
        last_msg = msg if msg is not None else last_msg
        if last_msg.is_terminated:
            states.set_mode(Mode.TERMINATED)
            break

        if last_msg.is_paused and not last_msg.next:
            states.pause()
            time.sleep(0.01)
            continue

        if not last_msg.is_paused:
            states.unpause()

        if i == len(dataset):
            states.set_mode(Mode.TERMINATED)
            break

        timestamp, img = dataset[i]

        # get frames last camera pose
        T_WC = (
            lietorch.Sim3.Identity(1, device=device)
            if i == 0
            else states.get_frame().T_WC
        )
        frame = create_frame(i, img, T_WC)
        
        
        # process
        if mode == Mode.INIT:
            
            ## 1
            # inference
            
            # look ahead N views for a stable start
            N = 3
            frame_tmp = [frame]
            for N in range(1, N):
                frame_tmp.append(create_frame(i + N, dataset[i + N][1], T_WC))
             
            out, feat = model(frame_tmp)
            out = out[0]

            frame.feat = feat

            # output parsing
            # depth confidence
            C_i = out.depth_conf
            C_i = C_i.reshape(-1, 1)

            # 3D point
            X_ii = torch.as_tensor(out.point_map_by_unprojection, device=device)
            X_ii = X_ii.reshape(-1, 3)
            
            # pose (extrinsic)
            T_WCi  = np.eye(4)
            if out.extrinsic is not None:
                T_WCi[:3, :4] = out.extrinsic.cpu().numpy()
            # get Sim(3) pose
            T_WCi = as_Sim3(T_WCi, device=device)
            
            # camera intrinsics (estimated by VGGT)
            frame.K = out.intrinsic.type(torch.float32)
 
            # assign
            frame.update_pointmap(X_ii, C_i)
                
            frame.T_WC = T_WCi
            
            keyframes.append(frame)
            
            
            if config['tracking']['use_mvs']:
                tracker.sliding_window.append(frame)
                factor_graph.update_Qreproj(frame)
            states.queue_global_optimization(len(keyframes) - 1, [], [])
            states.set_mode(Mode.TRACKING)
            states.set_frame(frame)
            
            i += 1
            continue
            
            
        # 2-ii) tracking
        #   - the common case
        if mode == Mode.TRACKING:

            add_new_kf = tracker.track(states, frame, factor_graph)

            # store the current state
            states.set_frame(frame)


        ## 3) whether to add the current frame as a keyframe
        #   - decided by tracking
        ###########################################################
        if add_new_kf:
            
            tracker.sub_window = []
            tracker.sub_window_cand = []
            
            with states.lock_mvs:
                states.mvs_cand_ids[:] = []
                states.mvs_cand_sim3[:] = []
            
            keyframes.append(frame)
            
                
            
            if config['tracking']['use_mvs']:
                
                tt_dynamic_view = TicToc()
                
                ## 0) update the existing voxel map
                #   - apply the optimized 3D points
                for keyframe in tracker.sliding_window:
                    factor_graph.voxel.change_voxel(keyframe)
                dirty_fids = {kf.frame_id for kf in tracker.sliding_window}
                factor_graph.refresh_Qreproj_rows(dirty_fids)
                
                tracker.sliding_window = []
                
                ## 1) update Qreproj & find the old keyframes with the most view overlap with the new keyframe, assign them to the sub window
                mvs_kf_cand_all, AND_cand, \
                    feat_kf_cand, feat_kf_score, \
                    vox_kf_cand, vox_kf_score = factor_graph.update_Qreproj(frame)

                if len(mvs_kf_cand_all) > 0:

                    opp_thr = 100.0

                    cur_dir = as_SE3_matrix(frame.T_WC)[:3,:3]
                    
                                        
                    def so3_min_angle_deg(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
                        Rrel = Rb @ Ra.transpose(-1, -2)
                        tr = torch.diagonal(Rrel, dim1=-2, dim2=-1).sum(-1)
                        cos_theta = (tr - 1.0) * 0.5
                        cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
                        theta = torch.acos(cos_theta)
                        return torch.rad2deg(theta)

                    def _keep_by_dir(fid: int) -> float:
                        kidx = keyframes.get_storage_index_from_frame_id(fid)
                        kf   = keyframes[kidx]
                        dirK = as_SE3_matrix(kf.T_WC)[:3,:3]
                        ang = so3_min_angle_deg(cur_dir, dirK).item()
                        return ang 


                    mvs_kf_cand_all = [fid for fid in mvs_kf_cand_all if _keep_by_dir(fid) < opp_thr]
                    
                    for j,mvs_kf_cand in enumerate(mvs_kf_cand_all):
                        mvs_kf_idx = keyframes.get_storage_index_from_frame_id(mvs_kf_cand)
                        mvs_kf = keyframes[mvs_kf_idx]
                        if j == 0:
                            tracker.sliding_window.append(mvs_kf)
                        else:
                            tracker.sub_window_cand.append(mvs_kf)
                    
                    # [VIZ] publish current candidates to states (yellow frustums)
                    if len(tracker.sub_window_cand) > 0:
                        with states.lock_mvs:
                            # ids
                            states.mvs_cand_ids[:] = [kf.frame_id for kf in tracker.sub_window_cand]
                            # poses as Sim3 7D tensors (CPU)
                            cand_tensors = [
                                (kf.T_WC.data[0] if isinstance(kf.T_WC, lietorch.Sim3) else kf.T_WC.tensor[0]).cpu()
                                for kf in tracker.sub_window_cand
                            ]
                            states.mvs_cand_sim3[:] = [torch.stack(cand_tensors, dim=0)]

                # the new keyframe is always assigned to the sliding window
                tracker.sliding_window.append(frame)
        
        
                fps_kf = float(tt_dynamic_view.toc('dynamic view'))

                
                if tracker.save_stat:
                    tracker.time_fps.setdefault('dynamic_view', [])

                    if dyn_prev_fps is not None and frames_after_kf > 0:
                        fill_val = dyn_prev_fps * frames_after_kf
                        tracker.time_fps['dynamic_view'].extend([fill_val] * frames_after_kf)

                    dyn_prev_fps = fps_kf
                    frames_after_kf = 0

                        
                                
                
            
            # for non-mvs loop closure
            if not config['tracking']['use_mvs']:
                feat_kf_cand, feat_kf_score = factor_graph.update_feat_db_only(frame)
                vox_kf_cand = []

            states.queue_global_optimization(len(keyframes) - 1, feat_kf_cand, vox_kf_cand)
            
            # in single threaded mode, wait for the backend to finish
            if config['local_opt']['do_loop_closure']:
                while config["single_thread"]:
                    with states.lock:
                        if len(states.global_optimizer_tasks) == 0:
                            break
                    time.sleep(0.01)
        ###########################################################
        
        if tracker.save_stat:
            get_gpu_usage(gpu_stats)
            
        frames_after_kf += 1


        i += 1
        
    # after the loop, handle the remaining interval
    if tracker.save_stat and dyn_prev_fps is not None and frames_after_kf > 0:
        tracker.time_fps.setdefault('dynamic_view', [])
        fill_val = dyn_prev_fps * frames_after_kf
        tracker.time_fps['dynamic_view'].extend([fill_val] * frames_after_kf)
            

    if dataset.save_results:
        save_dir, seq_name = eval.prepare_savedir(args, dataset)
        printc(f"main) saving results to {save_dir} ({seq_name})")
        eval.save_traj(save_dir, f"{seq_name}.txt", dataset.timestamps, keyframes)
        if not args.no_ply:
            eval.save_reconstruction(
                save_dir,
                f"{seq_name}.ply",
                keyframes,
            )
        eval.save_keyframes(
            save_dir / "keyframes" / seq_name, dataset.timestamps, keyframes
        )
        if tracker.save_stat:
            eval.save_stats(
                tracker, 
                save_dir,
                gpu_stats
            )
            printc("main) time & GPU statistics saved!")


    printc("main) done")
    if config['local_opt']['do_loop_closure']:
        backend.join()
    if not args.no_viz:
        viz.join()


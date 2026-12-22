import lietorch
import torch

from mast3r_slam.frame import Frame
from mast3r_slam.geometry import (
    act_Sim3,
    point_to_ray_dist,
    get_pixel_coords,
    constrain_points_to_ray,
    project_calib,
    decide_use_extra_view
)
from mast3r_slam.nonlinear_optimizer import check_convergence, huber
from mast3r_slam.config import config
from mast3r_slam.mast3r_utils import (
    mast3r_match_asymmetric,
    cat_window
)

from mast3r_slam.utils import (
    TicToc,
    printc,
    gather0
)

from functools import lru_cache
@lru_cache(maxsize=8)
def _uv_cache(H, W, device_str, dtype_str):
    uv = get_pixel_coords(1, (H, W), device=torch.device(device_str), dtype=getattr(torch, dtype_str))
    return uv


class FrameTracker:
    def __init__(self, model, frames, device):
        self.cfg = config["tracking"]
        self.model = model
        self.keyframes = frames
        self.device = device
        
        self.sliding_window = []
        self.sub_window = []
        self.sub_window_cand = []
        
        self.lambda_init = self.cfg["lambda_init"]

        self._noise_var_scale = float(config['tracking'].get('noise_var_scale', 1.0))
        if not self._noise_var_scale > 0:
            raise ValueError(f"tracking.noise_var_scale must be > 0, got {self._noise_var_scale!r}")
        self._sigma0 = self._noise_var_scale ** 0.5
        self.save_stat = config['fast_mode']['save_stat']
        self.time_fps = {}

        self._kf_storage_cache = {}
        
        self.reset_idx_f2k()

        self._last_b_norm2 = None
        self._last_dof = None
        self.last_res_chi2 = None
        
        self.use_sub_window = False
        
        
    def _get_storage_idx(self, fid):
        v = self._kf_storage_cache.get(fid)
        if v is None:
            v = self.keyframes.get_storage_index_from_frame_id(fid)
            self._kf_storage_cache[fid] = v
        return v   
            
    def record_time(self, key: str, fps):
        if not self.save_stat:
            return
        try:
            v = float(fps)
        except Exception:
            return
        self.time_fps.setdefault(key, []).append(v)

    def get_time_stats(self):
        return {k: list(v) for k, v in self.time_fps.items()}    

    def reset_idx_f2k(self):
        self.idx_f2k = None


    def _rerank_Wv_fast(self, factor_graph, query_kf):
        """
        Rerank right after each optimization.
        """

        # skip if there is at most one candidate
        if len(self.sub_window_cand) <= 1:
            return
        pinned_ids = set()
        if len(self.sliding_window) > 0:
            pinned_ids.add(self.sliding_window[0].frame_id)
        for kf in self.sub_window:
            pinned_ids.add(kf.frame_id)

        remain = [kf for kf in self.sub_window_cand if kf.frame_id not in pinned_ids]
        if len(remain) == 0:
            return
        cand_ids = [kf.frame_id for kf in remain]

        # rerank by information gain
        best_ids, sorted_ids, _ = factor_graph.get_best_cand_cov(
            query_kf, cand_ids=cand_ids, S_sample=4096, min_valid_frac=0.2
        )
        order_ids = sorted_ids if len(sorted_ids) > 0 else cand_ids

        id2kf = {kf.frame_id: kf for kf in self.sub_window_cand}
        new_cand = [id2kf[i] for i in order_ids if i in id2kf and i not in pinned_ids]
        fixed_prefix = [kf for kf in self.sub_window_cand if kf.frame_id in pinned_ids]

        self.sub_window_cand = fixed_prefix + new_cand





    def track(self, states, frame: Frame, factor_graph):
        
        
        # get the last keyframe
        keyframe = self.keyframes.last_keyframe()
        
        ## 1) estimate pointclouds etc. with the model
        #####################################################################################
        idx_f2k_prior = self.idx_f2k
            
        # extra views (sub-window) enabled by the chi2 gate of the previous frame
        use_sub_window = self.use_sub_window
        
        #   - X_ff: current frame pointcloud expressed in the 'f'rame coordinates
        #   - X_kf: previous keyframe pointcloud expressed in the 'f'rame coordinates
        #   - C: pointcloud confidence
        #   - idx_f2k: match indices from the current frame to the keyframe (note the reverse direction)
        idx_f2k_all, valid_match_k_all, \
            X_xf_all, C_xf_all, K_x_all, \
            fps_view_select, fps_forward, fps_matching = mast3r_match_asymmetric(
                                states, 
                                self.model, 
                                frame, keyframe, self.sliding_window, self.sub_window,
                                idx_i2j_init=idx_f2k_prior,
                                use_sub_window=use_sub_window,
                            )

        # - idx_f2k_all: curr->prev matches
        #   [f->k, k->h, ...] (N-1)
        # - valid_match_k_all: validity of the curr->prev matches
        #   [valid_(f->k), valid_(k->h), ...] (N-1)
        # - C_xf_all: per-frame confidence
        #   [C_f, C_k, C_h, ...] (N)  
        
        # save idx for next
        self.idx_f2k = idx_f2k_all[0].clone()        
        
        # gather idx matching & Quadratic-conf results
        tt_gather_data = TicToc()
        
        idx_c2p_all = []
        valid_match_c2p_all = []    
        Q_p_all = []
               
        for i in range(len(idx_f2k_all)):
            idx_c2p = idx_f2k_all[i].select(0, 0)
            valid_c2p = valid_match_k_all[i].select(0, 0)

            C_c = C_xf_all[i].contiguous().view(-1, 1)
            C_p = C_xf_all[i + 1].contiguous().view(-1, 1)

            Cc_g = gather0(C_c, idx_c2p)
            Q_p  = torch.sqrt(Cc_g * C_p)

            idx_c2p_all.append(idx_c2p)
            valid_match_c2p_all.append(valid_c2p)
            Q_p_all.append(Q_p)
            
        fps_gather_data = tt_gather_data.toc("gather data")
        #####################################################################################
        

        ## 2) assign the current frame pointmap
        #####################################################################################
        tt_update_pointmap = TicToc()

        X_ff = X_xf_all[0]
        X_kf = X_xf_all[1]
        X_ff = X_ff.view(-1, 3)
        X_kf = X_kf.view(-1, 3)
        
        C_ff = C_xf_all[0]
        C_ff = C_ff.view(-1, 1)
        
        assert frame.N == 0
   
        frame.update_pointmap(X_ff, C_ff)
            
        fps_update_pointmap = tt_update_pointmap.toc("update pointmap")
        #####################################################################################


        ## 3) pose optimization
        #####################################################################################
        img_size = frame.img.shape[-2:]
            
        # get (initial) poses and point correspondneces and confidences
        tt_gather_data = TicToc()

        opt_packet_all, T_WCx_all = self.get_points_poses(
                                        frame, keyframe, self.sliding_window, self.sub_window,
                                        idx_c2p_all, valid_match_c2p_all, 
                                        img_size, K_x_all,
                                        use_sub_window=use_sub_window
                                    )
        
        ####################
        idx_f2k = idx_c2p_all[0]
        valid_match_k = valid_match_c2p_all[0]

        # keyframe pose used as the anchor: to remove the gauge freedom
        T_WCk = T_WCx_all[1]
        ####################

        # for latest keyframe 'k'
        valid_kf = valid_match_c2p_all[0]
        valid_opt_kf = opt_packet_all[0]['valid_opt_c2p']
        
        match_frac = valid_opt_kf.sum() / valid_opt_kf.numel()
        
        fps_get_pointpose = tt_gather_data.toc("get_points_poses")

        

        if match_frac < self.cfg["min_match_frac"]:
            printc(f'match_frac: {match_frac:.3f}', color='red')
            assert 0

        
        
        tt_optimize = TicToc()


        # track
        if config['tracking']['use_mvs'] and len(idx_f2k_all) > 1:
            T_pc_opt_all, converged = self.opt_mvs_pose_fusion_sim3(
                opt_packet_all, T_WCx_all, Q_p_all, K_x_all, img_size
            )
        else:
            T_CkCf_opt, converged = self.opt_pose_fusion_sim3(
                opt_packet_all, T_WCx_all, Q_p_all, K_x_all, img_size
            )

        fps_optimize = tt_optimize.toc("optimize")
        
        
        if self.save_stat:
            self.record_time('view_select', fps_view_select)
            self.record_time('forward', fps_forward)
            self.record_time('matching', fps_matching)
            self.record_time('gather_data', fps_gather_data)
            self.record_time('update_frame_pointmap', fps_update_pointmap)
            self.record_time('get_pointpose', fps_get_pointpose)
            self.record_time('optimize', fps_optimize)


        

        
        tt_update_keyframe_pose = TicToc()

        if config['tracking']['use_mvs'] and len(idx_f2k_all) > 1:
            '''
            - sliding_window: sliding window (excluding the current frame)
                [..., h, k] (N-1)
                - forward order: oldest=>latest (chronological)
                - used only in the MVS case
            - T_WCx_all: pose of each frame in world coordinates
                [T_WCf, T_WCk, T_WCh, ...] (N)
                - reverse order: latest=>oldest
            - T_pc_opt_all: prev->curr relative pose
                [T_kf, T_hk, ...] (N-1)
                - reverse order: latest=>oldest
            '''
            
            # chain-style re-calculation of the current frame pose  
            T_W_anchor = T_WCx_all[-1]
            
            # same chain order as optimization/matching
            if use_sub_window:
                total_window = cat_window(self.sub_window, self.sliding_window) + [frame]
            else:
                total_window = self.sliding_window + [frame]
            
            # revert: T_pc_opt_all[::-1] = [..., T_hk, T_kf]
            for i,T_pc_opt in enumerate(T_pc_opt_all[::-1]): 
                
                # skip the current frame: it is not archived yet, its pose is updated below
                if use_sub_window:
                    if i == len(self.sub_window) + len(self.sliding_window) - 1:
                        break
                else:
                    if i == len(self.sliding_window) - 1:
                        break
                
                T_W_anchor = T_W_anchor * T_pc_opt
                    
                # keyframe to update
                keyframe_update = total_window[i+1]
                idx_update = keyframe_update.frame_id
                idx_update_storage = self._get_storage_idx(idx_update)
                assert idx_update_storage is not None
                
                # update
                self.keyframes.update_T_WCs(T_W_anchor, idx_update_storage)
                    
                # for visualization sync
                total_window[i+1].T_WC = T_W_anchor
            
            T_WCk = T_W_anchor
            
            # the latest relative pose: k->f
            T_CkCf = T_pc_opt_all[0]
        else:
            T_CkCf = T_CkCf_opt
            
        # re-assign
        T_WCf = T_WCk * T_CkCf 
        frame.T_WC = T_WCf
        
        # use pose to transform points to update keyframe
        C_kf = C_xf_all[1]
        C_kf = C_kf.view(-1, 1)
        
        Xkk = T_CkCf.act(X_kf)

        fps_update_keyframe_pose = tt_update_keyframe_pose.toc("update_keyframe_pose")

        
        tt_update_keyframe_pointmap = TicToc()

        keyframe.update_pointmap(Xkk, C_kf)
        self.keyframes[len(self.keyframes) - 1] = keyframe
        
        # also update the points of past keyframes
        if config['tracking']['use_mvs'] and len(idx_f2k_all) > 1:
            for i,keyframe_p in enumerate(total_window[:-1]): 
            
                T_Wp = keyframe_p.T_WC
                T_pf = T_Wp.inv() * T_WCf
                
                X_pf = X_xf_all[-(i+1)][0].view(-1, 3)
                C_pf = C_xf_all[-(i+1)].view(-1, 1)
                
                Xpp = T_pf.act(X_pf)
                
                    
                keyframe_p.update_pointmap(Xpp, C_pf)
                
                idx_update = self.keyframes.get_storage_index_from_frame_id(keyframe_p.frame_id)
                self.keyframes[idx_update] = keyframe_p
                
            # update the candidate reranking
            query_kf = keyframe
            try:
                tt_rerank = TicToc()
                self._rerank_Wv_fast(factor_graph, query_kf)
                # update the visualizer with the latest candidate order
                if len(self.sub_window_cand) > 0:
                    with states.lock_mvs:
                        states.mvs_cand_ids[:] = [kf.frame_id for kf in self.sub_window_cand]
                tt_rerank.toc('Re-Rank')
            except Exception as _:
                pass
            
        fps_update_keyframe_pointmap = tt_update_keyframe_pointmap.toc("update_keyframe_pointmap")
        #####################################################################################
        
        
        # visualization update
        if config['tracking']['use_mvs'] and len(idx_f2k_all) > 1:
            with states.lock_mvs:
                updated_cand_ids = list(states.mvs_cand_ids)
                cand_tensors = []
                for fid in updated_cand_ids:
                    kidx = self.keyframes.get_storage_index_from_frame_id(fid)
                    if kidx is not None:
                        kf = self.keyframes[kidx]
                        # get the latest optimized pose
                        cand_tensors.append(
                            (kf.T_WC.data[0] if isinstance(kf.T_WC, lietorch.Sim3) 
                            else kf.T_WC.tensor[0]).cpu()
                        )
                if len(cand_tensors) > 0:
                    states.mvs_cand_sim3[:] = [torch.stack(cand_tensors, dim=0)]
                
               
                
        # keyframe selection
        #####################################################################################   
        tt_keyframe_select = TicToc()

        n_valid = valid_kf.sum()
        match_frac_k = n_valid / valid_kf.numel()
        unique_frac_f = (
            torch.unique(idx_f2k[valid_match_k[:, 0]]).shape[0] / valid_kf.numel()
        )

        # next frame will be a new keyframe
        new_kf = min(match_frac_k, unique_frac_f) < self.cfg["match_frac_thresh"]


        want_extra = decide_use_extra_view(self._last_b_norm2, self._last_dof)

        if want_extra:
            self.use_sub_window = True
            
            new_chi2 = self._last_b_norm2 / (self._last_dof + 1e-9)
            
            Ls = len(self.sub_window)
            Ls_cand = len(self.sub_window_cand)

            if Ls_cand > 0:
                if Ls == 0 or self.last_res_chi2 is None:
                    self.sub_window.append(self.sub_window_cand[0])
                else:
                    if new_chi2 <= self.last_res_chi2:
                        if Ls < Ls_cand:
                            self.sub_window.append(self.sub_window_cand[Ls])
                    else:
                        self.use_sub_window = False
                        self.sub_window = []
        else:
            self.use_sub_window = False
            self.sub_window = []

        fps_keyframe_select = tt_keyframe_select.toc("keyframe_select")


        if self.save_stat:
            self.record_time('update_keyframe_pose', fps_update_keyframe_pose)
            self.record_time('update_keyframe_pointmap', fps_update_keyframe_pointmap)
            self.record_time('keyframe_select', fps_keyframe_select)

        
        if (self._last_b_norm2 is not None) and (self._last_dof is not None) and (self._last_dof > 0):
            self.last_res_chi2 = self._last_b_norm2 / (self._last_dof + 1e-9)
            
            
        # rest idx if new keyframe
        if new_kf:
            self.reset_idx_f2k()
            
            self.use_sub_window = False
            self.last_res_chi2 = None
        #####################################################################################

        return new_kf
        













    def get_points_poses(self, 
                         frame, keyframe, sliding_window, sub_window, 
                         idx_c2p_all, valid_match_c2p_all, 
                         img_size, K_all,
                         use_sub_window=False):
        ## MVS case
        if len(sliding_window) > 0:
            assert keyframe.frame_id == sliding_window[-1].frame_id
        
        opt_packet_all  = []
        T_WCx_all = []
        
        
        H, W = img_size
        
        # average 3D pointmap
        X_c = frame.X_canon
        
        # average confidence
        C_c = frame.get_average_conf()

        # camera pose
        T_WCx_all.append(frame.T_WC)

        device_str = str(X_c.device); dtype_str = str(X_c.dtype).split('.')[-1]
        uv_p = _uv_cache(H, W, device_str, dtype_str).view(-1, 2)
                
        ## MVS case
        if len(sliding_window) > 0:
            if use_sub_window and len(sub_window) > 0:
                total_window = cat_window(sub_window, sliding_window)
            else:
                total_window = sliding_window
                
            for i, prevframe_ in enumerate(total_window[::-1]):
                
                kfid_arxiv = self.keyframes.get_storage_index_from_frame_id(prevframe_.frame_id)
                prevframe = self.keyframes[kfid_arxiv]
                
                X_p = prevframe.X_canon
                C_p = prevframe.get_average_conf()
                if C_p.dim() == 1:
                    C_p = C_p.view(-1, 1)

                X_c = constrain_points_to_ray(img_size, X_c.view(1, H, W, 3), K_all[i]).view(-1, 3)
                X_p = constrain_points_to_ray(img_size, X_p.view(1, H, W, 3), K_all[i + 1]).view(-1, 3)

                # build the measurements
                z_p = X_p.select(1, 2).view(-1, 1)
                meas_p = torch.cat((uv_p, torch.log(z_p)), dim=-1)

                q25 = torch.quantile(meas_p.select(1, 2), 0.25)
                valid_meas_p = (meas_p.select(1, 2) > q25).view(-1, 1)

                meas_p.masked_fill_(~valid_meas_p.expand_as(meas_p), 0.0)

                    
                idx_c2p = idx_c2p_all[i]
                
                # get valid
                valid_match_p = valid_match_c2p_all[i]
                
                # use percentail confidence average
                percentile = 0.25
                while True:
                    C_c_gather = gather0(C_c, idx_c2p)
                    valid_C_c = C_c_gather > torch.quantile(C_c_gather, percentile)
                    valid_C_p = C_p > torch.quantile(C_p, percentile)
                    
                    # for optimization
                    valid_opt_c2p = valid_match_p & valid_C_c & valid_C_p
                    valid_opt_c2p_frac = valid_opt_c2p.sum() / valid_opt_c2p.numel()
                    
                    # check if the fraction satisfies the condition
                    if i > 0 or valid_opt_c2p_frac >= self.cfg["min_match_frac"]:
                        break
                    
                    # increase the percentile for the next iteration
                    percentile += 0.25
                    if percentile >= 1.0:
                        valid_C_c = torch.ones_like(valid_match_p, dtype=torch.bool)
                        valid_C_p = torch.ones_like(valid_match_p, dtype=torch.bool)
                        break
                
                # for optimization
                valid_opt_c2p = valid_match_p & valid_C_c & valid_C_p
                
                # save
                T_WCx_all.append(prevframe.T_WC)
                
            
                opt_packet_all.append(dict(X_c=gather0(X_c, idx_c2p),
                                            X_p=X_p,
                                            C_c=gather0(C_c, idx_c2p),
                                            C_p=C_p,
                                            valid_opt_c2p=valid_opt_c2p,
                                            meas_p=meas_p,
                                            valid_meas_p=valid_meas_p))
                
                # for next iter
                X_c = X_p
                C_c = C_p

        ## two-view case   
        else:
            X_p = keyframe.X_canon
            C_p = keyframe.get_average_conf()

            X_c = constrain_points_to_ray(img_size, X_c.view(1, H, W, 3), K_all[0]).view(-1, 3)
            X_p = constrain_points_to_ray(img_size, X_p.view(1, H, W, 3), K_all[1]).view(-1, 3)

            # build the measurements
            z_p = X_p.select(1, 2).view(-1, 1)
            meas_p = torch.cat((uv_p, torch.log(z_p)), dim=-1)

            q25 = torch.quantile(meas_p.select(1, 2), 0.25)
            valid_meas_p = (meas_p.select(1, 2) > q25).view(-1, 1)

            meas_p.masked_fill_(~valid_meas_p.expand_as(meas_p), 0.0)


            idx_c2p = idx_c2p_all[0]
            
            # get valid
            valid_match_p = valid_match_c2p_all[0]
            
            # use percentail confidence average
            percentile = 0.25
            while True:
                C_c_gather = gather0(C_c, idx_c2p)
                valid_C_c = C_c_gather > torch.quantile(C_c_gather, percentile)
                valid_C_p = C_p > torch.quantile(C_p, percentile)
                
                # for optimization
                valid_opt_c2p = valid_match_p & valid_C_c & valid_C_p
                valid_opt_c2p_frac = valid_opt_c2p.sum() / valid_opt_c2p.numel()
                
                # check if the fraction satisfies the condition
                if valid_opt_c2p_frac >= self.cfg["min_match_frac"]:
                    break
                
                # increase the percentile for the next iteration
                percentile += 0.25
                if percentile >= 1.0:
                    valid_C_c = torch.ones_like(valid_match_p, dtype=torch.bool)
                    valid_C_p = torch.ones_like(valid_match_p, dtype=torch.bool)
                    break
            
            # for optimization
            valid_opt_c2p = valid_match_p & valid_C_c & valid_C_p
                
            # save
            T_WCx_all.append(keyframe.T_WC)
            
            
            opt_packet_all.append(dict(X_c=gather0(X_c, idx_c2p),
                                        X_p=X_p,
                                        C_c=gather0(C_c, idx_c2p),
                                        C_p=C_p,
                                        valid_opt_c2p=valid_opt_c2p,
                                        meas_p=meas_p,
                                        valid_meas_p=valid_meas_p))


        return opt_packet_all, T_WCx_all




    def solve(self, sqrt_info, r, J):
        whitened_r = sqrt_info * r
        robust_sqrt_info = sqrt_info * torch.sqrt(
            huber(whitened_r, k=self.cfg["huber"])
        )
        
        # flatten for the linear solve
        mdim = J.shape[-1]
        A = (robust_sqrt_info[..., None] * J).view(-1, mdim)
        b = (robust_sqrt_info * r).view(-1, 1)
        
        H = A.T @ A
        g = -A.T @ b
        cost = 0.5 * (b.T @ b).item()

        L = torch.linalg.cholesky(H, upper=False)
        tau_j = torch.cholesky_solve(g, L, upper=False).view(1, -1)
        
        A0 = (sqrt_info[..., None] * J).view(-1, mdim)
        b0 = (sqrt_info * r).view(-1, 1) / self._sigma0

        bT_b_total = float((b0.T @ b0).item())
        rank = int(torch.linalg.matrix_rank(A0, tol=1e-6).item())
        M = A0.shape[0]
        dof_total = max(M - rank, 1)

        self._last_b_norm2 = bT_b_total
        self._last_dof     = max(dof_total, 1)

        return tau_j, cost



    def solve_mvs(self, r_prevcurr_all, J_prevcurr_all, lambda_curr,
                                    J0_prevcurr_all=None, r0_prevcurr_all=None):
        """
        r_prevcurr_all: [b_i], each (M_i, 1)  (whitened + Huber, flattened)
        J_prevcurr_all: [A_i], each (M_i, 7)
        - builds a block-diagonal H and solves all relative poses at once
        """

        assert len(r_prevcurr_all) == len(J_prevcurr_all)
        L = len(J_prevcurr_all)
        if L == 0:
            return torch.zeros(1, 0, device='cpu'), 0.0

        mdim = 7
        device = J_prevcurr_all[0].device
        dtype  = J_prevcurr_all[0].dtype

        # block-diagonal H, per-block g, cost
        H = torch.zeros(mdim*L, mdim*L, device=device, dtype=dtype)
        g = torch.zeros(mdim*L, 1,        device=device, dtype=dtype)
        cost = 0.0

        I7 = torch.eye(mdim, device=device, dtype=dtype)

        for i, (Ai, bi) in enumerate(zip(J_prevcurr_all, r_prevcurr_all)):
            if Ai.numel() == 0:
                continue
            Hi = Ai.T @ Ai
            gi = -Ai.T @ bi
            s, e = i*mdim, (i+1)*mdim
            H[s:e, s:e] = Hi + lambda_curr * I7
            g[s:e, 0:1] = gi
            cost += 0.5 * (bi.T @ bi).item()

        # one Cholesky solve of the whole block-diagonal system
        Lc = torch.linalg.cholesky(H, upper=False)
        tau_all = torch.cholesky_solve(g, Lc, upper=False).view(1, -1)

        bT_b_total = 0.0
        dof_total = 0
        for A0_i, b0_i in zip(J0_prevcurr_all, r0_prevcurr_all):

            if A0_i.numel() == 0:
                continue
            b0_i = b0_i / self._sigma0
            bT_b_total += float((b0_i.T @ b0_i).item())
            rank_i = int(torch.linalg.matrix_rank(A0_i, tol=1e-6).item())
            Mi = A0_i.shape[0]
            dof_total += max(Mi - rank_i, 1)

        self._last_b_norm2 = bT_b_total
        self._last_dof     = max(dof_total, 1)

        return tau_all, cost
    







    def opt_pose_fusion_sim3(self, opt_packet_all, T_WCx_all, Q_p_all,
                                 K_all, img_size):
        '''
        Args:
            c: curr
            p: prev
            
            - opt_packet_all: packets for optimization
                [pkt(f->k), pkt(k->h), ...] (N-1)
                - reverse order: latest=>oldest
            - T_WCx_all: pose of each frame in world coordinates
                [T_WCf, T_WCk, T_WCh, ...] (N)
                - reverse order: latest=>oldest
          - Q_p_all: quadra-confidence of each prev frame
            [Q_k, Q_h, ...] (N-1)
        
        Returns:
            - T_CkCf: keyframe->frame pose
        '''
        
        T_WCf = T_WCx_all[0]
        T_WCk = T_WCx_all[1]
        
        Qk = Q_p_all[0]
        sqrtQ = torch.sqrt(Qk)
        
        packet_f2k = opt_packet_all[0]
        valid_f2k = packet_f2k['valid_opt_c2p']
        Xf = packet_f2k['X_c']
        
        ## i) dist
        Xk = packet_f2k['X_p']
        # precalculate distance and ray for obs k
        rd_k = point_to_ray_dist(Xk, jacobian=False)
            
        # sqrt-information weights
        s_ray   = (valid_f2k * sqrtQ) * (1.0 / self.cfg["sigma_ray"])
        s_dist  = (valid_f2k * sqrtQ) * (1.0 / self.cfg["sigma_dist"])
        sqrt_info_ray = torch.cat((s_ray.expand(-1, 3), s_dist), dim=1)
        
        ## ii) calib
        meas_k = packet_f2k['meas_p']
        valid_meas_k = packet_f2k['valid_meas_p']
            
        s_pix   = (valid_f2k * sqrtQ) * (1.0 / self.cfg["sigma_pixel"])
        s_depth = (valid_f2k * sqrtQ) * (1.0 / self.cfg["sigma_depth"])
        sqrt_info_pix = torch.cat((s_pix.expand(-1, 2), s_depth), dim=1)

        T_CkCf = T_WCk.inv() * T_WCf
        
        # Xk, Xf: N x 3
        old_cost = float("inf")
        last_error = 0
        converged = False
        
        ## fusion
        alpha = 0.5
        sA = torch.sqrt(torch.as_tensor(alpha, device=Xf.device, dtype=Xf.dtype))
        sB = torch.sqrt(1.0 - sA*sA)
        
        for step in range(self.cfg["max_iters"]):
            # dXf_Ck_dT_CkCf: N x 3 x 7
            Xf_Ck, dXf_Ck_dT_CkCf = act_Sim3(T_CkCf, Xf, jacobian=True)

            ## i) dist
            # rd_f_Ck: N x 4
            # drd_f_Ck_dXf_Ck: N x 4 x 3
            rd_f_Ck, drd_f_Ck_dXf_Ck = point_to_ray_dist(Xf_Ck, jacobian=True)
            
            # r = z-h(x) : N x 4
            r_ray = rd_k - rd_f_Ck
            # Jacobian : N x 4 x 7
            J_ray = -drd_f_Ck_dXf_Ck @ dXf_Ck_dT_CkCf
            
            ## ii) calib
            K_proj = K_all[1]
            pzf_Ck, dpzf_Ck_dXf_Ck, valid_proj = project_calib(
                Xf_Ck,
                K_proj,
                img_size,
                jacobian=True,
                border=self.cfg["pixel_border"],
                z_eps=self.cfg["depth_eps"],
            )
            valid2 = valid_proj & valid_meas_k
            sqrt_info_pix2 = valid2 * sqrt_info_pix

            # r = z-h(x)
            r_pix = meas_k - pzf_Ck
            # Jacobian
            J_pix = -dpzf_Ck_dXf_Ck @ dXf_Ck_dT_CkCf
            
            ## fusion
            sqrt_info_mix = torch.cat((sA*sqrt_info_pix2, sB*sqrt_info_ray), dim=1)
            r_mix         = torch.cat((r_pix, r_ray), dim=1)
            J_mix         = torch.cat((J_pix, J_ray), dim=1)
            
            # solve
            tau_ij_sim3, new_cost = self.solve(sqrt_info_mix, r_mix, J_mix)
            
            # update pose
            T_CkCf = T_CkCf.retr(tau_ij_sim3)

            # check convergence
            if check_convergence(
                step,
                self.cfg["rel_error"],
                self.cfg["delta_norm"],
                old_cost,
                new_cost,
                tau_ij_sim3,
                verbose=False
            ):
                converged = True
                break
            old_cost = new_cost

            if step == self.cfg["max_iters"] - 1:
                print(f"max iters reached {last_error}")

        return T_CkCf, converged




    def opt_mvs_pose_fusion_sim3(self, 
                                   opt_packet_all, T_WCx_all, Q_p_all,
                                   K_all, img_size):
        '''
        Args:
            c: curr
            p: prev
            
            - opt_packet_all: packets for optimization
                [pkt(f->k), pkt(k->h), ...] (N-1)
                - reverse order: latest=>oldest
            - T_WCx_all: pose of each frame in world coordinates
                [T_WCf, T_WCk, T_WCh, ...] (N)
                - reverse order: latest=>oldest
          - Q_p_all: quadra-confidence of each prev frame
            [Q_k, Q_h, ...] (N-1)
        
        Returns:
            - T_pc_all: prev->curr relative pose
                [T_kf, T_hk, ...] (N-1)
                - reverse order: latest=>oldest
        '''
        
        N_rel = len(opt_packet_all)
        
        
        sqrt_info_c2p_ray_all = []
        sqrt_info_c2p_pix_all = []
        valid_meas_p_all = []
        
        T_pc_all = []
        Xc_all = []
        
        rd_p_obs_all = []
        meas_p_obs_all = []
        
        for i in range(N_rel):
            
            Q_p = Q_p_all[i]
            
            packet_c2p = opt_packet_all[i]
            valid_c2p = packet_c2p['valid_opt_c2p']
                
                
            sqrtQ = torch.sqrt(Q_p)

            # i) ray/dist sqrt information
            s_ray  = (valid_c2p * sqrtQ) * (1.0 / self.cfg["sigma_ray"])
            s_dist = (valid_c2p * sqrtQ) * (1.0 / self.cfg["sigma_dist"])
            sqrt_info_c2p_ray = torch.cat(
                (s_ray.expand(-1, 3), s_dist), dim=1
            )
            sqrt_info_c2p_ray_all.append(sqrt_info_c2p_ray)

            # ii) pixel/depth sqrt information
            s_pix   = (valid_c2p * sqrtQ) * (1.0 / self.cfg["sigma_pixel"])
            s_depth = (valid_c2p * sqrtQ) * (1.0 / self.cfg["sigma_depth"])
            sqrt_info_c2p_pix = torch.cat(
                (s_pix.expand(-1, 2), s_depth), dim=1
            )
            sqrt_info_c2p_pix_all.append(sqrt_info_c2p_pix)
            
            
            valid_meas_p = packet_c2p['valid_meas_p']
            valid_meas_p_all.append(valid_meas_p)

            T_Wc = T_WCx_all[i]
            T_Wp = T_WCx_all[i+1]
            T_pc = T_Wp.inv() * T_Wc

            # 3D point obs
            Xc = packet_c2p['X_c']
            Xp = packet_c2p['X_p']
            meas_p = packet_c2p['meas_p']
            
            # precalculate distance and ray for obs k
            rd_p = point_to_ray_dist(Xp, jacobian=False)
            
            # save      
            T_pc_all.append(T_pc)      
            Xc_all.append(Xc)
            rd_p_obs_all.append(rd_p)
            meas_p_obs_all.append(meas_p)
        
        
        
        # Xk, Xf: N x 3
        old_cost = float("inf")
        last_error = 0
        lambda_curr = self.lambda_init
        converged = False
        
        ## fusion
        alpha = 0.5
        sA = torch.sqrt(torch.as_tensor(alpha, device=Xc.device, dtype=Xc.dtype))
        sB = torch.sqrt(1.0 - sA*sA)

        for step in range(self.cfg["max_iters"]):
            
            J_pc_all = []
            r_pc_all = []
            J0_pc_all, r0_pc_all = [], []
            
            for i in range(N_rel):
                
                Xc = Xc_all[i]
                T_pc = T_pc_all[i]
            
                # dXf_Ck_dT_CkCf: N x 3 x 7
                Xp_est, dXp_est_dT_pc = act_Sim3(T_pc, Xc, jacobian=True)
                
                
                ## i) dist
                rd_p_obs = rd_p_obs_all[i]

                # rd_f_Ck: N x 4
                # drd_f_Ck_dXf_Ck: N x 4 x 3
                rd_p_est, drd_p_est_dXp_est = point_to_ray_dist(Xp_est, jacobian=True)
                
                # r = z-h(x) : N x 4
                r_pc_ray = rd_p_obs - rd_p_est
                # Jacobian : N x 4 x 7
                J_pc_ray = -drd_p_est_dXp_est @ dXp_est_dT_pc
                
                # pre-apply the sqrt information
                sqrt_info_c2p_ray = sqrt_info_c2p_ray_all[i]
                
                ## ii) calib
                meas_p_obs = meas_p_obs_all[i]
                K_proj = K_all[i+1]

                # rd_f_Ck: N x 4
                # drd_f_Ck_dXf_Ck: N x 4 x 3
                meas_p_est, dpzf_Ck_dXf_Ck, valid_proj = project_calib(
                    Xp_est,
                    K_proj,
                    img_size,
                    jacobian=True,
                    border=self.cfg["pixel_border"],
                    z_eps=self.cfg["depth_eps"],
                )
                
                # r = z-h(x) : N x 3
                r_pc_pix = meas_p_obs - meas_p_est
                # Jacobian : N x 3 x 7
                J_pc_pix = -dpzf_Ck_dXf_Ck @ dXp_est_dT_pc
                
                # pre-apply the sqrt information
                valid_meas_p = valid_meas_p_all[i]
                sqrt_info_c2p_pix = sqrt_info_c2p_pix_all[i]
                valid2 = valid_proj & valid_meas_p
                sqrt_info_c2p_pix = valid2 * sqrt_info_c2p_pix
                
                ## fusion
                sqrt_info_mix = torch.cat((sA*sqrt_info_c2p_pix, sB*sqrt_info_c2p_ray), dim=1)
                r_mix         = torch.cat((r_pc_pix, r_pc_ray), dim=1)
                J_mix         = torch.cat((J_pc_pix, J_pc_ray), dim=1)
                
                mdim = J_pc_ray.shape[-1]

                A0 = (sqrt_info_mix[..., None] * J_mix).view(-1, mdim)
                b0 = (sqrt_info_mix * r_mix).view(-1, 1)
                J0_pc_all.append(A0); r0_pc_all.append(b0)

                # whiten + robust huber + flatten
                whitened_r_mix = sqrt_info_mix * r_mix
                robust_sqrt_info_mix = sqrt_info_mix * torch.sqrt(
                    huber(whitened_r_mix, k=self.cfg["huber"])
                )
                # flatten for the linear solve
                # apply the sqrt information
                J_mix = (robust_sqrt_info_mix[..., None] * J_mix).view(-1, mdim)
                r_mix = (robust_sqrt_info_mix * r_mix).view(-1, 1)
                
                # save
                J_pc_all.append(J_mix)
                r_pc_all.append(r_mix)

            # Gauss-Newton
            tau_pc_sim3_all, new_cost = self.solve_mvs(
                r_pc_all, J_pc_all, lambda_curr,
                J0_prevcurr_all=J0_pc_all, r0_prevcurr_all=r0_pc_all
            )

            for i in range(N_rel):
                tau_pc_sim3 = tau_pc_sim3_all[:, 7*i:7*(i+1)]
                norm_val = tau_pc_sim3.norm().item()
                if i > 0 and norm_val > 0.1:
                    tau_pc_sim3 = tau_pc_sim3 * (0.1 / norm_val)
                    tau_pc_sim3_all[:, 7*i:7*(i+1)] = tau_pc_sim3

            # pose update
            for i in range(N_rel):
                tau_pc_sim3 = tau_pc_sim3_all[:,7*(i):7*(i+1)]
                T_pc_all[i] = T_pc_all[i].retr(tau_pc_sim3)

            tau_kf_sim3 = tau_pc_sim3_all[:,:7]

            # check convergence
            if check_convergence(
                step,
                self.cfg["rel_error"],
                self.cfg["delta_norm"],
                old_cost,
                new_cost,
                tau_kf_sim3,
                verbose=False
            ):
                converged = True
                break
            if new_cost < old_cost:
                lambda_curr *= 1e-1
            else:
                lambda_curr *= 1e+1

            old_cost = new_cost

            if step == self.cfg["max_iters"] - 1:
                print(f"max iters reached. last error: {last_error}")


        return T_pc_all, converged

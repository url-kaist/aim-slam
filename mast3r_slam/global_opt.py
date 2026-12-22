import lietorch
import torch
from mast3r_slam.config import config
from mast3r_slam.frame import SharedKeyframes
from mast3r_slam.geometry import constrain_points_to_ray
from mast3r_slam.mast3r_utils import mast3r_match_symmetric
import mast3r_slam_backends

from mast3r_slam.utils import TicToc

import numpy as np
from collections import defaultdict

from collections import OrderedDict


from mast3r_slam.geometry import act_Sim3, project_calib
from mast3r_slam.lietorch_utils import get_scale_rot




class VoxelMap:
    def __init__(self, voxel_size=0.1):
        """
        :param voxel_size: voxel side length.
        """
        self.voxel_size = voxel_size
        
        self.voxel_map   = defaultdict(set) # voxel_map k->v: voxel_idx(x,y,z) -> set of frame_ids
        self.kf_voxels = {}  # inverse voxel map k->v: frame ID -> voxel_idx(x, y, z)

    def voxelize_points(self, points):
        """
        Convert 3D points into unique voxel indices.
        :param points: (N, 3) world points (torch.Tensor or np.ndarray).
        :return: (M, 3) np.ndarray of unique voxel indices.
        """
        if isinstance(points, torch.Tensor):
            v = torch.floor(points / float(self.voxel_size)).to(torch.int64)
            v_unique = torch.unique(v, dim=0)
            return v_unique.detach().cpu().numpy()
        else:
            voxel_indices = np.floor(points / self.voxel_size).astype(np.int32)
            return np.unique(voxel_indices, axis=0)

    def add_observation(self, points, frame_id):
        voxels_np = self.voxelize_points(points)
        new_vox = {tuple(v) for v in voxels_np}

        # remove voxels no longer observed
        old_vox = self.kf_voxels.get(frame_id, set())
        if old_vox:
            for vox in (old_vox - new_vox):
                s = self.voxel_map.get(vox)
                if s:
                    s.discard(frame_id)
                    if not s:
                        del self.voxel_map[vox]

        for vox in new_vox:
            self.voxel_map[vox].add(frame_id)

        self.kf_voxels[frame_id] = new_vox

    def query_observed_frames(self, query_points):
        """
        :param query_points: (N, 3) world points
        :return: dict frame_id -> count of voxels hit
        """
        voxels_np = self.voxelize_points(query_points)
        counts = {}
        for v in voxels_np:
            key = tuple(v)
            for fid in self.voxel_map.get(key, ()):
                counts[fid] = counts.get(fid, 0) + 1
        return counts

    def change_voxel(self, frame):
        """
        Remove all voxel registrations of the frame and
        re-voxelize it from its current world points.
        """
        fid = frame.frame_id


        # 1) remove old registrations
        old_voxels = self.kf_voxels.pop(fid, set())
        for vox in old_voxels:
            s = self.voxel_map[vox]
            s.discard(fid)
            if not s:
                del self.voxel_map[vox]

        # 2) recompute (voxelize + unique in torch)
        pts_world = frame.T_WC.act(frame.X_canon.float())
        voxels_np = self.voxelize_points(pts_world)
        new_voxels = {tuple(v) for v in voxels_np}

        # 3) add new registrations
        for vox in new_voxels:
            self.voxel_map[vox].add(fid)

        # 4) inverse map
        self.kf_voxels[fid] = new_voxels





class FactorGraph:
    def __init__(self, model, frames: SharedKeyframes, device="cuda"):
        self.model = model
        self.frames = frames
        self.device = device
        self.cfg = config["local_opt"]
        self.ii = torch.as_tensor([], dtype=torch.long, device=self.device)
        self.jj = torch.as_tensor([], dtype=torch.long, device=self.device)
        self.idx_ii2jj = torch.as_tensor([], dtype=torch.long, device=self.device)
        self.idx_jj2ii = torch.as_tensor([], dtype=torch.long, device=self.device)
        self.valid_match_j = torch.as_tensor([], dtype=torch.bool, device=self.device)
        self.valid_match_i = torch.as_tensor([], dtype=torch.bool, device=self.device)
        self.Q_ii2jj = torch.as_tensor([], dtype=torch.float32, device=self.device)
        self.Q_jj2ii = torch.as_tensor([], dtype=torch.float32, device=self.device)
        
        # voxel overlap (number of shared voxels) between all keyframes (ii2jj); diagonal (the keyframe itself): -1
        self.Qreproj_ii2jj = -1 * torch.ones((1, 1), dtype=torch.float32)
        self.Qssim_ii2jj = -1 * torch.ones((1, 1), dtype=torch.float32)
        self.kfid_2_idx = OrderedDict()
        self.idx_2_kfid = OrderedDict()
        
        # voxel-based DB (raw)
        self.voxel_size = self.cfg["voxel_size"]
        self.voxel = VoxelMap(voxel_size=self.voxel_size)
        
        # feature-based DB (raw)
        self.raw_db = OrderedDict()
        
        self.topk = 7
        
        self.max_view = config["tracking"]["window_size"] - 2
    
    def _as_list(self, x):
        if x is None: return []
        return x if isinstance(x, (list, tuple, set)) else [x]
        
    
    def get_best_cand_exclude(self, query_frame0, query_frame, exclude_kf=None):
        """
        Returns: best frame_id or None
        Candidates: intersection of the feature top-k of query_frame and query_frame0;
            the top 5 by mean Qreproj overlap are re-ranked by covariance reduction.
        exclude_kf: single item or list (frame objects and/or frame_ids)
        """

        if self.Qssim_ii2jj.numel() == 0 or len(self.kfid_2_idx) < 3:
            return None

        # 1) build the exclude set (row indices)
        excl_fids = set()
        for e in self._as_list(exclude_kf) + [query_frame0, query_frame]:
            if hasattr(e, "frame_id"):
                fid = e.frame_id
            else:
                fid = int(e)
            if fid in self.kfid_2_idx:
                excl_fids.add(self.kfid_2_idx[fid])
        excl_idx_tensor = torch.tensor(sorted(excl_fids), dtype=torch.long) if len(excl_fids) else None

        # 2) valid index pool and top-k intersection
        q_idx  = self.kfid_2_idx[query_frame.frame_id]
        q0_idx = self.kfid_2_idx[query_frame0.frame_id]

        N = self.Qssim_ii2jj.shape[0]
        all_idx = torch.arange(N, dtype=torch.long)

        if excl_idx_tensor is not None:
            keep_mask = ~torch.isin(all_idx, excl_idx_tensor)
            valid_idx = all_idx[keep_mask]
        else:
            valid_idx = all_idx

        if valid_idx.numel() == 0:
            return None

        k = min(self.topk, valid_idx.numel())
        vals_q  = self.Qssim_ii2jj[q_idx,  valid_idx]
        vals_q0 = self.Qssim_ii2jj[q0_idx, valid_idx]
        inds_q  = valid_idx[torch.topk(vals_q,  k=k, largest=True).indices]
        inds_q0 = valid_idx[torch.topk(vals_q0, k=k, largest=True).indices]

        common = inds_q[torch.isin(inds_q, inds_q0)]
        if common.numel() == 0:
            return None

        # 3) keep the top candidates by mean overlap
        ovl = 0.5*(self.Qreproj_ii2jj[q_idx, common] + self.Qreproj_ii2jj[q0_idx, common])
        keep = ovl > 0.0
        if keep.sum() == 0:
            return None
        common = common[keep]
        ovl    = ovl[keep]

        # top-overlap candidates -> frame_id list
        k = min(5, common.numel())
        top_pos = torch.topk(ovl, k=k, largest=True).indices
        top_common = common[top_pos]
        cand_ids = [self.idx_2_kfid[int(i)] for i in top_common.tolist()]

        # 4) re-rank by covariance reduction (final selection)
        best_ids, _, _ = self.get_best_cand_cov(
            query_frame0, cand_ids=cand_ids,
            S_sample=4096, min_valid_frac=0.2
        )
        if len(best_ids) > 0:
            return best_ids[0]

        return cand_ids[0]
    

       
       
    @torch.no_grad()
    def get_best_cand_cov(self, query_frame,
                                cand_ids,
                                S_sample=4096, min_valid_frac=0.2):
        """
        Rank the candidate views (previous keyframes) by how much they shrink
        the 3D point covariance ellipsoid of the latest keyframe (query_frame).

        Returns:
            best_ids, sorted_ids, sorted_scores
        """
        
        tt_func = TicToc()
        
        device = query_frame.X_canon.device
        cfg = self.cfg
        img_size = self.frames[0].img.shape[-2:]

        K_query = self.get_average_K()

        X = query_frame.X_canon
        C = query_frame.get_average_conf().clamp_min(1e-6)

        N = X.shape[0]
        if N == 0:
            return [], [], []

        assert len(cand_ids) > 0

        sigma_pix   = float(cfg["sigma_pixel"])
        sigma_depth_base = float(cfg["sigma_depth"])
        eps = 1e-6

        if N > S_sample:
            eps = 1e-6
            S_ = X.shape[0]

            lam_max = (sigma_depth_base**2) / C.view(-1).clamp_min(eps)

            img = query_frame.img
            if img.dim() == 3 and img.shape[0] == 3:
                gray = 0.2989*img[0] + 0.5870*img[1] + 0.1140*img[2]
            elif img.dim() == 3:
                gray = img[0]
            else:
                gray = img
            gray = gray.to(device=X.device, dtype=X.dtype).unsqueeze(0).unsqueeze(0)

            kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], device=X.device, dtype=X.dtype).view(1,1,3,3)
            ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], device=X.device, dtype=X.dtype).view(1,1,3,3)
            gx = torch.nn.functional.conv2d(gray, kx, padding=1)
            gy = torch.nn.functional.conv2d(gray, ky, padding=1)
            gmag = torch.sqrt(gx*gx + gy*gy).squeeze(0).squeeze(0)
            g_med = torch.median(gmag)

            fx, fy = K_query[0,0], K_query[1,1]
            cx, cy = K_query[0,2], K_query[1,2]
            Z = X[:, 2].clamp_min(cfg["depth_eps"])
            u = fx * (X[:,0]/Z) + cx
            v = fy * (X[:,1]/Z) + cy
            H, W = img_size
            x_norm = (u / (W - 1)) * 2.0 - 1.0
            y_norm = (v / (H - 1)) * 2.0 - 1.0
            grid = torch.stack([x_norm, y_norm], dim=-1).view(1, -1, 1, 2)
            g_p = torch.nn.functional.grid_sample(
                gmag.unsqueeze(0).unsqueeze(0), grid,
                mode="bilinear", padding_mode="border", align_corners=False
            ).view(-1)

            Z_med = torch.median(Z)
            # more uncertain depth & high texture & low depth
            Nscore = lam_max * (g_p / (g_med + eps)) * (Z_med / (Z + eps))

            topk = min(S_sample, Nscore.numel())
            idx = torch.argsort(Nscore, descending=True)[:topk]

            X = X[idx]
            C = C[idx]

        # 3D covariance
        C_flat = C.view(-1).clamp_min(eps)
        S_ = X.shape[0]
        R_p = torch.zeros(S_, 3, 3, device=device, dtype=X.dtype)
        R_p[:, 0, 0] = sigma_pix**2
        R_p[:, 1, 1] = sigma_pix**2
        R_p[:, 2, 2] = (sigma_depth_base**2) / C_flat

        Xx, Xy, Xz = X.split([1,1,1], dim=-1)
        Z = Xz.clamp_min(cfg["depth_eps"])
        fx = K_query[0,0]; fy = K_query[1,1]

        J_inv = torch.zeros(S_, 3, 3, device=device, dtype=X.dtype)
        J_inv[:, 0, 0] = (Z[:,0] / fx)
        J_inv[:, 1, 1] = (Z[:,0] / fy)
        J_inv[:, 0, 2] = Xx[:,0] / Z[:,0]
        J_inv[:, 1, 2] = Xy[:,0] / Z[:,0]
        J_inv[:, 2, 2] = 1

        A = torch.matmul(J_inv, R_p)
        Sigma = torch.matmul(A, J_inv.transpose(-1,-2))
                
        
        def make_spd(M, eps=1e-9):
            M = 0.5*(M + M.transpose(-1, -2))
            wmin = torch.linalg.eigvalsh(M).amin(dim=-1)
            shift = (-wmin).clamp_min(0) + eps
            I = torch.eye(M.size(-1), device=M.device, dtype=M.dtype)
            return M + shift.unsqueeze(-1).unsqueeze(-1)*I

        def safe_logdet(M, base_eps=1e-9, tries=3):
            M = 0.5*(M + M.transpose(-1, -2))
            I = torch.eye(M.size(-1), device=M.device, dtype=M.dtype)
            eps = base_eps
            for _ in range(tries):
                try:
                    L = torch.linalg.cholesky(M + eps*I)
                    return 2.0*torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
                except RuntimeError:
                    eps *= 10.0
            sign, logabs = torch.linalg.slogdet(M + eps*I)
            return logabs

        Sigma = make_spd(Sigma, eps=1e-9)
        logdet_Sigma = safe_logdet(Sigma)

        scores = []
        for fid in cand_ids:
            try:
                ci = self.frames.get_storage_index_from_frame_id(fid)
                cand_kf = self.frames[ci]
            except Exception:
                print(f"Keyframe id {fid} not found in storage.")
                scores.append(-1e9); continue

            T_cq = cand_kf.T_WC.inv() * query_frame.T_WC
            s, R = get_scale_rot(T_cq)
            sR = s * R

            Xj = act_Sim3(T_cq, X, jacobian=False)

            K_j = self.get_average_K()

            pz_j, J_j, valid = project_calib(
                Xj, K_j, img_size, jacobian=True,
                border=cfg["pixel_border"], z_eps=cfg["depth_eps"]
            )

            vmask = valid.squeeze(-1) if valid.ndim == 2 else valid
            if vmask.float().mean().item() < min_valid_frac:
                scores.append(-1e9); continue

            Sigma_eff  = Sigma[vmask]
            J_eff      = J_j[vmask]
            J_eff = torch.matmul(J_eff, sR)

            H, W = img_size
            Cj = cand_kf.get_average_conf().view(H, W)
            uv_j = pz_j[vmask][:, :2]
            u_j = uv_j[:, 0].round().long().clamp(0, W - 1)
            v_j = uv_j[:, 1].round().long().clamp(0, H - 1)
            Cj_eff = Cj[v_j, u_j].clamp_min(1e-6)
            R_p_eff = torch.zeros(J_eff.size(0), 3, 3, device=X.device, dtype=X.dtype)
            R_p_eff[:,0,0] = sigma_pix**2
            R_p_eff[:,1,1] = sigma_pix**2
            R_p_eff[:,2,2] = (sigma_depth_base**2) / Cj_eff

            JS  = J_eff @ Sigma_eff
            S_m = make_spd(JS @ J_eff.transpose(-1, -2) + R_p_eff, eps=1e-9)

            # Kalman update
            tmp = torch.linalg.solve(S_m, JS)
            Sigma_post = make_spd(Sigma_eff - (Sigma_eff @ J_eff.transpose(-1, -2)) @ tmp, eps=1e-12)

            logdet_post = safe_logdet(Sigma_post)

            B  = 0.5 * (logdet_Sigma[vmask] - logdet_post)


            scores.append(float(B.mean().item()))

        scores = torch.tensor(scores)
        order = torch.argsort(scores, descending=True)
        sorted_ids = [cand_ids[int(i)] for i in order]
        
        
        tt_func.toc('get best cov')
        
        sorted_scores = [float(scores[int(i)].item()) for i in order]
        best_ids = sorted_ids if len(sorted_ids) > 0 and sorted_scores[0] > -1e8 else []
        
        return best_ids, sorted_ids, sorted_scores
        
       
        
    def get_average_K(self):
        K_all = self.frames.K  

        mask = K_all[:, 0, 0] != 0

        K_nonzero = K_all[mask]

        assert K_nonzero.numel() > 0

        return K_nonzero.mean(dim=0)
                
        
    # raw feature -> (D,) L2-normalized
    def _vec_from_feat(self, feat: torch.Tensor) -> torch.Tensor:
        v = feat.reshape(-1).detach().cpu().float()
        return torch.nn.functional.normalize(v, dim=0)

    # cosine top-k
    def _feature_candidates(self, vec):
        if not self.raw_db:
            return [], []
        ids  = list(self.raw_db.keys())
        mat  = torch.stack(list(self.raw_db.values()))
        sims = torch.matmul(mat, vec)
        topv, topi = torch.topk(sims, min(self.topk, sims.numel()))
        
        # extend with the new keyframe
        N = self.Qssim_ii2jj.shape[0]
        Qssim_new = torch.zeros((N+1, N+1), dtype=torch.float32)
        Qssim_new[:N, :N] = self.Qssim_ii2jj
        Qssim_new.fill_diagonal_(-1)
        
        if self.Qreproj_ii2jj.shape[0] > 1:
            for i,kf_id in enumerate(list(self.raw_db.keys())):
                idx_Qssim = self.kfid_2_idx[kf_id]
                Qssim_new[idx_Qssim, N] = sims[i]
                Qssim_new[N, idx_Qssim] = sims[i]
        self.Qssim_ii2jj = Qssim_new
        
        
        cand = []
        score = []
        for i, s in zip(topi, topv) :
            cand.append(ids[i])
            score.append(s)
            
        return cand, score

    def _voxel_candidates(self, X_w):
        """
        Find keyframes overlapping the given 3D points (X_w) via the voxel map
        and compute their overlap.
            - returns the top-k (self.topk) candidates
            - extends and updates Qreproj_ii2jj
        
        :param X_w: (N, 3) 3D points (world frame)
        :return: (kf_ids, overlap_scores) as two lists
        """
        if not self.voxel.voxel_map:
            return [], []

        shared_frames = self.voxel.query_observed_frames(X_w)
        
        N = self.Qreproj_ii2jj.shape[0]
        Qreproj_new = torch.zeros((N+1, N+1), dtype=torch.float32)
        Qreproj_new[:N, :N] = self.Qreproj_ii2jj
        Qreproj_new.fill_diagonal_(-1)
        
        filtered_shared_frames = {}
        for kf_id, count in shared_frames.items():
            filtered_shared_frames[kf_id] = count
            
            # add to Qreproj_ii2jj
            if self.Qreproj_ii2jj.shape[0] > 1:
                idx_Qreproj = self.kfid_2_idx[kf_id]
                Qreproj_new[idx_Qreproj, N] = count
                Qreproj_new[N, idx_Qreproj] = count

        shared_frames = filtered_shared_frames
        
        self.Qreproj_ii2jj = Qreproj_new
        
        # sort and take the top-k
        sorted_pairs = sorted(shared_frames.items(),
                            key=lambda kv: kv[1], reverse=True)

        top_pairs = sorted_pairs[:self.topk]


        ids, scores = zip(*top_pairs) if top_pairs else ([], [])
        return list(ids), list(scores)
    
    
    def update_feat_db_only(self, new_frame):
        
        # 0) feature vector
        vec = self._vec_from_feat(new_frame.feat)

        # 1) candidates by feature similarity
        cand_feat, score_feat = self._feature_candidates(vec)
        
        # 2) update DB
        self.raw_db[new_frame.frame_id] = vec
        
        return cand_feat, score_feat
    
    
    def query_Qreproj(self, cand_feat, cand_voxel):
        """
        Like update_Qreproj, but query only (no DB update): intersect the feature and voxel candidates.
        """

        set_feat = set(cand_feat)
        common_candidates = [kf_id for kf_id in cand_voxel if kf_id in set_feat]
        
        if common_candidates:
            best_id = next(iter(common_candidates))
            
            
            return best_id, common_candidates

        return None, None
    
    
        
    def refresh_Qreproj_full(self):
        # rebuild the index mappers if their sizes differ
        if len(self.kfid_2_idx) != len(self.idx_2_kfid):
            self.kfid_2_idx.clear(); self.idx_2_kfid.clear()
            for idx in range(len(self.frames)):
                fid = self.frames[idx].frame_id
                self.kfid_2_idx[fid] = idx
                self.idx_2_kfid[idx] = fid

        N = len(self.kfid_2_idx)
        Q = torch.full((N, N), -1.0, dtype=torch.float32)

        kv = self.voxel.kf_voxels
        for fid_i, vox_i in kv.items():
            i = self.kfid_2_idx.get(fid_i); 
            if i is None: continue
            for fid_j, vox_j in kv.items():
                j = self.kfid_2_idx.get(fid_j)
                if j is None or i == j: 
                    continue
                # overlap = number of shared voxels
                Q[i, j] = float(len(vox_i & vox_j))

        self.Qreproj_ii2jj = Q
            
            
    def _ensure_qreproj_shape(self, N: int):
        if self.Qreproj_ii2jj.shape[0] != N:
            Q = torch.full((N, N), -1.0, dtype=torch.float32)
            n0 = self.Qreproj_ii2jj.shape[0]
            if n0 > 0:
                Q[:n0, :n0] = self.Qreproj_ii2jj
            self.Qreproj_ii2jj = Q


    def refresh_Qreproj_rows(self, dirty_fids):
        """Update (i, j) and (j, i) entries only for the dirty keyframes."""
        # repair the index mappers
        if len(self.kfid_2_idx) != len(self.idx_2_kfid):
            self.kfid_2_idx.clear(); self.idx_2_kfid.clear()
            for idx in range(len(self.frames)):
                fid = self.frames[idx].frame_id
                self.kfid_2_idx[fid] = idx
                self.idx_2_kfid[idx] = fid

        N = len(self.kfid_2_idx)
        self._ensure_qreproj_shape(N)

        vm = self.voxel.voxel_map
        kv = self.voxel.kf_voxels

        for fid_i in dirty_fids:
            i = self.kfid_2_idx.get(fid_i, None)
            if i is None: 
                continue
            vox_i = kv.get(fid_i, set())
            if not vox_i:
                # keyframe has no voxels: leave its entries unchanged
                continue

            # collect neighbors and count shared voxels (== overlap)
            overlap_counts = {}
            for vox in vox_i:
                for fid_j in vm.get(vox, ()):
                    if fid_j == fid_i: 
                        continue
                    overlap_counts[fid_j] = overlap_counts.get(fid_j, 0) + 1

            # update row/column i only
            for fid_j, cnt in overlap_counts.items():
                j = self.kfid_2_idx.get(fid_j, None)
                if j is None:
                    continue
                self.Qreproj_ii2jj[i, j] = cnt
                self.Qreproj_ii2jj[j, i] = cnt
            
    def update_Qreproj(self, new_frame):
        """Collect voxel-overlap and feature-similarity candidates and their intersection (AND_cand);
        best_ids are the top voxel-overlap candidates re-ranked by covariance reduction."""
        
        # 0) feature vector
        vec = self._vec_from_feat(new_frame.feat)

        # 1) candidates by feature similarity
        cand_feat, score_feat = self._feature_candidates(vec)

        # 2) candidates by voxel overlap
        X_w = new_frame.T_WC.act(new_frame.X_canon.float())
        cand_voxel, score_voxel = self._voxel_candidates(X_w)
        score_voxel_orig = score_voxel.copy()
        
        # 3) combine voxel and feature candidates
        best_id = None
        AND_cand = None
        if len(cand_feat) > 0:
            best_id, AND_cand = self.query_Qreproj(cand_feat, cand_voxel)

        # 4) update DB / voxel map / idx mappers
        self.raw_db[new_frame.frame_id] = vec
        self.voxel.add_observation(X_w, new_frame.frame_id)
        
        # idx mapper: kfid <--> idx in this class
        last_idx = len(self.kfid_2_idx)
        self.kfid_2_idx[new_frame.frame_id] = last_idx
        self.idx_2_kfid[last_idx] = new_frame.frame_id
        
        # top candidate indices (up to self.max_view) from the last row (new frame vs. existing frames)
        row = self.Qreproj_ii2jj[-1]
        
        if row.numel() > 1:
            k = min(self.max_view, row.numel() - 1)
            topv, topi = torch.topk(row, k=k, largest=True)
            # index -> frame_id
            top5_ids = [self.idx_2_kfid[int(i)] for i in topi.tolist()]
            
            # pick the candidates with the largest covariance reduction
            best_ids, sorted_ids, sorted_scores = self.get_best_cand_cov(
                new_frame, top5_ids,
                S_sample=4096, min_valid_frac=0.2
            )

            if len(best_ids) == 0:
                max_idx = torch.argmax(row).item()
                best_ids = [self.idx_2_kfid[max_idx]]
        
        else:
            # fallback: argmax
            max_idx = torch.argmax(row).item()
            best_ids = [self.idx_2_kfid[max_idx]]
        
        return best_ids, AND_cand, \
                cand_feat, score_feat, \
                cand_voxel, score_voxel_orig

        

        
        

    def add_factors(self, jj, ii, min_match_frac):
        '''
            - jj: current keyframe ID repeated N times
            - ii: previous keyframes connected to the current keyframe by edges
                - smooth edges (latest first: j-1, j-2, ...) + loop edges (0 to 2)
        '''
        
        
        j = jj[0]
        kf_j = [self.frames[j]]
        kf_ii = [self.frames[idx] for idx in ii]
        
        loop_window = kf_j + kf_ii
        
        (
            idx_i2j,
            idx_j2i,
            valid_match_j,
            valid_match_i,
            Qj,
            Qi,
        ) = mast3r_match_symmetric(self.model, loop_window)
        
        valid_Qj = Qj > 0.0
        valid_Qi = Qi > 0.0
        valid_j = valid_match_j & valid_Qj
        valid_i = valid_match_i & valid_Qi
        nj = valid_j.shape[1] * valid_j.shape[2]
        ni = valid_i.shape[1] * valid_i.shape[2]
        match_frac_j = valid_j.sum(dim=(1, 2)) / nj
        match_frac_i = valid_i.sum(dim=(1, 2)) / ni

        ii_tensor = torch.as_tensor(ii, device=self.device)
        jj_tensor = torch.as_tensor(jj, device=self.device)

        invalid_edges = torch.minimum(match_frac_j, match_frac_i) < min_match_frac
        consecutive_edges = ii_tensor == (jj_tensor - 1)
        invalid_edges = (~consecutive_edges) & invalid_edges

        valid_edges = ~invalid_edges
        ii_tensor = ii_tensor[valid_edges]
        jj_tensor = jj_tensor[valid_edges]
        idx_i2j = idx_i2j[valid_edges]
        idx_j2i = idx_j2i[valid_edges]
        valid_match_j = valid_match_j[valid_edges]
        valid_match_i = valid_match_i[valid_edges]
        Qj = Qj[valid_edges]
        Qi = Qi[valid_edges]

        self.ii = torch.cat([self.ii, ii_tensor])
        self.jj = torch.cat([self.jj, jj_tensor])
        self.idx_ii2jj = torch.cat([self.idx_ii2jj, idx_i2j])
        self.idx_jj2ii = torch.cat([self.idx_jj2ii, idx_j2i])
        self.valid_match_j = torch.cat([self.valid_match_j, valid_match_j])
        self.valid_match_i = torch.cat([self.valid_match_i, valid_match_i])
        self.Q_ii2jj = torch.cat([self.Q_ii2jj, Qj])
        self.Q_jj2ii = torch.cat([self.Q_jj2ii, Qi])

        added_new_edges = valid_edges.sum() > 0
        return added_new_edges
        

                

    def get_unique_kf_idx(self):
        return torch.unique(torch.cat([self.ii, self.jj]), sorted=True)

    def prep_two_way_edges(self):
        ii = torch.cat((self.ii, self.jj), dim=0)
        jj = torch.cat((self.jj, self.ii), dim=0)
        idx_ii2jj = torch.cat((self.idx_ii2jj, self.idx_jj2ii), dim=0)
        valid_match = torch.cat((self.valid_match_j, self.valid_match_i), dim=0)
        Q_ii2jj = torch.cat((self.Q_ii2jj, self.Q_jj2ii), dim=0)
        return ii, jj, idx_ii2jj, valid_match, Q_ii2jj

    def get_poses_points(self, unique_kf_idx):
        kfs = [self.frames[idx] for idx in unique_kf_idx]
        Xs = torch.stack([kf.X_canon for kf in kfs])
        T_WCs = lietorch.Sim3(torch.stack([kf.T_WC.data for kf in kfs]))

        Cs = torch.stack([kf.get_average_conf() for kf in kfs])

        return Xs, T_WCs, Cs


    def solve_GN_calib(self):
        
        
        K = self.get_average_K()
        
        
        
        pin = self.cfg["pin"]
        unique_kf_idx = self.get_unique_kf_idx()
        n_unique_kf = unique_kf_idx.numel()
        if n_unique_kf <= pin:
            return

        Xs, T_WCs, Cs = self.get_poses_points(unique_kf_idx)

        img_size = self.frames[0].img.shape[-2:]
        Xs = constrain_points_to_ray(img_size, Xs, K)

        ii, jj, idx_ii2jj, valid_match, Q_ii2jj = self.prep_two_way_edges()

        C_thresh = self.cfg["C_conf"]
        Q_thresh = self.cfg["Q_conf"]
        pixel_border = self.cfg["pixel_border"]
        z_eps = self.cfg["depth_eps"]
        max_iter = self.cfg["max_iters"]
        sigma_pixel = self.cfg["sigma_pixel"]
        sigma_depth = self.cfg["sigma_depth"]
        delta_thresh = self.cfg["delta_norm"]

        pose_data = T_WCs.data[:, 0, :]

        img_size = self.frames[0].img.shape[-2:]
        height, width = img_size

        mast3r_slam_backends.gauss_newton_calib(
            pose_data,
            Xs,
            Cs,
            K,
            ii,
            jj,
            idx_ii2jj,
            valid_match,
            Q_ii2jj,
            height,
            width,
            pixel_border,
            z_eps,
            sigma_pixel,
            sigma_depth,
            C_thresh,
            Q_thresh,
            max_iter,
            delta_thresh,
        )

        self.frames.update_T_WCs(T_WCs[pin:], unique_kf_idx[pin:])

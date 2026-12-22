import torch
import lietorch

from mast3r_slam.config import config
import mast3r_slam.matching as matching

from mast3r_slam.utils import TicToc, gather0


def mast3r_match_symmetric(model, loop_window,  
                            idx_i2j_init=None, device='cuda'):
    out, _ = model(loop_window)
    
    ## 1) current keyframe
    out_j = out[0]
    
    # 3D point: w.r.t. the current keyframe
    X_jj    = torch.tensor(out_j.point_map_by_unprojection, device=device) 
    h, w, _ = X_jj.shape
    X_jj = X_jj.reshape(-1, 3) # (h x w) x 3
    X_jj = X_jj.reshape(1, h, w, 3).contiguous() # b x h x w x 3
    X_jj = X_jj.contiguous().float()

    # depth confidence
    C_j = out_j.depth_conf
    C_j = C_j.reshape(-1, 1) # (h x w) x 1
      
        
    ## 2) previous keyframes
    idx_i2j_all, idx_j2i_all = [], []
    valid_match_j_all, valid_match_i_all = [], []
    Q_j_all, Q_i_all = [], []
    
    for i in range(len(out) - 1):
        # i = 0 : current frame
        # i = 1 : latest keyframe
        # i > 1 : previous keyframe
        #  ordering
        #   < actual time axis >
        #   i (past) ----> j (current)
        #   < model input order >
        #   i (past) <---- j (current)
        #                  |- first model input; coordinate frame defined w.r.t. the current frame
        
        out_i = out[i + 1] # t-k
            
        # 3D point: w.r.t. the current keyframe
        X_ij = torch.tensor(out_i.point_map_by_unprojection, device=device)
        X_ij = X_ij.reshape(-1, 3) # (h x w) x 3
            
        # depth confidence
        C_i = out_i.depth_conf 
        C_i = C_i.reshape(-1, 1) # (h x w) x 1
        
        # matching
        X_ij = X_ij.reshape(1, h, w, 3).contiguous() # b x h x w x 3
        X_ij = X_ij.contiguous().float()
        
        idx_i2j, valid_match_j = matching.match(
            X_ij, X_jj, idx_1_to_2_init=idx_i2j_init
        )
        idx_j2i, valid_match_i = matching.match(
            X_jj, X_ij, idx_1_to_2_init=idx_i2j_init
        )
    
        # get rid of batch dim
        idx_i2j, idx_j2i = idx_i2j[0], idx_j2i[0]
        valid_match_j, valid_match_i = valid_match_j[0], valid_match_i[0] 

        # compute pointcloud confidence from the depth confidences
        Q_j = torch.sqrt(gather0(C_i, idx_i2j) * C_j)
        Q_i = torch.sqrt(gather0(C_j, idx_j2i) * C_i)
        
        # save        
        idx_i2j_all.append(idx_i2j)
        idx_j2i_all.append(idx_j2i)
        valid_match_j_all.append(valid_match_j)
        valid_match_i_all.append(valid_match_i)
        Q_j_all.append(Q_j)
        Q_i_all.append(Q_i)
    
    # stack all
    idx_i2j_all = torch.stack(idx_i2j_all, dim=0) # (N x h x w)
    idx_j2i_all = torch.stack(idx_j2i_all, dim=0) # (N x h x w)
    valid_match_j_all = torch.stack(valid_match_j_all, dim=0) # (N x h x w)
    valid_match_i_all = torch.stack(valid_match_i_all, dim=0) # (N x h x w)
    Q_j_all = torch.stack(Q_j_all, dim=0) # (N x h x w)
    Q_i_all = torch.stack(Q_i_all, dim=0) # (N x h x w)


    return idx_i2j_all, idx_j2i_all, \
            valid_match_j_all, valid_match_i_all, \
            Q_j_all, Q_i_all


def cat_window(sub_window, sliding_window):

    return sub_window[::-1] + sliding_window

@torch.inference_mode()
def mast3r_match_asymmetric(states, model, frame_i, frame_j, 
                            sliding_window, sub_window,
                            idx_i2j_init=None, device='cuda', use_sub_window=False):
    '''
    Args:
        - frame_i: current frame
        - frame_j: previous keyframe
        j(t-1) => i(t)
    Returns:
        - idx_i2j_all: for each consecutive input pair (i, i+1), indices of input-i points that match to input i+1
        - valid_match_j_all: validity of those matches
        - X_xi_all: 1 x h x w x 3 pointmap of every input, in the coordinates of the current frame (first input)
        - C_x_all: (h x w) x 1 depth confidence of every input
        - K_x_all: camera intrinsics collected in the matching loop below
        - fps_view_select, fps_forward, fps_matching: rates of the three stages
    '''

    ## MVS prior view selection
    #######################################################
    view_prior = None
    
    tt_view_select = TicToc()

    # N-view
    if config['tracking']['use_mvs']:
        assert frame_j.frame_id == sliding_window[-1].frame_id, \
                f"frame_j {frame_j.frame_id} != sliding_window[-1] {sliding_window[-1].frame_id}"

        if use_sub_window and len(sub_window) > 0:
            view_prior = cat_window(sub_window, sliding_window)[::-1] 
        else:
            view_prior = sliding_window[::-1] 
        
    # two-view (frame~keyframe)
    else:
        view_prior = [frame_j]
    
    # for mvs edge visualization
    if config['tracking']['use_mvs']:
        mvs_edge_ii = [frame_i.frame_id for _ in view_prior]    
        mvs_edge_jj = [kf_prior.frame_id for kf_prior in view_prior]    

        mvs_edge_jj_tensor = [ (f.T_WC.data.select(0,0) if isinstance(f.T_WC, lietorch.Sim3)
                                else f.T_WC.tensor.select(0,0)) for f in view_prior ]
        mvs_edge_jj_tensor = torch.stack(mvs_edge_jj_tensor, dim=0).contiguous()
        
        with states.lock_mvs:
            states.mvs_edges_ii[:] = mvs_edge_ii
            states.mvs_edges_jj[:] = mvs_edge_jj
            states.mvs_edge_jj_sim3[:] = [mvs_edge_jj_tensor.cpu()]
          
    # aggregate inputs
    #   - reverse order, since the current frame is the reference frame
    frame_inputs = [frame_i] + view_prior

    fps_view_select = tt_view_select.toc("multi-view selection")
    #######################################################
    
    tt_forward = TicToc()
    out, feat = model(frame_inputs)
    fps_forward = tt_forward.toc("forward")

    frame_i.feat = feat
    
    X_xi_all  = []
    C_x_all   = []
    K_x_all = []
    
    idx_i2j_all = []
    valid_match_j_all = []
    
    tt_matching = TicToc()

    for i in range(len(out)):
        # i = 0 : current frame
        # i = 1 : latest keyframe
        # i > 1 : previous keyframe
        #  ordering
        #   < actual time axis >
        #   j (past) ----> i (current)
        #   < model input order >
        #   j (past) <---- i (current)
        #                  |- first model input; coordinate frame defined w.r.t. the current frame
        
        if i == len(out) - 1:
            break
        
        out_j = out[i + 1] # t-k
        out_i = out[i]     # t
        
        # camera intrinsic
        K_j = out_j.intrinsic
        K_i = out_i.intrinsic
            
        # 3D point
        #   - 3D points in the common world frame defined by the first input frame
        X_ii = torch.as_tensor(out_i.point_map_by_unprojection) \
                    .to(device=device, dtype=torch.float32, non_blocking=True) \
                    .reshape(1, *out_i.point_map_by_unprojection.shape[:2], 3)
        X_ji = torch.as_tensor(out_j.point_map_by_unprojection) \
                    .to(device=device, dtype=torch.float32, non_blocking=True) \
                    .reshape(1, *out_j.point_map_by_unprojection.shape[:2], 3)
        h, w = X_ii.shape[1], X_ii.shape[2]
            
        # depth confidence
        C_j = out_j.depth_conf.reshape(-1, 1).contiguous()
        C_i = out_i.depth_conf.reshape(-1, 1).contiguous()
        
        # matching
        X_ji = X_ji.reshape(1, h, w, 3).contiguous() # b x h x w x 3
        X_ii = X_ii.reshape(1, h, w, 3).contiguous() # b x h x w x 3
        
        X_ji = X_ji.contiguous().float()
        X_ii = X_ii.contiguous().float()
        
        idx_i2j, valid_match_j = matching.match(
            X_ii, X_ji, idx_1_to_2_init=idx_i2j_init
        )

        # save
        if i == 0:
            X_xi_all.append(X_ii)
            C_x_all.append(C_i)
            frame_inputs[0].update_intrinsic(K_i)
            K_x_all.append(K_i) 
                
        X_xi_all.append(X_ji)
        C_x_all.append(C_j)
        frame_inputs[i+1].update_intrinsic(K_j)
        K_x_all.append(frame_inputs[i].K)
        
        idx_i2j_all.append(idx_i2j)
        valid_match_j_all.append(valid_match_j)

    fps_matching = tt_matching.toc("matching")

    
    return idx_i2j_all, valid_match_j_all, \
            X_xi_all, C_x_all, K_x_all, \
            fps_view_select, fps_forward, fps_matching

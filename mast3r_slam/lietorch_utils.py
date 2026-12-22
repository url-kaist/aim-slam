import einops
import lietorch
import torch
from scipy.spatial.transform import Rotation




def get_scale_rot(X):
    
    _, q, s = einops.rearrange(X.data.detach().cpu(), "... c -> (...) c").split(
        [3, 4, 1], -1
    )
    s = s.to(X.device)
    R = torch.as_tensor(Rotation.from_quat(q).as_matrix()).to(X.device) # 3x3

    return s.float(), R.float()


def as_SE3(X):
    if isinstance(X, lietorch.SE3):
        return X
    t, q, s = einops.rearrange(X.data.detach().cpu(), "... c -> (...) c").split(
        [3, 4, 1], -1
    )
    T_WC = lietorch.SE3(torch.cat([t, q], dim=-1))
    return T_WC

def as_SE3_matrix(X):
    
    X_SE3_lie = as_SE3(X).data
    
    t_WC = X_SE3_lie[:, :3] # 1x3
    q_WC = X_SE3_lie[0, 3:].cpu().numpy() # q(x,y,z,w)
    R_WC = torch.as_tensor(Rotation.from_quat(q_WC).as_matrix()).to(X.device) # 3x3
    
    X_SE3 = torch.eye(4, device=X.device) 
    X_SE3[:3, :3] = R_WC 
    X_SE3[:3, 3] = t_WC.squeeze() 
    
    return X_SE3



def as_Sim3(X, scale=None, device='cpu'):
    # lietorch.Sim3
    if isinstance(X, lietorch.Sim3):
        assert 0, 'as_Sim3 expects a 4x4 matrix (np.ndarray), not lietorch.Sim3'
    # np.array
    else:
        if X.ndim == 3:
            t = X[0, :3, 3]
            R = X[0, :3, :3]
        elif X.ndim == 2:
            t = X[:3, 3]
            R = X[:3, :3]
        else:
            assert 0, 'non-supported ndim!'
        
        t = torch.as_tensor(t).unsqueeze(0)
        
        r = Rotation.from_matrix(R)
        q_xyzw = torch.as_tensor(r.as_quat()).unsqueeze(0)
    
    if scale is not None:
        if scale.ndim == 0:
            scale = scale.unsqueeze(0).unsqueeze(0)
        elif scale.ndim == 1:
            scale = scale.unsqueeze(0)
    else:
        scale = torch.ones_like(t[:, :1])
    
    T_sim3 = lietorch.Sim3(torch.cat([t, q_xyzw, scale], dim=-1).float().to(device=device))
        
    return T_sim3
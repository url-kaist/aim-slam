import math
import torch
import numpy as np


def check_convergence(
    iter,
    rel_error_threshold,
    delta_norm_threshold,
    old_cost,
    new_cost,
    delta,
    verbose=False,
):
    cost_diff = old_cost - new_cost
    rel_dec = math.fabs(cost_diff / old_cost)
    delta_norm = torch.linalg.norm(delta)

    converged = rel_dec < rel_error_threshold or delta_norm < delta_norm_threshold
    converged = converged and not np.isnan(rel_dec)

    if verbose:
        print("iter: ", iter)
        print(f"new cost: {new_cost}  (cost diff: {cost_diff})")
        print(f"relative decrease: {rel_dec}  (threshold: {rel_error_threshold})")
        print(f"delta norm: {delta_norm}  (threshold: {delta_norm_threshold})")
        print(f"converged: {converged}")
        print('--------')

    # print(f"{iter=} | {new_cost=} {cost_diff=} {rel_dec=} {delta_norm=} | {converged=}")
    return converged


def huber(r, k=1.345):
    unit = torch.ones((1), dtype=r.dtype, device=r.device)
    r_abs = torch.abs(r)
    mask = r_abs < k
    w = torch.where(mask, unit, k / r_abs)
    return w



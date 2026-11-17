from ...numerics import compute_grad

import numpy as np

def compute_vorticity(mesh, soln, BCs):

    # compute velocity gradients 
    grad_u_x, grad_u_y = compute_grad(mesh, soln, BCs, field="u")
    grad_v_x, grad_v_y = compute_grad(mesh, soln, BCs, field="v")

    # construct velocity gradient tensor (∇v)
    nabla_v = np.zeros((mesh.n_cells, 2, 2))

    nabla_v[:, 0, 0] = grad_u_x
    nabla_v[:, 0, 1] = grad_u_y
    nabla_v[:, 1, 0] = grad_v_x
    nabla_v[:, 1, 1] = grad_v_y

    nabla_v_T = np.transpose(nabla_v, (0, 2, 1)) # transpose (∇v)^T

    # vorticity tensor (antisymmetric part of ∇v)
    W = 1/2 * (nabla_v - nabla_v_T) 

    # compute magnitude of vorticity tensor using double contraction
    W_mag = np.sqrt(2 * np.sum(W * W, axis=(1, 2)))

    return W_mag
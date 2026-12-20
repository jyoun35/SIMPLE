import numpy as np
from numba import njit

from .gradients import compute_grad_wlsq, compute_grad_ggnbg, FIELD_P_PRIME


@njit(parallel=False, cache=True, fastmath=True)
def assemble_matrices(mesh, csr, M_u_data, M_v_data, soln):
    """
    Split the M·U in M·U = b into A (diagonal) and H (off-diagonal): 
    
    M·U = A·U - H
    
    where,
        A   = diag(M) (without the 'U')
        H   = A·U - M·U
    """
    n = mesh.n_cells        # number of cells in the mesh

    # pre-allocated 1D arrays (with the size of the number of cells) for inverse of the diagonal of the momentum matrix (A_inv) and the off-diagonal (H)
    A_u_inv = np.empty(n)   
    A_v_inv = np.empty(n)
    H_u     = np.empty(n)
    H_v     = np.empty(n)

    # Loop through each cell and the position in the 1D array associated with that cell (need the second loop in order to evaluate M·U)
    for c in range(n):

        # Note:
        # - M_u_data = only the coefficient of the implicit for the u-momentum... is different than M_u @ u
        # - M_v_data = only the coefficient of the implicit for the v-momentum... is different than M_v @ v

        A_u = M_u_data[csr.diag_idx[c]] # A_u is the coefficient of the diagaonl of M_u in M_u @ u = b_u (just the diagonal coefficient not multiplied with 'u')
        A_v = M_v_data[csr.diag_idx[c]] # A_v is the coefficient of the diagonal of M_v in M_v @ v = b_v (just the diagonal coefficient not multiplied with 'v')

        s_u = 0.0 # will store the value of M_u @ u (so not just the coefficient but the actual evaluated value)
        s_v = 0.0 # will store the value of M_v @ v (so not just the coefficient but the actual evaluated value)

        # Loop through the positions in the 1D array associated with the current cell 'c'
        # - need to evaluate each row to get M_u @ u and M_v @ v
        # - for instance, the first pass of the loop will evaluate the diagonal part of the row of the current cell then next 'k' will be an off-diagonal on that row
        for k in range(csr.indptr[c], csr.indptr[c + 1]):

            j = csr.indices[k] # value of the cell index in the solution associated with the 'k' index in CSR

            # j = column position in the 'M' matrix so that we know which the 'u' and 'v' of which cell to multiply the coefficient by
            # k = index in the CSR which just goes through nnz 
            # csr.indices = stores the actual cell index for a given position in the CSR array 
            
            # evaluate the M_u @ u and M_v @ v for one entry of the row of the current cell 'c'
            s_u += M_u_data[k] * soln.u[j]
            s_v += M_v_data[k] * soln.v[j]

        # get the inverse of the diagonal by multiplying by one over itself i.e. A_inv = 1/A
        A_u_inv[c] = 1.0 / A_u
        A_v_inv[c] = 1.0 / A_v

        # get the off-diagonal by evaluating H = A·U - M·U
        H_u[c] = (A_u * soln.u[c]) - s_u
        H_v[c] = (A_v * soln.v[c]) - s_v

    return A_u_inv, A_v_inv, H_u, H_v # return the A_inv and H matrices for u- and v-momentum matrices


@njit(parallel=False, cache=True, fastmath=True)
def predicted_velocity(A_u_inv, A_v_inv, H_u, H_v, b_u, b_v):
    '''
    Compute the predicted (intermediate) velocity (U*):
    * this predicted velocity satisfies the momentum conservation equations
    * the diagonals are treated implicitly and the off-diagonals are treated explicitly
    * it does not satisfy continuity for which a pressure correction must be applied (latter steps)

        M·U = A·U - H

        M·U = b where b = -∇p
        
        A·U* - H = -∇p
        
        U* = A⁻¹ (H - ∇p)
    '''

    n = A_u_inv.shape[0] # equal to number of cells, also note that A_inv is a square matrix (so could have used A_u_inv.shape[1])
    
    U_u = np.empty(n) # pre-allocate array to hold intermediate u-velocity --> u*
    U_v = np.empty(n) # pre-allocate array to hold intermediate v-velocity --> v*

    # Loop through every cell in the mesh (n = number of cells)
    for c in range(n):
        U_u[c] = A_u_inv[c] * (H_u[c] + b_u[c]) # solve u* = Aᵤ⁻¹ (Hᵤ - ∇pₓ) for cell 'c'
        U_v[c] = A_v_inv[c] * (H_v[c] + b_v[c]) # solve v* = Aᵥ⁻¹ (Hᵥ - ∇pᵧ) for cell 'c'
    
    return U_u, U_v # return the predicted velocities (u* and v*)


@njit(parallel=False, cache=True, fastmath=True)
def correct_v_and_p(mesh, u, v, p,
                    U_star_u, U_star_v,
                    A_u_inv, A_v_inv, p_prime,
                    alpha_u, alpha_v, alpha_p, bc_data):
    '''
    Correct the velocity and pressure using u' and p', respectively.

    Velocity Update:
    uᵏ⁺¹ = uᵏ + (α_u)(u')
    vᵏ⁺¹ = vᵏ + (α_v)(v')

    where
        u' = -Aᵤ⁻¹(∇p'ₓ)
        v' = -Aᵥ⁻¹(∇p'ᵧ)

    Pressure Update:
    pᵏ⁺¹ = pᵏ + (α_P)(p')
    '''
    
    n = mesh.n_cells # number of cells in the mesh
    gpPrimeX, gpPrimeY = compute_grad_ggnbg(mesh, p_prime, p_prime, p_prime, bc_data, FIELD_P_PRIME) # gradient of pressure correction (p') at the cell centers

    u_new = np.empty(n) # 1D array for new u-velocity solution
    v_new = np.empty(n) # 1D array for new v-velocity solution
    p_new = np.empty(n) # 1D array for new pressure solution

    # Loop through and update each of the cells... (follow the equations in the function description)
    for c in range(n):
        u_t = U_star_u[c] - (A_u_inv[c] * gpPrimeX[c])
        v_t = U_star_v[c] - (A_v_inv[c] * gpPrimeY[c])

        u_new[c] = u[c] + alpha_u * (u_t - u[c])
        v_new[c] = v[c] + alpha_v * (v_t - v[c])

        p_new[c] = p[c] + alpha_p * p_prime[c]
        
    return u_new, v_new, p_new # return the 1D array of solutions for every cell throughout the domain
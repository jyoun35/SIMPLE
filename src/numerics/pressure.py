import numpy as np
from numba import njit

from ..boundaries import (
    VELOCITY_INLET, PRESSURE_OUTLET, SLIP_WALL, NO_SLIP_WALL,
)
from .interpolations import linear_interp, rhie_and_chow_interp
from .gradients import compute_grad_ggnbg, compute_grad_wlsq, FIELD_P, FIELD_P_PRIME


@njit(parallel=False, cache=True, fastmath=True)
def assemble_pressure_system(mesh, csr, A_u_inv, A_v_inv,
                             p, U_star_u, U_star_v, bc_data):
    """
    Build pressure Poisson matrix 'L':

    * rewrite the momentum equation to solve for velocity
        
        MU = -∇p
        
        AU - H = -∇p
        
        U = A⁻¹H - A⁻¹∇p

    * U* currently satisfies this with p_current which we will call p*    
    * let's consider a correction to the pressure (p' in p = p* + p')
    * also an according correction to the velocity (U' in U = U* + U')
    * notice that 'A⁻¹H' is treated explicitly as it is the same for the 'U*' and 'U' eqns below

        U* = A⁻¹H - A⁻¹∇p* # current U* and p* satisfies the diagonalized momentum equation (off-diagonal contributions (H) are explicit)

        U = A⁻¹H - A⁻¹∇p   # corrected velocity (U = U* + U') corresponding to a corrected pressure; this also satisfies the diagonlized momentum equation

        U - U* = -A⁻¹∇p* + A⁻¹∇p

        U' = A⁻¹∇(p* - p) 
           
           = -A⁻¹∇(p - p*) 

        U' = -A⁻¹∇p' 

    * enforce the continuity constraint in order to get a Poisson equation for the pressure correction (p')

        ∇·U = 0
        
        ∇·(U' + U*) = 0

        ∇·U' + ∇·U* = 0

        ∇·(-A⁻¹∇p') + ∇·U* = 0

        ∇·(A⁻¹∇p') = ∇·U*

    * discretizing this we will write this as

        Lp' = b

        where L = coefficient for ∇·(A⁻¹∇p') [implicit coefficient for p' Poisson equation]
              b = ∇·U*                       [explicit source term]

    * Note: that the 'U' and 'p' at the end of an iteration (before applying under relaxation) satisfies:
        - the diagonalized momentum equation with the frozen off-diagonal contribution A⁻¹H (not the actual, full momentum equation)
        - the continuity equation ∇·U=0
    """
    
    n   = mesh.n_cells          # number of cells in the mesh
    nnz = csr.indices.shape[0]  # number of non-zero entries (so really the # of all diagonal and neighbor cells in the M_u, M_v, and L matrices (some entires may be zero))
    n_int = mesh.n_internal     # number of internal faces in the mesh
    n_bnd = mesh.n_boundary     # number of boundary faces in the mesh


    gpx, gpy = compute_grad_ggnbg(mesh, p, p, p, bc_data, FIELD_P) # compute cell center pressure gradients (used in Rhie & Chow interpolation)

    # ---------- internal face pass ---------- #
    int_D    = np.empty(n_int) # 1D array which contains the face contributions to the matrix of coefficients for the pressure Poisson equation (L)
    int_flux = np.empty(n_int) # 1D array which contains the internal face contributions to the ∇·U* source term (or actually the cell integral of the ∇·U*)

    for i in range(n_int):
        cP = mesh.internal_face_cells[i, 0]     # 'P' cell index associated with the internal face
        cN = mesh.internal_face_cells[i, 1]     # 'N' cell index associated with the internal face
        nx = mesh.internal_face_normals[i, 0]   # internal face normal in the x-direction
        ny = mesh.internal_face_normals[i, 1]   # internal face normal in the y-direction
        L  = mesh.internal_face_lengths[i]      # internal face length
        fx = mesh.internal_face_centroids[i, 0] # x-component of internal face centroid
        fy = mesh.internal_face_centroids[i, 1] # y-component of internal face centroid

        cPx = mesh.cell_centroids[cP, 0]        # x-component of cell P centroid
        cPy = mesh.cell_centroids[cP, 1]        # y-component of cell P centroid
        cNx = mesh.cell_centroids[cN, 0]        # x-component of cell N centroid
        cNy = mesh.cell_centroids[cN, 1]        # y-component of cell N centroid
        
        dPf = ((fx - cPx) ** 2 + (fy - cPy) ** 2) ** 0.5    # distance from centroid of cell P to face centroid
        dNf = ((fx - cNx) ** 2 + (fy - cNy) ** 2) ** 0.5    # distance from centroid of cell N to face centroid

        Au_inv_f = linear_interp(A_u_inv[cP], A_u_inv[cN], dPf, dNf)    # linearly interpolated face value of the inverse of diagonal of u-mometum matrix
        Av_inv_f = linear_interp(A_v_inv[cP], A_v_inv[cN], dPf, dNf)    # linearly interpolated face value of the inverse of diagonal of v-momentum matrix

        dPNx    = cNx - cPx                     # Δx from cell 'P' centroid to cell 'N' centroid
        dPNy    = cNy - cPy                     # Δy from cell 'P' centroid to cell 'N' centroid
        dPN_sq  = dPNx * dPNx + dPNy * dPNy     # square of the distance between cell 'P' and cell 'N'

        n_sq    = nx * nx + ny * ny             # dot product of face normal component with itself
        n_dot_d = nx * dPNx + ny * dPNy         # dot product of face normal with vector from cell 'P' centroid to cell 'N' centroid

        # Note: D = the implicit orthogonal coefficient for a face using the over-relaxed approach for the LHS coeff
        # - pressure-correction eqn --> ∇·(A⁻¹∇p') = ∇·U*
        # - integrate over cell + add divergence theorem --> ∑_f (L_f (A⁻¹∇p')_f)·n_f = RHS_P
        # - the flux for each internal face --> F_f = L_f (A⁻¹∇p')_f  ·n_ortho_f
        # 
        # - the gradient for the orthogonal component (using over-relaxed) --> 
        #   ∇p'_f = ((p'_N - p'_P) / d_PN) * (d_hat_PN)
        #       where
        #       (p'_N - p'_P) / d_PN --> scalar rate of change of p'
        #       (d_hat_PN) --> vector which turns it into a vector gradient
        # 
        # - written out per component for the pressure correction (p') gradient we get
        #       (∂_x p')_f = (Δp'/d_PN) (d_PN_x/d_PN) = Δp' * (d_PN_x / (d_PN^2))
        #       (∂_y p')_f = (Δp'/d_PN) (d_PN_y/d_PN) = Δp' * (d_PN_y / (d_PN^2))
        #       where 
        #       Δp' = p'_N - p'_P
        #
        # - Therefore,
        #       D Δp' = L_f (A⁻¹∇p')_f · n_ortho_f
        #       n_ortho = (n_sq / n_dot_d) d_PN     (refer to non_ortho.py for how 'n_ortho' was determined)

        # Recall: (n_sq / n_dot_d) is the over-relaxation factor (the amount dPN is scaled to get our over-relaxed normal in the orthogonal direction)
        # Note: this ONLY corresponds to the orthogonal part; the non-orthogonal part will be treated later
        D = L * (n_sq / n_dot_d) * ((Au_inv_f*dPNx) * (dPNx/dPN_sq) + (Av_inv_f*dPNy) * (dPNy/dPN_sq))

        # - the '(n_sq / n_dot_d)' is a pre-factor in the orthogonal coefficient
        # - the '(Au_inv_f*dPNx)' and '(Av_inv_f*dPNy)' is the (A⁻¹_f · n_ortho_f)
        # - the '(dPNx/dPN_sq)' and '(dPNy/dPN_sq)' is from the comopnents of the gradient in the PN direction; part of (∂_x p')_f and (∂_y p')_f 
        # - the 'L' comes from when we integrate then apply divergence theorem

        # Rhie and Chow interpolation for the intermediate velocities at the face
        u_star_f, v_star_f = rhie_and_chow_interp(
            cPx, cPy, cNx, cNy, nx, ny, dPf, dNf,
            U_star_u[cP], U_star_u[cN], U_star_v[cP], U_star_v[cN],
            p[cP], p[cN],
            gpx[cP], gpx[cN], gpy[cP], gpy[cN],
            Au_inv_f, Av_inv_f,
        )

        int_D[i]    = D                                     # add the coefficient for the LHS for the face to the array (this is only the orthogonal part BTW)
        int_flux[i] = (u_star_f * nx + v_star_f * ny) * L   # add the coefficient for the RHS for the face to the array


    # ---------- boundary face pass ---------- #
    bnd_D    = np.zeros(n_bnd)  # same 'D' as before but for boundary; this is a 1D array
    bnd_flux = np.zeros(n_bnd)  # same 'flux' as before (for ∇·U*) but for the boundary; this is a 1D array

    for i in range(n_bnd):
        c  = mesh.boundary_face_cells[i]                # cell 'P' associated with the boundary face (i.e. the cell touching/owning the boundary face)
        bt = mesh.boundary_face_types[i]                # boundary type of the boundary face
        nx = mesh.boundary_face_normals[i, 0]           # x-component of the normal of the boundary face
        ny = mesh.boundary_face_normals[i, 1]           # x-component of the normal of the boundary face
        L  = mesh.boundary_face_lengths[i]              # length of the boundary face   
        fx = mesh.boundary_face_centroids[i, 0]         # x-component of the centroid of the boundary face
        fy = mesh.boundary_face_centroids[i, 1]         # y-component of the centroid of the boundary face
        cx = mesh.cell_centroids[c, 0]                  # x-component of the centroid of the owner cell
        cy = mesh.cell_centroids[c, 1]                  # y-component of the centroid of the owner cell
        dPf = ((fx - cx) ** 2 + (fy - cy) ** 2) ** 0.5  # distance from cell centroid to center of the boundary face


        if bt == PRESSURE_OUTLET:

            # Recall: 
            # - the 'D' face contribution comes from D Δp' = L_f (A⁻¹∇p')_f · n_ortho_f where Δp' = p'_N - p'_P
            # - now we don't want to correct the specified outlet pressure so we can us the face value of the correction p'_f = 0 ()
            # - therefore, our Δp' becomes Δp' = 0 - p'_P = - p'_P
            # - so use same equation but using Δp' = p'_P

            dPfx   = fx - cx                    # Δx from cell 'P' centroid to face centroid
            dPfy   = fy - cy                    # Δy from cell 'P' centroid to face centroid
            dPf_sq = dPfx*dPfx + dPfy*dPfy      # square of the distance between cell 'P' and face centroid

            n_sq    = nx*nx + ny*ny             # dot product of boundary face normal component with itself
            n_dot_d = nx*dPfx + ny*dPfy         # dot product of boundary face normal with vector from cell 'P' centroid to face centroid

            D_bnd = L * (n_sq / n_dot_d) * ((A_u_inv[c]*dPfx) * (dPfx/dPf_sq) + (A_v_inv[c] * dPfy) * (dPfy / dPf_sq))

            bnd_D[i] = -D_bnd # contribution from boundary face to the coefficient matrix
                              # notice the '-' factor multiplication which is there because in the cell construction it will only be applied to p'_P without a 'sign' correction

            bnd_flux[i] = (U_star_u[c] * nx + U_star_v[c] * ny) * L # contribution from boundary for ∇·U* based on cell-center velocities since zero-gradient velocity

        elif bt == VELOCITY_INLET:
            bnd_D[i] = 0                                                    # zero-gradient pressure correction (b/c we already have zero-gradient pressure)
            bnd_flux[i] = (bc_data.inlet_u * nx + bc_data.inlet_v * ny) * L # contribution from boundary for ∇·U* based on specified inlet velocities

        elif bt in (SLIP_WALL, NO_SLIP_WALL):
            
            # walls: D = 0, flux = 0
            bnd_D[i] = 0        # zero-gradient pressure correction (b/c we already have zero-gradient pressure)
            bnd_flux[i] = 0     # no contribution to the ∇·U* since velocity and as well its correction (U*) is zero

        else:
            raise NotImplementedError(f"Boundary type {bt} not implemented.")
        
    # ---------- cell pass ----------
    L_data = np.zeros(nnz)  # 1D array that will store the data for the CSR matrix for the coefficients of the pressure Poisson equation (L); size: non-zero entries
    b_p    = np.zeros(n)    # 1D array that will store the source term contributions to the RHS (cell integral of ∇·U*); size: number of cells

    # Loop through each cell and each face of the cell to get the contributions to the LHS and RHS from the face
    for c in range(n):

        diag = csr.diag_idx[c] # location in the flat array of the index relating the the diagonal coefficient of cell 'c' (i.e. L_PP so if c=3 this corresponds to L_33 location in flat array)

        # Loops through the positions in the flattened CSR array for internal faces associated w/ cell 'c'
        for k in range(mesh.cell_int_face_indptr[c], mesh.cell_int_face_indptr[c + 1]):
            
            fi   = mesh.cell_int_face_indices[k] # gives the internal face index corresponding to the 'k' position
            sign = mesh.cell_int_face_sign[k]    # tells us if the cell is the owner (P) or neighbor (N) of the face (Recall: sign is -1 if it is the neighbor because then the normal must be flipped as only one normal is recorded per face)
            
            D    = int_D[fi]        # contribution of the internal face to the LHS coefficient matrix 
            flux = int_flux[fi]     # contribution of the internal face to teh RHS source array

            # Recall:
            # - 'D' contributionto the diagonal is going to be negative because Δp' = p'_N - p'_P (notice that the 'p'_P' has a '-' in front of it)
            L_data[diag] += -D 

            if sign > 0: # meaning cell 'P' is the owner (i.e. face normal is pointing away from the cell centroid)
                L_data[csr.PN_idx[fi]] += D     # add coefficient to the off-diagonal to be multiplied by "p'_N"
                b_p[c] += flux                  # flux is multiplied by P->N normal (so no change needed)

            else: # meaning cell 'N' is the owner (i.e. face normal is pointing towards the cell centroid)
                L_data[csr.NP_idx[fi]] += D     # add coefficient to the off-diagonal to be multiplied by "p'_N"
                b_p[c] += -flux                 # flux is multiplied by P->N normal (so need to flip the sign of the flux

        # Loops through the positions in the flattened CSR array for boundary faces associated w/ cell 'c'
        for k in range(mesh.cell_bnd_face_indptr[c], mesh.cell_bnd_face_indptr[c + 1]):
            fi = mesh.cell_bnd_face_indices[k]  # gives the boundary face index corresponding to the 'k' position ('k' is just position in the array)
            L_data[diag] += bnd_D[fi]           # add the contribution to the coefficient matrix on the LHS from the boundary face
            b_p[c]       += bnd_flux[fi]        # add the contribution to the source term on the RHS from the boundary face

    # Return:
    # - L_data = data for the CSR construction of 'L' which is the matrix of coeffs for the pressure Poisson eqn on the LHS
    # - b_p = source term for the integral of ∇·U* on the RHS
    #
    # Note: both sides are integrals... i.e. ∫[∇·(A⁻¹∇p')] = ∫[∇·U*]
    return L_data, b_p 
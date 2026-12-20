import numpy as np
from numba import njit

from ..boundaries import (
    VELOCITY_INLET, PRESSURE_OUTLET, SLIP_WALL, NO_SLIP_WALL,
)
from .interpolations import linear_interp, rhie_and_chow_interp
from .gradients import compute_grad_wlsq, compute_grad_ggnbg, FIELD_U, FIELD_V, FIELD_P
from .non_ortho import non_ortho_corr_flux


@njit(cache=True, fastmath=True, inline="always")
def _bc_convective(bt, u_c, v_c, nx, ny, L, bc_data):
    
    if bt == VELOCITY_INLET:
        u_f = bc_data.inlet_u # prescribed inlet u-velocity
        v_f = bc_data.inlet_v # prescribed inlet v-velocity
        
        m_dot = u_f * nx + v_f * ny # mass flow rate based on presibed boundary velocities

        # explcicit source contribution to RHS (which is why there is a negative sign) based on prescribed inlet velocity
        b_u = -u_f * m_dot * L
        b_v = -v_f * m_dot * L
        
        return 0.0, 0.0, b_u, b_v
    
    elif bt == PRESSURE_OUTLET:
        m_dot = u_c * nx + v_c * ny # mass flow rate based on cell center velocities

        if m_dot >= 0.0: # outflow -> upwind using interior value; implicit
            M_u = m_dot * L
            M_v = m_dot * L
            return M_u, M_v, 0.0, 0.0
        
        elif m_dot < 0.0: # backflow -> use interior value; explicit
            b_u = -m_dot * u_c * L
            b_v = -m_dot * v_c * L
            return 0.0, 0.0, b_u, b_v

    elif bt in (SLIP_WALL, NO_SLIP_WALL):
        # SLIP_WALL    --> has no velocity component normal to the face and hence no convective flux out of or into it from the boundary face
        # NO_SLIP_WALL --> has no velocity component at the wall and hence no convective (or mass) flux out of or into it from the boundary face
        return 0.0, 0.0, 0.0, 0.0

    else: raise NotImplementedError(f"Specified boundary condition {bt} not implemented.")


@njit(cache=True, fastmath=True, inline="always")
def _bc_diffusive(bt, mu, u_c, v_c, nx, ny, fx, fy, L, cx, cy,
                  gu_x_P, gu_y_P, gv_x_P, gv_y_P, bc_data):

    # For reference, recall that:
    # - incompressible N-S eqn with ρ=1: ∂u/∂t + ∇·(uu) − ∇·(μ∇u) = −∇p
    
    if bt == PRESSURE_OUTLET:
        return 0.0, 0.0, 0.0, 0.0

    elif bt in (VELOCITY_INLET, SLIP_WALL, NO_SLIP_WALL):

        # compute the implicit orthogonal coeff and explicit non-orthogonal coeff for the u- and v-velocity gradients
        cu, eu = non_ortho_corr_flux(nx, ny, fx, fy, L,
                                    cx, cy, fx, fy,
                                    gu_x_P, gu_x_P, gu_y_P, gu_y_P) # use simplification that gradient at the face and cell center is the same
        cv, ev = non_ortho_corr_flux(nx, ny, fx, fy, L,
                                    cx, cy, fx, fy,
                                    gv_x_P, gv_x_P, gv_y_P, gv_y_P) # use simplification that gradient at the face and cell center is the same

        if bt == VELOCITY_INLET:
            return (
                    # implicit diffusion coefficient (multiplied by 'mu') to be multiplied by owner cell's velocity
                    mu * cu,                              
                    mu * cv,                           

                    # explicit diffusion source contributions from:
                    #   1) face velocity contribution to the gradient calculation --> mu * cu * bc_data.inlet_u (would have been negative on LHS but it now positive on RHS as a source)  
                    #   2) explicit non-orthogonal correction --> mu * ev
                    mu * (cu * bc_data.inlet_u + eu),   
                    mu * (cv * bc_data.inlet_v + ev)    
                   )
        
        elif bt == SLIP_WALL:

            # Note:
            # - wall normal velocity --> u_f = u_c - u_n*n_x; v_f = v_c - u_n*n_y
            # - tangential velocity at wall --> u_f = u_c - (u_n*n_x); v_f = v_c - (u_n*n_y)
            # - the diffusive flux 
            #   - for u-momentum --> ∂u/∂n = (u_f - u_c) / d_Pf = -(u_n*n_x) / d_Pf
            #   - for v-momentum --> ∂v/∂n = (v_f - v_c) / d_Pf = -(u_n*n_y) / d_Pf
            # - substitute the normal velocity definition
            #   - for u-momentum --> ∂u/∂n = -(u_c*n_x + v_c*n_y)*n_x / d_Pf = -(u_c*n_x² + v_c*n_x*n_y) / d_Pf
            #   - for v-momentum --> ∂v/∂n = -(u_c*n_x + v_c*n_y)*n_y / d_Pf = -(u_c*n_xn_y + v_c*n_y²) / d_Pf
            #
            # - notice that there is an implicit contribution but also two explicit source contributions
            # - those explicit source contributions being:
            #   1) the part of the diffusive flux that has 'v_c' (for u-momentum) and 'u_c' (for v-momentum) since those are not implicit for their respective equations
            #   2) the explicit contribution from the non-orthogonal correction

            return (
                    # implicit orthogonal coefficient for the diffusive flux 
                    mu * cu * nx * nx,  # for u-momentum
                    mu * cv * ny * ny,  # for v-momentum

                    # explicit source for the diffusive flux
                    -mu * cu * nx * ny * v_c + mu * eu,     # for u-momentum
                    -mu * cv * nx * ny * u_c + mu * ev      # for v-momentum
                    )

        elif bt == NO_SLIP_WALL:
            return (mu * cu,    # implicit orthogonal component for diffusive flux of u-component of momentum
                    mu * cv,    # implicit orthogonal component for diffusive flux of v-component of momentum
                    mu * eu,    # explicit non-orthogonal source for diffusive flux of u-component of momentum (would have been negative on th)
                    mu * ev)    # explicit non-orthogonal source for diffusive flux of v-component of momentum
            
            # Note:
            # - for the no slip wall, the gradient is taken as difference between cell center velocity and zero at the wall
            # - hence no contribution to the gradient from the wall 

    else: raise NotImplementedError(f"Specified boundary condition {bt} not implemented.")


@njit(parallel=False, cache=True, fastmath=True)
def build_momentum_matrix(
        it, 
        mesh, 
        csr, 
        soln, 
        mu, 
        bc_data, 
        A_u_inv_prev, 
        A_v_inv_prev
    ):
    """
    Build momentum matrix 'M':
        MU = -∇p

    * u-momentum -> Mᵤu = -∇pₓ
    * v-momentum -> Mᵥv = -∇pᵧ
    * note that bᵤ=-∇pₓ and bᵥ=-∇pᵧ
    """

    n   = mesh.n_cells          # number of cells
    nnz = csr.indices.shape[0]  # number of non-zeros; entries that will be needed
    
    # Note: 
    # - 'nnz' is the sum of total number of non-zero columns for each row (this correspond to the total sum of how many diagonal and off-diagonals cells exist for each row)

    # ---------- gradients ---------- #
    gpx, gpy = compute_grad_ggnbg(mesh, soln.u, soln.v, soln.p, bc_data, FIELD_P) # returns gradient at cell centers ∇pₓ and ∇pᵧ (n_cells,)
    gux, guy = compute_grad_ggnbg(mesh, soln.u, soln.v, soln.p, bc_data, FIELD_U) # returns gradient at cell centers ∇uₓ and ∇uᵧ (n_cells,)
    gvx, gvy = compute_grad_ggnbg(mesh, soln.u, soln.v, soln.p, bc_data, FIELD_V) # returns gradient at cell centers ∇vₓ and ∇vᵧ (n_cells,)

    b_u = np.empty(n) # initialize source term for x-momentum --> bᵤ=-∇pₓ
    b_v = np.empty(n) # initialize source term for y-momentum --> bᵥ=-∇pᵧ

    # Loop: through each cell gradient and multiply by cell areas (make sure to book keep this)
    for c in range(n):
        b_u[c] = -gpx[c] * mesh.cell_areas[c] # we are creating bᵤ=-∇pₓ·Aₚ 
        b_v[c] = -gpy[c] * mesh.cell_areas[c] # we are creating bᵥ=-∇pᵧ·Aₚ 

    # IMPORTANT: to book keep that the source term is multiplied by the area


    # ---------- internal faces ---------- #
    n_int = mesh.n_internal     # number of internal faces
    int_mdot = np.empty(n_int)  # mass flux of internal faces
    int_L = np.empty(n_int)     # length of internal faces
    int_cu = np.empty(n_int)
    int_eu = np.empty(n_int)
    int_cv = np.empty(n_int)
    int_ev = np.empty(n_int)

    # Loop through each internal face
    for i in range(n_int):

        # Note: we denoted 'internal_face_cells' to be sorted by cell index and moving forward we have used the first cell as "cell P" i.e. the "owner cell"
        cP = mesh.internal_face_cells[i, 0]      # owner cell - first internal cell touching that has that face (sorted by cell index) 
        cN = mesh.internal_face_cells[i, 1]      # neighbor cell - second internal cell touching that has that face (sorted by cell index)

        nx = mesh.internal_face_normals[i, 0]    # x-component of normal of the internal face (based on pointing away from cell P centroid)
        ny = mesh.internal_face_normals[i, 1]    # y-component of normal of the internal face (based on pointing away from cell P centroid)

        L  = mesh.internal_face_lengths[i]       # length of the edge

        fx = mesh.internal_face_centroids[i, 0]  # x-component of the face centroid
        fy = mesh.internal_face_centroids[i, 1]  # y-component of the face centroid
        
        cPx = mesh.cell_centroids[cP, 0]         # x-coord of cell P centroid
        cPy = mesh.cell_centroids[cP, 1]         # y-coord of cell P centroid
        cNx = mesh.cell_centroids[cN, 0]         # x-coord of cell N centroid
        cNy = mesh.cell_centroids[cN, 1]         # y-coord of cell N centroid

        dPf = ((fx - cPx) ** 2 + (fy - cPy) ** 2) ** 0.5    # distance from face centroid to cell P centroid (same operation as 'np.linalg.norm')
        dNf = ((fx - cNx) ** 2 + (fy - cNy) ** 2) ** 0.5    # distance from face centroid to cell N centroid (same operation as 'np.linalg.norm')

        # perform linear interpolation for face velocities for first iteration
        if it == 0:
            u_f = linear_interp(soln.u[cP], soln.u[cN], dPf, dNf)
            v_f = linear_interp(soln.v[cP], soln.v[cN], dPf, dNf)

        # perform Rhie & Chow interpolation for face velocities for iterations after the first
        else:
            Au_inv_f = linear_interp(A_u_inv_prev[cP], A_u_inv_prev[cN], dPf, dNf) # linearly interpolate for face value of the inverse diagonal of Mᵤ (Aᵤ⁻¹)
            Av_inv_f = linear_interp(A_v_inv_prev[cP], A_v_inv_prev[cN], dPf, dNf) # linearly interpolate for face value of the inverse diagonal of Mᵥ (Aᵥ⁻¹)

            u_f, v_f = rhie_and_chow_interp(
                cPx, cPy,                   # x- and y- coords of cell P centroid
                cNx, cNy,                   # x- and y- coords of cell N centroid
                nx, ny,                     # x- and y- component of face normals of cell P (pointing away from cell P centroid)
                dPf, dNf,                   # distances from face centroid to cell P/N centroids
                soln.u[cP], soln.u[cN],     # 'u' for cell P/N
                soln.v[cP], soln.v[cN],     # 'v' for cell P/N
                soln.p[cP], soln.p[cN],     # 'p' for cell P/N
                gpx[cP], gpx[cN],           # pressure gradient in x-direction for cell P/N
                gpy[cP], gpy[cN],           # pressure gradient in y-direction for cell P/N
                Au_inv_f, Av_inv_f,         # interpolated face values for inverse diagonal of momentum matrix 
            )

        int_mdot[i] = u_f * nx + v_f * ny   # mass flux through the face in the normal direction pointing away from cell centroid P
        int_L[i]    = L                     # length of the internal face

        # non_ortho_corr_flux returns
        # - cu: implicit orthogonal coefficient for diffusive flux of u-momentum (multiplied by face length)
        # - eu: explicit non-orthogonal coefficient for diffusive flux of u-momentum (face length mutliplied by face flux)
        # - cv: implicit orthogonal coefficient for diffusive flux of v-momentum (multiplied by face length)
        # - ev: explicit non-orthogonal coefficient for diffusive flux of v-momentum (face length mutliplied by face flux)
        cu, eu = non_ortho_corr_flux(nx, ny, 
                                     fx, fy, 
                                     L,
                                     cPx, cPy, 
                                     cNx, cNy,
                                     gux[cP], gux[cN], 
                                     guy[cP], guy[cN]
                                    )
        cv, ev = non_ortho_corr_flux(nx, ny, 
                                     fx, fy, 
                                     L,
                                     cPx, cPy, 
                                     cNx, cNy,
                                     gvx[cP], gvx[cN],
                                     gvy[cP], gvy[cN]
                                    )

        # store the implicit non-orthogonal and explicit orthogonal terms for the current internal face
        int_cu[i] = cu
        int_eu[i] = eu
        int_cv[i] = cv
        int_ev[i] = ev

    # ---------- boundary faces ---------- #
    n_bnd = mesh.n_boundary # number of boundary faces

    bMc_u = np.empty(n_bnd);  bMc_v = np.empty(n_bnd)   # convective flux contributions from boundary face for M_u and M_v (implicit coeff)
    bbc_u = np.empty(n_bnd);  bbc_v = np.empty(n_bnd)   # convective flux contributions from boundary face for b_u and b_v (explicit source)
    
    bMd_u = np.empty(n_bnd);  bMd_v = np.empty(n_bnd)   # diffusive flux contribution from boundary face for M_u and M_v (implicit coeff)
    bbd_u = np.empty(n_bnd);  bbd_v = np.empty(n_bnd)   # diffusive flux contribution from boundary face for b_u and b_v (explicit source)

    # Loop through each boundary face and get the convective and diffusive flux contribution from the boundary face
    for i in range(n_bnd):

        c  = mesh.boundary_face_cells[i]        # cell associated with the boundary face
        bt = mesh.boundary_face_types[i]        # boundary type of the boundary face 
        nx = mesh.boundary_face_normals[i, 0]   # x-component of boundary face normal (normal points outwards from cell P)
        ny = mesh.boundary_face_normals[i, 1]   # y-component of boundary face normal (normal points outwards from cell P)
        L  = mesh.boundary_face_lengths[i]      # boundary face length
        fx = mesh.boundary_face_centroids[i, 0] # boundary face x-coord for centroid
        fy = mesh.boundary_face_centroids[i, 1] # boundary face y-coord for centroid
        cx = mesh.cell_centroids[c, 0]          # x-coord for cell centroid associated with boundary face's cell
        cy = mesh.cell_centroids[c, 1]          # y-coord for cell centroid associated with boundary face's cell
        u_c = soln.u[c]                         # u-velocity of the cell associate with the boundary face
        v_c = soln.v[c]                         # v-velocity of the cell associate with the boundary face

        # returns convective flux contributions to the implicit coeff matrix (M_u, M_v) and the explicit source term array (b_u, b_v) from the boundary face
        bMc_u[i], bMc_v[i], bbc_u[i], bbc_v[i] = _bc_convective(
            bt, u_c, v_c, nx, ny, L, bc_data,
        )

        # returns diffusive flux contributions to the implicit coeff matrix (M_u, M_v) and the explicit source term array (b_u, b_v) from the boundary face
        bMd_u[i], bMd_v[i], bbd_u[i], bbd_v[i] = _bc_diffusive(
            bt, mu, u_c, v_c, nx, ny, fx, fy, L, cx, cy,
            gux[c], guy[c], gvx[c], gvy[c], bc_data,
        )

    # ---------- cell contribution ---------- #

    # Description: in this chunk we are going to actually be summing up the face contributions for a cell to actually build hte momentum matrix

    # Recall: the steady incompressible N-S equations for ρ=1
    #
    #   (u·∇) u - ∇·(μ∇u) = −∇p

    data_u = np.zeros(nnz) # data for the CSR for the u-momenutm matrix
    data_v = np.zeros(nnz) # data for the CSR for the v-momentum matrix

    # Loop through each of the cells and the faces in each of the cell (assemble one cell at a time)
    # - c = number of cells in the mesh (n = mesh.n_cells)
    # - k = a position in the CSR data aray (not a face index) and it goes through the indices in the 1D compressed array that corresponds to the current cell 'c'

    # Recall: for example
    # cell_int_face_indptr = [0, 2, 5, 7]
    # cell_int_face_indices = [0, 1, 0, 2, 3, 2, 3]
    # cell_int_face_sign = [1, 1, -1, 1, 1, -1, -1]
    #
    # this means:
    # - cell: 0;    internal faces: 0,1;    signs: +1,+1
    # - cell: 1;    internal faces: 0,2,3;  signs: -1,+1,+1
    # - cell: 2;    internal faces: 2,3;    signs: -1,-1
    #
    # - notice that, for instance, face 0 appears twice: once with sign +1 and once with sign -1.
    # - the mesh stores each internal face once, but both cells need to account for its contribution to their respective finite-volume eqns.

    for c in range(n):

        diag = csr.diag_idx[c] # location in the flat array of the index relating the the diagonal coefficient of cell 'c' (i.e. M_PP so if c=3 this corresponds to M_33 location in the flat array)

        # Loops through the positions in the flattened CSR array for internal faces associated w/ cell 'c'
        for k in range(mesh.cell_int_face_indptr[c], mesh.cell_int_face_indptr[c + 1]): # 'cell_int_face_indptr' is a pointer that gives us position in the flattened CSR storage array
            
            fi   = mesh.cell_int_face_indices[k] # gives the internal face index corresponding to the 'k' position
            sign = mesh.cell_int_face_sign[k]    # tells us if the cell is the owner (P) or neighbor (N) of the face (Recall: sign is -1 if it is the neighbor because then the normal must be flipped as only one normal is recorded per face)
            L    = int_L[fi]                     # length of the face
            md   = sign * int_mdot[fi]           # signed mass flux (mass flux is calculated from P->N so if this is an face associated with a 'N' cell then we must flip the mass flux since the normal changes)

            # Recall:
            # - PN_idx = position of M[P,N] in the CSR
            # - NP_idx = position of M[N,P] in the CSR
            # - off = the off-diagonal index that is the neighbor of the current cell 'c' (if it is a 'P' cell for that face, the off correspond to 'N')
             
            if sign > 0: # i.e. if the current cell is the 'owner' of that face (owner = the normal points outward from the cell centroid)
                off = csr.PN_idx[fi]
            else: # i.e. if the current cell is the 'neighbor' of that face (neighbor = the normal points towards the cell centroid)
                off = csr.NP_idx[fi]

            # for first-order upwinding
            # - if the signed mass flows is out of cell 'c' (md > 0.0), the face value for the flux should come from 'c'
            # - if the signed mass flows is into cell 'c' (md < 0.0), the face value for the flux should come from the neighbor
            mP = (md if md > 0.0 else 0.0) * L
            mN = (md if md < 0.0 else 0.0) * L

            # add the mass flux coeff (mass flux * face length) to the proper term which is either the diagonal or off-diagonal (depending on what is upwind)
            data_u[diag] += mP # non-zero if mass is flowing out of cell 'c' into its respective adjacent cell (so we need to use u_c)
            data_u[off]  += mN # non-zero if mass is flowing into cell 'c' from its respective adjacent cell (so we need to use u_adjacent)
            data_v[diag] += mP # non-zero if mass is flowing out of cell 'c' into its respective adjacent cell (so we need to use v_c)
            data_v[off]  += mN # non-zero if mass is flowing into cell 'c' from its respective adjacent cell (so we need to use v_adjacent)

            # Note: mass flux is what is going to transport the upwind value so either the 'diag' or 'off' is non-zero and the non-zero determines if the current cell's velocity (diag) or adjacent cell's velocity (off) is being transported by the mass flux

            # add the diffusive flux contribution to the diagonal and off-diagonal (Recall: - ∇·(μ∇u) ; importantly there is a negative sign)
            # - int_cu[fi] = orthogonal coefficient associated with the current face
            
            # these two lines below build the gradient - ∇·(μ∇u) where we do, in words, {-mu * coeff_ortho * (u_current - u_neighbor)} ; notice the negative in front of the diffusion
            data_u[diag] += -(-mu * int_cu[fi])
            data_u[off]  +=  (-mu * int_cu[fi])

            # need to account for sign below since the explicit correction defines the gradient always in the direction of P->N so if the normal is flipped (as 'sign' would denote) the correction must also flip
            b_u[c]       +=  sign * mu * int_eu[fi] # source that which comes from the non-orthogonal correction

            data_v[diag] += -(-mu * int_cv[fi])
            data_v[off]  +=  (-mu * int_cv[fi])

            b_v[c]       +=  sign * mu * int_ev[fi] # source that which comes from the non-orthogonal correction

        # Loops through the positions in the flattened CSR array for boundary faces associated w/ cell 'c'
        for k in range(mesh.cell_bnd_face_indptr[c], mesh.cell_bnd_face_indptr[c + 1]):
            
            fi = mesh.cell_bnd_face_indices[k] # gives the boundary face index corresponding to the 'k' position
            
            data_u[diag] += bMc_u[fi] + bMd_u[fi] # implicit coefficients for the convective and diffusive contributions of the boundary face for the u-momentum
            data_v[diag] += bMc_v[fi] + bMd_v[fi] # implicit coefficients for the convective and diffusive contributions of the boundary face for the v-momentum
            
            b_u[c]       += bbc_u[fi] + bbd_u[fi] # explicit source terms associated with the convective and diffusive contributions of the boundary face for the u-momentum
            b_v[c]       += bbc_v[fi] + bbd_v[fi] # explicit source terms associated with the convective and diffusive contributions of the boundary face for the v-momentum


    # ---------- area scaling ---------- #
    # this is done in order to get our equations scaled correctly as we intend...
    # if we want the form of:
    #       M U = b
    #   where b = -∇p
    # then we must divide both sides by area to get the RHS to 'b = -∇p'
    #
    # is it necessary? no, not really... but good for consistency / book keeping

    for c in range(n):
        
        inv_a = 1.0 / mesh.cell_areas[c]
        
        for k in range(csr.indptr[c], csr.indptr[c + 1]):
            data_u[k] *= inv_a
            data_v[k] *= inv_a

        b_u[c] *= inv_a
        b_v[c] *= inv_a

    # # quick sanity check to make sure that the diagonals are positive
    # # - from diffusive flux the diagonal contribution should be positive because the coefficient (made up of area, distance, and mu are all positive)
    # # - from convective flux the diagonal contribution should be positive because we use upwinding (the contribution is always positive for diag and only negative for off-diag)
    # # - for convective flux it is because we only use the diagonal cell's velocity is the mass is flowing out of the cell i.e. the mass flux (which is the coefficient) is positive
    # diag_u = data_u[csr.diag_idx]
    # diag_v = data_v[csr.diag_idx]
    # print("Min diagonal u:", np.min(diag_u))
    # print("Min diagonal v:", np.min(diag_v))

    return data_u, data_v, b_u, b_v
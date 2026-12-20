import numpy as np
from numba import njit

from ..boundaries import (
    VELOCITY_INLET, PRESSURE_OUTLET, SLIP_WALL, NO_SLIP_WALL,
)

FIELD_U       = 0
FIELD_V       = 1
FIELD_P       = 2
FIELD_P_PRIME = 3


@njit(cache=True, fastmath=True, inline="always")
def _bc_velocity_component(bt, u_c, v_c, nx, ny, bc_data, comp):

    if bt == VELOCITY_INLET:
        if comp == 0:
            return bc_data.inlet_u # specified u-velocity @ inlet
        elif comp == 1:
            return bc_data.inlet_v # specified v-velocity @ inlet
        else:
            raise ValueError("Specified component must be '0' or '1'. Flow is 2D.")
    elif bt == PRESSURE_OUTLET:
        if comp == 0:
            return u_c # zero-gradient velocity
        elif comp == 1:
            return v_c # zero-gradient velocity
        else:
            raise ValueError("Specified component must be '0' or '1'. Flow is 2D.")      
    elif bt == SLIP_WALL:
        un = (u_c*nx) + (v_c*ny) # scalar telling you how much of the velocity component is in the normal direction (dot product of velocity and wall normal)

        if comp == 0:
            return (u_c - un*nx) # u-velocity of cell with wall-normal component removed (tangential component)
        elif comp == 1:
            return (v_c - un*ny) # v-velocity of cell with wall-normal component removed (tangential component)
        else:
            raise ValueError("Specified component must be '0' or '1'. Flow is 2D.")
    elif bt == NO_SLIP_WALL:
        return 0.0 # no u- or v- face velocity for a slip wall
    else:
        raise NotImplementedError(f"Specified boundary condition {bt} is not implemented.")


@njit(cache=True, fastmath=True, inline="always")
def _bc_face_pressure(bt, p_c, bc_data):

    if bt == PRESSURE_OUTLET:
        return bc_data.outlet_p # specified outlet pressure value
    elif bt in (VELOCITY_INLET, SLIP_WALL, NO_SLIP_WALL):
        return p_c # zero-gradient pressure
    else:
        raise NotImplementedError(f"Specified boundary condition {bt} is not implemented.")

@njit(cache=True, fastmath=True, inline="always")
def _bc_face_pressure_correction(bt, p_c):

    if bt == PRESSURE_OUTLET:
        return 0.0 # no additional correction needed on top of imposed zero-gradient pressure
    elif bt in (VELOCITY_INLET, SLIP_WALL, NO_SLIP_WALL):
        return p_c # zero-gradient pressure
    else:
        raise NotImplementedError(f"Specified boundary condition {bt} is not implemented.")
    

@njit(parallel=False, cache=True, fastmath=True)
def compute_grad_ggnbg(mesh, u, v, p, bc_data, field_id):
    """
    Compute cell-centered gradient using Green-Gauss node-based gradient.
    """
    
    n = mesh.n_cells                        # number of cells in the mesh               
    n_nodes = mesh.node_coords.shape[0]     # number of nodes is the mesh

    # determine which quantity we are computing the gradient of
    if field_id == FIELD_U: phi = u
    elif field_id == FIELD_V: phi = v
    elif field_id in (FIELD_P, FIELD_P_PRIME): phi = p
    else: raise ValueError("Gradient for this field not specified")

    # ---------- nodal averages ---------- #
    # Description: compute the value at the nodes by taking the distance-weighted average of the surrounding cells
    
    nodal_phi = np.empty(n_nodes) # 1D numpy array of length 'n_nodes' to store the node's distance-weighted average values

    # Loop through each node and then its surrouding cells calculate distance-weighted average
    # - node = current node
    # - k = cells that have the current node as one of its vertices
    for node in range(n_nodes):
        s = 0.0
        w = 0.0

        for k in range(mesh.node_cell_indptr[node], mesh.node_cell_indptr[node + 1]):
            ci = mesh.node_cell_indices[k]
            
            dx = mesh.node_coords[node, 0] - mesh.cell_centroids[ci, 0] # x-distance from current node to cell centroid
            dy = mesh.node_coords[node, 1] - mesh.cell_centroids[ci, 1] # y-distance from current node to cell centroid
            d  = (dx * dx + dy * dy) ** 0.5                             # total distance from current node to cell centroid
            
            wt = 1.0 / d        # distance weight (w = 1/{distance from current node to cell centroid})
            s += phi[ci] * wt   # cumsum the distance weighted value of the cell    
            w += wt             # cumsum the weights

        # get the distance-weighted average value at the node for the current field:
        # - consider we have 'field_ID=FIELD_P' i.e. pressure
        # - nodal_phi[node] = (p_1*w_1 + p_2*w_2 + ...) / (w_1 + w_2 + ...)
        # - where 'p_1' is pressure at neighbor cell 1 and 'w_1' is the {1/distance}
        nodal_phi[node] = s / w


    # ---------- internal-face contributions ---------- #
    # Description: 
    # - sum the values at the face*normal to get the contributions to the gradient from the internal faces
    # - get the face center values by using average of the nodes making up an edge

    ifc_x = np.empty(mesh.n_internal) # internal face contributions to the x-gradient
    ifc_y = np.empty(mesh.n_internal) # internal face contributions to the y-gradient

    # Loop through all the internal faces
    for i in range(mesh.n_internal):

        n1 = mesh.internal_face_nodes[i, 0] # first node at one end of the edge
        n2 = mesh.internal_face_nodes[i, 1] # second node at the other end of the edge
        
        phi_f = 0.5 * (nodal_phi[n1] + nodal_phi[n2]) # average the distance-weighted nodal average values

        s = phi_f * mesh.internal_face_lengths[i] # just convenient to multiply face center value ('phi_f') by the length of the face
        
        ifc_x[i] = s * mesh.internal_face_normals[i, 0] # contribution of the current internal face to the x-gradient
        ifc_y[i] = s * mesh.internal_face_normals[i, 1] # contribution of the current internal face to the y-gradient

    # ---------- boundary-face contributions ---------- #
    # Description: 
    # - sum the values at the face*normal to get the contributions to the gradient from the boundary faces
    # - get the face center values by using average of the nodes making up an edge

    bfc_x = np.empty(mesh.n_boundary) # boundary face contributions to the x-gradient
    bfc_y = np.empty(mesh.n_boundary) # boundary face contributions to the y-gradient

    # Loop through all the boundary faces
    for i in range(mesh.n_boundary):

        c  = mesh.boundary_face_cells[i]        # cell index of cell touching the boundary face
        bt = mesh.boundary_face_types[i]        # boundary type for the face
        nx = mesh.boundary_face_normals[i, 0]   # x-normal for the boundary face
        ny = mesh.boundary_face_normals[i, 1]   # y-normal for the boundary face
        L  = mesh.boundary_face_lengths[i]      # face length of the boundary face

        # get the face value at the boundary depending on the field and boundary condition type
        if field_id   == FIELD_U:       phi_f = _bc_velocity_component(bt, u[c], v[c], nx, ny, bc_data, 0)
        elif field_id == FIELD_V:       phi_f = _bc_velocity_component(bt, u[c], v[c], nx, ny, bc_data, 1)
        elif field_id == FIELD_P:       phi_f = _bc_face_pressure(bt, p[c], bc_data)
        elif field_id == FIELD_P_PRIME: phi_f = _bc_face_pressure_correction(bt, p[c])

        s = phi_f * L # just convenient to multiply face center value ('phi_f') by the length of the face

        bfc_x[i] = s * nx # contribution of the current boundary face to the x-gradient
        bfc_y[i] = s * ny # contribution of the current boundary face to the y-gradient

    # Note:
    # - for the internal face and boundary face loops, each face only shows up once
    # - i.e. there is no overwriting... each face has only one contribution which is either a 'bfc_x/y' or 'ifc_x/y'


    # ---------- accumulate per cell ---------- #
    # Description:
    # - this is where we actually sum up the contributions from the faces to get the x- and y- gradient for the cell

    grad_x = np.empty(n) # x-gradient of the cell (Recall: 'n' is the number of cells)
    grad_y = np.empty(n) # y-gradient of the cell

    # Loop for each of the cells, loop through each internal face and each boundary face and sum up the contributions
    # - c = current cell gradient is being built up for
    # - k = the index of the position in the 1D array holding the face indices for a cell (where the current 'k' range would tell us the bounds for the cell and the actual data is the face index)
    for c in range(n):

        gx = 0.0 # will hold the cell's x-gradient
        gy = 0.0 # will hold the cell's y-gradient
        
        for k in range(mesh.cell_int_face_indptr[c], mesh.cell_int_face_indptr[c + 1]): # the 'range' sections off the 1D array of face indices to the part corresponding to the current cell

            fi   = mesh.cell_int_face_indices[k] # returns one of the face indices of the internal cell (we loop through all the faces by going through range of 'k')
            
            sign = mesh.cell_int_face_sign[k] # return one of the face signs of the internal cell (we loop through all the faces by going through the range of 'k')

            # Note: the 'sign' is supposed to account for the orientation (direction) of the face normal relative to the cell currently being processed

            gx += sign * ifc_x[fi] # add the contribution from the internal cell's face (i.e. 'ifc_x[fi]') to the gradient while accounting for the 'sign'
            gy += sign * ifc_y[fi] # add the contribution from the internal cell's face (i.e. 'ifc_y[fi]') to the gradient while accounting for the 'sign'

        for k in range(mesh.cell_bnd_face_indptr[c], mesh.cell_bnd_face_indptr[c + 1]):

            fi = mesh.cell_bnd_face_indices[k] # returns one of the face indices of the boundary cell (we loop through all the faces by going through range of 'k')

            # Note: the 'sig' is not needed (or stored) here because there is no discrepancy as to P -> N or N -> P it always just points out of the face away from the one cell centroid that we have 

            gx += bfc_x[fi] # add the contribution from the boundary cell's face (i.e. 'ifc_x[fi]') to the gradient while accounting for the 'sign'
            gy += bfc_y[fi] # add the contribution from the boundary cell's face (i.e. 'ifc_y[fi]') to the gradient while accounting for the 'sign'

        # IMPORTANT:
        # - multiply the gradient of the current cell by the inverse of the area
        # - this means that our returned result is [∇φₓ and ∇φᵧ] NOT [∇φₓAₚ and ∇φᵧAₚ] i.e. we do NOT return gradient times area; we return JUST the gradient
        inv_a = 1.0 / mesh.cell_areas[c]
        grad_x[c] = gx * inv_a
        grad_y[c] = gy * inv_a


    return grad_x, grad_y # return the gradients ∇φₓ and ∇φᵧ which are indexed corresponding to the cell indexing


@njit(parallel=False, cache=True, fastmath=True)
def compute_grad_wlsq(mesh, u, v, p, bc_data, field_id):
    """
    Weighted least-squares gradient:

        gradient_c = G_c^-1 · D_c^T W^T W (delta phi)_c

    where 'c' denotes current cell

    Precomputed geometry from mesh:
        mesh.wlsq_G_inv     = G_c^-1       per cell
        mesh.wlsq_wtw_d_int = W^T W d_f    per internal face
        mesh.wlsq_wtw_d_bnd = W^T W d_v    per boundary face

    only thing that needs to be computed is the delta phi (where phi is whatever field of interest for the gradient).
    """

    n = mesh.n_cells # number of cells

    if   field_id == FIELD_U:                  phi = u
    elif field_id == FIELD_V:                  phi = v
    elif field_id in (FIELD_P, FIELD_P_PRIME): phi = p
    else: raise ValueError(f"Gradient for this field with field ID: {field_id} not specified.")

    # rhs_c = D_c^T W^T W (delta phi)_c --> accumulated per cell
    rhs_x = np.zeros(n) # for gradient in x-direction
    rhs_y = np.zeros(n) # for gradient in y-direction

    # ---------- internal faces ---------- #

    # Loop through each internal face
    for i in range(mesh.n_internal):

        P = mesh.internal_face_cells[i, 0] # owner cell P associated with the internal face
        N = mesh.internal_face_cells[i, 1] # neighbor cell N associated with the internal face
        
        dphi = phi[N] - phi[P] # delta across the current internal face

        cx = mesh.wlsq_wtw_d_int[i, 0] * dphi   # D_c^T W^T W (delta phi_x)_c --> for change in the x-direction
        cy = mesh.wlsq_wtw_d_int[i, 1] * dphi   # D_c^T W^T W (delta phi_y)_c --> for change in the y-direction

        rhs_x[P] += cx  # contribution for the x-gradient for cell P from the internal face    
        rhs_y[P] += cy  # contribution for the y-gradient for cell P from the internal face

        rhs_x[N] += cx  # contribution for the x-gradient for cell N from the boundary face  
        rhs_y[N] += cy  # contribution for the y-gradient for cell N from the boundary face

    # ---------- boundary faces ---------- #

    # Loop through each face in the boundary
    for i in range(mesh.n_boundary):
        c  = mesh.boundary_face_cells[i]        # cell associated with the boundary face
        bt = mesh.boundary_face_types[i]        # boundary type associate with the face
        nx = mesh.boundary_face_normals[i, 0]   # x-component of face normal
        ny = mesh.boundary_face_normals[i, 1]   # y-component of face normal

        if   field_id == FIELD_U:       phi_f = _bc_velocity_component(bt, u[c], v[c], nx, ny, bc_data, 0)  # u-velocity at face 
        elif field_id == FIELD_V:       phi_f = _bc_velocity_component(bt, u[c], v[c], nx, ny, bc_data, 1)  # v-velocity at face
        elif field_id == FIELD_P:       phi_f = _bc_face_pressure(bt, p[c], bc_data)                        # pressure at boundary face
        elif field_id == FIELD_P_PRIME: phi_f = _bc_face_pressure_correction(bt, p[c])                      # pressure correction at boundary face

        dphi = phi_f - phi[c] # delta between cell center and face value

        rhs_x[c] += mesh.wlsq_wtw_d_bnd[i, 0] * dphi # x-component for cell P from the boundary face
        rhs_y[c] += mesh.wlsq_wtw_d_bnd[i, 1] * dphi # y-component for cell P from the boundary face 

    # ---------- g_c = G_c^-1 @ rhs_c ---------- #

    grad_x = np.empty(n) # 1D array for the x-gradient at cell center (size: number of cells) 
    grad_y = np.empty(n) # 1D array for the y-gradient at cell center (size: number of cells)

    # Loop through each cell in the mesh and put together the gradient by multiplying G^-1 with 'rhs' for each cell
    for c in range(n):

        # extract the components of the inverse of the G matrix for the current cell
        invG00 = mesh.wlsq_G_inv[c, 0]
        invG01 = mesh.wlsq_G_inv[c, 1]     # symmetric: inv10 == inv01
        invG11 = mesh.wlsq_G_inv[c, 2]

        grad_x[c] = invG00 * rhs_x[c] + invG01 * rhs_y[c] # = Gxx*rhs_x + Gxy*rhs_y
        grad_y[c] = invG01 * rhs_x[c] + invG11 * rhs_y[c] # = Gyx*rhs_x + Gyy*rhs_y

    return grad_x, grad_y # return the gradients in the x- and y-direction


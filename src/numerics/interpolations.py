from numba import njit


@njit(cache=True, fastmath=True)
def linear_interp(phi_P, phi_N, d_P_to_f, d_N_to_f):
    return (d_N_to_f * phi_P + d_P_to_f * phi_N) / (d_P_to_f + d_N_to_f)


@njit(cache=True, fastmath=True)
def rhie_and_chow_interp(
    cp_Px, cp_Py, 
    cp_Nx, cp_Ny,         
    n_x, n_y,
    d_P_to_f, d_N_to_f,
    u_P, u_N, 
    v_P, v_N,
    p_P, p_N,
    gp_x_P, gp_x_N,
    gp_y_P, gp_y_N,
    A_u_inv_f, A_v_inv_f,
):
    u_f_lin = linear_interp(u_P, u_N, d_P_to_f, d_N_to_f) # linearly interpolate for face u-velocity
    v_f_lin = linear_interp(v_P, v_N, d_P_to_f, d_N_to_f) # linearly interpolate for face v-velocity

    gpx_f = linear_interp(gp_x_P, gp_x_N, d_P_to_f, d_N_to_f) # linearly interpolate for face pressure gradient in x-direction
    gpy_f = linear_interp(gp_y_P, gp_y_N, d_P_to_f, d_N_to_f) # linearly interpolate for face pressure gradient in y-direction

    dPN_x = cp_Nx - cp_Px                           # x-distance between cell P/N centroids
    dPN_y = cp_Ny - cp_Py                           # y-distance between cell P/N centroids
    dPN_mag = (dPN_x*dPN_x + dPN_y*dPN_y) ** 0.5    # magnitude of distance between cell P/N centroids

    n_PN_x = dPN_x / dPN_mag    # x-component of normal vector pointing from P -> N 
    n_PN_y = dPN_y / dPN_mag    # y-component of normal vector pointing from P -> N

    grad_interp = (gpx_f * n_PN_x) + (gpy_f * n_PN_y)   # interpolated pressure gradient at the face (∇p from ∇pₓ and ∇pᵧ scaled by contribution determined by distance)
    grad_direct = (p_N - p_P) / dPN_mag                 # direct gradient between cell P and cell N

    corr = grad_direct - grad_interp                    # correction which is the difference between the direct and interpolated gradient

    u_f = u_f_lin - A_u_inv_f * corr * n_x  # u-velocity at the face using Rhie & Chow interpolation
    v_f = v_f_lin - A_v_inv_f * corr * n_y  # v-velocity at the face using Rhie & Chow interpolation

    return u_f, v_f # return the face velocities
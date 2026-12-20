from numba import njit
from .interpolations import linear_interp


@njit(cache=True, fastmath=True, inline="always")
def non_ortho_corr_flux(n_x, n_y, fx, fy, flen,
                        Px, Py, Nx, Ny,
                        gxP, gxN, gyP, gyN):
    """
    Split diffusive flux into:
      * implicit orthogonal coeff (return the coefficient)
      * explicit non-orthogonal contribution (return the explicit source contribution)
    """

    # Note:
    # - orthogonal component is the component that is aligned with the P->N vector
    # - non-orthgonal component is that which remains

    dPNx = Nx - Px # x-distance from cell P to N 
    dPNy = Ny - Py # y-distance from cell P to N
    dPN_mag = (dPNx * dPNx + dPNy * dPNy) ** 0.5 # magnitude of distance between P and N

    dPf = ((fx - Px) ** 2 + (fy - Py) ** 2) ** 0.5 # magnitude of distance from face center to P
    dNf = ((fx - Nx) ** 2 + (fy - Ny) ** 2) ** 0.5 # magnitude of distance from face center to N

    # Note:
    # - n_sq = nₓ² + nᵧ² which gives the magnitude of the normal components (should be equal to 1 if they are unit normals)
    # - n_dot_d = nₓdₚₙ,ₓ + nᵧdₚₙ,ᵧ dot product which tells you how much of center-to-center displacement is in the face-normal direction (essentially a measure of mesh orthogonality)
    n_sq    = n_x * n_x + n_y * n_y 
    n_dot_d = n_x * dPNx + n_y * dPNy 

    # Note: this is actually kind of important so let's break it down (refer to the documentation for what normal I chose)
    # - we chose an over-relaxed approach to determine the normals (performs better than others)
    # - we want to contruct n_ortho such that it is: (refer to the documentation for image)
    #   - parallel to 'd_PN'
    #   - has the same projection onto 'n' as the original 'n' 
    # - first condition is --> n_ortho = C (d_PN)
    # - second condition is --> n_ortho ⋅ n = n ⋅ n
    # - therefore --> C =  (n ⋅ n) / (d_PN ⋅ n)
    # - 'C' tells us how much to scale the P-to-N displacement vector so that its projection onto the face-normal direction equals the original face normal's magnitude
    
    # orthogonal component computed as described above with the over-relaxed approach (n_ortho does not have a magnitude of 1 typically)
    n_ortho_x = dPNx * (n_sq / n_dot_d) 
    n_ortho_y = dPNy * (n_sq / n_dot_d)

    # non-orthogonal component is that which remains
    n_non_x = n_x - n_ortho_x
    n_non_y = n_y - n_ortho_y

    # convert the displacement vector from P->N into a unit normal (divide components by the magnitude)
    d_hat_x = dPNx / dPN_mag
    d_hat_y = dPNy / dPN_mag

    # Note: how to get orthogonal coefficient ('coeff_ortho')
    # - project the orthogonal vector onto the P->N direction
    # - it should already be in that direction because we contructed the orthogonal vector to be parallel to P->N
    # - therefore the (n_ortho ⋅ d_PN) = |n_ortho||d_PN|cos(θ) = |n_ortho|(1)(1)
    coeff_ortho = flen * (1 / dPN_mag) * (n_ortho_x * d_hat_x + n_ortho_y * d_hat_y)

    # get gradients at face via linear interpolation for the explicit non-orthogonal part
    gx_f = linear_interp(gxP, gxN, dPf, dNf)
    gy_f = linear_interp(gyP, gyN, dPf, dNf)

    # dot product the gradient at the face with the non-orhtogonal direction to get explicit contribution also multiply by 'flen' (face length)
    explicit = flen * (gx_f * n_non_x + gy_f * n_non_y)

    # return the coefficient for the orthogonal component and the explicit source term 
    return coeff_ortho, explicit

    # IMPORTANT: note that this is not multiplied by area anywhere... it is just the face flux contribution which include the face length (b/c its basically flux at face center times face length acting like a surface integral of an edge)
from scipy.sparse import lil_matrix, diags
from src.numerics import compute_grad, linear_interp, rhie_and_chow_interp, non_ortho_corr_flux

import numpy as np
from . import constants

def construct_advection_diffusion_operator(iter, mesh, soln, mu, BCs, A_u_inv, A_v_inv):
    """
    Construct the advection-diffusion operator for the Spalart-Allmaras transport equation
    - corresponds to Eq. (14) and its Jacobian (M_bar) in the original paper
    - returns both the explicit operator (RHS) and implicit operator (LHS)
    """

    n_cells = mesh.n_cells # number of cells

    # extract current solution
    u = soln.u
    v = soln.v
    p = soln.p
    nu = mu # using constant density (ρ=1)
    nu_tilde = soln.nu_tilde

    # compute gradients
    grad_p_x, grad_p_y = compute_grad(mesh, soln, BCs, field="p")
    grad_nu_tilde_x, grad_nu_tilde_y = compute_grad(mesh, soln, BCs, field="nu_tilde")
    
    # initialize explicit and implicit advection and diffusion operator matrices
    M_1_nu_tilde = np.zeros(n_cells) # corresponds to Eq. (23) in original paper
    M_2_nu_tilde = np.zeros(n_cells) # corresponds to Eq. (27) in original paper
    M_3_nu_tilde = np.zeros(n_cells) # corresponds to Eq. (28) in original paper

    M_bar_1 = lil_matrix((n_cells, n_cells)) # corresponds to Eq. (25) in original paper
    M_bar_2 = lil_matrix((n_cells, n_cells)) # corresponds to Eq. (30) in original paper
    M_bar_3 = lil_matrix((n_cells, n_cells)) # corresponds to Eq. (31) in original paper

    # ================== INTERNAL FACES ================== #
    for internal_face in mesh.internal_faces:

        node_1, node_2, cell_P, cell_N = internal_face
        key = (node_1, node_2, cell_P, cell_N)

        n_x, n_y      = mesh.face_normals[key]
        face_length   = mesh.face_lengths[key]
        face_centroid = mesh.face_centroids[key]

        cell_centroid_P = mesh.cell_centroids[cell_P]
        cell_centroid_N = mesh.cell_centroids[cell_N]
        cell_area_P = mesh.cell_areas[cell_P]
        cell_area_N = mesh.cell_areas[cell_N]

        d_P_to_f = np.linalg.norm(face_centroid - cell_centroid_P)
        d_N_to_f = np.linalg.norm(face_centroid - cell_centroid_N)

        # non-orthogonal corrector terms
        coeff_ortho_nu_tilde, explicit_non_ortho_nu_tilde = non_ortho_corr_flux(
            n_x, n_y,
            face_centroid, face_length,
            cell_centroid_P, cell_centroid_N,
            grad_nu_tilde_x[cell_P], grad_nu_tilde_x[cell_N],
            grad_nu_tilde_y[cell_P], grad_nu_tilde_y[cell_N],
        )

        # ---------------- Advective Operator (first-order upwind) ---------------- #
        
        # linear inteprolation for first iteration
        if iter == 0:
            u_f = linear_interp(u[cell_P], u[cell_N], d_P_to_f, d_N_to_f)
            v_f = linear_interp(v[cell_P], v[cell_N], d_P_to_f, d_N_to_f)

        # Rhie and Chow interpolation for subsequent iterations
        else:
            # face-interpolated A⁻¹
            A_u_inv_face = linear_interp(A_u_inv[cell_P], A_u_inv[cell_N], d_P_to_f, d_N_to_f)
            A_v_inv_face = linear_interp(A_v_inv[cell_P], A_v_inv[cell_N], d_P_to_f, d_N_to_f)

            u_f, v_f = rhie_and_chow_interp(
                        mesh,
                        cell_P, cell_N,
                        n_x, n_y,
                        d_P_to_f, d_N_to_f,
                        u[cell_P], u[cell_N], 
                        v[cell_P], v[cell_N], 
                        p[cell_P], p[cell_N], 
                        grad_p_x[cell_P], grad_p_x[cell_N],
                        grad_p_y[cell_P], grad_p_y[cell_N],
                        A_u_inv_face, A_v_inv_face
                    )

        # compute mass flux at the face
        m_dot = u_f * n_x + v_f * n_y

        # explicit advection term (using first-order accurate upwinding)
        M_1_nu_tilde[cell_P] += -max( m_dot, 0.0) * face_length * nu_tilde[cell_P] / cell_area_P
        M_1_nu_tilde[cell_P] += -min( m_dot, 0.0) * face_length * nu_tilde[cell_N] / cell_area_P

        M_1_nu_tilde[cell_N] += -max(-m_dot, 0.0) * face_length * nu_tilde[cell_N] / cell_area_N
        M_1_nu_tilde[cell_N] += -min(-m_dot, 0.0) * face_length * nu_tilde[cell_P] / cell_area_N

        # implicit advection operator
        M_bar_1[cell_P, cell_P] += -max( m_dot, 0.0) * face_length / cell_area_P
        M_bar_1[cell_P, cell_N] += -min( m_dot, 0.0) * face_length / cell_area_P

        M_bar_1[cell_N, cell_N] += -max(-m_dot, 0.0) * face_length / cell_area_N
        M_bar_1[cell_N, cell_P] += -min(-m_dot, 0.0) * face_length / cell_area_N


        # ---------------- Conservative Diffusive Operator (divergence form) ---------------- #

        # face-interpolated (nu + nu_tilde) corresponding to Eq. (29) in original paper 
        combined_nu_f = linear_interp(
            nu + nu_tilde[cell_P],
            nu + nu_tilde[cell_N],
            d_P_to_f,
            d_N_to_f
        )

        # per-cell prefactor: [(1 + cb2) / sigma] / V_cell
        coeff_1_cell_P = ((1 + constants.cb2) / constants.sigma) / cell_area_P
        coeff_1_cell_N = ((1 + constants.cb2) / constants.sigma) / cell_area_N

        # pure gradient face flux (equal & opposite for P and N)
        flux_grad_f = (
            coeff_ortho_nu_tilde * (nu_tilde[cell_N] - nu_tilde[cell_P])
            + explicit_non_ortho_nu_tilde
        )

        # explicit conservative diffusion term
        M_2_nu_tilde[cell_P] += coeff_1_cell_P * combined_nu_f * flux_grad_f
        M_2_nu_tilde[cell_N] -= coeff_1_cell_N * combined_nu_f * flux_grad_f

        # implicit conservative diffusion operator
        M_bar_2[cell_P, cell_P] += -coeff_1_cell_P * combined_nu_f * coeff_ortho_nu_tilde
        M_bar_2[cell_P, cell_N] += +coeff_1_cell_P * combined_nu_f * coeff_ortho_nu_tilde
        M_bar_2[cell_N, cell_N] += -coeff_1_cell_N * combined_nu_f * coeff_ortho_nu_tilde
        M_bar_2[cell_N, cell_P] += +coeff_1_cell_N * combined_nu_f * coeff_ortho_nu_tilde

    
        # ---------------- Non-Conservative Diffusive Operator (weighted Laplacian) ---------------- #

        # per-cell prefactor:  [-cb2 / sigma] / V_cell
        coeff_2_cell_P = -(constants.cb2 / constants.sigma) / cell_area_P
        coeff_2_cell_N = -(constants.cb2 / constants.sigma) / cell_area_N

        # cell-centered (nu + nu_tilde)
        combined_nu_P = nu + nu_tilde[cell_P]
        combined_nu_N = nu + nu_tilde[cell_N]

        # explicit non-conservative diffusion term
        M_3_nu_tilde[cell_P] += coeff_2_cell_P * combined_nu_P * flux_grad_f
        M_3_nu_tilde[cell_N] -= coeff_2_cell_N * combined_nu_N * flux_grad_f

        # implicit non-conservative diffusion operator
        M_bar_3[cell_P, cell_P] += -coeff_2_cell_P * combined_nu_P * coeff_ortho_nu_tilde
        M_bar_3[cell_P, cell_N] += +coeff_2_cell_P * combined_nu_P * coeff_ortho_nu_tilde
        M_bar_3[cell_N, cell_N] += -coeff_2_cell_N * combined_nu_N * coeff_ortho_nu_tilde
        M_bar_3[cell_N, cell_P] += +coeff_2_cell_N * combined_nu_N * coeff_ortho_nu_tilde  


    # ================== BOUNDARY FACES ================== #
    for boundary_face in mesh.boundary_faces:

        node_1, node_2, cell, name = boundary_face
        key = (node_1, node_2, cell, name)

        n_x, n_y      = mesh.face_normals[key]
        face_length   = mesh.face_lengths[key]
        face_centroid = mesh.face_centroids[key]

        cell_area_P = mesh.cell_areas[cell]

        # advective operator contribution from boundary face
        M_1_P, M_bar_1_PP = BCs[name].sa_advective_flux(
            u[cell], 
            v[cell], 
            nu_tilde[cell],
            n_x, 
            n_y, 
            face_length, 
            cell_area_P,
        )

        M_1_nu_tilde[cell] += M_1_P
        M_bar_1[cell, cell] += M_bar_1_PP

        # conservative diffusive operator contribution from boundary face
        M_2_P, M_bar_2_PP = BCs[name].sa_diffusive_1_flux(
            nu, 
            nu_tilde[cell],
            n_x, 
            n_y, 
            face_centroid, 
            face_length,
            mesh.cell_centroids[cell], 
            cell_area_P,
            grad_nu_tilde_x[cell], 
            grad_nu_tilde_y[cell],
        )

        M_2_nu_tilde[cell] += M_2_P
        M_bar_2[cell, cell] += M_bar_2_PP

        # non-conservative diffusive operator contribution from boundary face
        M_3_P, M_bar_3_PP = BCs[name].sa_diffusive_2_flux(
            nu, 
            nu_tilde[cell],
            n_x, 
            n_y,
            face_centroid,
            face_length,
            mesh.cell_centroids[cell],
            cell_area_P,
            grad_nu_tilde_x[cell],
            grad_nu_tilde_y[cell],
        )

        M_3_nu_tilde[cell] += M_3_P
        M_bar_3[cell, cell] += M_bar_3_PP

    # sum up contributions to get Eq. (14) and its Jacobian from original paper
    M_full = M_1_nu_tilde + M_2_nu_tilde + M_3_nu_tilde
    M_bar = M_bar_1 + M_bar_2 + M_bar_3

    return M_full, M_bar
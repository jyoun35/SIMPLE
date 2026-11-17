from .boundaries import BoundaryCondition
from ..numerics import non_ortho_corr_flux
from ..solution.SA import constants

class VelocityInlet(BoundaryCondition):
    """Constant-velocity inlet boundary condition."""

    # ---------------- Initialize ---------------- #
    def __init__(self, u, v, nu_tilde):
        self.u = u
        self.v = v
        self.nu_tilde = nu_tilde

    # ---------------- Getters ---------------- #
    def get_face_velocity(self, u_cell, v_cell, n_x, n_y):
        return self.u, self.v # specified inlet velocity

    def get_face_pressure(self, p_cell, n_x, n_y):
        return p_cell  # zero-gradient pressure

    def get_face_nu_tilde(self, nu_tilde_cell):
        return self.nu_tilde
    
    def get_face_pressure_correction(self, p_prime_cell):
        return p_prime_cell  # zero-gradient pressure correction (to maintain consistency with zero-gradient pressure)

    # ---------------- Convective ---------------- #
    def convective_face_flux(self, u_cell, v_cell, n_x, n_y, face_length):
        u_f, v_f = self.u, self.v
        m_dot = u_f * n_x + v_f * n_y # mass flux at face

        # explicit convective contribution to source (based on prescribed velocity)
        b_u = -u_f * m_dot * face_length
        b_v = -v_f * m_dot * face_length

        return 0.0, 0.0, b_u, b_v

    # ---------------- Diffusive ---------------- #
    def diffusive_face_flux(self,
                            mu,
                            u_cell, v_cell,
                            n_x, n_y,
                            face_centroid, face_length,
                            cell_centroid_P,
                            grad_u_x_P, grad_u_y_P,
                            grad_v_x_P, grad_v_y_P):

        # implicit orthogonal coefficient + explicit non-orthgonal correction
        coeff_ortho_u, explicit_corr_u = non_ortho_corr_flux(
            n_x, n_y,
            face_centroid, face_length,
            cell_centroid_P, face_centroid,  # <- boundary "trick"
            grad_u_x_P, grad_u_x_P,          # <- pass cell center gradient twice
            grad_u_y_P, grad_u_y_P,
        )

        coeff_ortho_v, explicit_corr_v = non_ortho_corr_flux(
            n_x, n_y,
            face_centroid, face_length,
            cell_centroid_P, face_centroid,
            grad_v_x_P, grad_v_x_P,
            grad_v_y_P, grad_v_y_P,
        )

        # prescribed Dirichlet values
        u_f, v_f = self.u, self.v

        # u-momentum: implicit orthogonal component + explicit non-orthogonal correction
        M_u = mu * coeff_ortho_u
        b_u = mu * (coeff_ortho_u * u_f + explicit_corr_u)

        # v-momentum: implicit orthogonal component + explicit non-orthogonal correction
        M_v = mu * coeff_ortho_v
        b_v = mu * (coeff_ortho_v * v_f + explicit_corr_v)

        return M_u, M_v, b_u, b_v

    # ---------------- Pressure-Correction ---------------- #
    def pressure_correction_face_flux(self, A_u_inv, A_v_inv, n_x, n_y, d_P_to_f, face_length):
        
        # zero-gradient pressure -> no contribution
        return 0.0

    def intermediate_velocity_face_flux(self, U_star_u_P, U_star_v_P, n_x, n_y, face_length):

        # compute flux based on prescribed inlet velocity
        u_f, v_f = self.u, self.v
        m_dot_star = u_f * n_x + v_f * n_y
        flux = m_dot_star * face_length

        return flux


    # ---------------- SA: Advective Flux (first-order upwind) ---------------- #
    def sa_advective_flux(self, u_cell, v_cell, nu_tilde_P, n_x, n_y, face_length, cell_area_P):

        # prescribed face velocity from BC
        u_f, v_f = self.u, self.v
        m_dot = u_f * n_x + v_f * n_y 

        # specified boundary value of nu_tilde
        nu_tilde_f = self.get_face_nu_tilde(nu_tilde_cell=nu_tilde_P)

        if m_dot >= 0: # outflow
            M_1_P = -m_dot * face_length * nu_tilde_P / cell_area_P
            M_bar_1_PP = -m_dot * face_length / cell_area_P
        
        else: # inflow
            M_1_P = -m_dot * face_length * nu_tilde_f / cell_area_P
            M_bar_1_PP = 0

        return M_1_P, M_bar_1_PP


    # ---------------- SA: Conservative Diffusive Flux (divergence form) ---------------- #
    def sa_diffusive_1_flux(
            self,
            nu,
            nu_tilde_P,
            n_x, n_y,
            face_centroid, face_length,
            cell_centroid_P,
            cell_area_P,
            grad_nu_tilde_x_cell_P, grad_nu_tilde_y_cell_P,
        ):

        # non-orthogonal corrector at wall face
        coeff_ortho_nu_tilde, explicit_non_ortho_nu_tilde = non_ortho_corr_flux(
            n_x, n_y,
            face_centroid, face_length,
            cell_centroid_P, face_centroid,        
            grad_nu_tilde_x_cell_P, grad_nu_tilde_x_cell_P,
            grad_nu_tilde_y_cell_P, grad_nu_tilde_y_cell_P,
        )

        # get face values
        nu_tilde_f = self.get_face_nu_tilde(nu_tilde_cell=nu_tilde_P)
        combined_nu_f  = nu + nu_tilde_f 

        # per-cell prefactor: [(1 + cb2) / sigma] / V_cell
        coeff_1_cell_P = ((1 + constants.cb2) / constants.sigma) / cell_area_P

        # pure gradient face flux (equal & opposite for P and N)
        flux_f = combined_nu_f * (
            coeff_ortho_nu_tilde * (nu_tilde_f - nu_tilde_P)
            + explicit_non_ortho_nu_tilde
        )

        # explicit conservative diffusion term
        M_2_P = coeff_1_cell_P * flux_f

        # implicit conservative diffusion operator
        M_bar_2_PP = -coeff_1_cell_P * combined_nu_f * coeff_ortho_nu_tilde

        return M_2_P, M_bar_2_PP


    # ---------------- SA: Non-Conservative Diffusive Flux (weighted Laplacian) ---------------- #
    def sa_diffusive_2_flux(
            self,
            nu,
            nu_tilde_P,
            n_x, n_y,
            face_centroid, face_length,
            cell_centroid_P,
            cell_area_P,
            grad_nu_tilde_x_cell_P, grad_nu_tilde_y_cell_P,
        ):

        # non-orthogonal corrector at wall face
        coeff_ortho_nu_tilde, explicit_non_ortho_nu_tilde = non_ortho_corr_flux(
            n_x, n_y,
            face_centroid, face_length,
            cell_centroid_P, face_centroid,      
            grad_nu_tilde_x_cell_P, grad_nu_tilde_x_cell_P,
            grad_nu_tilde_y_cell_P, grad_nu_tilde_y_cell_P,
        )

        # get face value
        nu_tilde_f = self.get_face_nu_tilde(nu_tilde_cell=nu_tilde_P)

        # per-cell prefactor:  [-cb2 / sigma] / V_cell
        coeff_2_cell_P = -(constants.cb2 / constants.sigma) / cell_area_P  

        # cell-centered (nu + nu_tilde)
        combined_nu_P  = nu + nu_tilde_P                                 

        # pure gradient face flux (equal & opposite for P and N)
        flux_f = coeff_ortho_nu_tilde * (nu_tilde_f - nu_tilde_P) + explicit_non_ortho_nu_tilde

        # explicit non-conservative diffusion term
        M_3_P = coeff_2_cell_P * combined_nu_P * flux_f

        # implicit non-conservative diffusion operator
        M_bar_3_PP = -coeff_2_cell_P * combined_nu_P * coeff_ortho_nu_tilde

        return M_3_P, M_bar_3_PP
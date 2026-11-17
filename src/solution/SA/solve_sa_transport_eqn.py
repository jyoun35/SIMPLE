from .advection_diffusion_operator import *
from .production_and_destruction import *
from ..SIMPLE import _linear_urf

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve_sa_transport_eqn(iter, mesh, soln, mu, BCs, URF, A_u_inv, A_v_inv):
    """
    Solve a Newton-Raphson linear system for the change in modified diffusivity (nu_tilde) based on the Spalart-Allmaras transport equation.
    """

    nu = mu # using constant density (ρ=1)

    # construct advection-diffusion operator and production/destruction arrays
    M_full, M_bar = construct_advection_diffusion_operator(iter, mesh, soln, mu, BCs, A_u_inv, A_v_inv) # corresponds to Eq. (14) in original paper
    P, P_prime, P_full = construct_production_arrays(mesh, soln, nu, BCs)                               # corresponds to Eq. (15) in original paper
    D, D_prime, D_full = construct_destruction_arrays(mesh, soln, nu, BCs)                              # corresponds to Eq. (16) in original paper

    # compute (D\bar - P\bar) as per Eq. (40) in original paper (to ensure solution positivity)
    pos_D_minus_P = np.maximum(D - P, 0.0)
    pos_Dprime_minus_Pprime = np.maximum(D_prime - P_prime, 0.0)
    D_bar_minus_P_bar = pos_D_minus_P + pos_Dprime_minus_Pprime * soln.nu_tilde

    # compute residual for nu_tilde transport equation
    nu_tilde_residual = M_full + P_full - D_full

    # construct LHS and RHS for Newton-Raphson iteration linear system
    LHS_operator = M_bar - sp.diags(D_bar_minus_P_bar)
    LHS_operator = LHS_operator.tocsr()
    RHS_source = -(M_full + P_full - D_full)
    
    # solve the linear system for change in nu_tilde
    delta_nu_tilde = spla.spsolve(LHS_operator, RHS_source)
    
    # update solution with specified URF
    alpha_nu_tilde = _linear_urf(iter, URF["alpha-nu_tilde"])
    soln.nu_tilde = soln.nu_tilde + (alpha_nu_tilde * delta_nu_tilde)

    # clamp the solution to ensure non-negativity (this is a safeguard against numerical instability)
    soln.nu_tilde = np.maximum(soln.nu_tilde, 0.0)

    # transform nu_tilde to nu_t via f_v1 damping function
    X = soln.nu_tilde / nu
    f_v1 = X**3 / (X**3 + constants.cnu1**3)
    soln.nu_t = soln.nu_tilde * f_v1

    return soln, nu_tilde_residual